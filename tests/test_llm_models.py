import asyncio
import os
import signal
from importlib import metadata

import llm
import pytest
import pytest_asyncio
from conftest import fake_model, wait_for_state
from datasette_agent.models import get_agent_models
from datasette_llm import LLM

from datasette_llama_server import llm_models
from datasette_llama_server.manager import LlamaServerManager, set_manager

TEXT = "unsloth/Qwen3.5-4B-GGUF:Q4_K_XL"
VISION = "unsloth/Qwen3.6-27B-GGUF:Q4_K_M"


def our_models():
    return [
        m for m in llm.get_models_with_aliases()
        if m.model.model_id.startswith("llama-server/")
    ]


def test_entry_point_declared():
    entry_points = metadata.distribution("datasette-llama-server").entry_points
    llm_eps = [ep for ep in entry_points if ep.group == "llm"]
    assert [ep.value for ep in llm_eps] == ["datasette_llama_server.llm_models"]


def test_hook_loaded_through_entry_point():
    llm.get_models_with_aliases()
    from llm.plugins import pm

    assert pm.get_plugin("llama_server") is llm_models


def test_no_manager_registers_nothing():
    set_manager(None)
    assert our_models() == []


@pytest.mark.asyncio
async def test_binary_not_found_registers_nothing():
    manager = LlamaServerManager({})
    await manager.enable_model(TEXT)
    set_manager(manager)
    assert manager.state == "not_found"
    assert our_models() == []


@pytest_asyncio.fixture
async def lazy(datasette_factory, fake_llama_server):
    """A served Datasette whose llama-server has not been started yet."""
    fake_llama_server.set_models(
        fake_model(TEXT),
        fake_model(VISION, vision=True),
        fake_model("other/NotEnabled-GGUF:Q4"),
    )
    datasette = await datasette_factory(fake_llama_server.config(), start=False)
    manager = datasette._llama_server
    assert manager.state == "stopped"
    return datasette, manager


@pytest.mark.asyncio
async def test_registers_enabled_models_while_stopped(lazy, fake_llama_server):
    datasette, manager = lazy
    assert our_models() == []
    await manager.enable_model(TEXT)
    await manager.enable_model(VISION, vision=True)
    registered = our_models()
    assert [m.model.model_id for m in registered] == [
        "llama-server/" + TEXT,
        "llama-server/" + VISION,
    ]
    for entry in registered:
        for model in (entry.model, entry.async_model):
            assert model.supports_tools is True
            assert model.needs_key is None
            assert model.key_env_var is None
            assert model.manager is manager
    assert registered[0].model.model_name == TEXT
    assert registered[0].model.vision is False
    assert registered[1].async_model.vision is True

    await manager.disable_model(VISION)
    assert [m.model.model_id for m in our_models()] == ["llama-server/" + TEXT]
    assert manager.state == "stopped"
    assert fake_llama_server.launches == []


@pytest.mark.asyncio
async def test_models_visible_to_datasette_llm_and_agent_while_stopped(
    lazy, fake_llama_server
):
    datasette, manager = lazy
    await manager.enable_model(TEXT)
    await manager.enable_model(VISION)
    llm_ids = [m.model_id for m in await LLM(datasette).models()]
    assert "llama-server/" + TEXT in llm_ids
    assert "llama-server/" + VISION in llm_ids
    assert "llama-server/other/NotEnabled-GGUF:Q4" not in llm_ids

    agent_ids, _ = await get_agent_models(datasette, {"id": "root"})
    assert "llama-server/" + TEXT in agent_ids
    assert "llama-server/" + VISION in agent_ids
    assert manager.state == "stopped"
    assert fake_llama_server.launches == []


@pytest.mark.asyncio
async def test_models_disappear_after_shutdown(lazy):
    datasette, manager = lazy
    await manager.enable_model(TEXT)
    assert our_models()
    await datasette.invoke_shutdown()
    assert our_models() == []


async def prompt(datasette, text="Say hi", stream=True):
    model = await LLM(datasette).model("llama-server/" + TEXT)
    response = await model.prompt(text, stream=stream)
    return await response.text()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_first_prompt_launches_server(lazy, fake_llama_server, stream):
    datasette, manager = lazy
    fake_llama_server.update(chat_reply="Hi there from the fake")
    await manager.enable_model(TEXT)
    assert fake_llama_server.launches == []
    assert await prompt(datasette, stream=stream) == "Hi there from the fake"
    assert manager.state == "running"
    assert len(fake_llama_server.launches) == 1
    chat_requests = fake_llama_server.chat_requests
    assert len(chat_requests) == 1
    request = chat_requests[0]
    assert request["authorization"] == f"Bearer {manager._api_key}"
    assert request["body"]["model"] == TEXT
    assert request["body"]["stream"] is stream
    assert request["body"]["messages"][-1]["content"] == "Say hi"


@pytest.mark.asyncio
async def test_concurrent_first_prompts_launch_once(lazy, fake_llama_server):
    datasette, manager = lazy
    fake_llama_server.update(startup_delay=0.3)
    await manager.enable_model(TEXT)
    results = await asyncio.gather(*[prompt(datasette, f"p{i}") for i in range(4)])
    assert len(set(results)) == 1
    assert len(fake_llama_server.launches) == 1
    assert len(fake_llama_server.chat_requests) == 4


@pytest.mark.asyncio
async def test_failed_start_is_prompt_error_then_retries(lazy, fake_llama_server):
    datasette, manager = lazy
    fake_llama_server.update(exit_immediately=1)
    await manager.enable_model(TEXT)
    with pytest.raises(llm.ModelError) as excinfo:
        await prompt(datasette)
    assert str(excinfo.value) == (
        "llama-server could not be started: "
        "llama-server exited during startup with code 1"
    )
    assert manager.state == "failed"
    fake_llama_server.update(exit_immediately=None)
    assert await prompt(datasette) == "Hello from the fake llama-server"
    assert len(fake_llama_server.launches) == 2


@pytest.mark.asyncio
async def test_crashed_server_restarts_on_next_prompt(lazy, fake_llama_server):
    datasette, manager = lazy
    await manager.enable_model(TEXT)
    await prompt(datasette)
    os.kill(manager.pid, signal.SIGKILL)
    await wait_for_state(manager, {"failed"})
    assert await prompt(datasette) == "Hello from the fake llama-server"
    assert manager.state == "running"
    assert len(fake_llama_server.launches) == 2


@pytest.mark.asyncio
async def test_sync_model_from_thread(lazy, fake_llama_server):
    datasette, manager = lazy
    await manager.enable_model(TEXT)
    model = llm.get_model("llama-server/" + TEXT)
    text = await asyncio.to_thread(lambda: model.prompt("Hi").text())
    assert text == "Hello from the fake llama-server"
    assert fake_llama_server.chat_requests[0]["authorization"] == (
        f"Bearer {manager._api_key}"
    )


@pytest.mark.asyncio
async def test_sync_model_inside_event_loop_is_clear_error(lazy):
    datasette, manager = lazy
    await manager.enable_model(TEXT)
    model = llm.get_model("llama-server/" + TEXT)
    with pytest.raises(llm.ModelError) as excinfo:
        model.prompt("Hi").text()
    assert "use the async model" in str(excinfo.value)


# External llama-server (base_url)


@pytest.mark.asyncio
@pytest.mark.parametrize("api_key", ["sekrit", None])
async def test_external_prompt(datasette_factory, external_llama_server, api_key):
    server = external_llama_server(api_key=api_key, models=[fake_model(TEXT)])
    # The fixture's own readiness check
    fixture_requests = len(server.fake.requests)
    config = {"base_url": server.base_url + "/v1/"}
    if api_key:
        config["api_key"] = api_key
    datasette = await datasette_factory(config, start=False)
    manager = datasette._llama_server
    assert manager.mode == "external"
    await manager.enable_model(TEXT)
    assert "llama-server/" + TEXT in [m.model_id for m in await LLM(datasette).models()]
    # Lazy: nothing has talked to the server yet
    assert len(server.fake.requests) == fixture_requests

    assert await prompt(datasette) == "Hello from the fake llama-server"
    assert manager.state == "running"
    assert manager.pid is None
    assert len(server.fake.launches) == 1
    authorization = server.fake.chat_requests[0]["authorization"]
    if api_key:
        assert authorization == "Bearer sekrit"
    else:
        # LLM's OpenAI client always sends its placeholder key
        assert authorization == "Bearer DUMMY_KEY"
    if api_key:
        ours = server.fake.requests[fixture_requests:]
        assert ours and all(r["authorization"] == "Bearer sekrit" for r in ours)


@pytest.mark.asyncio
async def test_external_wrong_key_is_prompt_error(datasette_factory, external_llama_server):
    server = external_llama_server(api_key="right", models=[fake_model(TEXT)])
    datasette = await datasette_factory(
        {"base_url": server.base_url, "api_key": "wrong"}, start=False
    )
    await datasette._llama_server.enable_model(TEXT)
    with pytest.raises(llm.ModelError) as excinfo:
        await prompt(datasette)
    assert "Invalid API Key" in str(excinfo.value)


@pytest.mark.asyncio
async def test_external_unreachable_prompt_then_recovers(
    datasette_factory, external_llama_server
):
    server = external_llama_server(start=False, models=[fake_model(TEXT)])
    datasette = await datasette_factory({"base_url": server.base_url}, start=False)
    await datasette._llama_server.enable_model(TEXT)
    with pytest.raises(llm.ModelError) as excinfo:
        await prompt(datasette)
    assert f"Could not reach llama-server at {server.base_url}" in str(excinfo.value)
    server.start()
    assert await prompt(datasette) == "Hello from the fake llama-server"


@pytest.mark.asyncio
async def test_external_single_model_prompt(datasette_factory, external_llama_server):
    server = external_llama_server(single_model=True, models=["Qwen4-35B-A3B"])
    datasette = await datasette_factory({"base_url": server.base_url})
    manager = datasette._llama_server
    assert manager.router is False
    await manager.enable_model("Qwen4-35B-A3B")
    model = await LLM(datasette).model("llama-server/Qwen4-35B-A3B")
    response = await model.prompt("Hi")
    assert await response.text() == "Hello from the fake llama-server"


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_failed_load_explains_why(lazy, fake_llama_server, stream):
    datasette, manager = lazy
    fake_llama_server.update(fail_load=[TEXT], build_info="b12774-171527522")
    await manager.enable_model(TEXT)
    with pytest.raises(llm.ModelError) as excinfo:
        await prompt(datasette, stream=stream)
    assert str(excinfo.value) == (
        f"{TEXT} failed to load: error loading model vocabulary: "
        "unknown pre-tokenizer type: 'qwen4'. "
        "This llama-server (b12774-171527522) is probably too old for this model. "
        "Update llama-server and try again."
    )
    assert manager.model_activity(TEXT).active == 0


@pytest.mark.asyncio
async def test_failed_load_without_logged_errors_keeps_the_original_error(
    lazy, fake_llama_server
):
    datasette, manager = lazy
    fake_llama_server.update(fail_load=[TEXT], fail_load_errors=[])
    await manager.enable_model(TEXT)
    with pytest.raises(Exception) as excinfo:
        await prompt(datasette)
    assert not isinstance(excinfo.value, llm.ModelError)
    assert f"model name={TEXT} failed to load" in str(excinfo.value)


@pytest.mark.asyncio
async def test_sync_model_failed_load_explains_why(lazy, fake_llama_server):
    datasette, manager = lazy
    fake_llama_server.update(fail_load=[TEXT])
    await manager.enable_model(TEXT)
    model = llm.get_model("llama-server/" + TEXT)

    def run():
        return model.prompt("Say hi").text()

    with pytest.raises(llm.ModelError) as excinfo:
        await asyncio.to_thread(run)
    assert "unknown pre-tokenizer type: 'qwen4'" in str(excinfo.value)
