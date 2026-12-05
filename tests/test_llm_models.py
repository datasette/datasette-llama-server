from importlib import metadata

import llm
import pytest
import pytest_asyncio
from conftest import fake_model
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


def test_manager_not_running_registers_nothing(fake_llama_server):
    manager = LlamaServerManager(fake_llama_server.config())
    manager._enabled.add(TEXT)
    set_manager(manager)
    assert our_models() == []


@pytest_asyncio.fixture
async def running(datasette_factory, fake_llama_server):
    fake_llama_server.set_models(
        fake_model(TEXT),
        fake_model(VISION, vision=True),
        fake_model("other/NotEnabled-GGUF:Q4"),
    )
    datasette = await datasette_factory(fake_llama_server.config())
    manager = datasette._llama_server
    assert manager.state == "running"
    return datasette, manager


@pytest.mark.asyncio
async def test_registers_enabled_models(running):
    datasette, manager = running
    assert our_models() == []
    await manager.enable_model(TEXT)
    await manager.enable_model(VISION)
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
            assert model.api_base == f"http://127.0.0.1:{manager.port}/v1"
            assert model.headers == {"Authorization": f"Bearer {manager._api_key}"}
    assert registered[0].model.model_name == TEXT
    assert registered[0].model.vision is False
    assert registered[1].async_model.vision is True

    await manager.disable_model(VISION)
    assert [m.model.model_id for m in our_models()] == ["llama-server/" + TEXT]


@pytest.mark.asyncio
async def test_models_visible_to_datasette_llm_and_agent(running):
    datasette, manager = running
    await manager.enable_model(TEXT)
    await manager.enable_model(VISION)
    llm_ids = [m.model_id for m in await LLM(datasette).models()]
    assert "llama-server/" + TEXT in llm_ids
    assert "llama-server/" + VISION in llm_ids
    assert "llama-server/other/NotEnabled-GGUF:Q4" not in llm_ids

    agent_ids, _ = await get_agent_models(datasette, {"id": "root"})
    assert "llama-server/" + TEXT in agent_ids
    assert "llama-server/" + VISION in agent_ids


@pytest.mark.asyncio
async def test_models_disappear_after_shutdown(running):
    datasette, manager = running
    await manager.enable_model(TEXT)
    assert our_models()
    await datasette.invoke_shutdown()
    assert our_models() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_prompt_end_to_end(running, fake_llama_server, stream):
    datasette, manager = running
    fake_llama_server.update(chat_reply="Hi there from the fake")
    await manager.enable_model(TEXT)
    model = await LLM(datasette).model("llama-server/" + TEXT)
    response = await model.prompt("Say hi", stream=stream)
    assert await response.text() == "Hi there from the fake"
    chat_requests = fake_llama_server.chat_requests
    assert len(chat_requests) == 1
    request = chat_requests[0]
    assert request["authorization"] == f"Bearer {manager._api_key}"
    assert request["authorization"] != "Bearer DUMMY_KEY"
    assert request["body"]["model"] == TEXT
    assert request["body"]["stream"] is stream
    assert request["body"]["messages"][-1]["content"] == "Say hi"
