import asyncio
import os
import signal
import sys
import types

import pytest
from conftest import (
    REAL_COMPANION_PATH,
    REAL_FIND_ON_PATH,
    fake_model,
    pid_alive,
    wait_for_state,
)
from datasette.app import Datasette

from datasette_llama_server import manager as manager_module
from datasette_llama_server.manager import (
    LlamaServerError,
    LlamaServerManager,
    describe_model,
    discover_binary,
    get_manager,
)


def make_executable(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\nexit 0\n")
    path.chmod(0o755)
    return path


@pytest.fixture
def real_discovery(monkeypatch, tmp_path):
    """Re-enable PATH and companion discovery, restricted to tmp_path."""
    monkeypatch.setattr(manager_module, "_find_on_path", REAL_FIND_ON_PATH)
    monkeypatch.setattr(manager_module, "_companion_path", REAL_COMPANION_PATH)
    path_dir = tmp_path / "bin"
    path_dir.mkdir()
    monkeypatch.setenv("PATH", str(path_dir))
    monkeypatch.setitem(sys.modules, "datasette_llama_server_mac", None)
    return path_dir


def install_companion(monkeypatch, path):
    module = types.ModuleType("datasette_llama_server_mac")
    module.get_llama_server_path = lambda: path
    monkeypatch.setitem(sys.modules, "datasette_llama_server_mac", module)


def test_discovery_order(real_discovery, monkeypatch, tmp_path):
    assert discover_binary() == (None, None, "llama-server was not found")

    on_path = make_executable(real_discovery / "llama-server")
    assert discover_binary() == (str(on_path), "path", None)

    companion = make_executable(tmp_path / "companion" / "llama-server")
    install_companion(monkeypatch, companion)
    assert discover_binary() == (str(companion), "companion", None)

    configured = make_executable(tmp_path / "configured" / "llama-server")
    assert discover_binary(str(configured)) == (str(configured), "config", None)


def test_discovery_configured_path_missing_does_not_fall_back(real_discovery):
    make_executable(real_discovery / "llama-server")
    path, source, error = discover_binary("/nonexistent/llama-server")
    assert path is None and source is None
    assert "/nonexistent/llama-server" in error


def test_discovery_companion_returning_none_falls_back(real_discovery, monkeypatch):
    on_path = make_executable(real_discovery / "llama-server")
    install_companion(monkeypatch, None)
    assert discover_binary() == (str(on_path), "path", None)


def test_autouse_fixture_hides_real_binary():
    assert discover_binary() == (None, None, "llama-server was not found")


@pytest.mark.asyncio
async def test_not_found_state():
    manager = LlamaServerManager({})
    assert manager.state == "not_found"
    status = await manager.start()
    assert status["state"] == "not_found"
    assert status["error"] == "llama-server was not found"
    assert manager.llm_models() is None


@pytest.mark.asyncio
async def test_disabled_state(fake_llama_server):
    manager = LlamaServerManager(fake_llama_server.config(autostart=False))
    assert manager.state == "disabled"
    await manager.start()
    assert manager.state == "disabled"
    assert fake_llama_server.launches == []


@pytest.mark.asyncio
async def test_start_stop(fake_llama_server):
    fake_llama_server.update(spawn_child=True)
    manager = LlamaServerManager(fake_llama_server.config(), stop_timeout=3)
    try:
        status = await manager.start()
        assert status["state"] == "running"
        assert status["build_info"] == "fake-b1"
        assert status["binary_source"] == "config"
        assert "api_key" not in str(status).lower()
        launch = fake_llama_server.launches[0]
        assert launch["pid"] == manager.pid
        # start_new_session puts the server in its own group
        assert launch["pgid"] == launch["pid"] != os.getpgid(0)
        assert launch["has_api_key"]
        argv = launch["argv"]
        assert argv[1:] == [
            "--no-ui", "--host", "127.0.0.1", "--port", str(manager.port),
            "--models-max", "1",
        ]
        assert manager._api_key not in " ".join(argv)
        child_pid = launch["child_pids"][0]
        assert pid_alive(child_pid)
        assert any("server is listening" in line for line in manager.log_tail())

        # Idempotent start
        await manager.start()
        assert len(fake_llama_server.launches) == 1
    finally:
        status = await manager.stop()
    assert status["state"] == "stopped"
    assert status["pid"] is None
    assert not pid_alive(launch["pid"])
    assert not pid_alive(child_pid)
    with pytest.raises(ProcessLookupError):
        os.killpg(launch["pgid"], 0)
    # Idempotent stop
    assert (await manager.stop())["state"] == "stopped"


@pytest.mark.asyncio
async def test_stop_escalates_to_sigkill(fake_llama_server):
    fake_llama_server.update(ignore_sigterm=True, spawn_child=True)
    manager = LlamaServerManager(fake_llama_server.config(), stop_timeout=0.5)
    await manager.start()
    launch = fake_llama_server.launches[0]
    await manager.stop()
    assert not pid_alive(launch["pid"])
    assert not pid_alive(launch["child_pids"][0])
    assert any("SIGKILL" in line for line in manager.log_tail())
    assert manager.exit_code == -signal.SIGKILL


@pytest.mark.asyncio
async def test_custom_args_and_port(fake_llama_server):
    port = manager_module._free_port()
    manager = LlamaServerManager(
        fake_llama_server.config(port=port, args=["--models-max", "2", "--sleep-idle-seconds", "60"])
    )
    try:
        await manager.start()
        assert manager.port == port
        assert fake_llama_server.launches[0]["argv"][-4:] == [
            "--models-max", "2", "--sleep-idle-seconds", "60",
        ]
    finally:
        await manager.stop()


@pytest.mark.asyncio
async def test_failed_start_process_exits(fake_llama_server):
    fake_llama_server.update(exit_immediately=3)
    manager = LlamaServerManager(fake_llama_server.config())
    status = await manager.start()
    assert status["state"] == "failed"
    assert status["error"] == "llama-server exited during startup with code 3"
    assert status["exit_code"] == 3
    assert any("told to exit" in line for line in status["log"])
    assert manager.llm_models() is None
    with pytest.raises(LlamaServerError):
        await manager.list_models()
    # stop() after a failure keeps the failure visible
    assert (await manager.stop())["state"] == "failed"

    # A later start can succeed
    fake_llama_server.update(exit_immediately=None)
    try:
        assert (await manager.start())["state"] == "running"
        assert manager.error is None
    finally:
        await manager.stop()


@pytest.mark.asyncio
async def test_failed_start_never_healthy(fake_llama_server):
    fake_llama_server.update(health_status=503)
    manager = LlamaServerManager(
        fake_llama_server.config(), startup_timeout=1, stop_timeout=2
    )
    status = await manager.start()
    assert status["state"] == "failed"
    assert "did not become healthy within 1 seconds" in status["error"]
    pid = fake_llama_server.launches[0]["pid"]
    assert not pid_alive(pid)


@pytest.mark.asyncio
async def test_unexpected_exit_is_failed(fake_llama_server):
    manager = LlamaServerManager(fake_llama_server.config())
    await manager.start()
    os.kill(manager.pid, signal.SIGKILL)
    await wait_for_state(manager, {"failed"})
    assert "exited unexpectedly" in manager.error
    assert manager.llm_models() is None
    await manager.stop()
    assert manager.state == "failed"


@pytest.mark.asyncio
async def test_router_api(fake_llama_server):
    fake_llama_server.set_models(
        fake_model("unsloth/Text-GGUF:Q4_K_M"),
        fake_model("unsloth/Vision-GGUF:Q4_K_M", vision=True),
    )
    fake_llama_server.update(fail_load=["unsloth/Text-GGUF:Q4_K_M"])
    manager = LlamaServerManager(fake_llama_server.config())
    await manager.start()
    try:
        models = await manager.list_models()
        assert [m["id"] for m in models] == [
            "unsloth/Text-GGUF:Q4_K_M",
            "unsloth/Vision-GGUF:Q4_K_M",
        ]
        assert manager.models_snapshot == models
        assert describe_model(models[1])["vision"] is True

        # Every non-health request carried the key
        requests = [r for r in fake_llama_server.requests if r["path"] != "/health"]
        assert requests
        assert all(r["authorization"] == f"Bearer {manager._api_key}" for r in requests)

        # Install, with a download that progresses on each poll
        assert await manager.install_model("user/new-GGUF:Q8_0") == {"success": True}
        described = {m["id"]: m for m in await manager.describe_models()}
        new = described["user/new-GGUF:Q8_0"]
        assert new["status"] == "downloading"
        assert new["usable"] is False
        assert new["progress"] == {"done": 333, "total": 1000}
        # Pause and resume
        await manager.unload_model("user/new-GGUF:Q8_0")
        described = {m["id"]: m for m in await manager.describe_models()}
        assert described["user/new-GGUF:Q8_0"]["status"] == "incomplete"
        await manager.install_model("user/new-GGUF:Q8_0")
        for _ in range(3):
            described = {m["id"]: m for m in await manager.describe_models()}
        assert described["user/new-GGUF:Q8_0"]["status"] == "unloaded"
        assert described["user/new-GGUF:Q8_0"]["progress"] is None

        with pytest.raises(LlamaServerError) as excinfo:
            await manager.install_model("bad")
        assert excinfo.value.status_code == 400
        assert excinfo.value.message == "model 'bad' resolves no file to download"

        assert await manager.load_model("unsloth/Vision-GGUF:Q4_K_M") == {"success": True}
        with pytest.raises(LlamaServerError) as excinfo:
            await manager.load_model("unsloth/Text-GGUF:Q4_K_M")
        assert excinfo.value.status_code == 500
        described = {m["id"]: m for m in await manager.describe_models()}
        assert described["unsloth/Vision-GGUF:Q4_K_M"]["status"] == "loaded"
        assert described["unsloth/Text-GGUF:Q4_K_M"]["failed"] is True
        assert described["unsloth/Text-GGUF:Q4_K_M"]["exit_code"] == 1

        await manager.unload_model("unsloth/Vision-GGUF:Q4_K_M")
        assert await manager.delete_model("user/new-GGUF:Q8_0") == {"success": True}
        assert "user/new-GGUF:Q8_0" not in [m["id"] for m in manager.models_snapshot]
        with pytest.raises(LlamaServerError) as excinfo:
            await manager.delete_model("user/new-GGUF:Q8_0")
        assert excinfo.value.status_code == 404
        assert "not found" in excinfo.value.message

        # A wrong key gets the router's 401 message
        real_key = manager._api_key
        manager._api_key = "wrong"
        with pytest.raises(LlamaServerError) as excinfo:
            await manager.list_models()
        assert excinfo.value.status_code == 401
        assert excinfo.value.message == "Invalid API Key"
        manager._api_key = real_key
    finally:
        await manager.stop()
    with pytest.raises(LlamaServerError) as excinfo:
        await manager.list_models()
    assert excinfo.value.status_code is None


def test_describe_model_sums_progress():
    record = {
        "id": "a/b:Q4",
        "status": {
            "value": "downloading",
            "progress": {
                "x": {"done": 10, "total": 100},
                "y": {"done": 5, "total": 50},
            },
        },
        "architecture": {"input_modalities": ["text"]},
    }
    described = describe_model(record, enabled=True)
    assert described["progress"] == {"done": 15, "total": 150}
    assert described["llm_model_id"] == "llama-server/a/b:Q4"
    assert described["enabled"] is True
    assert described["usable"] is False


@pytest.mark.asyncio
async def test_enabled_models_persist(tmp_path):
    internal = tmp_path / "internal.db"
    datasette = Datasette(memory=True, internal=str(internal))
    manager = LlamaServerManager({}, internal_db=datasette.get_internal_database())
    await manager.load_enabled()
    await manager.enable_model("a/b:Q4")
    await manager.enable_model("c/d:Q8")
    await manager.enable_model("c/d:Q8")
    await manager.disable_model("a/b:Q4")
    assert manager.enabled_models == {"c/d:Q8"}
    datasette.close()

    datasette2 = Datasette(memory=True, internal=str(internal))
    manager2 = LlamaServerManager({}, internal_db=datasette2.get_internal_database())
    assert manager2.enabled_models == set()
    assert await manager2.load_enabled() == {"c/d:Q8"}
    datasette2.close()


@pytest.mark.asyncio
async def test_llm_models_record(fake_llama_server):
    fake_llama_server.set_models(
        fake_model("u/text-GGUF:Q4"),
        fake_model("u/vision-GGUF:Q4", vision=True),
        fake_model("u/not-enabled-GGUF:Q4"),
        fake_model("u/partial-GGUF:Q4", status="incomplete"),
    )
    manager = LlamaServerManager(fake_llama_server.config())
    for model_id in ("u/text-GGUF:Q4", "u/vision-GGUF:Q4", "u/partial-GGUF:Q4", "u/gone-GGUF:Q4"):
        await manager.enable_model(model_id)
    assert manager.llm_models() is None
    await manager.start()
    try:
        info = manager.llm_models()
        assert info.api_base == f"http://127.0.0.1:{manager.port}/v1"
        assert info.api_key == manager._api_key
        assert [(m.llm_model_id, m.router_model_id, m.vision) for m in info.models] == [
            ("llama-server/u/text-GGUF:Q4", "u/text-GGUF:Q4", False),
            ("llama-server/u/vision-GGUF:Q4", "u/vision-GGUF:Q4", True),
        ]
    finally:
        await manager.stop()
    assert manager.llm_models() is None


@pytest.mark.asyncio
async def test_datasette_lifecycle(datasette_factory, fake_llama_server, tmp_path):
    fake_llama_server.set_models("u/a-GGUF:Q4")
    datasette = await datasette_factory(fake_llama_server.config())
    manager = datasette._llama_server
    assert get_manager() is manager
    assert manager.state == "running"
    assert [m["id"] for m in manager.models_snapshot] == ["u/a-GGUF:Q4"]
    tasks = {t.name: t for t in datasette._background_tasks.tasks()}
    assert tasks["llama-server"].state == "running"
    pid = manager.pid

    await datasette.invoke_shutdown()
    assert manager.state == "stopped"
    assert not pid_alive(pid)
    assert get_manager() is None
    assert tasks["llama-server"].state == "cancelled"


@pytest.mark.asyncio
async def test_startup_alone_does_not_launch(datasette_factory, fake_llama_server):
    datasette = await datasette_factory(fake_llama_server.config(), start=False)
    assert datasette._llama_server.state == "stopped"
    await asyncio.sleep(0.2)
    assert fake_llama_server.launches == []


@pytest.mark.asyncio
async def test_autostart_false_registers_no_task(datasette_factory, fake_llama_server):
    datasette = await datasette_factory(fake_llama_server.config(autostart=False))
    assert datasette._llama_server.state == "disabled"
    assert "llama-server" not in {t.name for t in datasette._background_tasks.tasks()}
    assert fake_llama_server.launches == []


@pytest.mark.asyncio
async def test_not_found_does_not_break_startup(datasette_factory):
    datasette = await datasette_factory({})
    assert datasette._llama_server.state == "not_found"
    response = await datasette.client.get("/-/plugins.json")
    assert response.status_code == 200


@pytest.mark.asyncio
async def test_shutdown_keeps_newer_manager(datasette_factory, fake_llama_server):
    first = await datasette_factory(fake_llama_server.config(autostart=False))
    second = await datasette_factory(fake_llama_server.config(autostart=False))
    assert get_manager() is second._llama_server
    await first.invoke_shutdown()
    assert get_manager() is second._llama_server


@pytest.mark.asyncio
async def test_manage_action_registered():
    datasette = Datasette(memory=True)
    datasette.root_enabled = True
    await datasette.invoke_startup()
    assert "manage-llama-server" in datasette.actions
    assert await datasette.allowed(action="manage-llama-server", actor={"id": "root"})
    assert not await datasette.allowed(action="manage-llama-server", actor={"id": "x"})
    assert not await datasette.allowed(action="manage-llama-server", actor=None)
