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
    normalize_base_url,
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
    await manager.enable_model("a/b:Q4")
    # Prompts could never work, so nothing is registered
    assert manager.llm_models() == []
    with pytest.raises(LlamaServerError) as excinfo:
        await manager.ensure_started()
    assert "llama-server is not installed" in excinfo.value.message


@pytest.mark.asyncio
async def test_lazy_by_default(fake_llama_server):
    manager = LlamaServerManager(fake_llama_server.config())
    assert manager.autostart is False
    assert manager.should_run is False
    status = manager.status()
    assert status["state"] == "stopped"
    assert status["error"] is None
    assert status["autostart"] is False
    assert status["mode"] == "managed"
    assert fake_llama_server.launches == []
    # Explicit start works with autostart off
    try:
        assert (await manager.start())["state"] == "running"
    finally:
        await manager.stop()
    assert LlamaServerManager(fake_llama_server.config(autostart=True)).should_run


@pytest.mark.asyncio
async def test_ensure_started_concurrent_single_launch(fake_llama_server):
    fake_llama_server.update(startup_delay=0.3)
    manager = LlamaServerManager(fake_llama_server.config())
    try:
        await asyncio.gather(*[manager.ensure_started() for _ in range(5)])
        assert manager.state == "running"
        assert len(fake_llama_server.launches) == 1
        await manager.ensure_started()
        assert len(fake_llama_server.launches) == 1
    finally:
        await manager.stop()


@pytest.mark.asyncio
async def test_ensure_started_retries_after_failure_and_crash(fake_llama_server):
    fake_llama_server.update(exit_immediately=2)
    manager = LlamaServerManager(fake_llama_server.config())
    try:
        with pytest.raises(LlamaServerError) as excinfo:
            await manager.ensure_started()
        assert excinfo.value.message == (
            "llama-server could not be started: "
            "llama-server exited during startup with code 2"
        )
        fake_llama_server.update(exit_immediately=None)
        await manager.ensure_started()
        assert manager.state == "running"
        os.kill(manager.pid, signal.SIGKILL)
        await wait_for_state(manager, {"failed"})
        await manager.ensure_started()
        assert manager.state == "running"
        assert len(fake_llama_server.launches) == 3
    finally:
        await manager.stop()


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
            "--models-max", "2", "--metrics", "--sleep-idle-seconds", "900",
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
        fake_llama_server.config(port=port, args=["--models-max", "3", "--sleep-idle-seconds", "60"])
    )
    try:
        await manager.start()
        assert manager.port == port
        # The user's --sleep-idle-seconds wins and is not repeated
        assert fake_llama_server.launches[0]["argv"][-5:] == [
            "--models-max", "3", "--sleep-idle-seconds", "60", "--metrics",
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
    assert manager.current_connection() is None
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
    assert manager.current_connection() is None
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
    await manager.enable_model("c/d:Q8", vision=True)
    await manager.enable_model("c/d:Q8")
    await manager.disable_model("a/b:Q4")
    assert manager.enabled_models == {"c/d:Q8"}
    datasette.close()

    datasette2 = Datasette(memory=True, internal=str(internal))
    db2 = datasette2.get_internal_database()
    manager2 = LlamaServerManager({}, internal_db=db2)
    assert manager2.enabled_models == set()
    assert await manager2.load_enabled() == {"c/d:Q8"}
    rows = (await db2.execute("select model_id, vision from llama_server_enabled_models")).rows
    assert [tuple(r) for r in rows] == [("c/d:Q8", 1)]
    datasette2.close()


@pytest.mark.asyncio
async def test_llm_models_record(fake_llama_server, tmp_path):
    fake_llama_server.set_models(
        fake_model("u/text-GGUF:Q4"),
        fake_model("u/vision-GGUF:Q4", vision=True),
        fake_model("u/not-enabled-GGUF:Q4"),
        fake_model("u/partial-GGUF:Q4", status="incomplete"),
    )
    datasette = Datasette(memory=True, internal=str(tmp_path / "internal.db"))
    db = datasette.get_internal_database()
    manager = LlamaServerManager(fake_llama_server.config(), internal_db=db)
    for model_id in ("u/text-GGUF:Q4", "u/vision-GGUF:Q4", "u/partial-GGUF:Q4", "u/gone-GGUF:Q4"):
        await manager.enable_model(model_id)

    def records():
        return [(m.llm_model_id, m.router_model_id, m.vision) for m in manager.llm_models()]

    # Registered from the enabled list while stopped; vision unknown yet
    assert manager.state == "stopped"
    assert records() == [
        ("llama-server/u/text-GGUF:Q4", "u/text-GGUF:Q4", False),
        ("llama-server/u/vision-GGUF:Q4", "u/vision-GGUF:Q4", False),
        ("llama-server/u/partial-GGUF:Q4", "u/partial-GGUF:Q4", False),
        ("llama-server/u/gone-GGUF:Q4", "u/gone-GGUF:Q4", False),
    ]
    await manager.start()
    try:
        connection = manager.current_connection()
        assert connection.api_base == f"http://127.0.0.1:{manager.port}/v1"
        assert connection.api_key == manager._api_key
        # The snapshot fixed the vision flag and hides incomplete models
        assert sorted(records()) == [
            ("llama-server/u/gone-GGUF:Q4", "u/gone-GGUF:Q4", False),
            ("llama-server/u/text-GGUF:Q4", "u/text-GGUF:Q4", False),
            ("llama-server/u/vision-GGUF:Q4", "u/vision-GGUF:Q4", True),
        ]
    finally:
        await manager.stop()
    # The corrected vision flag was persisted
    manager2 = LlamaServerManager(fake_llama_server.config(), internal_db=db)
    await manager2.load_enabled()
    assert ("llama-server/u/vision-GGUF:Q4", "u/vision-GGUF:Q4", True) in [
        (m.llm_model_id, m.router_model_id, m.vision) for m in manager2.llm_models()
    ]
    datasette.close()


@pytest.mark.asyncio
async def test_autostart_true_starts_from_background_task(datasette_factory, fake_llama_server):
    fake_llama_server.set_models("u/a-GGUF:Q4")
    datasette = await datasette_factory(fake_llama_server.config(autostart=True), start=False)
    manager = datasette._llama_server
    assert get_manager() is manager
    await wait_for_state(manager, {"running"})
    await wait_for_state_snapshot(manager)
    assert [m["id"] for m in manager.models_snapshot] == ["u/a-GGUF:Q4"]
    tasks = {t.name: t for t in datasette._background_tasks.tasks()}
    assert tasks["llama-server"].state == "running"
    pid = manager.pid

    await datasette.invoke_shutdown()
    assert manager.state == "stopped"
    assert not pid_alive(pid)
    assert get_manager() is None
    assert tasks["llama-server"].state == "cancelled"


async def wait_for_state_snapshot(manager):
    for _ in range(100):
        if manager.models_snapshot:
            return
        await asyncio.sleep(0.05)


@pytest.mark.asyncio
async def test_serving_requests_does_not_launch(datasette_factory, fake_llama_server):
    datasette = await datasette_factory(fake_llama_server.config(), start=False)
    response = await datasette.client.get("/")
    assert response.status_code == 200
    await asyncio.sleep(0.2)
    assert datasette._llama_server.state == "stopped"
    assert "llama-server" not in {t.name for t in datasette._background_tasks.tasks()}
    assert fake_llama_server.launches == []


@pytest.mark.asyncio
async def test_datasette_factory_start_true_is_running(datasette_factory, fake_llama_server):
    datasette = await datasette_factory(fake_llama_server.config())
    manager = datasette._llama_server
    assert manager.state == "running"
    pid = manager.pid
    await datasette.invoke_shutdown()
    assert not pid_alive(pid)


@pytest.mark.asyncio
async def test_not_found_does_not_break_startup(datasette_factory):
    datasette = await datasette_factory({})
    assert datasette._llama_server.state == "not_found"
    response = await datasette.client.get("/-/plugins.json")
    assert response.status_code == 200


@pytest.mark.asyncio
async def test_shutdown_keeps_newer_manager(datasette_factory, fake_llama_server):
    first = await datasette_factory(fake_llama_server.config(), start=False)
    second = await datasette_factory(fake_llama_server.config(), start=False)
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


# External llama-server (base_url)


@pytest.mark.parametrize(
    "value,expected",
    [
        ("http://127.0.0.1:8080", "http://127.0.0.1:8080"),
        ("http://127.0.0.1:8080/", "http://127.0.0.1:8080"),
        ("http://127.0.0.1:8080/v1", "http://127.0.0.1:8080"),
        ("http://127.0.0.1:8080/v1/", "http://127.0.0.1:8080"),
        ("https://llama.example.com/proxy/v1", "https://llama.example.com/proxy"),
    ],
)
def test_normalize_base_url(value, expected):
    assert normalize_base_url(value) == (expected, None)


@pytest.mark.parametrize(
    "value", ["", "127.0.0.1:8080", "ftp://host", "http://", "http://h:99999", "http://h/?x=1", 8080]
)
@pytest.mark.asyncio
async def test_invalid_base_url_is_failed_state(value, datasette_factory):
    datasette = await datasette_factory({"base_url": value, "autostart": True})
    manager = datasette._llama_server
    assert manager.mode == "external"
    assert manager.state == "failed"
    assert "base_url" in manager.error
    assert manager.should_run is False
    await manager.enable_model("a/b:Q4")
    assert manager.llm_models() == []
    with pytest.raises(LlamaServerError):
        await manager.ensure_started()


@pytest.mark.asyncio
async def test_external_status_and_router_mode(datasette_factory, external_llama_server):
    server = external_llama_server(models=[fake_model("u/a-GGUF:Q4")])
    datasette = await datasette_factory(
        {"base_url": server.base_url + "/", "path": "/nonexistent", "port": 1, "args": ["--x"]},
        start=False,
    )
    manager = datasette._llama_server
    status = manager.status()
    assert status["mode"] == "external"
    assert status["state"] == "stopped"
    assert status["router"] is None
    assert status["base_url"] == server.base_url
    assert status["binary_path"] is None
    assert status["port"] is None
    assert status["pid"] is None

    status = await manager.start()
    assert status["state"] == "running"
    assert status["router"] is True
    assert status["build_info"] == "fake-b1"
    assert status["pid"] is None and status["port"] is None
    assert [m["id"] for m in manager.models_snapshot] == ["u/a-GGUF:Q4"]
    await manager.install_model("u/b-GGUF:Q8")
    assert len(server.fake.launches) == 1

    await datasette.invoke_shutdown()
    assert manager.state == "stopped"
    assert server.alive()


@pytest.mark.asyncio
async def test_external_single_model(datasette_factory, external_llama_server):
    server = external_llama_server(
        single_model=True,
        models=[fake_model("Qwen4-35B-A3B", vision=True, context_length=32768)],
    )
    datasette = await datasette_factory({"base_url": server.base_url})
    manager = datasette._llama_server
    assert manager.state == "running"
    assert manager.router is False
    described = await manager.describe_models()
    assert described == [
        {
            "id": "Qwen4-35B-A3B",
            "llm_model_id": "llama-server/Qwen4-35B-A3B",
            "status": "loaded",
            "failed": False,
            "exit_code": None,
            "progress": None,
            "vision": True,
            "context_length": 32768,
            "size": 34164760064,
            "can_remove": None,
            "source": None,
            "enabled": False,
            "usable": True,
            "load_error": None,
        }
    ]
    before = len(server.fake.requests)
    for call in (
        manager.install_model("a/b:Q4"),
        manager.load_model("Qwen4-35B-A3B"),
        manager.unload_model("Qwen4-35B-A3B"),
        manager.delete_model("Qwen4-35B-A3B"),
    ):
        with pytest.raises(LlamaServerError) as excinfo:
            await call
        assert excinfo.value.message == (
            f"The llama-server at {server.base_url} is not running in router mode"
        )
    assert len(server.fake.requests) == before
    await manager.enable_model("Qwen4-35B-A3B")
    assert [(m.llm_model_id, m.vision) for m in manager.llm_models()] == [
        ("llama-server/Qwen4-35B-A3B", True)
    ]


@pytest.mark.asyncio
async def test_external_lazy_no_probe(datasette_factory, external_llama_server):
    server = external_llama_server()
    before = len(server.fake.requests)
    datasette = await datasette_factory({"base_url": server.base_url}, start=False)
    await datasette.client.get("/")
    await asyncio.sleep(0.2)
    assert datasette._llama_server.state == "stopped"
    assert len(server.fake.requests) == before


@pytest.mark.asyncio
async def test_external_run_loop_follows_server(external_llama_server):
    server = external_llama_server(start=False, models=["u/a-GGUF:Q4"])
    manager = LlamaServerManager(
        {"base_url": server.base_url, "autostart": True}, refresh_interval=0.1
    )
    assert manager.should_run
    task = asyncio.create_task(manager.run())
    try:
        await wait_for_state(manager, {"failed"})
        assert manager.error.startswith(f"Could not reach llama-server at {server.base_url}")
        assert manager.router is None
        server.start()
        await wait_for_state(manager, {"running"})
        assert manager.router is True
        assert [m["id"] for m in manager.models_snapshot] == ["u/a-GGUF:Q4"]
        server.stop()
        await wait_for_state(manager, {"failed"})
        server.start()
        await wait_for_state(manager, {"running"})
    finally:
        task.cancel()
        await manager.stop()
    assert server.alive()


@pytest.mark.asyncio
async def test_external_autostart_background_task_and_shutdown(
    datasette_factory, external_llama_server
):
    server = external_llama_server()
    datasette = await datasette_factory(
        {"base_url": server.base_url, "autostart": True}, start=False
    )
    manager = datasette._llama_server
    await wait_for_state(manager, {"running"})
    await datasette.invoke_shutdown()
    assert server.alive()
    assert manager.state == "stopped"


@pytest.mark.asyncio
async def test_default_without_base_url_launches_own_server(
    datasette_factory, fake_llama_server, monkeypatch
):
    """No base_url: launch our own llama-server on an unused port with a random key."""
    keys = []
    for _ in range(2):
        datasette = await datasette_factory(fake_llama_server.config())
        manager = datasette._llama_server
        assert manager.mode == "managed"
        assert manager.state == "running"
        assert manager.pid is not None
        assert manager.base_url == f"http://127.0.0.1:{manager.port}"
        keys.append(manager._api_key)
        await datasette.invoke_shutdown()
    launches = fake_llama_server.launches
    assert len(launches) == 2
    assert all(launch["has_api_key"] for launch in launches)
    assert keys[0] != keys[1] and len(keys[0]) >= 32
    assert {r["authorization"] for r in fake_llama_server.requests if r["path"] == "/props"} == {
        f"Bearer {key}" for key in keys
    }


QWEN4 = "unsloth/Qwen4-35B-A3B-GGUF:Q4_K_M"
QWEN4_LOAD_LOG = [
    f"0.35.507.386 I srv          load: spawning server instance with name={QWEN4} on port 55381",
    "0.35.507.407 I srv          load: spawning server instance with args:",
    "[55381] 0.00.000.928 I srv  llama_server: initializing ...",
    "[55381] 0.00.657.119 E llama_model_load: error loading model: error loading model "
    "vocabulary: unknown pre-tokenizer type: 'qwen4'",
    "[55381] 0.00.657.124 E llama_model_load_from_file_impl: failed to load model",
    f"0.36.296.154 I srv           run: instance name={QWEN4} exited with status 1",
]


def manager_with_log(fake_llama_server, lines):
    manager = LlamaServerManager(fake_llama_server.config())
    for line in lines:
        manager._append_log(line)
    return manager


def test_load_failure_from_log(fake_llama_server):
    manager = manager_with_log(fake_llama_server, QWEN4_LOAD_LOG)
    manager.props = {"build_info": "b12774-171527522"}
    assert manager.log_tail() == QWEN4_LOAD_LOG
    assert manager.load_failure("other/Model-GGUF:Q4_K_M") is None
    assert manager.load_failure(QWEN4) == {
        "reason": "error loading model vocabulary: unknown pre-tokenizer type: 'qwen4'",
        "hint": (
            "This llama-server (b12774-171527522) is probably too old for this model. "
            "Update llama-server and try again."
        ),
        "lines": [
            "llama_model_load: error loading model: error loading model vocabulary: "
            "unknown pre-tokenizer type: 'qwen4'",
            "llama_model_load_from_file_impl: failed to load model",
        ],
    }


def test_load_failure_without_a_known_cause_has_no_hint(fake_llama_server):
    lines = [
        "0.01.000.000 I srv          load: spawning server instance with name=a/B-GGUF:Q4 on port 5001",
        "[5001] 0.00.100.000 E srv    load_model: failed to load model, '/tmp/b.gguf'",
        # Another instance's errors are not this model's
        "[5002] 0.00.100.000 E srv    load_model: something else",
    ]
    failure = manager_with_log(fake_llama_server, lines).load_failure("a/B-GGUF:Q4")
    assert failure == {
        "reason": "failed to load model, '/tmp/b.gguf'",
        "hint": None,
        "lines": ["srv    load_model: failed to load model, '/tmp/b.gguf'"],
    }


def test_load_failure_cleared_by_the_next_load(fake_llama_server):
    manager = manager_with_log(fake_llama_server, QWEN4_LOAD_LOG)
    manager._append_log(
        f"0.50.000.000 I srv          load: spawning server instance with name={QWEN4} on port 55390"
    )
    assert manager.load_failure(QWEN4) is None
    # Port 55381 belonged to the previous attempt
    manager._append_log("[55381] 0.00.700.000 E srv  late: late line")
    assert manager.load_failure(QWEN4) is None


def test_load_failure_keeps_a_bounded_number_of_lines(fake_llama_server):
    lines = [QWEN4_LOAD_LOG[0]] + [f"[55381] 0.00.1 E srv  x: error {n}" for n in range(100)]
    failure = manager_with_log(fake_llama_server, lines).load_failure(QWEN4)
    assert len(failure["lines"]) == 20
    assert failure["reason"] == "error 0"


@pytest.mark.asyncio
async def test_describe_models_includes_load_error(fake_llama_server):
    fake_llama_server.set_models(fake_model(QWEN4), fake_model("unsloth/Text-GGUF:Q4_K_M"))
    fake_llama_server.update(fail_load=[QWEN4])
    manager = LlamaServerManager(fake_llama_server.config())
    await manager.start()
    try:
        with pytest.raises(LlamaServerError):
            await manager.load_model(QWEN4)
        failure = await manager.wait_for_load_failure(QWEN4)
        assert failure["reason"].endswith("unknown pre-tokenizer type: 'qwen4'")
        described = {m["id"]: m for m in await manager.describe_models()}
        assert described[QWEN4]["failed"] is True
        assert described[QWEN4]["load_error"] == failure
        assert described["unsloth/Text-GGUF:Q4_K_M"]["load_error"] is None
        # A restart forgets the old server's failures
        await manager.restart()
        assert manager.load_failure(QWEN4) is None
    finally:
        await manager.stop()
