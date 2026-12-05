import asyncio
from urllib.parse import parse_qs

import llm
import pytest
from conftest import fake_model, wait_for_state
from datasette_llm import LLM

from datasette_llama_server.manager import LlamaServerError, LlamaServerManager
from datasette_llama_server.monitor import (
    CommandMissing,
    Monitor,
    get_monitor,
    model_memory,
    parse_ioreg,
    parse_metrics,
    parse_ps,
)

ROOT = {"id": "root"}
A = "unsloth/A-GGUF:Q4_K_M"
B = "unsloth/B-GGUF:Q4_K_M"
C = "unsloth/C-GGUF:Q4_K_M"

METRICS_TEXT = """\
# HELP llamacpp:prompt_tokens_total Number of prompt tokens processed.
# TYPE llamacpp:prompt_tokens_total counter
llamacpp:prompt_tokens_total 265
llamacpp:tokens_predicted_total 500
llamacpp:n_decode_total 742
llamacpp:predicted_tokens_seconds 123.746
llamacpp:requests_processing 1
llamacpp:requests_deferred 0
llamacpp:spec_decode_accepted{kind="draft"} 3
not a metric line
"""


def test_parse_metrics():
    metrics = parse_metrics(METRICS_TEXT)
    assert metrics["prompt_tokens_total"] == 265
    assert metrics["tokens_predicted_total"] == 500
    assert metrics["n_decode_total"] == 742
    assert metrics["predicted_tokens_seconds"] == 123.746
    assert metrics["requests_processing"] == 1
    assert metrics["spec_decode_accepted"] == 3
    assert "HELP" not in str(metrics)


def test_parse_ioreg():
    text = '| |   "PerformanceStatistics" = {"Device Utilization %"=6,"Renderer Utilization %"=5}'
    assert parse_ioreg(text) == 6
    assert parse_ioreg('"Device Utilization %"=6\n"Device Utilization %" = 87') == 87
    assert parse_ioreg("nothing here") is None


def test_model_memory_by_alias():
    output = """\
  100     1  50000 /usr/bin/llama-server --no-ui --port 9000
  201   100 1000000 /usr/bin/llama-server --alias unsloth/A-GGUF:Q4_K_M --port 9001 --metrics
  202   100   2000 /usr/bin/llama-server --port 9002 --alias=unsloth/B-GGUF:Q4_K_M
  300     1 900000 /usr/bin/llama-server --alias unsloth/A-GGUF:Q4_K_M
  bad line
"""
    processes = parse_ps(output)
    assert len(processes) == 4
    assert model_memory(processes, 100) == {A: 1000000 * 1024, B: 2000 * 1024}


class FakeCommands:
    """Injected ``run_command``: records argv, returns canned ps/ioreg output."""

    def __init__(self, manager, gpu=42, rss_kb=1000):
        self.manager = manager
        self.calls = []
        self.gpu = gpu
        self.rss_kb = rss_kb
        self.missing = set()

    async def __call__(self, argv):
        self.calls.append(argv[0])
        if argv[0] in self.missing:
            raise CommandMissing(argv[0])
        if argv[0] == "ps":
            pid = self.manager.pid
            return (
                f"{pid + 100000} {pid} {self.rss_kb} llama-server --alias {A} --metrics\n"
                f"{pid + 100001} {pid} {self.rss_kb * 2} llama-server --alias {B}\n"
                f"{pid + 100002} 1 99999 llama-server --alias {C}\n"
            )
        if argv[0] == "ioreg":
            return f'"PerformanceStatistics" = {{"Device Utilization %"={self.gpu}}}'
        return None


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


async def running_manager(datasette_factory, fake, **config):
    datasette = await datasette_factory(fake.config(**config))
    datasette.root_enabled = True
    manager = datasette._llama_server
    assert manager.state == "running", manager.error
    return datasette, manager


def monitoring_requests(fake):
    return [r for r in fake.requests if r["path"] in ("/metrics", "/slots")]


@pytest.mark.asyncio
async def test_live_rate_and_model_readings(datasette_factory, fake_llama_server):
    fake_llama_server.set_models(
        fake_model(A, status="loaded"),
        fake_model(B, status="sleeping"),
        fake_model(C, status="loaded"),
        fake_model("other/Idle-GGUF:Q4", status="unloaded"),
    )
    fake_llama_server.update(
        metrics={
            A: {"n_decode_total": 100, "decode_step": 40, "requests_processing": 1,
                "requests_deferred": 2, "tokens_predicted_total": 500,
                "n_tokens_max": 12010, "predicted_tokens_seconds": 96.0},
            C: {"n_decode_total": 10, "tokens_predicted_total": 7},
        },
        slots={
            A: [
                {"id": 0, "n_ctx": 32768, "is_processing": True, "n_prompt_tokens": 265,
                 "next_token": [{"has_next_token": True, "n_decoded": 242}]},
                {"id": 1, "n_ctx": 32768, "is_processing": True, "n_prompt_tokens": 9000,
                 "next_token": [{"n_decoded": 480}]},
            ]
        },
    )
    datasette, manager = await running_manager(datasette_factory, fake_llama_server)
    clock = Clock()
    commands = FakeCommands(manager)
    monitor = Monitor(manager, run_command=commands, platform="darwin", clock=clock)

    first = await monitor.tick()
    # A was already busy on the first tick, so no rate yet
    assert first["tokens_per_second"] is None
    clock.now += 2.0
    second = await monitor.tick()
    assert second["tokens_per_second"] == 20.0
    assert monitor.peak == 20.0
    assert second["running"] == 1
    assert second["waiting"] == 2
    assert second["gpu_percent"] == 42
    assert second["memory_bytes"] == 3000 * 1024

    models = monitor.models
    assert set(models) == {A, B, C}
    assert models[A] == {
        "status": "loaded",
        "busy": True,
        "memory_bytes": 1000 * 1024,
        "context_size": 32768,
        "context_used": 9480,
        "context_peak": 12010,
        "idle_seconds": None,
        "prompts": 0,
        "tokens_generated": 500,
        "average_tokens_per_second": 96.0,
    }
    assert models[B]["status"] == "sleeping"
    assert models[B]["busy"] is False
    assert models[B]["memory_bytes"] == 2000 * 1024
    assert models[C]["busy"] is False
    assert models[C]["context_used"] is None
    assert models[C]["average_tokens_per_second"] is None
    assert models[C]["memory_bytes"] is None

    requests = monitoring_requests(fake_llama_server)
    # Every monitoring request passes autoload=false
    assert requests
    for request in requests:
        assert parse_qs(request["query"])["autoload"] == ["false"]
    # /slots only for the busy model; never for the idle or sleeping ones
    slot_models = {parse_qs(r["query"])["model"][0] for r in requests if r["path"] == "/slots"}
    assert slot_models == {A}
    metric_models = {parse_qs(r["query"])["model"][0] for r in requests if r["path"] == "/metrics"}
    assert metric_models == {A, C}
    state = fake_llama_server.read_state()
    assert "woken" not in state
    assert "autoloaded" not in state
    assert commands.calls.count("ps") == 2
    assert commands.calls.count("ioreg") == 2


@pytest.mark.asyncio
async def test_idle_rate_is_zero(datasette_factory, fake_llama_server):
    fake_llama_server.set_models(fake_model(A, status="loaded"))
    datasette, manager = await running_manager(datasette_factory, fake_llama_server)
    clock = Clock()
    monitor = Monitor(manager, run_command=FakeCommands(manager), platform="darwin", clock=clock)
    assert (await monitor.tick())["tokens_per_second"] == 0.0
    clock.now += 2
    sample = await monitor.tick()
    assert sample["tokens_per_second"] == 0.0
    assert sample["running"] == 0
    # Nothing loaded at all is idle too
    fake_llama_server.set_models(fake_model(A, status="unloaded"))
    clock.now += 2
    sample = await monitor.tick()
    assert sample["tokens_per_second"] == 0.0
    assert sample["memory_bytes"] == 1000 * 1024 * 3


@pytest.mark.asyncio
async def test_non_macos_and_missing_commands(datasette_factory, fake_llama_server):
    fake_llama_server.set_models(fake_model(A, status="loaded"))
    datasette, manager = await running_manager(datasette_factory, fake_llama_server)
    commands = FakeCommands(manager)
    monitor = Monitor(manager, run_command=commands, platform="linux")
    sample = await monitor.tick()
    assert sample["gpu_percent"] is None
    assert "ioreg" not in commands.calls
    assert monitor._system()["gpu_available"] is False

    commands.missing = {"ps", "ioreg"}
    monitor = Monitor(manager, run_command=commands, platform="darwin")
    assert monitor._system()["gpu_available"] is True
    commands.calls.clear()
    for _ in range(3):
        sample = await monitor.tick()
    assert sample["memory_bytes"] is None
    assert sample["gpu_percent"] is None
    assert monitor.models[A]["memory_bytes"] is None
    # A missing command is not retried
    assert commands.calls == ["ps", "ioreg"]
    assert monitor._system()["gpu_available"] is False


@pytest.mark.asyncio
async def test_real_commands_do_not_raise(datasette_factory, fake_llama_server):
    fake_llama_server.set_models(fake_model(A, status="loaded"))
    datasette, manager = await running_manager(datasette_factory, fake_llama_server)
    monitor = Monitor(manager)
    sample = await monitor.tick()
    # No model children exist for the fake, so ps maps nothing
    assert sample["memory_bytes"] == 0


@pytest.mark.asyncio
async def test_sampler_on_demand(datasette_factory, fake_llama_server):
    fake_llama_server.set_models(fake_model(A, status="loaded"))
    datasette, manager = await running_manager(datasette_factory, fake_llama_server)
    monitor = get_monitor(
        manager, interval=0.05, idle_timeout=0.4, run_command=FakeCommands(manager)
    )
    assert not monitor.running
    data = await monitor.snapshot()
    assert monitor.running
    assert data["available"] is True
    assert len(data["samples"]) == 1
    assert data["now"] == data["samples"][-1]
    await asyncio.sleep(0.3)
    data = await monitor.snapshot()
    assert len(data["samples"]) >= 3
    times = [s["t"] for s in data["samples"]]
    assert times == sorted(times)
    # No requests: the sampler stops itself
    await asyncio.sleep(0.8)
    assert not monitor.running
    count = len(fake_llama_server.requests)
    await asyncio.sleep(0.2)
    assert len(fake_llama_server.requests) == count
    # Restarting begins a fresh history
    data = await monitor.snapshot()
    assert monitor.running
    assert len(data["samples"]) == 1


@pytest.mark.asyncio
async def test_history_is_bounded(datasette_factory, fake_llama_server):
    datasette, manager = await running_manager(datasette_factory, fake_llama_server)
    monitor = Monitor(manager, history=5, run_command=FakeCommands(manager))
    for _ in range(8):
        await monitor.tick()
    assert len(monitor.samples) == 5


# Routes


@pytest.mark.asyncio
@pytest.mark.parametrize("actor", [None, {"id": "alice"}])
async def test_monitor_routes_need_permission(datasette_factory, fake_llama_server, actor):
    datasette = await datasette_factory(fake_llama_server.config(), start=False)
    datasette.root_enabled = True
    response = await datasette.client.get("/-/llama-server/api/monitor", actor=actor)
    assert response.status_code == 403
    response = await datasette.client.post(
        "/-/llama-server/api/stop-when-idle", json={"enabled": True}, actor=actor
    )
    assert response.status_code == 403


@pytest.mark.asyncio
async def test_monitor_route_not_running(datasette_factory, fake_llama_server):
    datasette = await datasette_factory(fake_llama_server.config(), start=False)
    datasette.root_enabled = True
    response = await datasette.client.get("/-/llama-server/api/monitor", actor=ROOT)
    assert response.status_code == 200
    data = response.json()
    assert data["ok"] is True
    assert data["available"] is False
    assert data["samples"] == []
    assert data["models"] == {}
    assert data["now"] is None
    assert data["interval"] == 2.0
    assert set(data["system"]) == {"memory_total_bytes", "gpu_available"}
    assert data["system"]["memory_total_bytes"] > 0
    assert data["settings"] == {
        "sleep_idle_seconds": 900,
        "stop_idle_seconds": 1800,
        "stop_when_idle": False,
        "stops_in_seconds": None,
    }
    # It never starts the server
    assert datasette._llama_server.state == "stopped"
    assert fake_llama_server.launches == []


@pytest.mark.asyncio
async def test_monitor_route_running(datasette_factory, fake_llama_server):
    fake_llama_server.set_models(fake_model(A, status="loaded"))
    datasette, manager = await running_manager(datasette_factory, fake_llama_server)
    get_monitor(manager, run_command=FakeCommands(manager))
    response = await datasette.client.get("/-/llama-server/api/monitor", actor=ROOT)
    data = response.json()
    assert set(data) == {
        "ok", "available", "interval", "now", "samples", "peak_tokens_per_second",
        "system", "models", "settings",
    }
    assert data["available"] is True
    assert set(data["now"]) == {
        "t", "tokens_per_second", "gpu_percent", "memory_bytes", "running", "waiting",
    }
    assert set(data["models"][A]) == {
        "status", "busy", "memory_bytes", "context_size", "context_used", "context_peak",
        "idle_seconds", "prompts", "tokens_generated", "average_tokens_per_second",
    }
    assert set(data["settings"]) == {
        "sleep_idle_seconds", "stop_idle_seconds", "stop_when_idle", "stops_in_seconds",
    }
    # The page is open, so the idle stop is at least a minute away
    assert 60 <= data["settings"]["stops_in_seconds"] <= 1800


@pytest.mark.asyncio
async def test_stop_when_idle_route(datasette_factory, fake_llama_server):
    datasette = await datasette_factory(fake_llama_server.config(), start=False)
    datasette.root_enabled = True
    manager = datasette._llama_server
    url = "/-/llama-server/api/stop-when-idle"
    response = await datasette.client.post(url, json={"enabled": True}, actor=ROOT)
    assert response.status_code == 409
    assert "not running" in response.json()["error"]

    manager.idle_check_interval = 0.05
    await manager.start()
    response = await datasette.client.post(url, json={"enabled": "yes"}, actor=ROOT)
    assert response.status_code == 400
    response = await datasette.client.post(url, json={"enabled": False}, actor=ROOT)
    assert response.json() == {"ok": True, "settings": manager.idle_settings()}
    assert manager.state == "running"
    response = await datasette.client.post(url, json={"enabled": True}, actor=ROOT)
    assert response.status_code == 200
    assert response.json()["settings"]["stop_when_idle"] is True
    await wait_for_state(manager, {"stopped"}, timeout=5)
    assert manager.stop_when_idle is False


# Prompt accounting


@pytest.mark.asyncio
async def test_prompt_accounting(datasette_factory, fake_llama_server):
    fake_llama_server.set_models(fake_model(A))
    datasette, manager = await running_manager(datasette_factory, fake_llama_server)
    await manager.enable_model(A)
    await manager.enable_model("missing/Model-GGUF:Q4")
    model = await LLM(datasette).model("llama-server/" + A)
    response = await model.prompt("Hi")
    await response.text()
    activity = manager.model_activity(A)
    assert (activity.active, activity.prompts) == (0, 1)
    assert activity.last_activity is not None

    monitor = get_monitor(manager, run_command=FakeCommands(manager))
    await monitor.tick()
    assert monitor.models[A]["prompts"] == 1
    assert monitor.models[A]["idle_seconds"] == 0

    # Finished on error too
    model = await LLM(datasette).model("llama-server/missing/Model-GGUF:Q4")
    with pytest.raises(Exception):
        response = await model.prompt("Hi")
        await response.text()
    activity = manager.model_activity("missing/Model-GGUF:Q4")
    assert (activity.active, activity.prompts) == (0, 1)
    assert manager.active_prompts == 0


@pytest.mark.asyncio
async def test_prompt_accounting_on_cancel(datasette_factory, fake_llama_server):
    fake_llama_server.set_models(fake_model(A))
    fake_llama_server.update(chat_delay=2)
    datasette, manager = await running_manager(datasette_factory, fake_llama_server)
    await manager.enable_model(A)

    async def run():
        model = await LLM(datasette).model("llama-server/" + A)
        response = await model.prompt("Hi")
        await response.text()

    task = asyncio.create_task(run())
    for _ in range(100):
        if manager.active_prompts:
            break
        await asyncio.sleep(0.02)
    assert manager.active_prompts == 1
    assert manager.model_activity(A).active == 1
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert manager.active_prompts == 0


@pytest.mark.asyncio
async def test_prompt_accounting_abandoned_stream(datasette_factory, fake_llama_server):
    fake_llama_server.set_models(fake_model(A))
    fake_llama_server.update(chat_reply="one two three four five")
    datasette, manager = await running_manager(datasette_factory, fake_llama_server)
    await manager.enable_model(A)
    model = llm.get_async_model("llama-server/" + A)
    generator = model.execute(
        llm.Prompt("Hi", model=model), stream=True, response=llm.AsyncResponse(
            llm.Prompt("Hi", model=model), model, stream=True
        )
    )
    first = await generator.__anext__()
    assert first is not None
    assert manager.active_prompts == 1
    await generator.aclose()
    assert manager.active_prompts == 0
    assert manager.model_activity(A).prompts == 1


@pytest.mark.asyncio
async def test_accounting_never_raises():
    manager = LlamaServerManager({})
    manager._activity = None
    manager.prompt_started("x")
    manager.prompt_finished("x")


# Idle stop


async def idle_manager(datasette_factory, fake, **config):
    datasette = await datasette_factory(fake.config(**config), start=False)
    datasette.root_enabled = True
    manager = datasette._llama_server
    manager.idle_check_interval = 0.05
    await manager.start()
    assert manager.state == "running"
    return datasette, manager


@pytest.mark.asyncio
async def test_idle_stop_fires_and_next_prompt_restarts(datasette_factory, fake_llama_server):
    fake_llama_server.set_models(fake_model(A))
    datasette, manager = await idle_manager(
        datasette_factory, fake_llama_server, stop_idle_seconds=0.3
    )
    assert 0 <= manager.stops_in_seconds() <= 1
    await wait_for_state(manager, {"stopped"}, timeout=5)
    assert manager._idle_task is None
    assert any("idle for 0.3 seconds" in line for line in manager.log_tail())
    await manager.enable_model(A)
    model = await LLM(datasette).model("llama-server/" + A)
    response = await model.prompt("Hi")
    await response.text()
    assert len(fake_llama_server.launches) == 2


@pytest.mark.asyncio
async def test_idle_stop_disabled(datasette_factory, fake_llama_server):
    datasette, manager = await idle_manager(
        datasette_factory, fake_llama_server, stop_idle_seconds=0
    )
    assert manager.stop_idle_seconds is None
    assert manager.stops_in_seconds() is None
    await asyncio.sleep(0.4)
    assert manager.state == "running"


@pytest.mark.asyncio
async def test_idle_stop_waits_for_active_prompt(datasette_factory, fake_llama_server):
    fake_llama_server.set_models(fake_model(A))
    fake_llama_server.update(chat_delay=1.0)
    datasette, manager = await idle_manager(
        datasette_factory, fake_llama_server, stop_idle_seconds=0.2
    )
    await manager.enable_model(A)

    async def run():
        model = await LLM(datasette).model("llama-server/" + A)
        response = await model.prompt("Hi")
        return await response.text()

    task = asyncio.create_task(run())
    await asyncio.sleep(0.7)
    assert manager.active_prompts == 1
    assert manager.state == "running"
    assert manager.stops_in_seconds() is None
    assert await task
    await wait_for_state(manager, {"stopped"}, timeout=5)


@pytest.mark.asyncio
async def test_idle_stop_waits_for_download(datasette_factory, fake_llama_server):
    fake_llama_server.update(download_steps=100000)
    datasette, manager = await idle_manager(
        datasette_factory, fake_llama_server, stop_idle_seconds=0.2
    )
    await manager.install_model("user/Big-GGUF:Q8_0")
    await asyncio.sleep(0.6)
    assert manager.state == "running"
    await manager.unload_model("user/Big-GGUF:Q8_0")
    await wait_for_state(manager, {"stopped"}, timeout=5)


@pytest.mark.asyncio
async def test_idle_stop_waits_while_page_open(datasette_factory, fake_llama_server):
    datasette, manager = await idle_manager(
        datasette_factory, fake_llama_server, stop_idle_seconds=0.2
    )
    response = await datasette.client.get("/-/llama-server/api/status", actor=ROOT)
    assert response.status_code == 200
    await asyncio.sleep(0.5)
    assert manager.state == "running"
    assert manager.stops_in_seconds() >= 59
    # Pretend the page closed over a minute ago
    manager._page_seen -= 61
    await wait_for_state(manager, {"stopped"}, timeout=5)


@pytest.mark.asyncio
async def test_stop_when_idle_flag(datasette_factory, fake_llama_server):
    fake_llama_server.set_models(fake_model(A))
    fake_llama_server.update(chat_delay=0.6)
    datasette, manager = await idle_manager(
        datasette_factory, fake_llama_server, stop_idle_seconds=0
    )
    manager.idle_check_interval = 30
    await manager.enable_model(A)

    async def run():
        model = await LLM(datasette).model("llama-server/" + A)
        response = await model.prompt("Hi")
        return await response.text()

    task = asyncio.create_task(run())
    for _ in range(100):
        if manager.active_prompts:
            break
        await asyncio.sleep(0.02)
    manager.note_page_open()
    settings = manager.set_stop_when_idle(True)
    assert settings["stop_when_idle"] is True
    assert settings["stops_in_seconds"] is None
    await asyncio.sleep(0.2)
    assert manager.state == "running"
    await task
    # Woken by the prompt finishing, not the 30 second check interval
    await wait_for_state(manager, {"stopped"}, timeout=5)
    assert manager.stop_when_idle is False
    with pytest.raises(LlamaServerError):
        manager.set_stop_when_idle(True)
    await manager.start()
    assert manager.stop_when_idle is False
    assert manager.state == "running"


@pytest.mark.asyncio
async def test_stop_when_idle_waits_for_download(datasette_factory, fake_llama_server):
    fake_llama_server.update(download_steps=100000)
    datasette, manager = await idle_manager(
        datasette_factory, fake_llama_server, stop_idle_seconds=0
    )
    await manager.install_model("user/Big-GGUF:Q8_0")
    manager.set_stop_when_idle(True)
    await asyncio.sleep(0.4)
    assert manager.state == "running"
    await manager.delete_model("user/Big-GGUF:Q8_0")
    await wait_for_state(manager, {"stopped"}, timeout=5)


@pytest.mark.asyncio
async def test_idle_task_ends_with_stop_and_failure(datasette_factory, fake_llama_server):
    datasette, manager = await idle_manager(datasette_factory, fake_llama_server)
    task = manager._idle_task
    assert task is not None and not task.done()
    await manager.stop()
    await asyncio.sleep(0)
    assert task.done()

    await manager.start()
    task = manager._idle_task
    import os
    import signal

    os.kill(manager.pid, signal.SIGKILL)
    await wait_for_state(manager, {"failed"})
    await asyncio.sleep(0)
    assert task.done()
    assert manager._idle_task is None


@pytest.mark.asyncio
async def test_shutdown_ends_idle_task_and_sampler(datasette_factory, fake_llama_server):
    datasette, manager = await idle_manager(datasette_factory, fake_llama_server)
    monitor = get_monitor(manager, interval=0.05, run_command=FakeCommands(manager))
    await monitor.snapshot()
    idle_task = manager._idle_task
    sampler = monitor._task
    await datasette.invoke_shutdown()
    await asyncio.sleep(0)
    assert idle_task.done()
    assert sampler.done()


# Launch arguments


@pytest.mark.parametrize(
    "config,expected_tail",
    [
        ({}, ["--models-max", "2", "--metrics", "--sleep-idle-seconds", "900"]),
        ({"sleep_idle_seconds": 0}, ["--models-max", "2", "--metrics"]),
        ({"sleep_idle_seconds": None}, ["--models-max", "2", "--metrics"]),
        ({"sleep_idle_seconds": 60}, ["--models-max", "2", "--metrics", "--sleep-idle-seconds", "60"]),
        ({"args": ["--metrics"]}, ["--metrics", "--sleep-idle-seconds", "900"]),
        ({"args": ["--sleep-idle-seconds=5"]}, ["--sleep-idle-seconds=5", "--metrics"]),
    ],
)
def test_launch_arguments(fake_llama_server, config, expected_tail):
    manager = LlamaServerManager(fake_llama_server.config(**config))
    manager.port = 1234
    command = manager.command()
    assert command[1:6] == ["--no-ui", "--host", "127.0.0.1", "--port", "1234"]
    assert command[6:] == expected_tail


def test_idle_settings_defaults_and_external(fake_llama_server):
    manager = LlamaServerManager(fake_llama_server.config(stop_idle_seconds=None))
    assert manager.idle_settings() == {
        "sleep_idle_seconds": 900,
        "stop_idle_seconds": None,
        "stop_when_idle": False,
        "stops_in_seconds": None,
    }
    external = LlamaServerManager({"base_url": "http://127.0.0.1:1"})
    assert external.idle_settings() == {
        "sleep_idle_seconds": None,
        "stop_idle_seconds": None,
        "stop_when_idle": False,
        "stops_in_seconds": None,
    }


# External mode


@pytest.mark.asyncio
@pytest.mark.parametrize("metrics", [True, False])
async def test_external_monitor(datasette_factory, external_llama_server, metrics):
    server = external_llama_server(
        single_model=True,
        models=[fake_model("Qwen4-35B-A3B")],
        args=["--metrics"] if metrics else [],
    )
    server.fake.update(metrics={"Qwen4-35B-A3B": {"n_decode_total": 5, "decode_step": 10}})
    datasette = await datasette_factory({"base_url": server.base_url})
    datasette.root_enabled = True
    manager = datasette._llama_server
    assert manager._idle_task is None
    commands = FakeCommands(manager)
    clock = Clock()
    monitor = get_monitor(manager, run_command=commands, platform="darwin", clock=clock)
    data = await monitor.snapshot()
    assert data["available"] is True
    clock.now += 2
    sample = await monitor.tick()
    await monitor.tick()
    assert sample["memory_bytes"] is None
    assert "ps" not in commands.calls
    # Loopback base_url: GPU is read
    assert sample["gpu_percent"] == 42
    assert data["system"]["gpu_available"] is True
    metric_requests = [r for r in server.fake.requests if r["path"] == "/metrics"]
    if metrics:
        assert sample["tokens_per_second"] == 5.0
        assert len(metric_requests) == 3
        for request in metric_requests:
            assert parse_qs(request["query"]) == {"autoload": ["false"]}
        assert data["models"]["Qwen4-35B-A3B"]["status"] == "loaded"
    else:
        assert sample["tokens_per_second"] is None
        # 501 once, then not retried
        assert len(metric_requests) == 1
    assert data["settings"]["stop_idle_seconds"] is None
    response = await datasette.client.post(
        "/-/llama-server/api/stop-when-idle", json={"enabled": True}, actor=ROOT
    )
    assert response.status_code == 409


def test_external_non_loopback_has_no_gpu():
    manager = LlamaServerManager({"base_url": "http://10.1.2.3:8080"})
    monitor = Monitor(manager, platform="darwin")
    assert monitor._system()["gpu_available"] is False
    manager = LlamaServerManager({"base_url": "http://localhost:8080"})
    assert Monitor(manager, platform="darwin")._system()["gpu_available"] is True
