import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from conftest import fake_model, pid_alive, wait_for_state

from datasette_llama_server import manager as manager_module
from datasette_llama_server.manager import LlamaServerManager, spawn_watchdog

HELPER = Path(__file__).parent / "watchdog_helper.py"
SLEEPER = [sys.executable, "-c", "import time; time.sleep(60)"]
STUBBORN_SLEEPER = [
    sys.executable,
    "-c",
    "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)",
]


def wait_until(predicate, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return predicate()


def group_alive(pgid):
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.fixture
def target_group():
    """Start an unrelated process in its own group, killed at teardown."""
    processes = []

    def start(command=SLEEPER):
        process = subprocess.Popen(command, start_new_session=True)
        processes.append(process)
        # Give a SIGTERM-ignoring child time to install its handler
        time.sleep(0.3)
        return process

    yield start
    for process in processes:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def test_watchdog_stand_down_sends_no_signal(target_group):
    target = target_group()
    watchdog = spawn_watchdog(target.pid, 0.5)
    watchdog.stdin.write(b"x")
    watchdog.stdin.close()
    assert watchdog.wait(5) == 0
    time.sleep(0.2)
    assert target.poll() is None


def test_watchdog_eof_terminates_group(target_group):
    target = target_group()
    watchdog = spawn_watchdog(target.pid, 5)
    watchdog.stdin.close()
    # Reap the target first: as our unreaped zombie it would still count as
    # a live group member (once Datasette is dead, launchd reaps it)
    assert target.wait(5) == -signal.SIGTERM
    assert watchdog.wait(5) == 2


def test_watchdog_eof_escalates_to_sigkill(target_group):
    target = target_group(STUBBORN_SLEEPER)
    watchdog = spawn_watchdog(target.pid, 0.3)
    start = time.monotonic()
    watchdog.stdin.close()
    assert target.wait(5) == -signal.SIGKILL
    assert time.monotonic() - start >= 0.3
    assert watchdog.wait(5) == 2


def test_watchdog_ignores_sigint_and_sighup(target_group):
    target = target_group()
    watchdog = spawn_watchdog(target.pid, 0.5)
    time.sleep(0.3)
    os.kill(watchdog.pid, signal.SIGINT)
    os.kill(watchdog.pid, signal.SIGHUP)
    time.sleep(0.2)
    assert watchdog.poll() is None
    watchdog.stdin.write(b"x")
    watchdog.stdin.close()
    assert watchdog.wait(5) == 0
    assert target.poll() is None


@pytest.fixture
def spawned_watchdogs(monkeypatch):
    """Record every watchdog the manager spawns."""
    spawned = []
    original = manager_module.spawn_watchdog

    def recording(pgid, grace):
        process = original(pgid, grace)
        spawned.append(process)
        return process

    monkeypatch.setattr(manager_module, "spawn_watchdog", recording)
    return spawned


@pytest.mark.asyncio
async def test_manager_watchdog_lifecycle(fake_llama_server, spawned_watchdogs):
    manager = LlamaServerManager(fake_llama_server.config(), stop_timeout=3)
    try:
        status = await manager.start()
        assert status["watchdog_pid"] is not None
        (watchdog,) = spawned_watchdogs
        assert status["watchdog_pid"] == watchdog.pid
        assert watchdog.poll() is None
        # The write end must not leak into llama-server or any later child,
        # or EOF would never reach the watchdog when Datasette dies
        assert os.get_inheritable(watchdog.stdin.fileno()) is False
        assert watchdog.args[1:4] == ["-I", "-S", "-c"]
        assert watchdog.args[4:] == [manager_module.WATCHDOG_CODE, str(manager.pid), "10"]
    finally:
        status = await manager.stop()
    # Stood down (exit 0), not the signalling path (exit 2)
    assert watchdog.returncode == 0
    assert status["watchdog_pid"] is None


@pytest.mark.asyncio
async def test_watchdog_stands_down_when_server_exits_by_itself(
    fake_llama_server, spawned_watchdogs
):
    manager = LlamaServerManager(fake_llama_server.config())
    await manager.start()
    pid = manager.pid
    os.kill(pid, signal.SIGKILL)
    await wait_for_state(manager, {"failed"})
    (watchdog,) = spawned_watchdogs
    assert watchdog.returncode == 0
    assert manager.watchdog_pid is None
    await manager.stop()
    assert not pid_alive(pid)


@pytest.mark.asyncio
@pytest.mark.parametrize("behaviour", [{"exit_immediately": 1}, {"health_status": 503}])
async def test_failed_start_leaves_no_watchdog(
    fake_llama_server, spawned_watchdogs, behaviour
):
    fake_llama_server.update(**behaviour)
    manager = LlamaServerManager(
        fake_llama_server.config(), startup_timeout=1, stop_timeout=1
    )
    status = await manager.start()
    assert status["state"] == "failed"
    assert status["watchdog_pid"] is None
    (watchdog,) = spawned_watchdogs
    assert watchdog.returncode == 0


@pytest.mark.asyncio
async def test_external_mode_has_no_watchdog(external_llama_server, spawned_watchdogs):
    server = external_llama_server()
    manager = LlamaServerManager({"base_url": server.base_url})
    status = await manager.start()
    assert status["state"] == "running"
    assert status["watchdog_pid"] is None
    await manager.stop()
    assert spawned_watchdogs == []
    assert server.alive()


@pytest.fixture
def helper():
    """Run watchdog_helper.py as a stand-in for a Datasette process."""
    helpers = []

    def run(config, **options):
        process = subprocess.Popen(
            [sys.executable, str(HELPER), json.dumps(config), json.dumps(options)],
            stdout=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        helpers.append(process)
        info = json.loads(process.stdout.readline())
        assert info["state"] == "running", info
        return process, info

    yield run
    for process in helpers:
        if process.poll() is None:
            process.kill()
            process.wait()


def assert_all_gone(fake, info, timeout=10.0):
    pids = [info["pid"], info["watchdog_pid"]]
    for launch in fake.launches:
        pids.extend(launch["child_pids"])
    assert wait_until(lambda: not any(pid_alive(pid) for pid in pids), timeout), [
        pid for pid in pids if pid_alive(pid)
    ]
    assert not group_alive(info["pid"])


def test_sigkill_datasette_stops_server(helper, fake_llama_server):
    fake_llama_server.update(spawn_child=True)
    process, info = helper(fake_llama_server.config())
    assert info["watchdog_pid"]
    child = fake_llama_server.launches[0]["child_pids"][0]
    assert pid_alive(child)
    process.kill()
    process.wait()
    assert_all_gone(fake_llama_server, info, timeout=5)


def test_sigkill_datasette_stubborn_server(helper, fake_llama_server):
    fake_llama_server.update(spawn_child=True, ignore_sigterm=True)
    process, info = helper(
        fake_llama_server.config(), manager={"watchdog_grace": 0.5}
    )
    process.kill()
    process.wait()
    assert_all_gone(fake_llama_server, info, timeout=5)


def test_sigkill_datasette_during_stop(helper, fake_llama_server):
    # What really happened: stop() sent SIGTERM and was waiting to send
    # SIGKILL when Datasette itself was killed
    fake_llama_server.update(spawn_child=True, ignore_sigterm=True)
    process, info = helper(
        fake_llama_server.config(),
        stop=True,
        manager={"stop_timeout": 30, "watchdog_grace": 0.5},
    )
    assert process.stdout.readline().strip() == "stopping"
    time.sleep(0.5)
    assert pid_alive(info["pid"])
    process.kill()
    process.wait()
    assert_all_gone(fake_llama_server, info, timeout=5)


def test_helper_normal_stop_stands_down(helper, fake_llama_server):
    fake_llama_server.set_models(fake_model("u/a-GGUF:Q4"))
    process, info = helper(fake_llama_server.config(), stop=True)
    assert process.stdout.readline().strip() == "stopping"
    assert process.stdout.readline().strip() == "stopped"
    assert not pid_alive(info["pid"])
    assert wait_until(lambda: not pid_alive(info["watchdog_pid"]), 5)
