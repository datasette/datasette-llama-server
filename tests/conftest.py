import asyncio
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

# Load LLM plugins through this package's real ``llm`` entry point, and only
# that one: LLM reads this when llm.plugins is first imported.
os.environ["LLM_LOAD_PLUGINS"] = "datasette-llama-server"
if "llm.plugins" in sys.modules:
    sys.modules["llm.plugins"].LLM_LOAD_PLUGINS = "datasette-llama-server"

import pytest
import pytest_asyncio
from datasette.app import Datasette

from datasette_llama_server import manager as manager_module

SCRIPT_SOURCE = (Path(__file__).parent / "fake_llama_server_script.py").read_text()
REAL_FIND_ON_PATH = manager_module._find_on_path
REAL_COMPANION_PATH = manager_module._companion_path


def fake_model(model_id, *, vision=False, status="unloaded", **extra):
    """A model entry for the fake server's state: ``{"id", "status", "input_modalities"}``."""
    return {
        "id": model_id,
        "status": status,
        "input_modalities": ["text", "image"] if vision else ["text"],
        **extra,
    }


class FakeLlamaServer:
    """Handle on a fake llama-server executable and its JSON state file.

    ``path`` is the executable (named ``llama-server``) and ``state_path`` the
    JSON file controlling it. The fake re-reads the state on every request,
    so changes made with ``update()`` take effect immediately, even while it
    runs.

    State keys the fake reads (set them with ``update(key=value)``):

    - ``models``: list of ``fake_model()`` dicts (``id``, ``status``,
      ``input_modalities``, optional ``progress``, ``failed``, ``exit_code``)
    - ``exit_immediately``: exit code; the process prints an error and exits
      at once (to test the ``failed`` state)
    - ``health_status``: status ``/health`` returns (default 200; 503 means
      never healthy)
    - ``startup_delay``: seconds to sleep before listening
    - ``ignore_sigterm``: ignore SIGTERM (to test SIGKILL escalation)
    - ``spawn_child``: start a ``sleep`` child in the same process group
    - ``download_steps``: ``GET /models`` polls a download takes (default 3)
    - ``fail_load``: model ids for which ``/models/load`` and chat requests fail
    - ``fail_load_errors``: the error lines the failing model instance logs
    - ``chat_reply``: text returned by ``/v1/chat/completions``
    - ``chat_delay``: seconds ``/v1/chat/completions`` waits before answering
    - ``build_info``: returned by ``/props`` (default ``fake-b1``)
    - ``metrics``: ``{model_id: {metric_name: value, "decode_step": n}}``
      served by ``/metrics`` (missing names are 0; ``n_decode_total``
      grows by ``decode_step`` after each call). ``/metrics`` answers 501
      unless the fake was launched with ``--metrics``.
    - ``slots``: ``{model_id: [slot dicts]}`` served by ``/slots``
      (default: one idle slot with ``n_ctx`` 4096)

    ``/metrics`` and ``/slots`` behave like the router: they need
    ``?model=`` (except in ``single_model`` mode), give 400 "model is not
    loaded" for a model that is not loaded or sleeping when called with
    ``autoload=false``, and ``/slots`` wakes a sleeping model.

    Keys the fake writes: ``launches`` (one dict per process start with
    ``pid``, ``pgid``, ``argv``, ``has_api_key``, ``child_pids``),
    ``requests`` (``method``, ``path``, ``query``, ``authorization`` for
    every request), ``chat_requests`` (``authorization`` and JSON
    ``body``), ``woken`` (models ``/slots`` woke from sleeping) and
    ``autoloaded`` (models a monitoring request without
    ``autoload=false`` loaded).

    API: ``POST /models`` accepts ids shaped ``user/repo:quant`` and starts a
    download progressing over successive ``GET /models`` calls; anything else
    gets the router's 400 "resolves no file to download" error.
    ``/models/unload`` pauses a download (``incomplete``); posting it again
    resumes. Every endpoint but ``/health`` requires
    ``Authorization: Bearer $LLAMA_API_KEY`` when that variable is set.
    """

    def __init__(self, directory: Path):
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / "llama-server"
        self.state_path = directory / "fake-llama-state.json"
        self.state_path.write_text(json.dumps({"models": []}))
        self.path.write_text(
            f"#!{sys.executable} -I\nSTATE_PATH = {str(self.state_path)!r}\n"
            + SCRIPT_SOURCE
        )
        self.path.chmod(0o755)

    def _locked(self, fn):
        with open(str(self.state_path) + ".lock", "a") as fp:
            fcntl.flock(fp, fcntl.LOCK_EX)
            try:
                state = json.loads(self.state_path.read_text())
                result = fn(state)
                tmp = self.state_path.with_suffix(".tmp-test")
                tmp.write_text(json.dumps(state, indent=2))
                os.replace(tmp, self.state_path)
                return result
            finally:
                fcntl.flock(fp, fcntl.LOCK_UN)

    def read_state(self) -> dict:
        return self._locked(lambda state: json.loads(json.dumps(state)))

    def update(self, **values) -> None:
        self._locked(lambda state: state.update(values))

    def set_models(self, *models) -> None:
        """Replace the model list; accepts ids or ``fake_model()`` dicts."""
        self.update(
            models=[fake_model(m) if isinstance(m, str) else m for m in models]
        )

    @property
    def models(self) -> list[dict]:
        return self.read_state()["models"]

    @property
    def launches(self) -> list[dict]:
        return self.read_state().get("launches", [])

    @property
    def requests(self) -> list[dict]:
        return self.read_state().get("requests", [])

    @property
    def chat_requests(self) -> list[dict]:
        return self.read_state().get("chat_requests", [])

    def config(self, **extra) -> dict:
        """Plugin config for ``datasette-llama-server`` pointing ``path`` at this fake."""
        return {"path": str(self.path), **extra}


@pytest.fixture(autouse=True)
def no_real_llama_server(monkeypatch, tmp_path, tmp_path_factory):
    """Stop any test from discovering or launching a real llama-server.

    PATH lookup and the companion package both report nothing unless a test
    re-enables them (``REAL_FIND_ON_PATH`` / ``REAL_COMPANION_PATH``), and
    the manager refuses to launch any binary outside pytest's temporary
    directory. Also isolates LLM's user directory and resets the current
    manager global.
    """
    monkeypatch.setattr(manager_module, "_find_on_path", lambda: None)
    monkeypatch.setattr(manager_module, "_companion_path", lambda: None)
    base_temp = os.path.realpath(tmp_path_factory.getbasetemp())
    original_command = manager_module.LlamaServerManager.command

    def guarded_command(self):
        command = original_command(self)
        binary = os.path.realpath(command[0])
        if not binary.startswith(base_temp + os.sep):
            raise AssertionError(f"Refusing to launch {binary} from a test")
        return command

    monkeypatch.setattr(manager_module.LlamaServerManager, "command", guarded_command)
    llm_user = tmp_path / "llm-user"
    llm_user.mkdir()
    monkeypatch.setenv("LLM_USER_PATH", str(llm_user))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    yield
    manager_module.set_manager(None)


@pytest.fixture
def fake_llama_server(tmp_path) -> FakeLlamaServer:
    """A fake ``llama-server`` executable in ``tmp_path`` (see ``FakeLlamaServer``).

    Use directly with a manager::

        manager = LlamaServerManager(fake_llama_server.config(), stop_timeout=2)
        await manager.start()
        ...
        await manager.stop()

    or through ``datasette_factory`` for a full Datasette instance.
    """
    return FakeLlamaServer(tmp_path / "fake-llama-server")


@pytest_asyncio.fixture
async def datasette_factory():
    """Async factory for Datasette instances that are shut down after the test.

    ``await datasette_factory(plugin_config, start=True, **datasette_kwargs)``
    creates ``Datasette(memory=True, ...)`` with ``plugin_config`` as the
    ``datasette-llama-server`` plugin config and runs
    ``start_background_tasks()``. With ``start=True`` it then calls
    ``manager.start()`` explicitly (unless the binary was not found) and
    waits for ``running`` or ``failed``. With ``start=False`` the instance
    is lazy: llama-server is not started until the first prompt (or the
    ``autostart`` background task). The manager is
    ``datasette._llama_server``. Teardown calls ``invoke_shutdown()``,
    which stops the server.
    """
    instances = []

    async def make(plugin_config=None, start=True, **kwargs):
        config = kwargs.pop("config", {})
        if plugin_config is not None:
            config.setdefault("plugins", {})["datasette-llama-server"] = plugin_config
        kwargs.setdefault("memory", True)
        datasette = Datasette(config=config, **kwargs)
        instances.append(datasette)
        await datasette.start_background_tasks()
        if start:
            manager = datasette._llama_server
            if manager.state != "not_found":
                await manager.start()
                await wait_for_state(manager, {"running", "failed"})
        return datasette

    yield make
    for datasette in instances:
        await datasette.invoke_shutdown()


async def wait_for_state(manager, states, timeout=15.0):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while manager.state not in states:
        if loop.time() > deadline:
            raise AssertionError(
                f"Timed out waiting for {states}, state is {manager.state}: {manager.error}"
            )
        await asyncio.sleep(0.05)
    return manager.state


def pid_alive(pid) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # A zombie still answers kill(0); ask ps whether it has been reaped
    import subprocess

    result = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True
    )
    stat = result.stdout.strip()
    return bool(stat) and not stat.startswith("Z")


class ExternalServer:
    """A fake llama-server run as an independent process, as if the user
    had started it themselves. ``fake`` is its ``FakeLlamaServer`` (state,
    requests, chat_requests), ``base_url`` is ``http://127.0.0.1:<port>``,
    ``api_key`` the key it requires (or None), ``process`` the Popen."""

    def __init__(
        self, directory, *, api_key=None, single_model=False, port=None, args=()
    ):
        self.args = list(args)
        self.fake = FakeLlamaServer(directory)
        self.fake.update(single_model=single_model)
        self.api_key = api_key
        self.port = port or manager_module._free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.process = None

    def start(self, timeout=10.0):
        env = dict(os.environ)
        env.pop("LLAMA_API_KEY", None)
        if self.api_key:
            env["LLAMA_API_KEY"] = self.api_key
        self.process = subprocess.Popen(
            [str(self.fake.path), "--host", "127.0.0.1", "--port", str(self.port), *self.args],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                with urllib.request.urlopen(self.base_url + "/health", timeout=1) as r:
                    if r.status == 200:
                        return self
            except OSError:
                time.sleep(0.05)
        self.stop()
        raise AssertionError("External fake llama-server did not start")

    def alive(self):
        return self.process is not None and self.process.poll() is None

    def stop(self):
        if self.process is None:
            return
        try:
            os.killpg(self.process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        self.process.wait()
        self.process = None


@pytest.fixture
def external_llama_server(tmp_path):
    """Factory for fake llama-servers that the plugin should connect to,
    not launch (``base_url`` mode).

    ``server = external_llama_server(api_key=None, single_model=False,
    port=None, start=True, args=())`` returns an ``ExternalServer``. Configure
    models with ``server.fake.set_models(...)``; use ``start=False`` and
    later ``server.start()`` for a server that appears after Datasette.
    ``single_model=True`` mimics a plain llama-server started with one
    model (no ``role`` in ``/props``, no router endpoints). Every server is
    killed at teardown.
    """
    servers = []

    def launch(
        *, api_key=None, single_model=False, port=None, start=True, models=(), args=()
    ):
        server = ExternalServer(
            tmp_path / f"external-{len(servers)}",
            api_key=api_key,
            single_model=single_model,
            port=port,
            args=args,
        )
        servers.append(server)
        if models:
            server.fake.set_models(*models)
        if start:
            server.start()
        return server

    yield launch
    for server in servers:
        server.stop()
