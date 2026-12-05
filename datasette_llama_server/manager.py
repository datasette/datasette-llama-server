"""Lifecycle and API client for a llama-server router subprocess.

``LlamaServerManager`` finds the ``llama-server`` binary, runs it in
router mode on 127.0.0.1 protected by a random API key, talks to its
router API, and remembers which models the operator enabled for LLM.

A module-level "current manager" (``get_manager()`` / ``set_manager()``)
lets the synchronous LLM ``register_models`` hook find the running server
without any I/O.
"""

from __future__ import annotations

import asyncio
import atexit
import collections
import datetime
import importlib
import os
import secrets
import shutil
import signal
import socket
from dataclasses import dataclass, field
from typing import Any

import httpx2

DEFAULT_ARGS = ["--models-max", "1"]
ENABLED_MODELS_TABLE = "llama_server_enabled_models"
LLM_MODEL_PREFIX = "llama-server/"
COMPANION_PACKAGE = "datasette_llama_server_mac"

# Manager states, as reported by ``LlamaServerManager.state``
NOT_FOUND = "not_found"
DISABLED = "disabled"
STOPPED = "stopped"
STARTING = "starting"
RUNNING = "running"
STOPPING = "stopping"
FAILED = "failed"
STATES = (NOT_FOUND, DISABLED, STOPPED, STARTING, RUNNING, STOPPING, FAILED)

# Router statuses for models whose files are not complete yet
UNUSABLE_MODEL_STATUSES = {"downloading", "incomplete"}

_current_manager: LlamaServerManager | None = None


def get_manager() -> LlamaServerManager | None:
    """Return the manager for the most recently started Datasette instance, or None."""
    return _current_manager


def set_manager(manager: LlamaServerManager | None) -> None:
    """Set (or clear, with None) the manager the LLM hook reads from."""
    global _current_manager
    _current_manager = manager


class LlamaServerError(Exception):
    """A router API call failed.

    ``message`` is the router's own error message when it sent one (for
    example ``model 'x/y' resolves no file to download``), otherwise a
    description of the failure. ``status_code`` is the HTTP status, or
    None when no response was received (server not running, connection
    refused, timeout). ``body`` is the decoded JSON error body, if any.
    """

    def __init__(self, message: str, status_code: int | None = None, body=None):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.body = body


@dataclass(frozen=True)
class LlmModelRecord:
    """One model the LLM hook should register."""

    llm_model_id: str
    router_model_id: str
    vision: bool


@dataclass(frozen=True)
class LlmModelsInfo:
    """Everything the LLM ``register_models`` hook needs, gathered without I/O."""

    api_base: str
    api_key: str
    models: list[LlmModelRecord] = field(default_factory=list)


def llm_model_id(router_model_id: str) -> str:
    """``unsloth/Qwen3.5-4B-GGUF:Q4_K_XL`` -> ``llama-server/unsloth/Qwen3.5-4B-GGUF:Q4_K_XL``"""
    return LLM_MODEL_PREFIX + router_model_id


def model_supports_vision(record: dict) -> bool:
    modalities = (record.get("architecture") or {}).get("input_modalities") or []
    return "image" in modalities


def describe_model(record: dict, enabled: bool = False) -> dict:
    """Flatten one entry from the router's ``GET /models`` list for display.

    Returns a dict with ``id``, ``llm_model_id``, ``status`` (the router's
    ``status.value``: unloaded, loading, loaded, sleeping, downloading or
    incomplete), ``failed`` and ``exit_code`` (set when a load failed),
    ``progress`` (``{"done": int, "total": int}`` summed over every file
    being downloaded, or None), ``vision``, ``context_length``,
    ``can_remove``, ``source``, ``enabled`` and ``usable`` (False while
    the files are still downloading or incomplete).
    """
    status = record.get("status") or {}
    value = status.get("value")
    progress = None
    if status.get("progress"):
        done = total = 0
        for item in status["progress"].values():
            done += item.get("done") or 0
            total += item.get("total") or 0
        progress = {"done": done, "total": total}
    return {
        "id": record["id"],
        "llm_model_id": llm_model_id(record["id"]),
        "status": value,
        "failed": bool(status.get("failed")),
        "exit_code": status.get("exit_code"),
        "progress": progress,
        "vision": model_supports_vision(record),
        "context_length": record.get("context_length"),
        "can_remove": record.get("can_remove"),
        "source": record.get("source"),
        "enabled": enabled,
        "usable": value not in UNUSABLE_MODEL_STATUSES,
    }


def _find_on_path() -> str | None:
    return shutil.which("llama-server")


def _companion_path() -> str | None:
    try:
        module = importlib.import_module(COMPANION_PACKAGE)
    except ImportError:
        return None
    getter = getattr(module, "get_llama_server_path", None)
    if getter is None:
        return None
    path = getter()
    return str(path) if path else None


def _is_executable(path: str | None) -> bool:
    return bool(path) and os.path.isfile(path) and os.access(path, os.X_OK)


def discover_binary(config_path: str | None = None) -> tuple[str | None, str | None, str | None]:
    """Find the llama-server binary.

    Order: the plugin config ``path``, then the companion package
    ``datasette_llama_server_mac.get_llama_server_path()``, then
    ``llama-server`` on PATH.

    Returns ``(path, source, error)`` where ``source`` is ``"config"``,
    ``"companion"`` or ``"path"``. When nothing is found ``path`` and
    ``source`` are None and ``error`` explains why. A configured ``path``
    that is not an executable file is an error: discovery does not fall
    back to other locations, so a typo in configuration is not masked.
    """
    if config_path:
        config_path = os.path.expanduser(str(config_path))
        if _is_executable(config_path):
            return config_path, "config", None
        return None, None, f"Configured path is not an executable file: {config_path}"
    companion = _companion_path()
    if _is_executable(companion):
        return companion, "companion", None
    on_path = _find_on_path()
    if _is_executable(on_path):
        return on_path, "path", None
    return None, None, "llama-server was not found"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _killpg(pgid: int, sig: int) -> None:
    try:
        os.killpg(pgid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def _now() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat()


class LlamaServerManager:
    """Runs and talks to one llama-server router process.

    Construct with the plugin configuration dict (keys ``path``, ``port``,
    ``args``, ``autostart``) and optionally the Datasette internal
    database used to persist enabled models. All lifecycle and API methods
    are async and must be called from the event loop that started the
    process.

    ``startup_timeout`` is how long ``start()`` waits for ``/health``;
    ``stop_timeout`` is the grace period between SIGTERM and SIGKILL;
    ``refresh_interval`` is how often ``run()`` refreshes the model list.
    """

    def __init__(
        self,
        config: dict | None = None,
        *,
        internal_db=None,
        startup_timeout: float = 120.0,
        stop_timeout: float = 10.0,
        refresh_interval: float = 15.0,
        log_lines: int = 500,
    ):
        self.config = dict(config or {})
        self.internal_db = internal_db
        self.startup_timeout = startup_timeout
        self.stop_timeout = stop_timeout
        self.refresh_interval = refresh_interval
        self.autostart = bool(self.config.get("autostart", True))
        args = self.config.get("args")
        self.extra_args = list(DEFAULT_ARGS if args is None else args)

        self.binary_path, self.binary_source, error = discover_binary(
            self.config.get("path")
        )
        if self.binary_path is None:
            self._state = NOT_FOUND
            self._error = error
        else:
            self._state = STOPPED if self.autostart else DISABLED
            self._error = None

        self.port: int | None = None
        self._api_key: str | None = None
        self._process: asyncio.subprocess.Process | None = None
        self._pgid: int | None = None
        self._log: collections.deque[str] = collections.deque(maxlen=log_lines)
        self._reader_task: asyncio.Task | None = None
        self._watch_task: asyncio.Task | None = None
        self._start_lock = asyncio.Lock()
        self._stop_requested = False
        self._atexit_registered = False
        self.props: dict | None = None
        self.started_at: str | None = None
        self.exit_code: int | None = None

        self._enabled: set[str] = set()
        self._models: list[dict] = []
        self._models_fetched_at: str | None = None

    # State

    @property
    def state(self) -> str:
        """One of ``STATES``: not_found, disabled, stopped, starting,
        running, stopping or failed."""
        return self._state

    @property
    def error(self) -> str | None:
        """The last error (why the binary was not found, why start failed,
        or how the process exited unexpectedly), or None."""
        return self._error

    @property
    def pid(self) -> int | None:
        if self._process is not None and self._process.returncode is None:
            return self._process.pid
        return None

    @property
    def base_url(self) -> str | None:
        """Router API base URL, e.g. ``http://127.0.0.1:8123``, while a process exists."""
        if self.port is None:
            return None
        return f"http://127.0.0.1:{self.port}"

    @property
    def build_info(self) -> str | None:
        return (self.props or {}).get("build_info")

    @property
    def should_run(self) -> bool:
        """Whether the Datasette background task should call ``run()``."""
        return self.autostart and self.binary_path is not None

    def log_tail(self, lines: int | None = None) -> list[str]:
        """The last ``lines`` lines of llama-server stdout/stderr (all kept lines by default)."""
        log = list(self._log)
        if lines is not None:
            log = log[-lines:] if lines > 0 else []
        return log

    def status(self, log_lines: int = 50) -> dict:
        """A JSON-serializable snapshot for the UI.

        Keys: ``state``, ``error``, ``binary_path``, ``binary_source``,
        ``autostart``, ``port``, ``pid``, ``base_url``, ``build_info``,
        ``started_at``, ``exit_code``, ``enabled_models`` (sorted list),
        ``models_fetched_at`` and ``log`` (last ``log_lines`` lines).
        The API key is never included.
        """
        return {
            "state": self._state,
            "error": self._error,
            "binary_path": self.binary_path,
            "binary_source": self.binary_source,
            "autostart": self.autostart,
            "port": self.port,
            "pid": self.pid,
            "base_url": self.base_url,
            "build_info": self.build_info,
            "started_at": self.started_at,
            "exit_code": self.exit_code,
            "enabled_models": sorted(self._enabled),
            "models_fetched_at": self._models_fetched_at,
            "log": self.log_tail(log_lines),
        }

    def _note(self, message: str) -> None:
        self._log.append(f"[datasette-llama-server] {message}")

    # Lifecycle

    def command(self) -> list[str]:
        """The argv used to launch llama-server (never contains the API key)."""
        return [
            self.binary_path,
            "--no-ui",
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            *self.extra_args,
        ]

    async def start(self) -> dict:
        """Start llama-server and wait until ``/health`` answers.

        Idempotent: does nothing if already starting or running, or if the
        state is ``not_found`` or ``disabled``. On failure the state
        becomes ``failed`` with ``error`` set and the log tail holding the
        process output; no exception is raised. Returns ``status()``.
        """
        if self._state in (NOT_FOUND, DISABLED):
            return self.status()
        async with self._start_lock:
            if self._state in (STARTING, RUNNING):
                return self.status()
            await self._start()
        if self._state == RUNNING:
            try:
                await self.refresh_props()
                await self.list_models()
            except LlamaServerError as ex:
                self._note(f"initial refresh failed: {ex.message}")
        return self.status()

    async def _start(self) -> None:
        self._state = STARTING
        self._error = None
        self.exit_code = None
        self.props = None
        self._models = []
        self._models_fetched_at = None
        self._stop_requested = False
        self.port = int(self.config["port"]) if self.config.get("port") else _free_port()
        self._api_key = secrets.token_urlsafe(32)
        env = dict(os.environ)
        env["LLAMA_API_KEY"] = self._api_key
        command = self.command()
        self._note("starting: " + " ".join(command))
        try:
            process = await asyncio.create_subprocess_exec(
                *command,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
        except OSError as ex:
            self._fail(f"Could not launch {self.binary_path}: {ex}")
            return
        self._process = process
        self._pgid = process.pid
        self.started_at = _now()
        if not self._atexit_registered:
            atexit.register(self._atexit_kill)
            self._atexit_registered = True
        self._reader_task = asyncio.create_task(self._read_output(process))
        try:
            healthy = await self._wait_until_healthy(process)
        except asyncio.CancelledError:
            _killpg(process.pid, signal.SIGKILL)
            raise
        if self._stop_requested:
            return
        if not healthy:
            if process.returncode is not None:
                self.exit_code = process.returncode
                message = f"llama-server exited during startup with code {process.returncode}"
                _killpg(process.pid, signal.SIGKILL)
            else:
                message = (
                    f"llama-server did not become healthy within {self.startup_timeout:g} seconds"
                )
                await self._terminate(process)
            await self._finish_reader()
            self._fail(message)
            return
        self._state = RUNNING
        self._note(f"running on port {self.port} (pid {process.pid})")
        self._watch_task = asyncio.create_task(self._watch(process))

    def _fail(self, message: str) -> None:
        if self._process is not None and self._process.returncode is not None:
            self._pgid = None
        self._state = FAILED
        self._error = message
        self._note(message)

    async def _wait_until_healthy(self, process) -> bool:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.startup_timeout
        async with httpx2.AsyncClient(timeout=2.0) as client:
            while loop.time() < deadline:
                if process.returncode is not None or self._stop_requested:
                    return False
                try:
                    response = await client.get(f"{self.base_url}/health")
                    if response.status_code == 200:
                        return True
                except httpx2.HTTPError:
                    pass
                try:
                    await asyncio.wait_for(asyncio.shield(process.wait()), 0.2)
                except TimeoutError:
                    pass
        return False

    async def _read_output(self, process) -> None:
        partial = b""
        while True:
            chunk = await process.stdout.read(65536)
            if not chunk:
                break
            partial += chunk
            *lines, partial = partial.split(b"\n")
            for line in lines:
                self._log.append(line.decode("utf-8", "replace").rstrip("\r"))
            if len(partial) > 65536:
                self._log.append(partial.decode("utf-8", "replace"))
                partial = b""
        if partial:
            self._log.append(partial.decode("utf-8", "replace").rstrip("\r"))

    async def _finish_reader(self) -> None:
        if self._reader_task is None:
            return
        try:
            await asyncio.wait_for(asyncio.shield(self._reader_task), 2)
        except (TimeoutError, asyncio.CancelledError):
            self._reader_task.cancel()
        self._reader_task = None

    async def _watch(self, process) -> None:
        returncode = await process.wait()
        if self._stop_requested or self._process is not process:
            return
        self.exit_code = returncode
        # The router's per-model children share its process group
        _killpg(process.pid, signal.SIGKILL)
        await self._finish_reader()
        self._fail(f"llama-server exited unexpectedly with code {returncode}")

    async def _terminate(self, process) -> None:
        pgid = process.pid
        _killpg(pgid, signal.SIGTERM)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.stop_timeout
        try:
            await asyncio.wait_for(asyncio.shield(process.wait()), self.stop_timeout)
        except TimeoutError:
            pass
        while _group_alive(pgid) and loop.time() < deadline:
            await asyncio.sleep(0.05)
        if _group_alive(pgid) or process.returncode is None:
            self._note("process group did not exit after SIGTERM, sending SIGKILL")
            _killpg(pgid, signal.SIGKILL)
            await process.wait()
            for _ in range(100):
                if not _group_alive(pgid):
                    break
                await asyncio.sleep(0.02)

    async def stop(self) -> dict:
        """Stop llama-server: SIGTERM to its process group, then SIGKILL
        after ``stop_timeout`` seconds. Idempotent. Returns ``status()``."""
        process = self._process
        self._stop_requested = True
        if process is None:
            return self.status()
        previous = self._state
        self._state = STOPPING
        if self._watch_task is not None:
            self._watch_task.cancel()
            self._watch_task = None
        if process.returncode is None or self._pgid is not None:
            await self._terminate(process)
        await self._finish_reader()
        self.exit_code = process.returncode
        self._process = None
        self._pgid = None
        self._api_key = None
        self._models = []
        if self._atexit_registered:
            atexit.unregister(self._atexit_kill)
            self._atexit_registered = False
        self._note(f"stopped (exit code {process.returncode})")
        # A failure recorded before stop() stays visible
        self._state = FAILED if previous == FAILED else STOPPED
        return self.status()

    async def restart(self) -> dict:
        """``stop()`` then ``start()``; returns ``status()``."""
        await self.stop()
        if self._state in (NOT_FOUND, DISABLED):
            return self.status()
        self._state = STOPPED
        return await self.start()

    def _atexit_kill(self) -> None:
        pgid = self._pgid
        if pgid is None or not _group_alive(pgid):
            return
        _killpg(pgid, signal.SIGTERM)
        import time

        deadline = time.monotonic() + 2
        while time.monotonic() < deadline and _group_alive(pgid):
            time.sleep(0.05)
        _killpg(pgid, signal.SIGKILL)

    async def run(self) -> None:
        """Body of the Datasette background task: start the server, then
        refresh the model snapshot every ``refresh_interval`` seconds while
        it is running. Runs until cancelled."""
        await self.start()
        while True:
            await asyncio.sleep(self.refresh_interval)
            if self._state == RUNNING:
                try:
                    await self.list_models()
                except LlamaServerError:
                    pass

    # Router API

    async def _request(self, method: str, path: str, *, json=None, params=None, timeout=30.0):
        if self._state != RUNNING or self._api_key is None:
            raise LlamaServerError(f"llama-server is not running (state: {self._state})")
        headers = {"Authorization": f"Bearer {self._api_key}"}
        try:
            async with httpx2.AsyncClient(timeout=timeout) as client:
                response = await client.request(
                    method,
                    f"{self.base_url}{path}",
                    json=json,
                    params=params,
                    headers=headers,
                )
        except httpx2.HTTPError as ex:
            raise LlamaServerError(f"Could not reach llama-server: {ex}") from ex
        try:
            data = response.json()
        except ValueError:
            data = None
        if response.status_code >= 300:
            message = None
            if isinstance(data, dict):
                error = data.get("error")
                if isinstance(error, dict):
                    message = error.get("message")
                elif isinstance(error, str):
                    message = error
            if not message:
                message = response.text.strip() or f"HTTP {response.status_code}"
            raise LlamaServerError(message, status_code=response.status_code, body=data)
        return data

    async def refresh_props(self) -> dict:
        """``GET /props``; stores and returns it (``build_info`` holds the build)."""
        self.props = await self._request("GET", "/props")
        return self.props

    async def list_models(self) -> list[dict]:
        """``GET /models``: the router's raw model records (see
        ``describe_model()``). Also updates the snapshot the LLM hook reads."""
        data = await self._request("GET", "/models")
        models = list((data or {}).get("data") or [])
        self._models = models
        self._models_fetched_at = _now()
        return models

    async def describe_models(self) -> list[dict]:
        """``list_models()`` flattened with ``describe_model()``, including ``enabled``."""
        return [
            describe_model(record, record["id"] in self._enabled)
            for record in await self.list_models()
        ]

    async def install_model(self, model_id: str) -> dict:
        """``POST /models``: start (or resume) a non-blocking download of
        ``user/repo:quant`` from Hugging Face. Poll ``list_models()`` for progress."""
        return await self._request("POST", "/models", json={"model": model_id})

    async def load_model(self, model_id: str) -> dict:
        """``POST /models/load``."""
        return await self._request("POST", "/models/load", json={"model": model_id}, timeout=300)

    async def unload_model(self, model_id: str) -> dict:
        """``POST /models/unload``; pauses a download in progress."""
        return await self._request("POST", "/models/unload", json={"model": model_id})

    async def delete_model(self, model_id: str) -> dict:
        """``DELETE /models?model=<id>``: remove a cached model or partial download.
        The model is dropped from the snapshot; its enabled flag is kept."""
        result = await self._request("DELETE", "/models", params={"model": model_id})
        self._models = [m for m in self._models if m.get("id") != model_id]
        return result

    # Enabled models

    @property
    def enabled_models(self) -> frozenset[str]:
        """Router model ids the operator enabled for LLM (in-memory mirror)."""
        return frozenset(self._enabled)

    @property
    def models_snapshot(self) -> list[dict]:
        """The most recent ``list_models()`` result (empty when not running)."""
        return list(self._models)

    async def ensure_table(self) -> None:
        if self.internal_db is None:
            return
        await self.internal_db.execute_write(
            f"""
            create table if not exists {ENABLED_MODELS_TABLE} (
                model_id text primary key,
                enabled_at text
            )
            """
        )

    async def load_enabled(self) -> frozenset[str]:
        """Read enabled models from the internal database into memory."""
        if self.internal_db is not None:
            await self.ensure_table()
            rows = await self.internal_db.execute(
                f"select model_id from {ENABLED_MODELS_TABLE}"
            )
            self._enabled = {row["model_id"] for row in rows}
        return self.enabled_models

    async def enable_model(self, model_id: str) -> None:
        """Register ``model_id`` with LLM (once it is present in the router's list)."""
        if self.internal_db is not None:
            await self.ensure_table()
            await self.internal_db.execute_write(
                f"insert or ignore into {ENABLED_MODELS_TABLE} (model_id, enabled_at) values (?, ?)",
                [model_id, _now()],
            )
        self._enabled.add(model_id)

    async def disable_model(self, model_id: str) -> None:
        if self.internal_db is not None:
            await self.ensure_table()
            await self.internal_db.execute_write(
                f"delete from {ENABLED_MODELS_TABLE} where model_id = ?", [model_id]
            )
        self._enabled.discard(model_id)

    # LLM hook support

    def llm_models(self) -> LlmModelsInfo | None:
        """What the LLM ``register_models`` hook needs. Synchronous and I/O-free.

        Returns None unless the server is running. Otherwise lists models
        that are enabled and present in the latest model snapshot, skipping
        ones still downloading or incomplete, in snapshot order.
        """
        if self._state != RUNNING or self._api_key is None or self.port is None:
            return None
        records = []
        for record in self._models:
            router_id = record.get("id")
            if router_id not in self._enabled:
                continue
            if ((record.get("status") or {}).get("value")) in UNUSABLE_MODEL_STATUSES:
                continue
            records.append(
                LlmModelRecord(
                    llm_model_id=llm_model_id(router_id),
                    router_model_id=router_id,
                    vision=model_supports_vision(record),
                )
            )
        return LlmModelsInfo(
            api_base=f"{self.base_url}/v1", api_key=self._api_key, models=records
        )


def manager_from_datasette(datasette, **kwargs: Any) -> LlamaServerManager:
    """Build a manager from the ``datasette-llama-server`` plugin config."""
    config = datasette.plugin_config("datasette-llama-server") or {}
    return LlamaServerManager(
        config, internal_db=datasette.get_internal_database(), **kwargs
    )
