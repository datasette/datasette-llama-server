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
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

import httpx2

DEFAULT_ARGS = ["--models-max", "2"]
DEFAULT_SLEEP_IDLE_SECONDS = 900
DEFAULT_STOP_IDLE_SECONDS = 1800
# A status or monitor request this recent means the management page is open
PAGE_OPEN_SECONDS = 60
# Model statuses that block an idle stop
BUSY_MODEL_STATUSES = {"downloading", "loading"}

# Run as ``python -I -S -c WATCHDOG_CODE <pgid> <grace seconds>`` with a pipe
# on stdin. EOF on stdin means every holder of the write end (Datasette) has
# gone, however it died: SIGTERM the llama-server process group, wait up to
# the grace period, then SIGKILL it. A byte on stdin means stand down: exit
# 0 without signalling anything. Standard library only, so it starts fast.
WATCHDOG_CODE = """
import os, signal, sys, time
signal.signal(signal.SIGINT, signal.SIG_IGN)
signal.signal(signal.SIGHUP, signal.SIG_IGN)
pgid = int(sys.argv[1])
grace = float(sys.argv[2])
try:
    data = os.read(0, 1)
except OSError:
    data = b""
if data:
    sys.exit(0)

def alive():
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True

if not alive():
    sys.exit(0)
try:
    os.killpg(pgid, signal.SIGTERM)
except (ProcessLookupError, PermissionError):
    sys.exit(0)
deadline = time.monotonic() + grace
while time.monotonic() < deadline and alive():
    time.sleep(0.05)
if alive():
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
sys.exit(2)
"""


def spawn_watchdog(pgid: int, grace: float) -> subprocess.Popen:
    """Start a watchdog for process group ``pgid`` (see ``WATCHDOG_CODE``).

    Its stdin is a pipe whose write end is held by this process only (the
    pipe is non-inheritable and ``close_fds`` is on), in its own session so
    signals aimed at Datasette's or llama-server's group do not reach it.
    """
    return subprocess.Popen(
        [sys.executable, "-I", "-S", "-c", WATCHDOG_CODE, str(pgid), f"{grace:g}"],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        close_fds=True,
        start_new_session=True,
    )
ENABLED_MODELS_TABLE = "llama_server_enabled_models"
LLM_MODEL_PREFIX = "llama-server/"
MANAGED = "managed"
EXTERNAL = "external"
COMPANION_PACKAGE = "datasette_llama_server_mac"

# Manager states, as reported by ``LlamaServerManager.state``
NOT_FOUND = "not_found"
STOPPED = "stopped"
STARTING = "starting"
RUNNING = "running"
STOPPING = "stopping"
FAILED = "failed"
STATES = (NOT_FOUND, STOPPED, STARTING, RUNNING, STOPPING, FAILED)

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


@dataclass
class ModelActivity:
    """Prompt accounting for one router model id since the server started."""

    active: int = 0
    prompts: int = 0
    # time.monotonic() of the last finished prompt, or None
    last_activity: float | None = None


def _seconds_setting(config: dict, key: str, default):
    """A duration in seconds from config: missing -> default, 0/null/false -> None."""
    value = config.get(key, default)
    if value is None or value is False:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    if value <= 0:
        return None
    return int(value) if value.is_integer() else value


def _has_flag(args: list, flag: str) -> bool:
    return any(str(arg) == flag or str(arg).startswith(flag + "=") for arg in args)


@dataclass(frozen=True)
class LlmConnection:
    """Where a prompt should be sent, from ``LlamaServerManager.connection()``.

    ``api_base`` ends in ``/v1``. ``api_key`` is None for an external
    server configured without a key: send no Authorization header then.
    """

    api_base: str
    api_key: str | None


def llm_model_id(router_model_id: str) -> str:
    """``unsloth/Qwen3.5-4B-GGUF:Q4_K_XL`` -> ``llama-server/unsloth/Qwen3.5-4B-GGUF:Q4_K_XL``"""
    return LLM_MODEL_PREFIX + router_model_id


def model_supports_vision(record: dict) -> bool:
    modalities = (record.get("architecture") or {}).get("input_modalities") or []
    return "image" in modalities


# The router announcing a model instance, and an error line from one.
# Instance output is prefixed with the port the instance listens on.
INSTANCE_SPAWN_RE = re.compile(r"spawning server instance with name=(.+) on port (\d+)\s*$")
INSTANCE_ERROR_RE = re.compile(r"^\[(\d+)\]\s+\S+\s+E\s+(.*)$")
LOG_FUNCTION_PREFIX_RE = re.compile(r"^(?:\w+\s+)?[\w()]+:\s+")
TOO_OLD_RE = re.compile(r"unknown (?:model architecture|pre-tokenizer type|tokenizer)", re.I)
MAX_LOAD_ERROR_LINES = 20


def load_failure_reason(lines: list[str]) -> str:
    """The first error a model instance logged, without the logging noise."""
    reason = LOG_FUNCTION_PREFIX_RE.sub("", lines[0], count=1)
    prefix = "error loading model: "
    while reason.startswith(prefix):
        reason = reason[len(prefix):]
    return reason.strip()


def describe_model(record: dict, enabled: bool = False) -> dict:
    """Flatten one entry from the router's ``GET /models`` list for display.

    Returns a dict with ``id``, ``llm_model_id``, ``status`` (the router's
    ``status.value``: unloaded, loading, loaded, sleeping, downloading or
    incomplete), ``failed`` and ``exit_code`` (set when a load failed;
    ``LlamaServerManager.describe()`` adds ``load_error`` with the reason),
    ``progress`` (``{"done": int, "total": int}`` summed over every file
    being downloaded, or None), ``vision``, ``context_length``, ``size``
    (bytes, or None when unknown), ``can_remove``, ``source``, ``enabled``
    and ``usable`` (False while the files are still downloading or
    incomplete).

    A plain single-model llama-server lists its one model without a
    ``status``; that model is reported as ``loaded``. Its context length
    and size come from ``meta.n_ctx`` and ``meta.size``.
    """
    status = record.get("status") or {}
    value = status.get("value") if "status" in record else "loaded"
    meta = record.get("meta") or {}
    context_length = record.get("context_length")
    if context_length is None:
        context_length = meta.get("n_ctx")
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
        "context_length": context_length,
        "size": meta.get("size"),
        "can_remove": record.get("can_remove"),
        "source": record.get("source"),
        "enabled": enabled,
        "usable": value not in UNUSABLE_MODEL_STATUSES,
    }


def normalize_base_url(value) -> tuple[str | None, str | None]:
    """Normalise the ``base_url`` config value.

    Strips a trailing slash and a trailing ``/v1``. Returns ``(url, None)``,
    or ``(None, error)`` unless it is an http(s) URL with a host and no
    query string or fragment. A path prefix (for a reverse proxy) is kept.
    """
    if not isinstance(value, str) or not value.strip():
        return None, f"base_url must be an http:// or https:// URL, got {value!r}"
    url = value.strip().rstrip("/")
    if url.endswith("/v1"):
        url = url[: -len("/v1")].rstrip("/")
    try:
        parsed = urlparse(url)
        parsed.port
    except ValueError as ex:
        return None, f"Invalid base_url {value!r}: {ex}"
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return None, f"base_url must be an http:// or https:// URL, got {value!r}"
    if parsed.query or parsed.fragment or parsed.params:
        return None, f"base_url must not have a query string or fragment, got {value!r}"
    return url, None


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
    """Runs and talks to one llama-server router process, or connects to
    an existing llama-server.

    Construct with the plugin configuration dict (keys ``path``, ``port``,
    ``args``, ``autostart``, ``base_url``, ``api_key``) and optionally the
    Datasette internal database used to persist enabled models. All
    lifecycle and API methods are async and must be called from the event
    loop that started the process.

    ``mode`` is ``"managed"`` (we launch llama-server on a free port with a
    random key) unless ``base_url`` is configured, which selects
    ``"external"``: nothing is ever launched, signalled or killed;
    ``path``, ``port`` and ``args`` are ignored; ``api_key`` (optional) is
    sent as a Bearer token; ``start()`` / ``run()`` probe the server and
    the state moves between ``running`` and ``failed`` as it comes and goes.

    Config ``sleep_idle_seconds`` (default 900) is passed to a managed
    llama-server as ``--sleep-idle-seconds``; ``stop_idle_seconds``
    (default 1800) stops a managed server after that long idle. 0 or null
    disables either. ``idle_check_interval`` is how often the idle check runs.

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
        watchdog_grace: float = 10.0,
        refresh_interval: float = 15.0,
        log_lines: int = 500,
        idle_check_interval: float = 30.0,
    ):
        self.config = dict(config or {})
        self.internal_db = internal_db
        self.startup_timeout = startup_timeout
        self.stop_timeout = stop_timeout
        self.watchdog_grace = watchdog_grace
        self.refresh_interval = refresh_interval
        self.autostart = bool(self.config.get("autostart", False))
        args = self.config.get("args")
        self.extra_args = list(DEFAULT_ARGS if args is None else args)
        self.sleep_idle_seconds = _seconds_setting(
            self.config, "sleep_idle_seconds", DEFAULT_SLEEP_IDLE_SECONDS
        )
        self.stop_idle_seconds = _seconds_setting(
            self.config, "stop_idle_seconds", DEFAULT_STOP_IDLE_SECONDS
        )
        self.idle_check_interval = idle_check_interval

        self.mode = EXTERNAL if self.config.get("base_url") is not None else MANAGED
        self._external_url: str | None = None
        self._configured_api_key: str | None = None
        self.router: bool | None = None

        if self.mode == EXTERNAL:
            self.binary_path = self.binary_source = None
            self._external_url, error = normalize_base_url(self.config["base_url"])
            self._configured_api_key = self.config.get("api_key") or None
            if self._external_url is None:
                self._state = FAILED
                self._error = error
            else:
                self._state = STOPPED
                self._error = None
        else:
            self.binary_path, self.binary_source, error = discover_binary(
                self.config.get("path")
            )
            if self.binary_path is None:
                self._state = NOT_FOUND
                self._error = error
            else:
                self._state = STOPPED
                self._error = None

        self.port: int | None = None
        self._api_key: str | None = self._configured_api_key
        self._process: asyncio.subprocess.Process | None = None
        self._pgid: int | None = None
        self._log: collections.deque[str] = collections.deque(maxlen=log_lines)
        self._reader_task: asyncio.Task | None = None
        self._watch_task: asyncio.Task | None = None
        self._start_lock = asyncio.Lock()
        self._stop_requested = False
        self._atexit_registered = False
        self._watchdog: subprocess.Popen | None = None
        # Watchdogs left running because their group outlived SIGKILL
        self._lingering_watchdogs: list[subprocess.Popen] = []
        self.props: dict | None = None
        self.started_at: str | None = None
        self.exit_code: int | None = None
        # Errors logged by each model's latest instance, to explain a failed load
        self._instance_models: dict[str, str] = {}
        # External mode: how often status requests retry a server that is down
        self.external_retry_interval = 5.0
        self._last_probe: float | None = None
        self._load_errors: dict[str, list[str]] = {}

        # router model id -> vision flag, mirrored from the internal database
        self._enabled: dict[str, bool] = {}
        self._ensure_task: asyncio.Task | None = None
        try:
            self.loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            self.loop = None
        self._models: list[dict] = []
        self._models_fetched_at: str | None = None

        # Activity tracking for the idle stop and the monitor
        self._activity: dict[str, ModelActivity] = {}
        self._active_prompts = 0
        self._last_activity: float | None = None
        self._page_seen: float | None = None
        self._stop_when_idle = False
        self._idle_task: asyncio.Task | None = None
        self._idle_wake: asyncio.Event | None = None

    # State

    @property
    def state(self) -> str:
        """One of ``STATES``: not_found, stopped, starting,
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
    def watchdog_pid(self) -> int | None:
        """Pid of the watchdog that stops llama-server if Datasette dies, or None."""
        if self._watchdog is not None and self._watchdog.poll() is None:
            return self._watchdog.pid
        return None

    @property
    def base_url(self) -> str | None:
        """API base URL without ``/v1``: the configured external URL, or for
        a managed server ``http://127.0.0.1:<port>`` while a process exists."""
        if self.mode == EXTERNAL:
            return self._external_url
        if self.port is None:
            return None
        return f"http://127.0.0.1:{self.port}"

    @property
    def build_info(self) -> str | None:
        return (self.props or {}).get("build_info")

    @property
    def should_run(self) -> bool:
        """Whether the Datasette background task should call ``run()``.

        True only with ``autostart: true`` (and, for a managed server, a
        binary). By default llama-server starts lazily: ``ensure_started()``
        launches it on the first prompt."""
        if self.mode == EXTERNAL:
            return self.autostart and self._external_url is not None
        return self.autostart and self.binary_path is not None

    def log_tail(self, lines: int | None = None) -> list[str]:
        """The last ``lines`` lines of llama-server stdout/stderr (all kept lines by default)."""
        log = list(self._log)
        if lines is not None:
            log = log[-lines:] if lines > 0 else []
        return log

    def status(self, log_lines: int = 50) -> dict:
        """A JSON-serializable snapshot for the UI.

        Keys: ``state``, ``error``, ``mode`` (managed or external),
        ``router`` (True, False, or None when unknown), ``binary_path``,
        ``binary_source``,
        ``autostart``, ``port``, ``pid``, ``base_url``, ``build_info``,
        ``started_at``, ``exit_code``, ``watchdog_pid``, ``enabled_models`` (sorted list),
        ``models_fetched_at`` and ``log`` (last ``log_lines`` lines).
        The API key is never included.
        """
        return {
            "state": self._state,
            "error": self._error,
            "mode": self.mode,
            "router": self.router,
            "binary_path": self.binary_path,
            "binary_source": self.binary_source,
            "autostart": self.autostart,
            "port": self.port,
            "pid": self.pid,
            "base_url": self.base_url,
            "build_info": self.build_info,
            "started_at": self.started_at,
            "exit_code": self.exit_code,
            "watchdog_pid": self.watchdog_pid,
            "enabled_models": sorted(self._enabled),
            "models_fetched_at": self._models_fetched_at,
            "log": self.log_tail(log_lines),
        }

    def _note(self, message: str) -> None:
        self._log.append(f"[datasette-llama-server] {message}")

    def _append_log(self, line: str) -> None:
        self._log.append(line)
        spawned = INSTANCE_SPAWN_RE.search(line)
        if spawned:
            model_id, port = spawned.groups()
            for old_port, old_model in list(self._instance_models.items()):
                if old_model == model_id:
                    del self._instance_models[old_port]
            self._instance_models[port] = model_id
            self._load_errors.pop(model_id, None)
            return
        error = INSTANCE_ERROR_RE.match(line)
        if error:
            model_id = self._instance_models.get(error.group(1))
            if model_id is not None:
                errors = self._load_errors.setdefault(model_id, [])
                if len(errors) < MAX_LOAD_ERROR_LINES:
                    errors.append(error.group(2))

    def load_failure(self, model_id: str) -> dict | None:
        """Why the latest load of ``model_id`` failed, from the errors its
        instance logged: ``reason``, ``hint`` (advice, or None) and
        ``lines``. None when it logged no errors, which is always the case
        for an external server, whose log is not ours to read."""
        lines = self._load_errors.get(model_id)
        if not lines:
            return None
        reason = load_failure_reason(lines)
        hint = None
        if TOO_OLD_RE.search(reason):
            build = f" ({self.build_info})" if self.build_info else ""
            hint = (
                f"This llama-server{build} is probably too old for this model. "
                "Update llama-server and try again."
            )
        return {"reason": reason, "hint": hint, "lines": list(lines)}

    async def wait_for_load_failure(self, model_id: str, timeout: float = 1.0) -> dict | None:
        """``load_failure()``, allowing the log reader a moment to catch up
        with a failure the router has just reported over HTTP."""
        deadline = time.monotonic() + timeout
        while True:
            failure = self.load_failure(model_id)
            if failure is not None or not self.reads_log or time.monotonic() >= deadline:
                return failure
            await asyncio.sleep(0.02)

    @property
    def reads_log(self) -> bool:
        """Whether llama-server's output is being captured (managed mode, running)."""
        return self._reader_task is not None and not self._reader_task.done()

    def describe(self, record: dict) -> dict:
        """``describe_model()`` plus ``load_error``: ``load_failure()`` for
        a model whose load failed, otherwise None."""
        model = describe_model(record, record.get("id") in self._enabled)
        model["load_error"] = self.load_failure(model["id"]) if model["failed"] else None
        return model

    # Lifecycle

    def command(self) -> list[str]:
        """The argv used to launch llama-server (never contains the API key).

        Always includes ``--metrics`` and, unless disabled,
        ``--sleep-idle-seconds``; a flag the configured ``args`` already
        set is not added again."""
        command = [
            self.binary_path,
            "--no-ui",
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            *self.extra_args,
        ]
        if not _has_flag(self.extra_args, "--metrics"):
            command.append("--metrics")
        if self.sleep_idle_seconds is not None and not _has_flag(
            self.extra_args, "--sleep-idle-seconds"
        ):
            command.extend(["--sleep-idle-seconds", str(self.sleep_idle_seconds)])
        return command

    async def start(self) -> dict:
        """Start llama-server and wait until ``/health`` answers.

        Idempotent: does nothing if already starting or running, or if the
        state is ``not_found``. In external mode this probes the server
        instead. On failure the state
        becomes ``failed`` with ``error`` set and the log tail holding the
        process output; no exception is raised. Returns ``status()``.
        """
        if self._state == NOT_FOUND:
            return self.status()
        self.loop = asyncio.get_running_loop()
        if self.mode == EXTERNAL:
            if self._external_url is not None:
                self._stop_requested = False
                await self.probe()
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
        self.router = None
        self._models = []
        self._models_fetched_at = None
        self._instance_models.clear()
        self._load_errors.clear()
        self._stop_requested = False
        self._stop_when_idle = False
        for activity in self._activity.values():
            activity.prompts = 0
            activity.last_activity = None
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
        try:
            self._watchdog = spawn_watchdog(process.pid, self.watchdog_grace)
        except OSError as ex:
            self._watchdog = None
            self._note(f"could not start watchdog, llama-server will not be stopped if Datasette is killed: {ex}")
        self.started_at = _now()
        if not self._atexit_registered:
            atexit.register(self._atexit_kill)
            self._atexit_registered = True
        self._reader_task = asyncio.create_task(self._read_output(process))
        try:
            healthy = await self._wait_until_healthy(process)
        except asyncio.CancelledError:
            _killpg(process.pid, signal.SIGKILL)
            self._retire_watchdog_now(process.pid)
            raise
        if self._stop_requested:
            return
        if not healthy:
            if process.returncode is not None:
                self.exit_code = process.returncode
                message = f"llama-server exited during startup with code {process.returncode}"
                _killpg(process.pid, signal.SIGKILL)
                await self._retire_watchdog(process.pid)
            else:
                message = (
                    f"llama-server did not become healthy within {self.startup_timeout:g} seconds"
                )
                await self._terminate(process)
                await self._retire_watchdog(process.pid)
            await self._finish_reader()
            self._fail(message)
            return
        self._state = RUNNING
        self._note(f"running on port {self.port} (pid {process.pid})")
        self._watch_task = asyncio.create_task(self._watch(process))
        self.note_activity()
        self._idle_wake = asyncio.Event()
        self._idle_task = asyncio.create_task(self._idle_loop(process))

    def _fail(self, message: str) -> None:
        self._cancel_idle_task()
        self._stop_when_idle = False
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
                self._append_log(line.decode("utf-8", "replace").rstrip("\r"))
            if len(partial) > 65536:
                self._append_log(partial.decode("utf-8", "replace"))
                partial = b""
        if partial:
            self._append_log(partial.decode("utf-8", "replace").rstrip("\r"))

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
        await self._retire_watchdog(process.pid)
        await self._finish_reader()
        self._fail(f"llama-server exited unexpectedly with code {returncode}")

    async def _retire_watchdog(self, pgid: int, timeout: float = 2.0) -> None:
        """Stand the watchdog down once group ``pgid`` is gone, and reap it."""
        if self._watchdog is None:
            return
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while _group_alive(pgid) and loop.time() < deadline:
            await asyncio.sleep(0.02)
        watchdog = self._release_watchdog(pgid)
        if watchdog is None:
            return
        deadline = loop.time() + timeout
        while watchdog.poll() is None and loop.time() < deadline:
            await asyncio.sleep(0.01)
        if watchdog.poll() is None:
            watchdog.kill()
            watchdog.wait()

    def _retire_watchdog_now(self, pgid: int) -> None:
        # Synchronous variant for cancellation paths: brief wait, no reaping
        # (subprocess reaps finished Popen objects on its own later)
        deadline = time.monotonic() + 0.5
        while _group_alive(pgid) and time.monotonic() < deadline:
            time.sleep(0.01)
        self._release_watchdog(pgid)

    def _release_watchdog(self, pgid: int) -> subprocess.Popen | None:
        watchdog, self._watchdog = self._watchdog, None
        if watchdog is None:
            return None
        if _group_alive(pgid):
            # Keep the pipe open: the watchdog will deal with the group if
            # Datasette dies, and it must not be told to stand down
            self._note(f"process group {pgid} still alive, leaving its watchdog running")
            self._lingering_watchdogs.append(watchdog)
            return None
        try:
            watchdog.stdin.write(b"x")
            watchdog.stdin.flush()
        except OSError:
            pass
        try:
            watchdog.stdin.close()
        except OSError:
            pass
        return watchdog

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
        monitor = getattr(self, "_monitor", None)
        if monitor is not None:
            monitor.stop()
        if self.mode == EXTERNAL:
            # Never touch an external process: just stop using it
            if self._state == RUNNING:
                self._state = STOPPED
                self._note(f"stopped using {self._external_url}")
            self._models = []
            return self.status()
        if process is None:
            return self.status()
        previous = self._state
        self._state = STOPPING
        self._stop_when_idle = False
        self._cancel_idle_task()
        if self._watch_task is not None:
            self._watch_task.cancel()
            self._watch_task = None
        if process.returncode is None or self._pgid is not None:
            await self._terminate(process)
        # Only now that the group is dead: if Datasette is killed during
        # _terminate() the watchdog still finishes the job
        await self._retire_watchdog(process.pid)
        await self._finish_reader()
        self.exit_code = process.returncode
        self._process = None
        self._pgid = None
        self._api_key = None
        self.router = None
        self._models = []
        if self._atexit_registered:
            atexit.unregister(self._atexit_kill)
            self._atexit_registered = False
        self._note(f"stopped (exit code {process.returncode})")
        # A failure recorded before stop() stays visible
        self._state = FAILED if previous == FAILED else STOPPED
        return self.status()

    # Activity and the idle stop

    def note_activity(self) -> None:
        """Record activity that postpones the idle stop (a management action)."""
        self._last_activity = time.monotonic()

    def note_page_open(self) -> None:
        """The management page asked for status or monitoring data."""
        self._page_seen = time.monotonic()

    def prompt_started(self, router_model_id: str) -> None:
        """Called by the model classes as a prompt starts. Never raises."""
        try:
            activity = self._activity.setdefault(router_model_id, ModelActivity())
            activity.active += 1
            self._active_prompts += 1
        except Exception:
            pass

    def prompt_finished(self, router_model_id: str) -> None:
        """Called when a prompt ends, however it ends. Never raises."""
        try:
            now = time.monotonic()
            activity = self._activity.setdefault(router_model_id, ModelActivity())
            activity.active = max(0, activity.active - 1)
            activity.prompts += 1
            activity.last_activity = now
            self._active_prompts = max(0, self._active_prompts - 1)
            self._last_activity = now
            if self._stop_when_idle:
                self._wake_idle_check()
        except Exception:
            pass

    def model_activity(self, router_model_id: str) -> ModelActivity | None:
        return self._activity.get(router_model_id)

    @property
    def active_prompts(self) -> int:
        return self._active_prompts

    @property
    def stop_when_idle(self) -> bool:
        return self._stop_when_idle

    def set_stop_when_idle(self, enabled: bool) -> dict:
        """Set or clear the one-shot "stop as soon as idle" flag.

        Raises ``LlamaServerError`` unless this is a running managed server.
        Returns ``idle_settings()``. The flag clears itself when the server
        stops or starts.
        """
        if self.mode == EXTERNAL:
            raise LlamaServerError("An external llama-server is not stopped by this plugin")
        if self._state != RUNNING:
            raise LlamaServerError(f"llama-server is not running (state: {self._state})")
        self._stop_when_idle = bool(enabled)
        self.note_activity()
        if enabled:
            self._wake_idle_check()
        return self.idle_settings()

    def stops_in_seconds(self) -> float | None:
        """Seconds until the idle stop would fire if nothing else happens,
        or None when it is disabled or not applicable."""
        if self.mode != MANAGED or self._state != RUNNING:
            return None
        if self._active_prompts:
            return None
        if self._stop_when_idle:
            return 0
        if self.stop_idle_seconds is None:
            return None
        now = time.monotonic()
        fire_at = (self._last_activity or now) + self.stop_idle_seconds
        if self._page_seen is not None:
            fire_at = max(fire_at, self._page_seen + PAGE_OPEN_SECONDS)
        return max(0, round(fire_at - now))

    def idle_settings(self) -> dict:
        """``sleep_idle_seconds``, ``stop_idle_seconds``, ``stop_when_idle``,
        ``stops_in_seconds``. The idle settings are None in external mode."""
        external = self.mode == EXTERNAL
        return {
            "sleep_idle_seconds": None if external else self.sleep_idle_seconds,
            "stop_idle_seconds": None if external else self.stop_idle_seconds,
            "stop_when_idle": self._stop_when_idle,
            "stops_in_seconds": self.stops_in_seconds(),
        }

    def _wake_idle_check(self) -> None:
        event = self._idle_wake
        if event is None:
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is not None and running is self.loop:
            event.set()
        elif self.loop is not None and not self.loop.is_closed():
            self.loop.call_soon_threadsafe(event.set)

    def _cancel_idle_task(self) -> None:
        task, self._idle_task = self._idle_task, None
        if task is not None and task is not asyncio.current_task():
            task.cancel()

    async def _idle_loop(self, process) -> None:
        while self._state == RUNNING and self._process is process:
            try:
                await asyncio.wait_for(self._idle_wake.wait(), self.idle_check_interval)
            except TimeoutError:
                pass
            self._idle_wake.clear()
            if self._state != RUNNING or self._process is not process:
                return
            reason = await self._idle_stop_reason()
            if reason:
                self._note(f"stopping: {reason}")
                await self.stop()
                return

    async def _idle_stop_reason(self) -> str | None:
        """Why the server should be stopped now, or None to keep it."""
        if self._active_prompts:
            return None
        now = time.monotonic()
        if not self._stop_when_idle:
            if self.stop_idle_seconds is None:
                return None
            if self._page_seen is not None and now - self._page_seen < PAGE_OPEN_SECONDS:
                return None
            if self._last_activity is not None and (
                now - self._last_activity < self.stop_idle_seconds
            ):
                return None
        try:
            models = await self.list_models()
        except LlamaServerError:
            return None
        if any(
            (m.get("status") or {}).get("value") in BUSY_MODEL_STATUSES for m in models
        ):
            return None
        if self._active_prompts:
            return None
        if self._stop_when_idle:
            return "stop when idle was requested"
        return f"idle for {self.stop_idle_seconds} seconds"

    async def restart(self) -> dict:
        """``stop()`` then ``start()``; returns ``status()``."""
        await self.stop()
        if self._state == NOT_FOUND:
            return self.status()
        if self.mode == EXTERNAL and self._external_url is None:
            return self.status()
        self._state = STOPPED
        return await self.start()

    def _atexit_kill(self) -> None:
        pgid = self._pgid
        if pgid is None or not _group_alive(pgid):
            return
        _killpg(pgid, signal.SIGTERM)
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline and _group_alive(pgid):
            time.sleep(0.05)
        _killpg(pgid, signal.SIGKILL)

    async def run(self) -> None:
        """Body of the Datasette background task: start the server, then
        refresh the model snapshot every ``refresh_interval`` seconds while
        it is running. For an external server it re-probes every
        ``refresh_interval`` seconds instead (unless ``stop()`` was called),
        so the state follows the server. Runs until cancelled."""
        await self.start()
        while True:
            await asyncio.sleep(self.refresh_interval)
            if self.mode == EXTERNAL:
                if not self._stop_requested and self._external_url is not None:
                    await self.probe()
            elif self._state == RUNNING:
                try:
                    await self.list_models()
                except LlamaServerError:
                    pass

    async def ensure_started(self) -> None:
        """Return once the server is usable, starting it if needed.

        Called before every prompt. A managed server that is stopped or
        failed is (re)started; concurrent callers share one start attempt.
        An external server gets a quick ``/health`` check, plus a full
        probe if it is not known to be running. Raises ``LlamaServerError``
        with a message suitable for a chat user if it cannot be used.
        """
        if self.mode == EXTERNAL:
            if self._external_url is None:
                raise LlamaServerError(self._error or "Invalid base_url")
            self._stop_requested = False
            if self._state == RUNNING and self.props is not None:
                try:
                    async with httpx2.AsyncClient(timeout=5.0) as client:
                        response = await client.get(
                            f"{self._external_url}/health", headers=self._auth_headers()
                        )
                    if response.status_code == 200:
                        return
                except httpx2.HTTPError:
                    pass
            await self.probe()
            if self._state != RUNNING:
                raise LlamaServerError(self._error or "llama-server is not available")
            return
        if self._state == NOT_FOUND:
            raise LlamaServerError(
                "llama-server is not installed, so local models cannot run: "
                + (self._error or "binary not found")
            )
        if (
            self._state == RUNNING
            and self._process is not None
            and self._process.returncode is None
        ):
            return
        if self._ensure_task is None or self._ensure_task.done():
            self._ensure_task = asyncio.ensure_future(self._ensure_start())
        # Shielded so a cancelled prompt does not cancel a start others wait on
        await asyncio.shield(self._ensure_task)
        if self._state != RUNNING:
            raise LlamaServerError(
                "llama-server could not be started: " + (self._error or self._state)
            )

    async def _ensure_start(self) -> None:
        if self._state in (RUNNING, FAILED) and (
            self._process is None or self._process.returncode is not None
        ):
            self._state = STOPPED
        await self.start()

    async def connection(self) -> LlmConnection:
        """``ensure_started()``, then the ``api_base`` and key for a prompt."""
        await self.ensure_started()
        return self.current_connection()

    def current_connection(self) -> LlmConnection | None:
        """The connection details if the server is running now, else None. No I/O."""
        if self._state != RUNNING or self.base_url is None:
            return None
        if self.mode == MANAGED and self._api_key is None:
            return None
        return LlmConnection(api_base=f"{self.base_url}/v1", api_key=self._api_key)

    async def probe(self) -> bool:
        """External mode: check ``/health``, then ``/props`` and the model
        list. Sets the state to ``running`` or ``failed`` and returns
        whether it is running."""
        url = self._external_url
        self._last_probe = time.monotonic()
        try:
            async with httpx2.AsyncClient(timeout=5.0) as client:
                response = await client.get(f"{url}/health", headers=self._auth_headers())
            if response.status_code != 200:
                raise LlamaServerError(
                    f"health check returned HTTP {response.status_code}",
                    status_code=response.status_code,
                )
            await self.refresh_props(_probing=True)
            await self.list_models(_probing=True)
        except (httpx2.HTTPError, LlamaServerError) as ex:
            message = ex.message if isinstance(ex, LlamaServerError) else str(ex)
            error = f"Could not reach llama-server at {url}: {message}"
            if self._state != FAILED or self._error != error:
                self._note(error)
            self._state = FAILED
            self._error = error
            self.router = None
            self._models = []
            return False
        if self._state != RUNNING:
            self._note(
                f"connected to {url} ("
                + ("router mode" if self.router else "single-model mode")
                + ")"
            )
            if self.started_at is None or self._state == FAILED:
                self.started_at = _now()
        self._state = RUNNING
        self._error = None
        return True

    async def follow_external(self, failed: bool = False) -> None:
        """External mode: bring the state in step with the server, for a
        status request. ``run()`` only does this with ``autostart``, so
        without it nothing else notices the server going away or coming
        back. ``failed=True`` reports that a request to a server thought
        to be running has just failed. A server that is down is retried
        at most every ``external_retry_interval`` seconds. Does nothing
        after ``stop()``."""
        if self.mode != EXTERNAL or self._external_url is None or self._stop_requested:
            return
        if failed and self._state == RUNNING:
            await self.probe()
        elif self._state == FAILED and (
            self._last_probe is None
            or time.monotonic() - self._last_probe >= self.external_retry_interval
        ):
            await self.probe()

    def _auth_headers(self) -> dict:
        if self._api_key:
            return {"Authorization": f"Bearer {self._api_key}"}
        return {}

    def _require_router(self) -> None:
        if self.router is False:
            raise LlamaServerError(
                f"The llama-server at {self.base_url} is not running in router mode"
            )

    # Router API

    async def _request(
        self,
        method: str,
        path: str,
        *,
        json=None,
        params=None,
        timeout=30.0,
        _probing=False,
        text=False,
    ):
        if not _probing and (
            self._state != RUNNING or (self.mode == MANAGED and self._api_key is None)
        ):
            raise LlamaServerError(f"llama-server is not running (state: {self._state})")
        headers = self._auth_headers()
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
        if text and response.status_code < 300:
            return response.text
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

    async def refresh_props(self, _probing=False) -> dict:
        """``GET /props``; stores and returns it (``build_info`` holds the
        build). Sets ``router``: True when ``role`` is ``router``."""
        props = await self._request("GET", "/props", _probing=_probing)
        self.props = props if isinstance(props, dict) else {}
        self.router = self.props.get("role") == "router"
        return self.props

    async def list_models(self, _probing=False) -> list[dict]:
        """``GET /models``: the router's raw model records (see
        ``describe_model()``). Also updates the snapshot the LLM hook reads.
        Works for a single-model server too (one record, no ``status``)."""
        data = await self._request("GET", "/models", _probing=_probing)
        models = list((data or {}).get("data") or [])
        self._models = models
        self._models_fetched_at = _now()
        await self._refresh_enabled_vision(models)
        return models

    async def describe_models(self) -> list[dict]:
        """``list_models()`` flattened with ``describe()``, including ``enabled``."""
        return [self.describe(record) for record in await self.list_models()]

    async def install_model(self, model_id: str) -> dict:
        """``POST /models``: start (or resume) a non-blocking download of
        ``user/repo:quant`` from Hugging Face. Poll ``list_models()`` for progress."""
        self._require_router()
        self.note_activity()
        return await self._request("POST", "/models", json={"model": model_id})

    async def load_model(self, model_id: str) -> dict:
        """``POST /models/load``."""
        self._require_router()
        self.note_activity()
        return await self._request("POST", "/models/load", json={"model": model_id}, timeout=300)

    async def unload_model(self, model_id: str) -> dict:
        """``POST /models/unload``; pauses a download in progress."""
        self._require_router()
        self.note_activity()
        return await self._request("POST", "/models/unload", json={"model": model_id})

    async def delete_model(self, model_id: str) -> dict:
        """``DELETE /models?model=<id>``: remove a cached model or partial download.
        The model is dropped from the snapshot; its enabled flag is kept."""
        self._require_router()
        self.note_activity()
        result = await self._request("DELETE", "/models", params={"model": model_id})
        self._models = [m for m in self._models if m.get("id") != model_id]
        return result

    # Enabled models

    @property
    def enabled_models(self) -> frozenset[str]:
        """Router model ids the operator enabled for LLM (in-memory mirror)."""
        return frozenset(self._enabled)

    def _snapshot_record(self, model_id: str) -> dict | None:
        for record in self._models:
            if record.get("id") == model_id:
                return record
        return None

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
                vision integer not null default 0,
                enabled_at text
            )
            """
        )

    async def load_enabled(self) -> frozenset[str]:
        """Read enabled models from the internal database into memory."""
        if self.internal_db is not None:
            await self.ensure_table()
            rows = await self.internal_db.execute(
                f"select model_id, vision from {ENABLED_MODELS_TABLE} order by enabled_at, model_id"
            )
            self._enabled = {row["model_id"]: bool(row["vision"]) for row in rows}
        return self.enabled_models

    async def enable_model(self, model_id: str, vision: bool | None = None) -> None:
        """Register ``model_id`` with LLM. Works while the server is stopped.

        ``vision`` defaults to what the latest model snapshot says, else the
        value already stored, else False. It is corrected automatically by
        later ``list_models()`` calls.
        """
        if vision is None:
            self.note_activity()
            record = self._snapshot_record(model_id)
            if record is not None:
                vision = model_supports_vision(record)
            else:
                vision = self._enabled.get(model_id, False)
        if self.internal_db is not None:
            await self.ensure_table()
            await self.internal_db.execute_write(
                f"""
                insert into {ENABLED_MODELS_TABLE} (model_id, vision, enabled_at)
                values (?, ?, ?)
                on conflict(model_id) do update set vision = excluded.vision
                """,
                [model_id, int(vision), _now()],
            )
        self._enabled[model_id] = bool(vision)

    async def _refresh_enabled_vision(self, models: list[dict]) -> None:
        for record in models:
            model_id = record.get("id")
            if model_id in self._enabled:
                vision = model_supports_vision(record)
                if self._enabled[model_id] != vision:
                    await self.enable_model(model_id, vision=vision)

    async def disable_model(self, model_id: str) -> None:
        self.note_activity()
        if self.internal_db is not None:
            await self.ensure_table()
            await self.internal_db.execute_write(
                f"delete from {ENABLED_MODELS_TABLE} where model_id = ?", [model_id]
            )
        self._enabled.pop(model_id, None)

    # LLM hook support

    def llm_models(self) -> list[LlmModelRecord]:
        """The models the LLM ``register_models`` hook should register.

        Synchronous and I/O-free; works whether or not the server is
        running, from the persisted enabled list. Empty when the managed
        binary was not found or ``base_url`` is invalid, since prompts
        could never work. Models the latest snapshot shows as still
        downloading or incomplete are left out.
        """
        if self._state == NOT_FOUND:
            return []
        if self.mode == EXTERNAL and self._external_url is None:
            return []
        records = []
        for router_id, vision in self._enabled.items():
            record = self._snapshot_record(router_id)
            if record is not None and (
                (record.get("status") or {}).get("value") in UNUSABLE_MODEL_STATUSES
            ):
                continue
            records.append(
                LlmModelRecord(
                    llm_model_id=llm_model_id(router_id),
                    router_model_id=router_id,
                    vision=vision,
                )
            )
        return records


def manager_from_datasette(datasette, **kwargs: Any) -> LlamaServerManager:
    """Build a manager from the ``datasette-llama-server`` plugin config."""
    config = datasette.plugin_config("datasette-llama-server") or {}
    return LlamaServerManager(
        config, internal_db=datasette.get_internal_database(), **kwargs
    )
