"""Live monitoring for the management page.

``Monitor`` samples the running llama-server every ``interval`` seconds
into a ring buffer, but only while someone is looking: ``snapshot()``
(the ``api/monitor`` route) starts the sampler, and it stops itself after
``idle_timeout`` seconds without a snapshot request. A sampler that
starts again begins a fresh history.

Each tick makes one ``GET /models``; ``GET /metrics?model=..&autoload=false``
for each loaded model; ``GET /slots`` only for a model whose metrics show
``requests_processing > 0`` in the same tick (``/slots`` wakes a sleeping
model and resets its idle timer, ``/metrics`` does not); one ``ps`` call
for the router's per-model children; and one ``ioreg`` call on macOS.
Every failure becomes a null reading; nothing is raised out of a tick.
"""

from __future__ import annotations

import asyncio
import collections
import ipaddress
import os
import re
import sys
import time
from urllib.parse import urlparse

from .manager import EXTERNAL, RUNNING, LlamaServerError, LlamaServerManager

DEFAULT_INTERVAL = 2.0
DEFAULT_HISTORY = 150
DEFAULT_IDLE_TIMEOUT = 20.0
COMMAND_TIMEOUT = 3.0

_METRIC_LINE = re.compile(r"^(?:llamacpp:)?([A-Za-z_][A-Za-z0-9_]*)(?:\{[^}]*\})?\s+(\S+)")
_GPU_UTILIZATION = re.compile(r'"Device Utilization %"\s*=\s*(\d+)')


def parse_metrics(text: str) -> dict[str, float]:
    """Prometheus text from ``/metrics`` -> ``{"n_decode_total": 512.0, ...}``
    with the ``llamacpp:`` prefix removed. HELP/TYPE comments are skipped."""
    metrics = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = _METRIC_LINE.match(line)
        if not match:
            continue
        try:
            metrics[match.group(1)] = float(match.group(2))
        except ValueError:
            continue
    return metrics


def parse_ioreg(text: str) -> int | None:
    """Highest ``"Device Utilization %"`` in ``ioreg -c IOAccelerator`` output."""
    values = [int(v) for v in _GPU_UTILIZATION.findall(text or "")]
    return max(values) if values else None


def parse_ps(text: str) -> list[dict]:
    """``ps -A -o pid=,ppid=,rss=,command=`` output -> list of dicts with
    ``pid``, ``ppid``, ``rss_bytes`` and ``command``."""
    processes = []
    for line in (text or "").splitlines():
        parts = line.split(None, 3)
        if len(parts) < 4:
            continue
        try:
            pid, ppid, rss = int(parts[0]), int(parts[1]), int(parts[2])
        except ValueError:
            continue
        processes.append(
            {"pid": pid, "ppid": ppid, "rss_bytes": rss * 1024, "command": parts[3]}
        )
    return processes


def _alias(command: str) -> str | None:
    parts = command.split()
    for i, part in enumerate(parts):
        if part == "--alias" and i + 1 < len(parts):
            return parts[i + 1]
        if part.startswith("--alias="):
            return part.split("=", 1)[1]
    return None


def model_memory(processes: list[dict], router_pid: int) -> dict[str, int]:
    """Map router model id -> RSS bytes for the router's child processes,
    identified by the ``--alias <model id>`` on their command line."""
    memory = {}
    for process in processes:
        if process["ppid"] != router_pid:
            continue
        alias = _alias(process["command"])
        if alias:
            memory[alias] = memory.get(alias, 0) + process["rss_bytes"]
    return memory


def total_memory_bytes() -> int | None:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return None


def _is_loopback(url: str | None) -> bool:
    if not url:
        return False
    host = urlparse(url).hostname or ""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class CommandMissing(Exception):
    pass


async def run_command(argv: list[str], timeout: float = COMMAND_TIMEOUT) -> str | None:
    """Run ``argv`` and return its stdout, or None on failure or timeout.
    Raises ``CommandMissing`` if the executable does not exist."""
    try:
        process = await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
    except FileNotFoundError as ex:
        raise CommandMissing(argv[0]) from ex
    except OSError:
        return None
    try:
        stdout, _ = await asyncio.wait_for(process.communicate(), timeout)
    except TimeoutError:
        process.kill()
        await process.wait()
        return None
    if process.returncode != 0:
        return None
    return stdout.decode("utf-8", "replace")


class Monitor:
    """Samples one ``LlamaServerManager`` for the management page.

    ``run_command`` (async ``argv -> str | None``, may raise
    ``CommandMissing``), ``platform`` and ``clock`` (used for the live
    rate) can be replaced in tests.
    """

    def __init__(
        self,
        manager: LlamaServerManager,
        *,
        interval: float = DEFAULT_INTERVAL,
        history: int = DEFAULT_HISTORY,
        idle_timeout: float = DEFAULT_IDLE_TIMEOUT,
        run_command=run_command,
        platform: str = sys.platform,
        clock=time.monotonic,
    ):
        self.manager = manager
        self.interval = interval
        self.idle_timeout = idle_timeout
        self.run_command = run_command
        self.platform = platform
        self.clock = clock
        self.samples: collections.deque[dict] = collections.deque(maxlen=history)
        self.models: dict[str, dict] = {}
        self.peak: float | None = None
        self._task: asyncio.Task | None = None
        self._last_request = 0.0
        self._missing_commands: set[str] = set()
        self._previous: dict[str, tuple[float, float]] = {}
        self._context_size: dict[str, int] = {}
        self._metrics_unsupported = False
        self._server_run = None

    @property
    def running(self) -> bool:
        """Whether the sampler task is active."""
        return self._task is not None and not self._task.done()

    def _gpu_applicable(self) -> bool:
        if self.platform != "darwin" or "ioreg" in self._missing_commands:
            return False
        if self.manager.mode == EXTERNAL:
            return _is_loopback(self.manager.base_url)
        return True

    def _system(self) -> dict:
        return {
            "memory_total_bytes": total_memory_bytes(),
            "gpu_available": self._gpu_applicable(),
        }

    def _check_server_run(self) -> None:
        # Peak, context sizes and counters belong to one server run
        run = (self.manager.started_at, self.manager.pid)
        if run != self._server_run:
            self._server_run = run
            self.peak = None
            self._context_size = {}
            self._previous = {}
            self._metrics_unsupported = False
            self.samples.clear()
            self.models = {}

    async def snapshot(self) -> dict:
        """The ``api/monitor`` JSON. Counts as the page being open; starts
        the sampler if the server is running. Never starts the server."""
        manager = self.manager
        manager.note_page_open()
        self._last_request = time.monotonic()
        result = {
            "ok": True,
            "available": False,
            "interval": self.interval,
            "now": None,
            "samples": [],
            "peak_tokens_per_second": None,
            "system": self._system(),
            "models": {},
            "settings": manager.idle_settings(),
        }
        if manager.state != RUNNING:
            self.stop()
            return result
        self._check_server_run()
        if not self.running:
            self.samples.clear()
            self._previous = {}
            await self.tick()
            self._task = asyncio.create_task(self._loop())
        result.update(
            {
                "available": True,
                "now": self.samples[-1] if self.samples else None,
                "samples": list(self.samples),
                "peak_tokens_per_second": self.peak,
                "system": self._system(),
                "models": self.models,
                "settings": manager.idle_settings(),
            }
        )
        return result

    def stop(self) -> None:
        task, self._task = self._task, None
        if task is not None and task is not asyncio.current_task():
            task.cancel()

    async def _loop(self) -> None:
        try:
            while True:
                await asyncio.sleep(self.interval)
                if time.monotonic() - self._last_request > self.idle_timeout:
                    return
                if self.manager.state != RUNNING:
                    return
                self._check_server_run()
                await self.tick()
        finally:
            if self._task is asyncio.current_task():
                self._task = None

    async def _command(self, argv: list[str]) -> str | None:
        name = argv[0]
        if name in self._missing_commands:
            return None
        try:
            return await self.run_command(argv)
        except CommandMissing:
            self._missing_commands.add(name)
            return None
        except Exception:
            return None

    async def _get(self, path: str, params: dict, text: bool = False):
        return await self.manager._request(
            "GET", path, params=params, timeout=5.0, text=text
        )

    async def tick(self) -> dict:
        """Take one reading, append it to ``samples`` and return it."""
        try:
            return await self._tick()
        except Exception:
            sample = {
                "t": time.time(),
                "tokens_per_second": None,
                "gpu_percent": None,
                "memory_bytes": None,
                "running": None,
                "waiting": None,
            }
            self.samples.append(sample)
            return sample

    async def _tick(self) -> dict:
        manager = self.manager
        t = time.time()
        monotonic = self.clock()
        router = manager.router is not False
        try:
            records = await manager.list_models()
        except LlamaServerError:
            records = None

        tracked = {}
        loaded = []
        for record in records or []:
            status = (record.get("status") or {}).get("value") if "status" in record else "loaded"
            if status in ("loaded", "loading", "sleeping"):
                tracked[record["id"]] = status
            if status == "loaded":
                loaded.append(record["id"])

        metrics_by_model: dict[str, dict | None] = {}
        slots_by_model: dict[str, dict | None] = {}
        for model_id in loaded:
            metrics = None
            if not self._metrics_unsupported:
                params = {"autoload": "false"}
                if router:
                    params["model"] = model_id
                try:
                    metrics = parse_metrics(await self._get("/metrics", params, text=True))
                except LlamaServerError as ex:
                    if ex.status_code in (404, 501):
                        self._metrics_unsupported = True
                    metrics = None
            metrics_by_model[model_id] = metrics
            if metrics and metrics.get("requests_processing", 0) > 0:
                params = {"autoload": "false"}
                if router:
                    params["model"] = model_id
                try:
                    slots = await self._get("/slots", params)
                except LlamaServerError:
                    slots = None
                slots_by_model[model_id] = _busiest_slot(slots)

        # Live rate: change in n_decode_total (which advances during a
        # generation, unlike tokens_predicted_total) over elapsed time
        rate = None
        rates_known = True
        any_metrics = False
        total = 0.0
        for model_id, metrics in metrics_by_model.items():
            if metrics is None or "n_decode_total" not in metrics:
                continue
            any_metrics = True
            current = metrics["n_decode_total"]
            previous = self._previous.get(model_id)
            self._previous[model_id] = (monotonic, current)
            if previous is None:
                if metrics.get("requests_processing", 0) > 0:
                    rates_known = False
                continue
            elapsed = monotonic - previous[0]
            if elapsed > 0 and current >= previous[1]:
                total += (current - previous[1]) / elapsed
        for model_id in list(self._previous):
            if model_id not in metrics_by_model:
                del self._previous[model_id]
        if records is not None:
            if not loaded:
                rate = 0.0
            elif any_metrics and rates_known:
                rate = round(total, 1)
        if rate is not None and (self.peak is None or rate > self.peak):
            self.peak = rate

        running = waiting = None
        if records is not None:
            if not loaded:
                running = waiting = 0
            elif any_metrics:
                running = int(sum((m or {}).get("requests_processing", 0) for m in metrics_by_model.values()))
                waiting = int(sum((m or {}).get("requests_deferred", 0) for m in metrics_by_model.values()))

        memory_by_model = None
        if manager.mode != EXTERNAL and manager.pid is not None:
            ps = await self._command(["ps", "-A", "-o", "pid=,ppid=,rss=,command="])
            if ps is not None:
                memory_by_model = model_memory(parse_ps(ps), manager.pid)

        gpu = None
        if self._gpu_applicable():
            output = await self._command(["ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"])
            if output is not None:
                gpu = parse_ioreg(output)

        models = {}
        for model_id, status in tracked.items():
            metrics = metrics_by_model.get(model_id)
            slot = slots_by_model.get(model_id)
            if slot and slot.get("n_ctx"):
                self._context_size[model_id] = int(slot["n_ctx"])
            busy = bool(metrics and metrics.get("requests_processing", 0) > 0)
            activity = manager.model_activity(model_id)
            idle_seconds = None
            prompts = 0
            if activity is not None:
                prompts = activity.prompts
                if activity.active:
                    idle_seconds = 0
                elif activity.last_activity is not None:
                    idle_seconds = int(time.monotonic() - activity.last_activity)
            average = metrics.get("predicted_tokens_seconds") if metrics else None
            if not average and metrics:
                # Some builds report the gauge as 0: work it out from the totals
                seconds = metrics.get("tokens_predicted_seconds_total")
                total = metrics.get("tokens_predicted_total")
                if seconds and total:
                    average = total / seconds
            models[model_id] = {
                "status": status,
                "busy": busy,
                "memory_bytes": (memory_by_model or {}).get(model_id)
                if memory_by_model is not None
                else None,
                "context_size": self._context_size.get(model_id),
                "context_used": _context_used(slot) if busy and slot else None,
                "context_peak": _int(metrics.get("n_tokens_max")) if metrics else None,
                "idle_seconds": idle_seconds,
                "prompts": prompts,
                "tokens_generated": _int(metrics.get("tokens_predicted_total")) if metrics else None,
                "average_tokens_per_second": round(average, 1) if average else None,
            }
        self.models = models

        sample = {
            "t": round(t, 3),
            "tokens_per_second": rate,
            "gpu_percent": gpu,
            "memory_bytes": sum(memory_by_model.values()) if memory_by_model is not None else None,
            "running": running,
            "waiting": waiting,
        }
        self.samples.append(sample)
        return sample


def _int(value):
    return int(value) if value is not None else None


def _busiest_slot(slots) -> dict | None:
    if not isinstance(slots, list):
        return None
    busy = [s for s in slots if isinstance(s, dict) and s.get("is_processing")]
    if not busy:
        return None
    return max(busy, key=_context_used)


def _context_used(slot: dict) -> int:
    decoded = 0
    for token in slot.get("next_token") or []:
        decoded = max(decoded, token.get("n_decoded") or 0)
    return int((slot.get("n_prompt_tokens") or 0) + decoded)


def get_monitor(manager: LlamaServerManager, **kwargs) -> Monitor:
    """The ``Monitor`` for ``manager``, created on first use with ``kwargs``."""
    monitor = getattr(manager, "_monitor", None)
    if monitor is None:
        monitor = Monitor(manager, **kwargs)
        manager._monitor = monitor
    return monitor
