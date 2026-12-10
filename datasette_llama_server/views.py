"""The /-/llama-server management page and its JSON API.

Every route requires the ``manage-llama-server`` action. Model ids
contain ``/`` and ``:`` so they travel in JSON request bodies, never in
URL paths. POST endpoints require a JSON body (``Content-Type:
application/json``); Datasette's header-based cross-origin protection
(``Sec-Fetch-Site`` / ``Origin``) covers them like any other POST.
"""

from __future__ import annotations

import asyncio
import json

from datasette import Response
from datasette.plugins import pm

from . import MANAGE_ACTION
from .disk import disk_info, download_blobs, hf_hub_cache_dir, model_size_on_disk
from .manager import LlamaServerError
from .monitor import get_monitor

AGENT_MODULE = "datasette_agent"


def _manager(datasette):
    return getattr(datasette, "_llama_server", None)


async def _allowed(datasette, request) -> bool:
    return await datasette.allowed(action=MANAGE_ACTION, actor=request.actor)


def _error(message: str, status: int) -> Response:
    return Response.json({"ok": False, "error": message}, status=status)


def _forbidden() -> Response:
    return _error("Permission denied: requires manage-llama-server", 403)


def _error_status(ex: LlamaServerError) -> int:
    """HTTP status for a failed router call.

    No response (not running, unreachable): 503. The router rejected the
    request (bad model name, unknown model): its own 4xx. Anything else,
    including the router refusing our API key or failing internally: 502.
    """
    code = ex.status_code
    if code is None:
        return 503
    if 400 <= code < 500 and code not in (401, 403, 407):
        return code
    return 502


def _agent_info(datasette) -> dict:
    installed = any(
        getattr(plugin, "__name__", None) == AGENT_MODULE for plugin in pm.get_plugins()
    )
    return {
        "installed": installed,
        "url": datasette.urls.path("/-/agent") if installed else None,
    }


async def _llm_info(datasette, actor) -> dict:
    """Link to datasette-llm's Manage LLMs page, for actors who can open it.
    datasette-llm is optional, and older releases have no such page."""
    try:
        import datasette_llm
    except ImportError:
        return {"url": None}
    action = getattr(datasette_llm, "MANAGE_ACTION", None)
    url = None
    if action is not None and await datasette.allowed(action=action, actor=actor):
        url = datasette.urls.path("/-/llm")
    return {"url": url}


def _with_size(model: dict, cache_dir) -> dict:
    model = dict(model)
    if model.get("size") is None:
        model["size"] = model_size_on_disk(model["id"], cache_dir)
        model["size_source"] = "cache" if model["size"] is not None else None
    else:
        model["size_source"] = "server"
    if model.get("status") in ("downloading", "incomplete") and not model.get("progress"):
        # Some llama-server builds report a download with no byte counts,
        # so give the page what is on disk to work the progress out from
        blobs = download_blobs(model["id"], cache_dir)
        if blobs is not None:
            model["download"] = {
                "blobs": blobs,
                "partial_bytes": sum(b["size"] for b in blobs if b["partial"]),
            }
    return model


async def build_status(datasette, actor=None) -> dict:
    """Everything the page needs in one JSON document. Never starts the
    server; for an external server it checks whether it is still there."""
    manager = _manager(datasette)
    cache_dir = hf_hub_cache_dir()
    result = {
        "ok": True,
        "state": "not_started",
        "error": None,
        "mode": "managed",
        "router": None,
        "enabled_models": [],
        "log": [],
        "models": [],
        "models_loaded": False,
        "models_error": None,
    }
    if manager is not None:
        await manager.follow_external()
        status = manager.status()
        result.update(status)
        result.setdefault("mode", "managed")
        result.setdefault("router", None)
        if status.get("state") == "running":
            try:
                models = await manager.describe_models()
                result["models_loaded"] = True
            except LlamaServerError as ex:
                result["models_error"] = ex.message
                # An external server that has gone away becomes "failed"
                await manager.follow_external(failed=True)
                result.update(manager.status())
                models = [manager.describe(record) for record in manager.models_snapshot]
            result["models"] = [_with_size(m, cache_dir) for m in models]
            # describe_models() may have learned whether this is a router
            result["router"] = manager.status().get("router", result["router"])
    result["disk"] = disk_info(cache_dir)
    result["agent"] = _agent_info(datasette)
    result["llm"] = await _llm_info(datasette, actor)
    return result


async def llama_server_page(request, datasette):
    await datasette.ensure_permission(action=MANAGE_ACTION, actor=request.actor)
    return Response.html(
        await datasette.render_template(
            "llama_server.html",
            {
                "api_base": datasette.urls.path("/-/llama-server/api/"),
                "agent_installed": _agent_info(datasette)["installed"],
            },
            request=request,
        )
    )


async def api_status(request, datasette):
    if not await _allowed(datasette, request):
        return _forbidden()
    if request.method != "GET":
        return _error("Method not allowed", 405)
    manager = _manager(datasette)
    if manager is not None:
        # The page is open: postpone the idle stop
        manager.note_page_open()
    return Response.json(await build_status(datasette, request.actor))


async def _read_json(request) -> tuple[dict | None, Response | None]:
    if request.method != "POST":
        return None, _error("Method not allowed", 405)
    content_type = (request.headers.get("content-type") or "").split(";")[0].strip()
    if content_type != "application/json":
        return None, _error("Content-Type must be application/json", 415)
    body = await request.post_body()
    if not body.strip():
        return {}, None
    try:
        data = json.loads(body)
    except ValueError:
        return None, _error("Request body is not valid JSON", 400)
    if not isinstance(data, dict):
        return None, _error("Request body must be a JSON object", 400)
    return data, None


def _model_from(data: dict) -> tuple[str | None, Response | None]:
    model = data.get("model")
    if not isinstance(model, str) or not model.strip():
        return None, _error('Missing "model"', 400)
    model = model.strip()
    if any(c.isspace() for c in model) or len(model) > 500:
        return None, _error("Invalid model id", 400)
    return model, None


async def _prepare(request, datasette, needs_model=True):
    """Permission, method, body and manager checks shared by every POST route.

    Returns ``(manager, model, error_response)``.
    """
    if not await _allowed(datasette, request):
        return None, None, _forbidden()
    data, error = await _read_json(request)
    if error:
        return None, None, error
    model = None
    if needs_model:
        model, error = _model_from(data)
        if error:
            return None, None, error
    manager = _manager(datasette)
    if manager is None:
        return None, None, _error("llama-server manager has not started yet", 503)
    return manager, model, None


def _router_call(method_name):
    async def view(request, datasette):
        manager, model, error = await _prepare(request, datasette)
        if error:
            return error
        try:
            result = await getattr(manager, method_name)(model)
        except LlamaServerError as ex:
            return _error(ex.message, _error_status(ex))
        return Response.json({"ok": True, "model": model, "result": result})

    view.__name__ = f"api_{method_name}"
    return view


api_install = _router_call("install_model")
api_load = _router_call("load_model")
api_unload = _router_call("unload_model")
api_delete = _router_call("delete_model")


async def api_enable(request, datasette):
    manager, model, error = await _prepare(request, datasette)
    if error:
        return error
    await manager.enable_model(model)
    return Response.json(
        {"ok": True, "model": model, "enabled_models": sorted(manager.enabled_models)}
    )


async def api_disable(request, datasette):
    manager, model, error = await _prepare(request, datasette)
    if error:
        return error
    await manager.disable_model(model)
    return Response.json(
        {"ok": True, "model": model, "enabled_models": sorted(manager.enabled_models)}
    )


async def _lifecycle(datasette, manager, method_name):
    # Shielded so a browser navigating away mid-start cannot cancel the
    # start and kill the half-launched process
    tasks = datasette.__dict__.setdefault("_llama_server_ui_tasks", set())
    task = asyncio.ensure_future(getattr(manager, method_name)())
    tasks.add(task)
    task.add_done_callback(tasks.discard)
    status = await asyncio.shield(task)
    return Response.json({"ok": True, **status})


async def api_start(request, datasette):
    manager, _, error = await _prepare(request, datasette, needs_model=False)
    if error:
        return error
    if manager.state == "not_found":
        return _error(manager.error or "llama-server was not found", 409)
    return await _lifecycle(datasette, manager, "start")


async def api_restart(request, datasette):
    manager, _, error = await _prepare(request, datasette, needs_model=False)
    if error:
        return error
    if manager.state == "not_found":
        return _error(manager.error or "llama-server was not found", 409)
    return await _lifecycle(datasette, manager, "restart")


async def api_monitor(request, datasette):
    """Live readings for the dashboard. Starts sampling, never the server."""
    if not await _allowed(datasette, request):
        return _forbidden()
    if request.method != "GET":
        return _error("Method not allowed", 405)
    manager = _manager(datasette)
    if manager is None:
        return _error("llama-server manager has not started yet", 503)
    return Response.json(await get_monitor(manager).snapshot())


async def api_stop_when_idle(request, datasette):
    """Set or clear the one-shot "stop llama-server once idle" flag."""
    if not await _allowed(datasette, request):
        return _forbidden()
    data, error = await _read_json(request)
    if error:
        return error
    enabled = data.get("enabled")
    if not isinstance(enabled, bool):
        return _error('"enabled" must be true or false', 400)
    manager = _manager(datasette)
    if manager is None:
        return _error("llama-server manager has not started yet", 503)
    try:
        settings = manager.set_stop_when_idle(enabled)
    except LlamaServerError as ex:
        return _error(ex.message, 409)
    return Response.json({"ok": True, "settings": settings})


ROUTES = [
    (r"^/-/llama-server$", llama_server_page),
    (r"^/-/llama-server/api/status$", api_status),
    (r"^/-/llama-server/api/start$", api_start),
    (r"^/-/llama-server/api/restart$", api_restart),
    (r"^/-/llama-server/api/install$", api_install),
    (r"^/-/llama-server/api/load$", api_load),
    (r"^/-/llama-server/api/unload$", api_unload),
    (r"^/-/llama-server/api/delete$", api_delete),
    (r"^/-/llama-server/api/enable$", api_enable),
    (r"^/-/llama-server/api/disable$", api_disable),
    (r"^/-/llama-server/api/monitor$", api_monitor),
    (r"^/-/llama-server/api/stop-when-idle$", api_stop_when_idle),
]
