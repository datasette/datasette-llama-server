import os

import pytest

from conftest import fake_model, wait_for_state

ROOT = {"id": "root"}
POST_ROUTES = ["install", "enable", "disable", "load", "unload", "delete", "start", "restart"]
MODEL = "org/Model-GGUF:Q4_K_M"


async def make_datasette(datasette_factory, plugin_config, start=False, **kwargs):
    datasette = await datasette_factory(plugin_config, start=start, **kwargs)
    datasette.root_enabled = True
    return datasette


async def running_datasette(datasette_factory, fake_llama_server, **config):
    datasette = await make_datasette(
        datasette_factory, fake_llama_server.config(**config), start=True
    )
    manager = datasette._llama_server
    if manager.state != "running":
        await manager.start()
    assert manager.state == "running", manager.error
    return datasette


async def status(datasette, actor=ROOT):
    response = await datasette.client.get("/-/llama-server/api/status", actor=actor)
    assert response.status_code == 200, response.text
    return response.json()


async def post(datasette, route, body=None, actor=ROOT, **kwargs):
    return await datasette.client.post(
        f"/-/llama-server/api/{route}",
        json={} if body is None else body,
        actor=actor,
        **kwargs,
    )


def model_by_id(data, model_id):
    return next((m for m in data["models"] if m["id"] == model_id), None)


# Permissions


@pytest.mark.asyncio
@pytest.mark.parametrize("actor", [None, {"id": "alice"}])
async def test_page_and_api_forbidden_without_permission(
    datasette_factory, fake_llama_server, actor
):
    datasette = await make_datasette(datasette_factory, fake_llama_server.config())
    page = await datasette.client.get("/-/llama-server", actor=actor)
    assert page.status_code == 403
    response = await datasette.client.get("/-/llama-server/api/status", actor=actor)
    assert response.status_code == 403
    assert response.json()["ok"] is False
    for route in POST_ROUTES:
        response = await post(datasette, route, {"model": MODEL}, actor=actor)
        assert response.status_code == 403, route
    # None of those requests started the server
    assert datasette._llama_server.state == "stopped"
    assert fake_llama_server.launches == []


@pytest.mark.asyncio
async def test_root_can_view_page(datasette_factory, fake_llama_server):
    datasette = await make_datasette(datasette_factory, fake_llama_server.config())
    response = await datasette.client.get("/-/llama-server", actor=ROOT)
    assert response.status_code == 200
    assert 'id="llama-server"' in response.text
    assert 'data-api-base="/-/llama-server/api/"' in response.text
    assert "/-/static-plugins/datasette-llama-server/llama-server.js" in response.text
    assert "/-/static-plugins/datasette-llama-server/llama-server.css" in response.text


@pytest.mark.asyncio
async def test_permission_can_be_granted_in_config(datasette_factory, fake_llama_server):
    datasette = await make_datasette(
        datasette_factory,
        fake_llama_server.config(),
        config={"permissions": {"manage-llama-server": {"id": "alice"}}},
    )
    alice = {"id": "alice"}
    assert (await datasette.client.get("/-/llama-server", actor=alice)).status_code == 200
    assert (await status(datasette, actor=alice))["state"] == "stopped"
    bob = {"id": "bob"}
    assert (await datasette.client.get("/-/llama-server", actor=bob)).status_code == 403


@pytest.mark.asyncio
async def test_menu_link_only_for_permitted_actors(datasette_factory, fake_llama_server):
    datasette = await make_datasette(datasette_factory, fake_llama_server.config())
    root_page = await datasette.client.get("/", actor=ROOT)
    assert 'href="/-/llama-server"' in root_page.text
    for actor in (None, {"id": "alice"}):
        page = await datasette.client.get("/", actor=actor)
        assert page.status_code == 200
        assert 'href="/-/llama-server"' not in page.text


@pytest.mark.asyncio
async def test_static_assets_served(datasette_factory, fake_llama_server):
    datasette = await make_datasette(datasette_factory, fake_llama_server.config())
    for name in ("llama-server.js", "llama-server.css"):
        response = await datasette.client.get(
            f"/-/static-plugins/datasette-llama-server/{name}"
        )
        assert response.status_code == 200


# Status and lifecycle


@pytest.mark.asyncio
async def test_status_when_stopped_does_not_start(datasette_factory, fake_llama_server):
    datasette = await make_datasette(datasette_factory, fake_llama_server.config())
    data = await status(datasette)
    assert data["ok"] is True
    assert data["state"] == "stopped"
    assert data["error"] is None
    assert data["mode"] == "managed"
    assert data["models"] == []
    assert data["models_loaded"] is False
    assert data["binary_path"] == str(fake_llama_server.path)
    assert data["binary_source"] == "config"
    assert data["disk"]["free"] > 0
    assert data["agent"] == {"installed": True, "url": "/-/agent"}
    assert fake_llama_server.launches == []


@pytest.mark.asyncio
async def test_status_links_to_manage_llms_when_allowed(
    datasette_factory, fake_llama_server, monkeypatch
):
    import datasette_llm

    from datasette_llama_server import MANAGE_ACTION

    datasette = await make_datasette(datasette_factory, fake_llama_server.config())
    # A datasette-llm with no Manage LLMs page
    monkeypatch.delattr(datasette_llm, "MANAGE_ACTION", raising=False)
    assert (await status(datasette))["llm"] == {"url": None}
    # One that has it, guarded by an action this actor is allowed
    monkeypatch.setattr(datasette_llm, "MANAGE_ACTION", MANAGE_ACTION, raising=False)
    assert (await status(datasette))["llm"] == {"url": "/-/llm"}


@pytest.mark.asyncio
async def test_start_then_status_lists_models(datasette_factory, fake_llama_server):
    fake_llama_server.set_models(
        fake_model("unsloth/Qwen3.5-4B-GGUF:Q4_K_XL"),
        fake_model("unsloth/Qwen3.6-27B-GGUF:Q4_K_M", vision=True, context_length=262144),
    )
    datasette = await make_datasette(datasette_factory, fake_llama_server.config())
    response = await post(datasette, "start")
    assert response.status_code == 200, response.text
    assert response.json()["state"] == "running"
    assert len(fake_llama_server.launches) == 1
    data = await status(datasette)
    assert data["state"] == "running"
    assert data["build_info"] == "fake-b1"
    assert data["models_loaded"] is True
    assert [m["id"] for m in data["models"]] == [
        "unsloth/Qwen3.5-4B-GGUF:Q4_K_XL",
        "unsloth/Qwen3.6-27B-GGUF:Q4_K_M",
    ]
    vision = model_by_id(data, "unsloth/Qwen3.6-27B-GGUF:Q4_K_M")
    assert vision["vision"] is True
    assert vision["context_length"] == 262144
    assert vision["status"] == "unloaded"
    # Starting again is a no-op
    response = await post(datasette, "start")
    assert response.json()["state"] == "running"
    assert len(fake_llama_server.launches) == 1


@pytest.mark.asyncio
async def test_restart(datasette_factory, fake_llama_server):
    datasette = await running_datasette(datasette_factory, fake_llama_server)
    first_pid = datasette._llama_server.pid
    response = await post(datasette, "restart")
    assert response.status_code == 200, response.text
    assert response.json()["state"] == "running"
    assert datasette._llama_server.pid != first_pid
    assert len(fake_llama_server.launches) == 2


@pytest.mark.asyncio
async def test_not_found_state(datasette_factory, tmp_path):
    datasette = await make_datasette(
        datasette_factory, {"path": str(tmp_path / "missing" / "llama-server")}
    )
    data = await status(datasette)
    assert data["state"] == "not_found"
    assert "not an executable file" in data["error"]
    assert data["models"] == []
    for route in ("start", "restart"):
        response = await post(datasette, route)
        assert response.status_code == 409
        assert "not an executable file" in response.json()["error"]


@pytest.mark.asyncio
async def test_failed_state(datasette_factory, fake_llama_server):
    fake_llama_server.update(exit_immediately=3)
    datasette = await make_datasette(datasette_factory, fake_llama_server.config())
    response = await post(datasette, "start")
    assert response.status_code == 200
    assert response.json()["state"] == "failed"
    data = await status(datasette)
    assert data["state"] == "failed"
    assert "code 3" in data["error"]
    assert any("told to exit" in line for line in data["log"])
    assert data["models"] == []
    # Fix the problem and start again from the page
    fake_llama_server.update(exit_immediately=None)
    response = await post(datasette, "start")
    assert response.json()["state"] == "running"


@pytest.mark.asyncio
async def test_actions_when_not_running_return_503(datasette_factory, fake_llama_server):
    datasette = await make_datasette(datasette_factory, fake_llama_server.config())
    for route in ("install", "load", "unload", "delete"):
        response = await post(datasette, route, {"model": MODEL})
        assert response.status_code == 503, route
        assert "not running" in response.json()["error"]


# Models


@pytest.mark.asyncio
async def test_install_then_progress_across_polls(datasette_factory, fake_llama_server):
    fake_llama_server.update(download_steps=3)
    datasette = await running_datasette(datasette_factory, fake_llama_server)
    response = await post(datasette, "install", {"model": MODEL})
    assert response.status_code == 200, response.text
    assert response.json() == {"ok": True, "model": MODEL, "result": {"success": True}}
    seen = []
    for _ in range(6):
        model = model_by_id(await status(datasette), MODEL)
        seen.append((model["status"], model["progress"], model["usable"]))
        if model["status"] != "downloading":
            break
    assert seen[0] == ("downloading", {"done": 333, "total": 1000}, False)
    assert seen[1] == ("downloading", {"done": 666, "total": 1000}, False)
    assert seen[-1] == ("unloaded", None, True)


@pytest.mark.asyncio
async def test_pause_and_resume_download(datasette_factory, fake_llama_server):
    fake_llama_server.update(download_steps=50)
    datasette = await running_datasette(datasette_factory, fake_llama_server)
    await post(datasette, "install", {"model": MODEL})
    assert (await post(datasette, "unload", {"model": MODEL})).status_code == 200
    assert model_by_id(await status(datasette), MODEL)["status"] == "incomplete"
    assert (await post(datasette, "install", {"model": MODEL})).status_code == 200
    assert model_by_id(await status(datasette), MODEL)["status"] == "downloading"


@pytest.mark.asyncio
async def test_install_error_from_router(datasette_factory, fake_llama_server):
    datasette = await running_datasette(datasette_factory, fake_llama_server)
    response = await post(datasette, "install", {"model": "x/y"})
    assert response.status_code == 400
    assert response.json() == {
        "ok": False,
        "error": "model 'x/y' resolves no file to download",
    }


@pytest.mark.asyncio
async def test_load_unload_delete(datasette_factory, fake_llama_server):
    fake_llama_server.set_models(MODEL)
    datasette = await running_datasette(datasette_factory, fake_llama_server)
    assert (await post(datasette, "load", {"model": MODEL})).status_code == 200
    assert model_by_id(await status(datasette), MODEL)["status"] == "loaded"
    assert (await post(datasette, "unload", {"model": MODEL})).status_code == 200
    assert model_by_id(await status(datasette), MODEL)["status"] == "unloaded"
    assert (await post(datasette, "delete", {"model": MODEL})).status_code == 200
    assert model_by_id(await status(datasette), MODEL) is None
    response = await post(datasette, "delete", {"model": MODEL})
    assert response.status_code == 404
    assert "not found" in response.json()["error"]


@pytest.mark.asyncio
async def test_load_failure_maps_to_502(datasette_factory, fake_llama_server):
    fake_llama_server.set_models(MODEL)
    fake_llama_server.update(fail_load=[MODEL])
    datasette = await running_datasette(datasette_factory, fake_llama_server)
    response = await post(datasette, "load", {"model": MODEL})
    assert response.status_code == 502
    assert response.json()["error"] == f"failed to load model '{MODEL}'"
    model = model_by_id(await status(datasette), MODEL)
    assert model["failed"] is True
    assert model["exit_code"] == 1


@pytest.mark.asyncio
async def test_enable_disable_round_trip(datasette_factory, fake_llama_server):
    fake_llama_server.set_models(MODEL)
    datasette = await running_datasette(datasette_factory, fake_llama_server)
    response = await post(datasette, "enable", {"model": MODEL})
    assert response.status_code == 200
    assert response.json()["enabled_models"] == [MODEL]
    data = await status(datasette)
    assert data["enabled_models"] == [MODEL]
    assert model_by_id(data, MODEL)["enabled"] is True
    rows = await datasette.get_internal_database().execute(
        "select model_id from llama_server_enabled_models"
    )
    assert [r["model_id"] for r in rows] == [MODEL]
    response = await post(datasette, "disable", {"model": MODEL})
    assert response.json()["enabled_models"] == []
    assert model_by_id(await status(datasette), MODEL)["enabled"] is False


@pytest.mark.asyncio
async def test_enable_while_stopped(datasette_factory, fake_llama_server):
    datasette = await make_datasette(datasette_factory, fake_llama_server.config())
    response = await post(datasette, "enable", {"model": MODEL})
    assert response.status_code == 200
    data = await status(datasette)
    assert data["state"] == "stopped"
    assert data["enabled_models"] == [MODEL]
    assert fake_llama_server.launches == []


@pytest.mark.asyncio
async def test_enabled_model_missing_from_router(datasette_factory, fake_llama_server):
    fake_llama_server.set_models("org/Other-GGUF:Q8_0")
    datasette = await running_datasette(datasette_factory, fake_llama_server)
    await post(datasette, "enable", {"model": MODEL})
    data = await status(datasette)
    # The page shows enabled ids absent from a loaded model list as missing
    assert data["models_loaded"] is True
    assert data["enabled_models"] == [MODEL]
    assert model_by_id(data, MODEL) is None
    assert (await post(datasette, "disable", {"model": MODEL})).json()["enabled_models"] == []


@pytest.mark.asyncio
async def test_size_on_disk_from_cache(datasette_factory, fake_llama_server, tmp_path, monkeypatch):
    cache = tmp_path / "hf-cache"
    snapshot = cache / "models--org--Model-GGUF" / "snapshots" / "rev"
    blobs = cache / "models--org--Model-GGUF" / "blobs"
    snapshot.mkdir(parents=True)
    blobs.mkdir()
    for name, size in {"Model-Q4_K_M.gguf": 1234, "mmproj-F16.gguf": 99}.items():
        (blobs / name).write_bytes(b"x" * size)
        (snapshot / name).symlink_to(os.path.relpath(blobs / name, snapshot))
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    fake_llama_server.set_models(MODEL, "org/Unknown-GGUF:Q4_K_M")
    datasette = await running_datasette(datasette_factory, fake_llama_server)
    data = await status(datasette)
    assert data["disk"]["cache_dir"] == str(cache)
    assert data["disk"]["cache_exists"] is True
    known = model_by_id(data, MODEL)
    assert known["size"] == 1234
    assert known["size_source"] == "cache"
    assert model_by_id(data, "org/Unknown-GGUF:Q4_K_M")["size"] is None


# Request validation and CSRF


@pytest.mark.asyncio
async def test_request_validation(datasette_factory, fake_llama_server):
    datasette = await make_datasette(datasette_factory, fake_llama_server.config())
    response = await post(datasette, "enable", {})
    assert response.status_code == 400
    assert response.json()["error"] == 'Missing "model"'
    response = await post(datasette, "enable", {"model": "a b"})
    assert response.status_code == 400
    response = await datasette.client.post(
        "/-/llama-server/api/enable",
        content=b"model=org/x",
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        actor=ROOT,
    )
    assert response.status_code == 415
    response = await datasette.client.post(
        "/-/llama-server/api/enable",
        content=b"{not json",
        headers={"Content-Type": "application/json"},
        actor=ROOT,
    )
    assert response.status_code == 400
    response = await datasette.client.get("/-/llama-server/api/enable", actor=ROOT)
    assert response.status_code == 405
    response = await datasette.client.post(
        "/-/llama-server/api/status", json={}, actor=ROOT
    )
    assert response.status_code == 405


@pytest.mark.asyncio
async def test_cross_site_post_rejected(datasette_factory, fake_llama_server):
    datasette = await make_datasette(datasette_factory, fake_llama_server.config())
    cookies = {"ds_actor": datasette.client.actor_cookie(ROOT)}
    response = await datasette.client.post(
        "/-/llama-server/api/enable",
        json={"model": MODEL},
        cookies=cookies,
        headers={"Sec-Fetch-Site": "cross-site", "Origin": "https://evil.example"},
    )
    assert response.status_code == 403
    assert datasette._llama_server.enabled_models == frozenset()
    response = await datasette.client.post(
        "/-/llama-server/api/enable",
        json={"model": MODEL},
        cookies=cookies,
        headers={"Sec-Fetch-Site": "same-origin"},
    )
    assert response.status_code == 200
    assert datasette._llama_server.enabled_models == frozenset([MODEL])


@pytest.mark.asyncio
async def test_router_errors_without_response_map_to_503(
    datasette_factory, fake_llama_server
):
    datasette = await running_datasette(datasette_factory, fake_llama_server)
    manager = datasette._llama_server
    # Kill the process behind the manager's back: the next call cannot connect
    os.killpg(manager.pid, 9)
    await wait_for_state(manager, {"failed"})
    response = await post(datasette, "install", {"model": MODEL})
    assert response.status_code == 503


@pytest.mark.asyncio
async def test_download_without_router_progress_reports_blobs(
    datasette_factory, fake_llama_server, tmp_path, monkeypatch
):
    # llama-server b12774 lists a download with no byte counts
    cache = tmp_path / "hf-cache"
    blobs = cache / "models--org--Model-GGUF" / "blobs"
    blobs.mkdir(parents=True)
    (blobs / "abc").write_bytes(b"x" * 50)
    (blobs / "def.downloadInProgress").write_bytes(b"x" * 20)
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    fake_llama_server.set_models(fake_model(MODEL, status="incomplete"), "org/Other-GGUF:Q4_K_M")
    datasette = await running_datasette(datasette_factory, fake_llama_server)
    data = await status(datasette)
    assert model_by_id(data, MODEL)["download"] == {
        "blobs": [
            {"oid": "abc", "size": 50, "partial": False},
            {"oid": "def", "size": 20, "partial": True},
        ],
        "partial_bytes": 20,
    }
    assert "download" not in model_by_id(data, "org/Other-GGUF:Q4_K_M")


@pytest.mark.asyncio
async def test_status_explains_a_failed_load(datasette_factory, fake_llama_server):
    fake_llama_server.set_models(MODEL)
    fake_llama_server.update(fail_load=[MODEL], build_info="b12774-171527522")
    datasette = await running_datasette(datasette_factory, fake_llama_server)
    assert model_by_id(await status(datasette), MODEL)["load_error"] is None
    await post(datasette, "load", {"model": MODEL})
    await datasette._llama_server.wait_for_load_failure(MODEL)
    load_error = model_by_id(await status(datasette), MODEL)["load_error"]
    assert load_error["reason"] == (
        "error loading model vocabulary: unknown pre-tokenizer type: 'qwen4'"
    )
    assert "b12774-171527522" in load_error["hint"]
    assert len(load_error["lines"]) == 2


@pytest.mark.asyncio
async def test_external_status_follows_the_server(datasette_factory, external_llama_server):
    server = external_llama_server(models=[fake_model(MODEL)])
    datasette = await make_datasette(
        datasette_factory, {"base_url": server.base_url}, start=True
    )
    manager = datasette._llama_server
    data = await status(datasette)
    assert data["state"] == "running"
    assert [m["id"] for m in data["models"]] == [MODEL]

    # Nothing is probing in the background (autostart is off), so the
    # status request itself has to notice the server has gone
    server.stop()
    data = await status(datasette)
    assert data["state"] == "failed"
    assert data["error"].startswith(f"Could not reach llama-server at {server.base_url}")
    assert data["models"] == []
    assert data["models_loaded"] is False

    # While it is down, status requests retry no more often than the interval
    server.start()
    data = await status(datasette)
    assert data["state"] == "failed"
    manager.external_retry_interval = 0
    data = await status(datasette)
    assert data["state"] == "running"
    assert data["error"] is None
    assert [m["id"] for m in data["models"]] == [MODEL]


@pytest.mark.asyncio
async def test_external_status_does_not_reconnect_after_stop(
    datasette_factory, external_llama_server
):
    server = external_llama_server(models=[fake_model(MODEL)])
    datasette = await make_datasette(
        datasette_factory, {"base_url": server.base_url}, start=True
    )
    manager = datasette._llama_server
    manager.external_retry_interval = 0
    await manager.stop()
    before = len(server.fake.requests)
    assert (await status(datasette))["state"] != "running"
    assert len(server.fake.requests) == before


@pytest.mark.asyncio
async def test_datasette_agent_only_named_when_installed(
    datasette_factory, fake_llama_server, monkeypatch
):
    from datasette_llama_server import views

    datasette = await make_datasette(datasette_factory, fake_llama_server.config())
    page = await datasette.client.get("/-/llama-server", actor=ROOT)
    assert "Datasette Agent" in page.text

    monkeypatch.setattr(views, "AGENT_MODULE", "not_installed_plugin")
    page = await datasette.client.get("/-/llama-server", actor=ROOT)
    assert page.status_code == 200
    # The nav menu still links to the plugin, which really is installed here
    content = page.text.split('id="llama-server"')[1]
    assert "Datasette Agent" not in content
    assert "Datasette plugins that use LLM" in content
    assert (await status(datasette))["agent"] == {"installed": False, "url": None}
