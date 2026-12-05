# Body of the fake llama-server executable written by the
# ``fake_llama_server`` fixture in conftest.py. The fixture prepends a
# shebang line and a ``STATE_PATH = ...`` assignment. Standard library only.
#
# All behaviour is driven by the JSON file at STATE_PATH, which the server
# re-reads on every request and writes back after changing it. Both this
# process and the test process take an exclusive flock on STATE_PATH + ".lock"
# around every read-modify-write.

import fcntl
import json
import os
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

STATE_LOCK = threading.Lock()
API_KEY = os.environ.get("LLAMA_API_KEY")


class Locked:
    def __enter__(self):
        STATE_LOCK.acquire()
        self.fp = open(STATE_PATH + ".lock", "a")
        fcntl.flock(self.fp, fcntl.LOCK_EX)
        with open(STATE_PATH) as f:
            self.state = json.load(f)
        return self.state

    def __exit__(self, *exc):
        tmp = f"{STATE_PATH}.tmp-{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump(self.state, f, indent=2)
        os.replace(tmp, STATE_PATH)
        fcntl.flock(self.fp, fcntl.LOCK_UN)
        self.fp.close()
        STATE_LOCK.release()


def read_state():
    with Locked() as state:
        return json.loads(json.dumps(state))


def router_record(model, argv):
    status = {"value": model.get("status", "unloaded"), "args": argv, "preset": ""}
    if model.get("failed"):
        status["failed"] = True
        status["exit_code"] = model.get("exit_code", 1)
    if model.get("progress"):
        status["progress"] = model["progress"]
    modalities = model.get("input_modalities") or ["text"]
    return {
        "id": model["id"],
        "aliases": [],
        "tags": [],
        "object": "model",
        "owned_by": "llamacpp",
        "created": 1796439127,
        "status": status,
        "architecture": {
            "input_modalities": modalities,
            "output_modalities": ["text"],
        },
        "source": "cache",
        "can_remove": True,
        "context_length": model.get("context_length", 4096),
        "sidecars": ["mmproj"] if "image" in modalities else [],
    }


def single_model_record(model):
    # Shape of GET /models on a plain llama-server started with one model
    modalities = model.get("input_modalities") or ["text"]
    return {
        "id": model["id"],
        "aliases": [model["id"]],
        "tags": [],
        "object": "model",
        "architecture": {
            "input_modalities": modalities,
            "output_modalities": ["text"],
        },
        "created": 1796439867,
        "owned_by": "llamacpp",
        "meta": {
            "n_ctx": model.get("context_length", 32768),
            "n_ctx_train": 1048576,
            "size": model.get("size", 34164760064),
        },
    }


def find(state, model_id):
    for model in state["models"]:
        if model["id"] == model_id:
            return model
    return None


def advance_downloads(state):
    steps = state.get("download_steps", 3)
    for model in state["models"]:
        if model.get("status") != "downloading":
            continue
        model["download_polls"] = model.get("download_polls", 0) + 1
        fraction = min(1.0, model["download_polls"] / steps)
        for item in model["progress"].values():
            item["done"] = int(item["total"] * fraction)
        if fraction >= 1.0:
            model["status"] = "unloaded"
            model.pop("progress", None)
            model.pop("download_polls", None)


def new_download(model_id):
    base = f"https://huggingface.co/{model_id.split(':')[0]}/resolve/main/"
    return {
        base + "model.gguf": {"done": 0, "total": 900},
        base + "extra.gguf": {"done": 0, "total": 100},
    }


METRIC_NAMES = [
    "prompt_tokens_total",
    "prompt_seconds_total",
    "tokens_predicted_total",
    "tokens_predicted_seconds_total",
    "n_decode_total",
    "n_tokens_max",
    "prompt_tokens_seconds",
    "predicted_tokens_seconds",
    "requests_processing",
    "requests_deferred",
]


# What a real model instance logs when the build is too old for the model
FAIL_LOAD_ERRORS = [
    "llama_model_load: error loading model: error loading model vocabulary: "
    "unknown pre-tokenizer type: 'qwen4'",
    "llama_model_load_from_file_impl: failed to load model",
]


def log_failed_load(model_id, errors, port=55381):
    """Log a failed model load the way the real router and its instance do."""
    lines = [
        f"0.35.507.386 I srv          load: spawning server instance with name={model_id} on port {port}",
        f"[{port}] 0.00.000.928 I srv  llama_server: initializing ...",
        *[f"[{port}] 0.00.657.119 E {error}" for error in errors],
        f"0.36.296.154 I srv           run: instance name={model_id} exited with status 1",
    ]
    print("\n".join(lines), flush=True)


class Handler(BaseHTTPRequestHandler):
    def send_json(self, status, data):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def error(self, status, message, type_="invalid_request_error"):
        self.send_json(
            status, {"error": {"code": status, "message": message, "type": type_}}
        )

    def read_body(self):
        length = int(self.headers.get("Content-Length") or 0)
        if not length:
            return {}
        return json.loads(self.rfile.read(length))

    def handle_any(self, method):
        url = urlparse(self.path)
        path = url.path
        authorization = self.headers.get("Authorization")
        with Locked() as state:
            state.setdefault("requests", []).append(
                {
                    "method": method,
                    "path": path,
                    "query": url.query,
                    "authorization": authorization,
                }
            )
            health_status = state.get("health_status", 200)
            single_model = bool(state.get("single_model"))
        if path == "/health":
            if health_status == 200:
                return self.send_json(200, {"status": "ok"})
            return self.error(health_status, "Loading model", "unavailable_error")
        if API_KEY and authorization != f"Bearer {API_KEY}":
            return self.error(401, "Invalid API Key", "authentication_error")
        body = self.read_body() if method == "POST" else {}
        if path in ("/metrics", "/slots") and method == "GET":
            return self.monitoring(path, parse_qs(url.query), single_model)
        if path == "/props" and method == "GET" and single_model:
            state = read_state()
            return self.send_json(
                200,
                {
                    "model_alias": state["models"][0]["id"] if state["models"] else "",
                    "model_path": "/models/fake.gguf",
                    "build_info": state.get("build_info", "fake-b1"),
                },
            )
        if path == "/models" and method == "GET" and single_model:
            state = read_state()
            data = [single_model_record(m) for m in state["models"]]
            return self.send_json(200, {"data": data, "object": "list"})
        if single_model and path.startswith("/models"):
            return self.error(404, "File Not Found", "not_found_error")
        if path == "/props" and method == "GET":
            state = read_state()
            return self.send_json(
                200,
                {
                    "role": "router",
                    "max_instances": 1,
                    "models_autoload": True,
                    "model_alias": "llama-server",
                    "model_path": "none",
                    "build_info": state.get("build_info", "fake-b1"),
                },
            )
        if path == "/models" and method == "GET":
            with Locked() as state:
                advance_downloads(state)
                data = [router_record(m, sys.argv) for m in state["models"]]
            return self.send_json(200, {"data": data, "object": "list"})
        if path == "/models" and method == "POST":
            model_id = body.get("model") or ""
            if ":" not in model_id or "/" not in model_id:
                return self.error(
                    400, f"model '{model_id}' resolves no file to download"
                )
            with Locked() as state:
                model = find(state, model_id)
                if model is None:
                    state["models"].append(
                        {
                            "id": model_id,
                            "status": "downloading",
                            "progress": new_download(model_id),
                        }
                    )
                elif model.get("status") == "incomplete":
                    model["status"] = "downloading"
            return self.send_json(200, {"success": True})
        if path == "/models" and method == "DELETE":
            model_id = (parse_qs(url.query).get("model") or [""])[0]
            with Locked() as state:
                model = find(state, model_id)
                if model is not None:
                    state["models"].remove(model)
            if model is None:
                return self.error(404, f"model '{model_id}' not found", "not_found_error")
            return self.send_json(200, {"success": True})
        if path in ("/models/load", "/models/unload") and method == "POST":
            model_id = body.get("model")
            with Locked() as state:
                model = find(state, model_id)
                failed = False
                if model is not None:
                    if path == "/models/unload":
                        if model.get("status") == "downloading":
                            model["status"] = "incomplete"
                        elif model.get("status") == "loaded":
                            model["status"] = "unloaded"
                    elif model_id in state.get("fail_load", []):
                        model.update(status="unloaded", failed=True, exit_code=1)
                        failed = True
                        errors = state.get("fail_load_errors", FAIL_LOAD_ERRORS)
                    else:
                        model["status"] = "loaded"
                        model.pop("failed", None)
                        model.pop("exit_code", None)
            if model is None:
                return self.error(400, f"model '{model_id}' not found")
            if failed:
                log_failed_load(model_id, errors)
                return self.error(500, f"failed to load model '{model_id}'", "server_error")
            return self.send_json(200, {"success": True})
        if path == "/v1/chat/completions" and method == "POST":
            return self.chat(body, authorization)
        return self.error(404, "File Not Found", "not_found_error")

    def monitoring(self, path, query, single_model):
        model_id = (query.get("model") or [None])[0]
        autoload = (query.get("autoload") or ["true"])[0] != "false"
        if path == "/metrics" and "--metrics" not in sys.argv:
            return self.error(
                501,
                "This server does not support metrics endpoint. Start it with `--metrics`",
                "not_supported_error",
            )
        with Locked() as state:
            if single_model:
                model = state["models"][0] if state["models"] else None
            else:
                if not model_id:
                    return self.error(400, "model name is missing from the request")
                model = find(state, model_id)
                if model is None:
                    return self.error(400, f"model '{model_id}' not found")
                status = model.get("status", "unloaded")
                if status == "sleeping" and path == "/slots":
                    # As in the real router: /slots wakes a sleeping model
                    model["status"] = "loaded"
                    state.setdefault("woken", []).append(model_id)
                elif status not in ("loaded", "sleeping"):
                    if not autoload:
                        return self.error(400, "model is not loaded")
                    model["status"] = "loaded"
                    state.setdefault("autoloaded", []).append(model_id)
            key = model["id"] if model else ""
            if path == "/slots":
                slots = state.get("slots", {}).get(key) or [
                    {"id": 0, "n_ctx": 4096, "speculative": False, "is_processing": False}
                ]
                return self.send_json(200, slots)
            metrics = state.setdefault("metrics", {}).setdefault(key, {})
            values = {name: metrics.get(name, 0) for name in METRIC_NAMES}
            step = metrics.get("decode_step", 0)
            metrics["n_decode_total"] = metrics.get("n_decode_total", 0) + step
        lines = []
        for name, value in values.items():
            lines.append(f"# HELP llamacpp:{name} {name}")
            lines.append(f"# TYPE llamacpp:{name} counter")
            lines.append(f"llamacpp:{name} {value}")
        body = ("\n".join(lines) + "\n").encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; version=0.0.4")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def chat(self, body, authorization):
        model_id = body.get("model")
        with Locked() as state:
            state.setdefault("chat_requests", []).append(
                {"authorization": authorization, "body": body}
            )
            model = find(state, model_id)
            failed = model is not None and model_id in state.get("fail_load", [])
            if failed:
                model.update(status="unloaded", failed=True, exit_code=1)
                errors = state.get("fail_load_errors", FAIL_LOAD_ERRORS)
            elif model is not None and not state.get("single_model"):
                model["status"] = "loaded"
            reply = state.get("chat_reply", "Hello from the fake llama-server")
            delay = state.get("chat_delay", 0)
        if model is None:
            return self.error(400, f"model '{model_id}' not found")
        if failed:
            log_failed_load(model_id, errors)
            return self.error(500, f"model name={model_id} failed to load", "server_error")
        time.sleep(delay)
        usage = {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12}
        base = {"id": "chatcmpl-fake", "created": int(time.time()), "model": model_id}
        if not body.get("stream"):
            return self.send_json(
                200,
                {
                    **base,
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": reply},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": usage,
                },
            )
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        def send(data):
            self.wfile.write(f"data: {json.dumps(data)}\n\n".encode())
            self.wfile.flush()

        chunk = {**base, "object": "chat.completion.chunk"}
        send({**chunk, "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]})
        words = reply.split(" ")
        for i, word in enumerate(words):
            piece = word if i == 0 else " " + word
            send({**chunk, "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]})
        send({**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
        if (body.get("stream_options") or {}).get("include_usage"):
            send({**chunk, "choices": [], "usage": usage})
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def do_GET(self):
        self.handle_any("GET")

    def do_POST(self):
        self.handle_any("POST")

    def do_DELETE(self):
        self.handle_any("DELETE")


def main():
    argv = sys.argv[1:]
    port = int(argv[argv.index("--port") + 1])
    host = argv[argv.index("--host") + 1] if "--host" in argv else "127.0.0.1"
    with Locked() as state:
        launch = {
            "pid": os.getpid(),
            "pgid": os.getpgid(0),
            "argv": sys.argv,
            "has_api_key": bool(API_KEY),
            "child_pids": [],
        }
        state.setdefault("launches", []).append(launch)
        behaviour = dict(state)
    print(f"fake llama-server build {behaviour.get('build_info', 'fake-b1')}", flush=True)
    if behaviour.get("exit_immediately") is not None:
        print("error: fake llama-server was told to exit", file=sys.stderr, flush=True)
        sys.exit(behaviour["exit_immediately"])
    if behaviour.get("ignore_sigterm"):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    if behaviour.get("spawn_child"):
        child = subprocess.Popen(
            [sys.executable, "-c", "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(600)"]
            if behaviour.get("ignore_sigterm")
            else [sys.executable, "-c", "import time; time.sleep(600)"]
        )
        with Locked() as state:
            state["launches"][-1]["child_pids"].append(child.pid)
    time.sleep(behaviour.get("startup_delay", 0))
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"main: server is listening on http://{host}:{port}", flush=True)
    server.serve_forever()


main()
