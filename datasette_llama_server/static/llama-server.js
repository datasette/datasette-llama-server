// Management page for datasette-llama-server. Every value from the
// server or from Hugging Face is rendered with textContent, never as HTML.
(function () {
  "use strict";

  const root = document.getElementById("llama-server");
  if (!root) return;
  const API = root.dataset.apiBase;
  const HF = "https://huggingface.co";
  const FAST_POLL_MS = 2000;
  const SLOW_POLL_MS = 15000;
  const DEFAULT_QUANT = "Q4_K_M";
  const REPO_RE = /^[A-Za-z0-9][\w.-]*\/[\w.-]+$/;
  const MODEL_RE = /^[A-Za-z0-9][\w.-]*\/[\w.-]+(:[\w.-]+)?$/;
  const SHARD_RE = /-\d{5}-of-\d{5}$/i;
  const QUANT_RE =
    /(?:^|[-_.])((?:I?Q\d+(?:_[0-9A-Z]+)*)|(?:B?F(?:16|32))|(?:MXFP4(?:_[0-9A-Z]+)*)|(?:TQ\d_\d))$/i;

  const $ = (id) => document.getElementById(id);

  let status = null;
  let pollTimer = null;
  let pending = 0;
  let autoStartTried = false;
  let lastState = null;
  let lastModelStatuses = new Map();
  const toolSupport = new Map();
  // repo -> Hugging Face file listing, null while loading or unavailable
  const repoFiles = new Map();
  let searchResults = null;
  let searchInstalledKey = null;
  let quantChoice = null;
  // The open quantization picker; moved between result cards, never rebuilt by polling
  const picker = document.createElement("div");
  picker.className = "ls-picker";

  // DOM helpers

  function el(tag, attrs, ...children) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(attrs || {})) {
      if (value === null || value === undefined || value === false) continue;
      if (key === "class") node.className = value;
      else if (key === "text") node.textContent = value;
      else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
      else if (key in node && typeof value !== "string") node[key] = value;
      else node.setAttribute(key, value === true ? "" : value);
    }
    for (const child of children.flat()) {
      if (child === null || child === undefined || child === false) continue;
      node.append(child instanceof Node ? child : document.createTextNode(String(child)));
    }
    return node;
  }

  function replace(container, ...children) {
    container.replaceChildren(...children.flat().filter((c) => c));
  }

  function code(text) {
    return el("code", { text });
  }

  function badge(text, kind) {
    return el("span", { class: "ls-badge" + (kind ? " ls-badge-" + kind : ""), text });
  }

  function button(label, attrs) {
    const { variant, ...rest } = attrs || {};
    return el("button", {
      type: "button",
      class: "ls-btn" + (variant ? " ls-btn-" + variant : ""),
      text: label,
      ...rest,
    });
  }

  // Text that may only wrap after / - _ : so names never break mid-word
  function breakable(text) {
    const frag = document.createDocumentFragment();
    for (const piece of String(text).split(/(?<=[\/\-_:])/)) {
      frag.append(document.createTextNode(piece), document.createElement("wbr"));
    }
    return frag;
  }

  function formatBytes(bytes) {
    if (bytes === null || bytes === undefined || isNaN(bytes)) return null;
    const units = ["B", "KB", "MB", "GB", "TB"];
    let value = Number(bytes);
    let i = 0;
    while (value >= 1000 && i < units.length - 1) {
      value /= 1000;
      i++;
    }
    return (i === 0 ? value.toFixed(0) : value.toFixed(1)) + " " + units[i];
  }

  function formatCount(n) {
    if (typeof n !== "number") return null;
    if (n >= 1e9) return (n / 1e9).toFixed(1).replace(/\.0$/, "") + "B";
    if (n >= 1e6) return (n / 1e6).toFixed(1).replace(/\.0$/, "") + "M";
    if (n >= 1e3) return (n / 1e3).toFixed(1).replace(/\.0$/, "") + "K";
    return String(n);
  }

  function timeAgo(iso) {
    const then = Date.parse(iso);
    if (isNaN(then)) return null;
    const seconds = Math.max(0, Math.round((Date.now() - then) / 1000));
    if (seconds < 60) return "just now";
    const minutes = Math.round(seconds / 60);
    if (minutes < 60) return minutes + (minutes === 1 ? " minute ago" : " minutes ago");
    const hours = Math.round(minutes / 60);
    if (hours < 48) return hours + (hours === 1 ? " hour ago" : " hours ago");
    const days = Math.round(hours / 24);
    return days + " days ago";
  }

  function localTime(iso) {
    const then = new Date(iso);
    return isNaN(then.getTime()) ? iso : then.toLocaleString();
  }

  function announce(message) {
    $("ls-announce").textContent = message;
  }

  function showError(message) {
    const box = $("ls-error");
    box.textContent = message || "";
    box.hidden = !message;
  }

  function splitId(modelId) {
    const i = modelId.indexOf(":");
    return i === -1 ? [modelId, null] : [modelId.slice(0, i), modelId.slice(i + 1) || null];
  }

  function repoOf(modelId) {
    return splitId(modelId)[0];
  }

  function hfRepoPath(repo) {
    return repo.split("/").map(encodeURIComponent).join("/");
  }

  // Keep keyboard focus on the same control across re-renders
  function withFocus(render) {
    const active = document.activeElement;
    const key = active && active.dataset ? active.dataset.focusKey : null;
    render();
    if (key && document.activeElement !== active) {
      const again = root.querySelector('[data-focus-key="' + CSS.escape(key) + '"]');
      if (again) again.focus({ preventScroll: true });
    }
  }

  // Our API

  async function api(path, body) {
    const options = body === undefined
      ? { credentials: "same-origin", headers: { Accept: "application/json" } }
      : {
          method: "POST",
          credentials: "same-origin",
          headers: { "Content-Type": "application/json", Accept: "application/json" },
          body: JSON.stringify(body),
        };
    let response;
    try {
      response = await fetch(API + path, options);
    } catch (ex) {
      throw new Error("Could not reach Datasette: " + ex.message);
    }
    let data = null;
    try {
      data = await response.json();
    } catch (ex) {
      data = null;
    }
    if (!response.ok || !data || data.ok === false) {
      throw new Error((data && data.error) || "Request failed with HTTP " + response.status);
    }
    return data;
  }

  async function action(path, body, successMessage) {
    pending++;
    showError(null);
    try {
      const result = await api(path, body);
      if (successMessage) announce(successMessage);
      return result;
    } catch (ex) {
      showError(ex.message);
      return null;
    } finally {
      pending--;
      refresh();
    }
  }

  // Polling

  function busy() {
    if (!status) return true;
    if (pending > 0) return true;
    if (["starting", "stopping", "not_started"].includes(status.state)) return true;
    return (status.models || []).some((m) =>
      ["downloading", "loading"].includes(m.status)
    );
  }

  function schedule() {
    clearTimeout(pollTimer);
    pollTimer = null;
    if (document.hidden) return;
    pollTimer = setTimeout(refresh, busy() ? FAST_POLL_MS : SLOW_POLL_MS);
  }

  let refreshing = null;
  async function refresh() {
    if (refreshing) return refreshing;
    refreshing = (async () => {
      try {
        status = await api("status");
        render();
        maybeAutoStart();
      } catch (ex) {
        showError(ex.message);
      } finally {
        refreshing = null;
        schedule();
      }
    })();
    return refreshing;
  }

  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      clearTimeout(pollTimer);
      pollTimer = null;
    } else {
      refresh();
    }
  });

  // The page needs a running server to list and install models, so it
  // starts llama-server once when first opened. To require a click
  // instead, delete the call to maybeAutoStart() in refresh().
  function maybeAutoStart() {
    if (autoStartTried || !status || status.state !== "stopped") return;
    autoStartTried = true;
    startServer();
  }

  function startServer() {
    announce("Starting llama-server...");
    if (status) {
      status.state = "starting";
      render();
    }
    return action("start", {}, null).then((result) => {
      if (result && result.state === "running") announce("llama-server is running.");
    });
  }

  function restartServer() {
    announce("Restarting llama-server...");
    return action("restart", {}, null).then((result) => {
      if (result && result.state === "running") announce("llama-server restarted.");
    });
  }

  // Rendering

  function render() {
    withFocus(() => {
      renderServer();
      renderLog();
      renderDisk();
      renderNotes();
      renderModels();
      renderInstallAvailability();
      const installedKey = installedRepos().join("\n");
      if (searchResults && installedKey !== searchInstalledKey) renderSearchResults();
      if (quantChoice) updateQuantWarning();
    });
    announceChanges();
  }

  function announceChanges() {
    if (lastState !== null && lastState !== status.state) {
      announce("llama-server is now " + STATES[status.state].label.toLowerCase() + ".");
    }
    lastState = status.state;
    const current = new Map();
    for (const model of status.models || []) {
      const before = lastModelStatuses.get(model.id);
      if (before === "downloading" && model.usable) {
        announce("Finished downloading " + model.id + ".");
      }
      current.set(model.id, model.status);
    }
    lastModelStatuses = current;
  }

  const STATES = new Proxy(
    {
      not_started: { label: "Not started", tone: "idle" },
      not_found: { label: "Not installed", tone: "bad" },
      stopped: { label: "Stopped", tone: "idle" },
      starting: { label: "Starting", tone: "warn" },
      running: { label: "Running", tone: "good" },
      stopping: { label: "Stopping", tone: "warn" },
      failed: { label: "Failed", tone: "bad" },
    },
    { get: (target, key) => target[key] || { label: String(key), tone: "idle" } }
  );

  function isExternal() {
    return status && status.mode === "external";
  }

  function isPlainServer() {
    return status && status.router === false;
  }

  function sourceLabel(source) {
    return (
      {
        config: "set by the path option",
        companion: "from the datasette-llama-server-mac package",
        path: "found on PATH",
      }[source] || source
    );
  }

  function renderServer() {
    const s = status;
    const state = STATES[s.state];
    const pill = el(
      "span",
      { class: "ls-pill ls-tone-" + state.tone },
      el("span", { class: "ls-dot", "aria-hidden": "true" }),
      state.label
    );
    const facts = [];
    if (isExternal() && s.base_url) facts.push(s.base_url);
    if (s.build_info) facts.push("build " + s.build_info);
    if (s.state === "running" && s.started_at) {
      const ago = timeAgo(s.started_at);
      if (ago) facts.push((isExternal() ? "connected " : "started ") + ago);
    }
    if (s.state === "stopped" && !isExternal()) facts.push("starts on first use");
    const line = el("p", { class: "ls-server-line", text: facts.join(" · ") });

    let control = null;
    if (["stopped", "failed"].includes(s.state)) {
      control = button(isExternal() ? "Connect" : "Start llama-server", {
        variant: "primary",
        "data-focus-key": "server-start",
        onclick: startServer,
      });
    } else if (s.state === "running") {
      control = button(isExternal() ? "Reconnect" : "Restart", {
        "aria-label": isExternal() ? "Reconnect to llama-server" : "Restart llama-server",
        "data-focus-key": "server-restart",
        onclick: restartServer,
      });
    }
    replace($("ls-server-summary"), pill, line, control);
    replace($("ls-server-guidance"), guidance(s));
    renderDetails(s);
  }

  function guidance(s) {
    const callout = (tone, title, ...body) =>
      el(
        "div",
        { class: "ls-callout ls-callout-" + tone },
        title ? el("p", { class: "ls-callout-title", text: title }) : null,
        ...body
      );
    const p = (...children) => el("p", {}, ...children);
    switch (s.state) {
      case "not_started":
        return callout("info", null, p("The plugin has not finished starting up yet."));
      case "not_found":
        return callout(
          "bad",
          "llama-server is not installed",
          p(s.error || "llama-server was not found."),
          p(
            "Install llama.cpp, which provides llama-server: on macOS run ",
            code("brew install llama.cpp"),
            ", then restart Datasette. Or set the ",
            code("path"),
            " option in the datasette-llama-server plugin configuration to an existing llama-server binary."
          )
        );
      case "stopped":
        return callout(
          "info",
          null,
          p(
            isExternal()
              ? "Not connected to the external llama-server."
              : "llama-server is not running. It starts automatically the first time a prompt is sent to one of its models."
          )
        );
      case "starting":
        return callout("info", null, p("Starting llama-server. This usually takes a few seconds."));
      case "failed":
        return callout(
          "bad",
          isExternal() ? "Could not connect to llama-server" : "llama-server failed",
          p(s.error || "llama-server stopped unexpectedly."),
          p("The server log below has the details. Fix the problem, then start it again.")
        );
      default:
        return null;
    }
  }

  function renderDetails(s) {
    const list = $("ls-details-list");
    const items = [];
    const add = (label, ...value) => {
      if (value.every((v) => v === null || v === undefined || v === "")) return;
      items.push(el("dt", { text: label }), el("dd", {}, ...value));
    };
    add("Mode", isExternal() ? "External server (base_url)" : "Managed by Datasette");
    if (isExternal()) add("Server URL", s.base_url ? code(s.base_url) : null);
    add("Build", s.build_info);
    if (!isExternal()) {
      add(
        "Binary",
        s.binary_path ? code(s.binary_path) : null,
        s.binary_source ? el("span", { class: "ls-muted", text: " (" + sourceLabel(s.binary_source) + ")" }) : null
      );
      add("Port", s.port !== null && s.port !== undefined ? String(s.port) : null);
      add("Process ID", s.pid ? String(s.pid) : null);
    }
    if (s.router !== null && s.router !== undefined) {
      add("Type", s.router ? "Router (many models)" : "Single model");
    }
    add("Started", s.state === "running" && s.started_at ? localTime(s.started_at) : null);
    if (s.error && !["not_found", "failed"].includes(s.state)) add("Last error", s.error);
    replace(list, items);
    $("ls-details").hidden = !items.length;
  }

  function renderLog() {
    const lines = status.log || [];
    $("ls-log").textContent = lines.length ? lines.join("\n") : "(no output yet)";
    if (status.state === "failed" && lastState !== "failed") {
      $("ls-log-details").open = true;
    }
  }

  function renderDisk() {
    const disk = status.disk || {};
    const box = $("ls-disk");
    if (typeof disk.free !== "number" || typeof disk.total !== "number" || !disk.total) {
      replace(
        box,
        disk.error ? el("p", { class: "ls-muted", text: "Could not measure free disk space: " + disk.error }) : null
      );
      return;
    }
    const used = Math.max(0, disk.total - disk.free);
    const pct = Math.min(100, (used / disk.total) * 100);
    replace(
      box,
      el(
        "div",
        { class: "ls-disk-head" },
        el("span", { class: "ls-disk-label", text: "Disk space" }),
        el("span", {}, el("strong", { text: formatBytes(disk.free) + " free" }), " of " + formatBytes(disk.total))
      ),
      el(
        "div",
        { class: "ls-meter" + (pct > 90 ? " ls-meter-full" : ""), "aria-hidden": "true" },
        el("div", { class: "ls-meter-used", style: "width: " + pct.toFixed(1) + "%" })
      ),
      el(
        "p",
        { class: "ls-disk-path" },
        "Hugging Face cache: ",
        code(disk.cache_dir),
        disk.cache_exists ? "" : " (not created yet)",
        isExternal() ? ". Measured on the Datasette machine, which may not be where the external server keeps its models." : ""
      )
    );
  }

  function renderNotes() {
    const router = $("ls-router-note");
    if (isPlainServer()) {
      router.hidden = false;
      replace(
        router,
        el(
          "p",
          {},
          "This llama-server was started with a single model rather than in router mode, so models cannot be installed, loaded, unloaded or deleted here. You can still make its model available to Datasette Agent. To manage models here, run llama-server without a model argument."
        )
      );
    } else {
      router.hidden = true;
      router.replaceChildren();
    }

    const enabled = status.enabled_models || [];
    const agent = status.agent || {};
    const agentName = agent.installed && agent.url
      ? el("a", { href: agent.url, text: "Datasette Agent" })
      : "Datasette Agent";
    replace(
      $("ls-agent-note"),
      el(
        "p",
        {},
        enabled.length
          ? ["Models switched on below appear in ", agentName, "'s model picker."]
          : ["Switch a model on to make it available to ", agentName, "."],
        " The first prompt after a restart takes longer, because llama-server and the model have to start."
      )
    );
  }

  function renderInstallAvailability() {
    const unavailable = $("ls-install-unavailable");
    const body = $("ls-install-body");
    let message = null;
    if (isPlainServer()) {
      message = "Installing models needs llama-server in router mode.";
    } else if (status.state === "not_found") {
      message = "Install llama-server first (see the Server section above).";
    }
    unavailable.hidden = !message;
    unavailable.textContent = message || "";
    body.hidden = Boolean(message);
  }

  // Model cards

  function modelStatus(model) {
    // Returns [label, tone] for the meta line
    if (model.missing) return ["Missing", "bad"];
    if (model.status === null || model.status === undefined) return ["Status unknown", null];
    if (model.failed && model.status !== "loading") return ["Failed to load", "bad"];
    return (
      {
        downloading: ["Downloading", "warn"],
        incomplete: ["Download paused", "warn"],
        loading: ["Loading", "warn"],
        loaded: ["Loaded", "good"],
        unloaded: ["Not loaded", null],
        sleeping: ["Sleeping", null],
      }[model.status] || [model.status, null]
    );
  }

  function modelName(modelId, headingId, link) {
    const [repo, quant] = splitId(modelId);
    const repoNode = link
      ? el("a", { href: HF + "/" + hfRepoPath(repo), target: "_blank", rel: "noopener noreferrer" }, breakable(repo))
      : el("span", {}, breakable(repo));
    return el(
      "div",
      { class: "ls-card-head" },
      el("h3", { class: "ls-model-name", id: headingId }, repoNode),
      quant ? el("span", { class: "ls-quant", text: quant, title: "Quantization" }) : null
    );
  }

  function lookupRepoFiles(repo) {
    if (repoFiles.has(repo)) return;
    repoFiles.set(repo, null);
    fetch(HF + "/api/models/" + hfRepoPath(repo) + "/tree/main?recursive=true")
      .then((response) => (response.ok ? response.json() : null))
      .then((files) => {
        if (!Array.isArray(files)) return;
        repoFiles.set(repo, files);
        if (status) withFocus(renderModels);
      })
      .catch(() => {
        // Best effort: the card falls back to bytes downloaded so far
      });
  }

  // Some llama-server builds list a download with no byte counts. The
  // status API then reports the blobs in the model's cache directory, each
  // named after its sha256. Hugging Face gives the sha256 and full size of
  // every file, so the two together give the progress.
  function downloadProgress(model) {
    if (model.progress && model.progress.total) return model.progress;
    if (!model.download) return null;
    const [repo, quant] = splitId(model.id);
    if (!quant || !REPO_RE.test(repo)) return null;
    lookupRepoFiles(repo);
    const files = repoFiles.get(repo);
    if (!files) return null;
    const onDisk = new Map(model.download.blobs.map((blob) => [blob.oid, blob]));
    const oidOf = (file) => (file.lfs && file.lfs.oid) || null;
    const sizeOf = (file) => (typeof file.size === "number" ? file.size : (file.lfs && file.lfs.size) || 0);
    const ggufs = files.filter((file) => file && typeof file.path === "string" && /\.gguf$/i.test(file.path));
    const wanted = ggufs.filter((file) => ggufQuant(file.path) === quant.toUpperCase());
    if (!wanted.length) return null;
    // llama-server also fetches one vision projector when the repo has any
    const mmproj = ggufs
      .filter((file) => /^mmproj/i.test(file.path.split("/").pop()))
      .sort((a, b) => a.path.localeCompare(b.path));
    const arrived = mmproj.filter((file) => onDisk.has(oidOf(file)));
    if (arrived.length) wanted.push(...arrived);
    else if (mmproj.length) wanted.push(mmproj[0]);
    let done = 0;
    let total = 0;
    for (const file of wanted) {
      const size = sizeOf(file);
      total += size;
      const blob = onDisk.get(oidOf(file));
      if (blob) done += Math.min(blob.size, size);
    }
    return total ? { done, total } : null;
  }

  function progressBlock(model) {
    const progress = downloadProgress(model);
    const soFar = model.download ? model.download.partial_bytes : 0;
    if (model.status === "downloading") {
      const done = progress ? progress.done : 0;
      const total = progress ? progress.total : 0;
      const pct = total ? Math.floor((done / total) * 100) : null;
      return el(
        "div",
        { class: "ls-progress-block" },
        total
          ? el("progress", { max: total, value: done, "aria-label": "Downloading " + model.id })
          : el("progress", { "aria-label": "Downloading " + model.id }),
        el("p", {
          class: "ls-progress-text",
          text: total
            ? formatBytes(done) + " of " + formatBytes(total) + " · " + pct + "%"
            : soFar
              ? formatBytes(soFar) + " downloaded so far"
              : "Starting download",
        })
      );
    }
    if (model.status === "incomplete" && progress && progress.total) {
      return el(
        "div",
        { class: "ls-progress-block" },
        el("progress", {
          max: progress.total,
          value: progress.done,
          "aria-label": "Paused download of " + model.id,
        }),
        el("p", {
          class: "ls-progress-text",
          text: formatBytes(progress.done) + " of " + formatBytes(progress.total) + " downloaded",
        })
      );
    }
    if (model.status === "loading") {
      return el(
        "div",
        { class: "ls-progress-block" },
        el("progress", { "aria-label": "Loading " + model.id }),
        el("p", { class: "ls-progress-text", text: "Loading the model into memory" })
      );
    }
    return null;
  }

  function toolBadge(model) {
    const repo = repoOf(model.id);
    if (!REPO_RE.test(repo)) return null;
    lookupToolSupport(repo);
    const supported = toolSupport.get(repo);
    if (supported === true) return badge("tool calling", "good");
    if (supported === false) return badge("no tool calling support", "warn");
    return null;
  }

  async function lookupToolSupport(repo) {
    if (toolSupport.has(repo)) return;
    toolSupport.set(repo, null);
    try {
      const response = await fetch(HF + "/api/models/" + hfRepoPath(repo) + "?expand[]=gguf");
      if (!response.ok) return;
      const data = await response.json();
      const template = data && data.gguf && data.gguf.chat_template;
      if (typeof template !== "string") return;
      toolSupport.set(repo, template.includes("tools"));
      if (status) withFocus(renderModels);
    } catch (ex) {
      // Best effort: no badge
    }
  }

  function modelButtons(model) {
    if (model.missing || status.state !== "running" || isPlainServer()) return [];
    const make = (label, key, onclick, variant) =>
      button(label, {
        variant,
        "data-focus-key": key + ":" + model.id,
        "aria-label": label + " " + model.id,
        onclick,
      });
    const buttons = [];
    switch (model.status) {
      case "downloading":
        buttons.push(
          make("Pause", "pause", () =>
            action("unload", { model: model.id }, "Paused download of " + model.id + ".")
          )
        );
        break;
      case "incomplete":
        buttons.push(
          make("Resume", "resume", () =>
            action("install", { model: model.id }, "Resumed download of " + model.id + ".")
          )
        );
        break;
      case "loaded":
        buttons.push(
          make("Unload", "unload", () =>
            action("unload", { model: model.id }, "Unloaded " + model.id + ".")
          )
        );
        break;
      case "unloaded":
      case "sleeping":
        buttons.push(
          make("Load", "load", () => {
            announce("Loading " + model.id + "...");
            return action("load", { model: model.id }, "Loaded " + model.id + ".");
          })
        );
        break;
    }
    if (model.status !== "loading" && model.can_remove !== false) {
      buttons.push(make("Delete", "delete", () => deleteModel(model), "danger"));
    }
    return buttons;
  }

  function deleteModel(model) {
    const cache = (status.disk && status.disk.cache_dir) || "the Hugging Face cache";
    const size = formatBytes(model.size);
    const message =
      "Delete " + model.id + (size ? " (" + size + ")" : "") + "?\n\n" +
      "This removes its files from the shared Hugging Face cache at " + cache +
      ". Any other tool using that cache will have to download them again.";
    if (!window.confirm(message)) return;
    action("delete", { model: model.id }, "Deleted " + model.id + ".");
  }

  function enableSwitch(model, headingId) {
    const hint = model.missing
      ? "Switch off to remove it from Datasette Agent"
      : model.enabled && model.usable === false
        ? "Available once the download finishes"
        : null;
    return el(
      "label",
      { class: "ls-switch" },
      el("input", {
        type: "checkbox",
        role: "switch",
        checked: Boolean(model.enabled),
        "aria-describedby": headingId,
        "data-focus-key": "enable:" + model.id,
        onchange: (event) => {
          const on = event.target.checked;
          action(
            on ? "enable" : "disable",
            { model: model.id },
            (on ? "Made " + model.id + " available to Datasette Agent." : "Removed " + model.id + " from Datasette Agent.")
          );
        },
      }),
      el(
        "span",
        {},
        "Available to Datasette Agent",
        hint ? el("span", { class: "ls-switch-hint", text: hint }) : null
      )
    );
  }

  function modelCard(model, index) {
    const headingId = "ls-model-" + index;
    const [label, tone] = modelStatus(model);
    const meta = [el("span", { class: "ls-status" + (tone ? " ls-status-" + tone : ""), text: label })];
    if (model.status !== "downloading" && formatBytes(model.size)) meta.push(el("span", { text: formatBytes(model.size) }));
    if (model.context_length) {
      meta.push(el("span", { text: Number(model.context_length).toLocaleString() + " context" }));
    }
    const badges = [];
    if (!model.missing) {
      const tb = toolBadge(model);
      if (tb) badges.push(tb);
    }
    if (model.vision) badges.push(badge("vision"));

    let note = null;
    if (model.missing) {
      note = el("p", {
        class: "ls-card-note",
        text: "llama-server does not list this model. Its files may have been deleted outside this page.",
      });
    } else if (model.failed && model.status !== "loading") {
      note = el("p", {
        class: "ls-card-note ls-status-bad",
        text:
          "The last load failed" +
          (model.exit_code !== null && model.exit_code !== undefined ? " (exit code " + model.exit_code + ")" : "") +
          ". The server log has details.",
      });
    }

    const actions = modelButtons(model);
    return el(
      "article",
      {
        class:
          "ls-card" + (model.enabled ? " ls-card-enabled" : "") + (model.missing ? " ls-card-missing" : ""),
        "aria-labelledby": headingId,
        "data-model-id": model.id,
      },
      modelName(model.id, headingId, false),
      el("p", { class: "ls-meta" }, meta),
      el("div", { class: "ls-badges" }, badges),
      progressBlock(model),
      note,
      el("p", { class: "ls-llm-id", text: "llama-server/" + model.id }),
      el(
        "div",
        { class: "ls-card-foot" },
        enableSwitch(model, headingId),
        actions.length ? el("div", { class: "ls-actions" }, actions) : null
      )
    );
  }

  function renderModels() {
    const container = $("ls-models");
    const running = status.state === "running";
    const enabled = new Set(status.enabled_models || []);
    const rows = (status.models || []).map((m) => ({ ...m, enabled: enabled.has(m.id) }));
    const listed = new Set(rows.map((m) => m.id));
    for (const id of enabled) {
      if (listed.has(id)) continue;
      if (running && status.models_loaded) rows.push({ id, enabled: true, missing: true });
      else rows.push({ id, enabled: true, status: null });
    }
    const intro = [];
    if (!running && status.state !== "not_found") {
      intro.push(
        el("p", {
          class: "ls-empty",
          text:
            status.state === "starting"
              ? "The model list appears once llama-server is running."
              : "Start llama-server to see the models in the Hugging Face cache.",
        })
      );
    }
    if (status.models_error) {
      intro.push(el("p", { class: "ls-callout ls-callout-bad", text: "Could not list models: " + status.models_error }));
    }
    if (!rows.length && running) {
      intro.push(el("p", { class: "ls-empty", text: "No models installed yet. Search Hugging Face below to install one." }));
    }
    replace(container, intro, rows.map(modelCard));
  }

  // Hugging Face search

  function supportsTools(result) {
    const template = result && result.gguf && result.gguf.chat_template;
    return typeof template === "string" && template.includes("tools");
  }

  function installedRepos() {
    return (status && status.models ? status.models : []).map((m) => repoOf(m.id).toLowerCase()).sort();
  }

  function setResults(...children) {
    const box = $("ls-search-results");
    replace(box, ...children);
    box.hidden = box.childElementCount === 0;
  }

  async function search(query) {
    const statusLine = $("ls-search-status");
    statusLine.textContent = "Searching Hugging Face...";
    searchResults = null;
    closeQuantPicker();
    setResults();
    const params = new URLSearchParams({
      search: query,
      filter: "gguf",
      sort: "downloads",
      direction: "-1",
      limit: "30",
    });
    for (const field of ["gguf", "downloads", "likes", "gated", "pipeline_tag"]) {
      params.append("expand[]", field);
    }
    try {
      const response = await fetch(HF + "/api/models?" + params.toString());
      if (response.status === 429) throw new Error("Hugging Face rate limit reached, try again in a few minutes");
      if (!response.ok) throw new Error("HTTP " + response.status);
      const data = await response.json();
      if (!Array.isArray(data)) throw new Error("unexpected response");
      searchResults = data.filter((r) => r && typeof r.id === "string" && REPO_RE.test(r.id));
      renderSearchResults();
    } catch (ex) {
      statusLine.textContent = "Search failed: " + ex.message;
    }
  }

  function renderSearchResults() {
    searchInstalledKey = installedRepos().join("\n");
    const installed = new Set(installedRepos());
    // Datasette Agent needs tool calling, so other models are never offered
    const shown = searchResults.filter(supportsTools);
    $("ls-search-status").textContent = shown.length
      ? shown.length + " model" + (shown.length === 1 ? "" : "s") + "."
      : "No models found.";

    const cards = shown.map((result, index) => {
      const gguf = result.gguf || {};
      const headingId = "ls-result-" + index;
      const stats = [];
      if (typeof gguf.total === "number") stats.push(formatCount(gguf.total) + " parameters");
      if (typeof gguf.context_length === "number") stats.push(Number(gguf.context_length).toLocaleString() + " context");
      if (typeof result.downloads === "number") stats.push(formatCount(result.downloads) + " downloads");
      if (typeof result.likes === "number") stats.push(formatCount(result.likes) + " likes");
      const badges = [];
      if (typeof result.pipeline_tag === "string" && result.pipeline_tag.includes("image")) badges.push(badge("vision"));
      if (installed.has(result.id.toLowerCase())) badges.push(badge("installed"));
      const open = quantChoice && quantChoice.repo === result.id;
      const card = el(
        "article",
        { class: "ls-card", "aria-labelledby": headingId },
        modelName(result.id, headingId, true),
        stats.length ? el("p", { class: "ls-meta" }, stats.map((s) => el("span", { text: s }))) : null,
        badges.length ? el("div", { class: "ls-badges" }, badges) : null,
        result.gated
          ? el("p", {
              class: "ls-callout ls-callout-warn",
              text: "Gated repository: accept its terms on Hugging Face and set HF_TOKEN in the environment Datasette runs in, or the download will fail.",
            })
          : null,
        open
          ? null
          : el(
              "div",
              { class: "ls-card-foot" },
              el(
                "div",
                { class: "ls-actions" },
                button("Choose quantization", {
                  "aria-label": "Choose quantization for " + result.id,
                  "aria-expanded": "false",
                  "data-focus-key": "choose:" + result.id,
                  onclick: () => openQuantPicker(result.id),
                })
              )
            )
      );
      if (open) card.append(picker);
      return card;
    });
    setResults(cards);
  }

  // The quantization a .gguf file belongs to, or null for files that are
  // not model weights
  function ggufQuant(path) {
    const parts = path.split("/");
    const name = parts[parts.length - 1];
    if (!/\.gguf$/i.test(name) || /^mmproj/i.test(name)) return null;
    // Draft-head sidecars are not model quantizations, and llama-server
    // only downloads them when asked to
    if (/^(mtp|dflash|eagle3|dspark)[-_.]/i.test(name)) return null;
    const stem = name.replace(/\.gguf$/i, "").replace(SHARD_RE, "");
    let match = stem.match(QUANT_RE);
    if (!match && parts.length > 1) match = parts[parts.length - 2].match(QUANT_RE);
    return (match ? match[1] : stem).toUpperCase();
  }

  // Group a repository's .gguf files into quantizations
  function groupQuants(files) {
    const quants = new Map();
    const mmproj = [];
    for (const file of files) {
      if (!file || file.type === "directory" || typeof file.path !== "string") continue;
      if (!/\.gguf$/i.test(file.path)) continue;
      const parts = file.path.split("/");
      const name = parts[parts.length - 1];
      const size = typeof file.size === "number" ? file.size : (file.lfs && file.lfs.size) || 0;
      if (/^mmproj/i.test(name)) {
        mmproj.push({ path: file.path, size });
        continue;
      }
      const quant = ggufQuant(file.path);
      if (quant === null) continue;
      if (!quants.has(quant)) quants.set(quant, { quant, size: 0, files: 0 });
      const entry = quants.get(quant);
      entry.size += size;
      entry.files += 1;
    }
    mmproj.sort((a, b) => a.path.localeCompare(b.path));
    return { quants: [...quants.values()].sort((a, b) => a.size - b.size), mmproj };
  }

  function closeQuantPicker() {
    quantChoice = null;
    picker.remove();
    picker.replaceChildren();
  }

  async function openQuantPicker(repo) {
    quantChoice = { repo, quants: [], mmproj: [], selected: null };
    replace(picker, el("p", { class: "ls-muted", "aria-live": "polite", text: "Listing files in " + repo + "..." }));
    renderSearchResults();
    picker.scrollIntoView({ block: "nearest" });
    let files;
    try {
      const response = await fetch(HF + "/api/models/" + hfRepoPath(repo) + "/tree/main?recursive=true");
      if (!response.ok) throw new Error("HTTP " + response.status);
      files = await response.json();
      if (!Array.isArray(files)) throw new Error("unexpected response");
    } catch (ex) {
      if (!quantChoice || quantChoice.repo !== repo) return;
      replace(
        picker,
        el("p", { class: "ls-callout ls-callout-bad", text: "Could not list files for " + repo + ": " + ex.message }),
        el("div", { class: "ls-actions" }, button("Close", { onclick: cancelPicker }))
      );
      return;
    }
    if (!quantChoice || quantChoice.repo !== repo) return;
    const grouped = groupQuants(files);
    quantChoice.quants = grouped.quants;
    quantChoice.mmproj = grouped.mmproj;
    if (!grouped.quants.length) {
      replace(
        picker,
        el("p", { text: "No GGUF model files found in " + repo + "." }),
        el("div", { class: "ls-actions" }, button("Close", { onclick: cancelPicker }))
      );
      return;
    }
    const preferred = grouped.quants.find((q) => q.quant === DEFAULT_QUANT) || grouped.quants[0];
    quantChoice.selected = preferred.quant;

    const installedIds = new Set((status && status.models ? status.models : []).map((m) => m.id.toUpperCase()));
    const list = el("div", { class: "ls-quant-list" });
    for (const q of grouped.quants) {
      const extra = [];
      if (q.files > 1) extra.push(q.files + " files");
      if (q.quant === DEFAULT_QUANT) extra.push("default");
      if (installedIds.has((repo + ":" + q.quant).toUpperCase())) extra.push("installed");
      list.append(
        el(
          "label",
          { class: "ls-quant-option" },
          el("input", {
            type: "radio",
            name: "ls-quant",
            value: q.quant,
            checked: q.quant === preferred.quant,
            "data-focus-key": "quant:" + q.quant,
            onchange: () => {
              quantChoice.selected = q.quant;
              updateQuantWarning();
            },
          }),
          el(
            "span",
            {},
            el("code", { text: q.quant }),
            extra.length ? el("span", { class: "ls-quant-extra", text: extra.join(", ") }) : null
          ),
          el("span", { class: "ls-quant-size", text: formatBytes(q.size) })
        )
      );
    }

    replace(
      picker,
      el("fieldset", {}, el("legend", { text: "Quantization" }), list),
      grouped.mmproj.length
        ? el("p", {
            class: "ls-hint",
            text:
              "This model can read images, so llama-server also downloads its vision projector (" +
              grouped.mmproj[0].path + ", " + formatBytes(grouped.mmproj[0].size) + "). It is included in the size below.",
          })
        : null,
      el("p", { class: "ls-picker-total", id: "ls-quant-total" }),
      el("p", { class: "ls-callout ls-callout-warn", id: "ls-quant-warning", role: "alert", hidden: true }),
      el(
        "div",
        { class: "ls-card-foot" },
        el(
          "div",
          { class: "ls-actions" },
          button("Cancel", { onclick: cancelPicker }),
          button("Install", { variant: "primary", id: "ls-quant-install", onclick: installChosen })
        )
      )
    );
    updateQuantWarning();
    const checked = picker.querySelector('input[type="radio"]:checked');
    if (checked) checked.focus({ preventScroll: true });
    picker.scrollIntoView({ block: "nearest" });
  }

  function cancelPicker() {
    const repo = quantChoice && quantChoice.repo;
    closeQuantPicker();
    if (searchResults) renderSearchResults();
    if (repo) {
      const again = root.querySelector('[data-focus-key="' + CSS.escape("choose:" + repo) + '"]');
      if (again) again.focus();
    }
  }

  function chosenDownload() {
    if (!quantChoice || !quantChoice.selected) return null;
    const quant = quantChoice.quants.find((q) => q.quant === quantChoice.selected);
    if (!quant) return null;
    const mmproj = quantChoice.mmproj.length ? quantChoice.mmproj[0].size : 0;
    return { quant, total: quant.size + mmproj };
  }

  function tooBig(total) {
    const free = status && status.disk ? status.disk.free : null;
    return typeof free === "number" && total > free ? free : null;
  }

  function updateQuantWarning() {
    const totalLine = $("ls-quant-total");
    const warning = $("ls-quant-warning");
    if (!totalLine || !warning) return;
    const chosen = chosenDownload();
    if (!chosen) return;
    replace(
      totalLine,
      "Download size: " + formatBytes(chosen.total) + " for ",
      el("code", {}, breakable(quantChoice.repo + ":" + chosen.quant.quant))
    );
    const free = tooBig(chosen.total);
    warning.textContent =
      free === null
        ? ""
        : "Not enough disk space: this download needs " + formatBytes(chosen.total) +
          " but only " + formatBytes(free) + " is free on the volume holding the Hugging Face cache.";
    warning.hidden = free === null;
  }

  function installChosen() {
    const chosen = chosenDownload();
    if (!chosen) return;
    const modelId = quantChoice.repo + ":" + chosen.quant.quant;
    if (tooBig(chosen.total) !== null) {
      const ok = window.confirm(
        modelId + " needs " + formatBytes(chosen.total) + " but only " +
          formatBytes(status.disk.free) + " is free. The download will probably fail. Install anyway?"
      );
      if (!ok) return;
    }
    install(modelId).then((result) => {
      if (result) {
        closeQuantPicker();
        if (searchResults) renderSearchResults();
      }
    });
  }

  function install(modelId) {
    return action("install", { model: modelId }, "Started downloading " + modelId + ".");
  }

  // Wiring

  $("ls-search-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const query = $("ls-search-q").value.trim();
    if (query) search(query);
  });

  $("ls-direct-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const input = $("ls-direct");
    const value = input.value.trim();
    if (!MODEL_RE.test(value)) {
      showError("Enter a Hugging Face model as user/repo or user/repo:QUANT, for example unsloth/Qwen3.5-4B-GGUF:Q4_K_M");
      return;
    }
    install(value).then((result) => {
      if (result) input.value = "";
    });
  });

  refresh();
})();
