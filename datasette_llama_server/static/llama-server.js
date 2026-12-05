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
  let searchResults = null;
  let quantChoice = null;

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

  function announce(message) {
    $("ls-announce").textContent = message;
  }

  function showError(message) {
    const box = $("ls-error");
    box.textContent = message || "";
    box.hidden = !message;
  }

  function repoOf(modelId) {
    return modelId.split(":")[0];
  }

  function hfRepoPath(repo) {
    return repo.split("/").map(encodeURIComponent).join("/");
  }

  // Keep keyboard focus on the same control across re-renders
  function withFocus(render) {
    const active = document.activeElement;
    const key = active && active.dataset ? active.dataset.focusKey : null;
    render();
    if (key) {
      const again = root.querySelector('[data-focus-key="' + CSS.escape(key) + '"]');
      if (again) again.focus();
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
      if (searchResults) renderSearchResults();
      if (quantChoice) updateQuantWarning();
    });
    announceChanges();
  }

  function announceChanges() {
    if (lastState !== null && lastState !== status.state) {
      announce("llama-server is now " + stateLabel(status.state).toLowerCase() + ".");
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

  function stateLabel(state) {
    return (
      {
        not_started: "Not started",
        not_found: "Not installed",
        stopped: "Stopped",
        starting: "Starting",
        running: "Running",
        stopping: "Stopping",
        failed: "Failed",
      }[state] || state
    );
  }

  function isExternal() {
    return status && status.mode === "external";
  }

  function isPlainServer() {
    return status && status.router === false;
  }

  function sourceLabel(source) {
    return (
      {
        config: "plugin configuration (path)",
        companion: "datasette-llama-server-mac package",
        path: "found on PATH",
      }[source] || source
    );
  }

  function renderServer() {
    const s = status;
    const parts = [];
    parts.push(
      el(
        "p",
        {},
        "Status: ",
        el("span", { class: "ls-state ls-state-" + s.state, text: stateLabel(s.state) }),
        s.state === "starting" ? el("span", { class: "ls-loading", "aria-hidden": "true" }) : null
      )
    );
    parts.push(...guidance(s));

    const details = el("dl", { class: "ls-details" });
    const add = (label, ...value) => {
      if (value.every((v) => v === null || v === undefined || v === "")) return;
      details.append(el("dt", { text: label }), el("dd", {}, ...value));
    };
    add("Mode", isExternal() ? "External server (base_url)" : "Managed by Datasette");
    if (isExternal()) add("Server URL", s.base_url ? code(s.base_url) : null);
    add("Build", s.build_info);
    if (!isExternal()) {
      add(
        "Binary",
        s.binary_path ? code(s.binary_path) : null,
        s.binary_source ? el("span", { class: "ls-sub", text: sourceLabel(s.binary_source) }) : null
      );
      add("Port", s.port !== null && s.port !== undefined ? String(s.port) : null);
      add("Process ID", s.pid ? String(s.pid) : null);
    }
    if (s.router !== null && s.router !== undefined) {
      add("Type", s.router ? "Router (many models)" : "Single model");
    }
    add("Started", s.state === "running" ? s.started_at : null);
    if (s.error && !["not_found", "failed"].includes(s.state)) add("Last error", s.error);
    if (details.children.length) parts.push(details);

    const buttons = el("p", { class: "ls-actions" });
    if (["stopped", "failed"].includes(s.state)) {
      buttons.append(
        el("button", {
          type: "button",
          "data-focus-key": "server-start",
          text: isExternal() ? "Connect" : "Start llama-server",
          onclick: startServer,
        })
      );
    }
    if (s.state === "running" || (s.state === "failed" && isExternal())) {
      buttons.append(
        el("button", {
          type: "button",
          "data-focus-key": "server-restart",
          text: isExternal() ? "Reconnect" : "Restart llama-server",
          onclick: restartServer,
        })
      );
    }
    if (buttons.children.length) parts.push(buttons);
    replace($("ls-server"), parts);
  }

  function guidance(s) {
    const p = (...children) => el("p", {}, ...children);
    switch (s.state) {
      case "not_started":
        return [p("The plugin has not finished starting up yet.")];
      case "not_found":
        return [
          p(s.error || "llama-server was not found."),
          p(
            "Install llama.cpp, which provides llama-server: on macOS run ",
            code("brew install llama.cpp"),
            ", then restart Datasette. Or set the ",
            code("path"),
            " option in the datasette-llama-server plugin configuration to the location of an existing llama-server binary."
          ),
        ];
      case "stopped":
        return [
          p(
            isExternal()
              ? "Not connected to the external llama-server."
              : "llama-server is not running. It starts automatically the first time a prompt is sent to one of its models."
          ),
        ];
      case "starting":
        return [p("Starting llama-server. This usually takes a few seconds.")];
      case "stopping":
        return [p("Stopping llama-server...")];
      case "failed":
        return [
          p(s.error || "llama-server failed."),
          p("Check the server log below for details, fix the problem, then start it again."),
        ];
      case "running":
        return [];
      default:
        return s.error ? [p(s.error)] : [];
    }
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
    if (disk.free === null || disk.free === undefined) {
      box.textContent = disk.error ? "Could not measure free disk space: " + disk.error : "";
      return;
    }
    replace(
      box,
      el("strong", { text: formatBytes(disk.free) + " free" }),
      " of " + formatBytes(disk.total) + " on the volume holding the Hugging Face cache ",
      code(disk.cache_dir),
      disk.cache_exists ? "" : " (not created yet)",
      isExternal() ? ". This is measured on the Datasette machine, which may not be where the external server keeps its models." : "."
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
          "This llama-server was started with a single model rather than in router mode, so models cannot be installed, loaded, unloaded or deleted from this page. You can still enable its model for Datasette Agent. To manage models here, run llama-server without a model argument."
        )
      );
    } else {
      router.hidden = true;
      router.replaceChildren();
    }

    const note = $("ls-agent-note");
    const enabled = status.enabled_models || [];
    const agent = status.agent || {};
    const parts = [];
    if (enabled.length) {
      const picker = agent.installed && agent.url
        ? el("a", { href: agent.url, text: "Datasette Agent" })
        : "Datasette Agent";
      parts.push(
        el(
          "p",
          {},
          "Enabled models appear in ",
          picker,
          "'s model picker, with ids starting ",
          code("llama-server/"),
          "."
        )
      );
    } else {
      parts.push(el("p", {}, "Enable a model to make it available to Datasette Agent and other LLM tools."));
    }
    parts.push(
      el(
        "p",
        { class: "ls-muted" },
        "The first prompt after a restart takes longer, because llama-server and the model have to start."
      )
    );
    replace(note, parts);
  }

  function renderInstallAvailability() {
    const unavailable = $("ls-install-unavailable");
    const body = $("ls-install-body");
    let message = null;
    if (isPlainServer()) {
      message = "Installing models needs llama-server in router mode.";
    } else if (status.state === "not_found") {
      message = "Install llama-server first (see above).";
    }
    unavailable.hidden = !message;
    unavailable.textContent = message || "";
    body.hidden = Boolean(message);
  }

  function statusCell(model) {
    const cell = el("td", {});
    if (model.missing) {
      cell.append(
        badge("missing", "bad"),
        el("span", {
          class: "ls-sub",
          text: "Enabled, but llama-server does not list it. Its files may have been deleted.",
        })
      );
      return cell;
    }
    if (model.status === null || model.status === undefined) {
      cell.append(el("span", { class: "ls-muted", text: "unknown until llama-server is running" }));
      return cell;
    }
    const progress = model.progress;
    if (model.status === "downloading") {
      const done = progress ? progress.done : 0;
      const total = progress ? progress.total : 0;
      const pct = total ? Math.floor((done / total) * 100) : null;
      const label = "Downloading " + model.id;
      cell.append(
        el("span", { text: "Downloading" }),
        total
          ? el("progress", { max: total, value: done, "aria-label": label })
          : el("progress", { "aria-label": label }),
        el("span", {
          class: "ls-sub",
          text: total
            ? formatBytes(done) + " of " + formatBytes(total) + " (" + pct + "%)"
            : "starting download",
        })
      );
    } else if (model.status === "incomplete") {
      cell.append(badge("paused", "warn"));
      if (progress && progress.total) {
        cell.append(
          el("span", {
            class: "ls-sub",
            text: formatBytes(progress.done) + " of " + formatBytes(progress.total),
          })
        );
      } else {
        cell.append(el("span", { class: "ls-sub", text: "Download incomplete" }));
      }
    } else if (model.status === "loading") {
      cell.append(el("span", { class: "ls-loading", text: "Loading" }));
    } else if (model.status === "loaded") {
      cell.append(badge("loaded", "good"));
    } else if (model.status === "unloaded") {
      cell.append(el("span", { text: "Not loaded" }));
    } else {
      cell.append(el("span", { text: model.status }));
    }
    if (model.failed) {
      cell.append(
        el("span", {
          class: "ls-sub",
          text:
            "Failed to load" +
            (model.exit_code !== null && model.exit_code !== undefined
              ? " (exit code " + model.exit_code + ")"
              : "") +
            ". See the server log.",
        })
      );
    }
    return cell;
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
    const buttons = [];
    const button = (label, key, onclick, extra) =>
      el("button", {
        type: "button",
        text: label,
        "data-focus-key": key + ":" + model.id,
        "aria-label": label + " " + model.id,
        onclick,
        ...(extra || {}),
      });
    if (model.missing) {
      return buttons;
    }
    if (status.state !== "running" || isPlainServer()) return buttons;
    switch (model.status) {
      case "downloading":
        buttons.push(
          button("Pause", "pause", () =>
            action("unload", { model: model.id }, "Paused download of " + model.id + ".")
          )
        );
        break;
      case "incomplete":
        buttons.push(
          button("Resume", "resume", () =>
            action("install", { model: model.id }, "Resumed download of " + model.id + ".")
          )
        );
        break;
      case "loaded":
        buttons.push(
          button("Unload", "unload", () =>
            action("unload", { model: model.id }, "Unloaded " + model.id + ".")
          )
        );
        break;
      case "unloaded":
      case "sleeping":
        buttons.push(
          button("Load", "load", () => {
            announce("Loading " + model.id + "...");
            return action("load", { model: model.id }, "Loaded " + model.id + ".");
          })
        );
        break;
    }
    if (model.status !== "loading" && model.can_remove !== false) {
      buttons.push(button("Delete", "delete", () => deleteModel(model)));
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

  function renderModels() {
    const container = $("ls-models");
    const running = status.state === "running";
    const enabled = new Set(status.enabled_models || []);
    const rows = (status.models || []).map((m) => ({ ...m, enabled: enabled.has(m.id) }));
    const listed = new Set(rows.map((m) => m.id));
    for (const id of enabled) {
      if (listed.has(id)) continue;
      if (running && status.models_loaded) {
        rows.push({ id, enabled: true, missing: true });
      } else {
        rows.push({ id, enabled: true, status: null });
      }
    }
    const intro = [];
    if (!running) {
      intro.push(
        el("p", {
          class: "ls-muted",
          text:
            status.state === "starting"
              ? "The model list appears once llama-server is running."
              : "Start llama-server to see the models in the Hugging Face cache.",
        })
      );
    }
    if (status.models_error) {
      intro.push(el("p", { class: "ls-error", text: "Could not list models: " + status.models_error }));
    }
    if (!rows.length) {
      if (running) intro.push(el("p", { text: "No models installed yet. Install one below." }));
      replace(container, intro);
      return;
    }

    const tbody = el("tbody");
    for (const model of rows) {
      const nameCell = el(
        "td",
        {},
        el("span", { class: "ls-model-id", text: model.id }),
        el("span", { class: "ls-sub", text: "llama-server/" + model.id })
      );
      const badges = [];
      if (!model.missing) {
        const tb = toolBadge(model);
        if (tb) badges.push(tb);
      }
      if (model.vision) badges.push(badge("vision"));
      if (badges.length) nameCell.append(el("div", {}, ...badges));

      const checkboxId = "ls-enable-" + btoa(unescape(encodeURIComponent(model.id))).replace(/[^A-Za-z0-9]/g, "");
      const checkbox = el("input", {
        type: "checkbox",
        id: checkboxId,
        checked: Boolean(model.enabled),
        "data-focus-key": "enable:" + model.id,
        onchange: (event) => {
          const on = event.target.checked;
          action(
            on ? "enable" : "disable",
            { model: model.id },
            (on ? "Enabled " : "Disabled ") + model.id + (on ? " for Datasette Agent." : ".")
          );
        },
      });
      const enableCell = el(
        "td",
        {},
        checkbox,
        " ",
        el("label", { for: checkboxId, text: model.enabled ? "Enabled" : "Enable" })
      );
      if (model.enabled && model.usable === false) {
        enableCell.append(el("span", { class: "ls-sub", text: "Available once the download finishes" }));
      }

      tbody.append(
        el(
          "tr",
          {},
          nameCell,
          statusCell(model),
          el("td", { text: formatBytes(model.size) || "" }),
          el("td", {
            text: model.context_length ? Number(model.context_length).toLocaleString() : "",
          }),
          enableCell,
          el("td", { class: "ls-actions" }, ...modelButtons(model))
        )
      );
    }
    const table = el(
      "table",
      { class: "ls-models" },
      el(
        "thead",
        {},
        el(
          "tr",
          {},
          ["Model", "Status", "Size on disk", "Context", "Datasette Agent", "Actions"].map((h) =>
            el("th", { scope: "col", text: h })
          )
        )
      ),
      tbody
    );
    replace(container, intro, el("div", { class: "ls-table-wrap" }, table));
  }

  // Hugging Face search

  function supportsTools(result) {
    const template = result && result.gguf && result.gguf.chat_template;
    return typeof template === "string" && template.includes("tools");
  }

  async function search(query) {
    const statusLine = $("ls-search-status");
    statusLine.textContent = "Searching Hugging Face...";
    searchResults = null;
    closeQuantPicker();
    replace($("ls-search-results"));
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
    const showAll = $("ls-show-all").checked;
    const withTools = searchResults.filter(supportsTools);
    const shown = showAll ? searchResults : withTools;
    const hidden = searchResults.length - withTools.length;
    let summary = shown.length + " model" + (shown.length === 1 ? "" : "s");
    if (!showAll && hidden) {
      summary += ", " + hidden + " hidden without tool calling support";
    }
    $("ls-search-status").textContent = searchResults.length ? summary + "." : "No GGUF models found.";
    const installed = new Set((status && status.models ? status.models : []).map((m) => repoOf(m.id).toLowerCase()));
    const list = el("ul", { class: "ls-results" });
    for (const result of shown) {
      const gguf = result.gguf || {};
      const facts = [];
      if (typeof gguf.total === "number") facts.push(formatCount(gguf.total) + " parameters");
      if (typeof gguf.architecture === "string") facts.push(gguf.architecture);
      if (typeof gguf.context_length === "number") facts.push(Number(gguf.context_length).toLocaleString() + " context");
      if (typeof result.downloads === "number") facts.push(formatCount(result.downloads) + " downloads");
      if (typeof result.likes === "number") facts.push(formatCount(result.likes) + " likes");
      if (typeof result.pipeline_tag === "string") facts.push(result.pipeline_tag);
      const badges = [];
      if (supportsTools(result)) badges.push(badge("tool calling", "good"));
      else badges.push(badge("no tool calling support", "warn"));
      if (result.gated) badges.push(badge("gated: needs HF_TOKEN in Datasette's environment", "warn"));
      if (installed.has(result.id.toLowerCase())) badges.push(badge("installed"));
      const selected = quantChoice && quantChoice.repo === result.id;
      list.append(
        el(
          "li",
          { class: selected ? "ls-selected" : null },
          el("a", { href: HF + "/" + hfRepoPath(result.id), class: "ls-model-id", text: result.id, target: "_blank", rel: "noopener noreferrer" }),
          " ",
          el("button", {
            type: "button",
            text: "Choose quantization",
            "aria-label": "Choose quantization for " + result.id,
            "data-focus-key": "choose:" + result.id,
            onclick: () => openQuantPicker(result.id, Boolean(result.gated)),
          }),
          el("div", {}, ...badges),
          facts.length ? el("span", { class: "ls-sub", text: facts.join(" · ") }) : null
        )
      );
    }
    replace($("ls-search-results"), list);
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
      const stem = name.replace(/\.gguf$/i, "").replace(SHARD_RE, "");
      let match = stem.match(QUANT_RE);
      if (!match && parts.length > 1) {
        match = parts[parts.length - 2].match(QUANT_RE);
      }
      const quant = (match ? match[1] : stem).toUpperCase();
      if (!quants.has(quant)) quants.set(quant, { quant, size: 0, files: 0 });
      const entry = quants.get(quant);
      entry.size += size;
      entry.files += 1;
    }
    mmproj.sort((a, b) => a.path.localeCompare(b.path));
    return {
      quants: [...quants.values()].sort((a, b) => a.size - b.size),
      mmproj,
    };
  }

  function closeQuantPicker() {
    quantChoice = null;
    const picker = $("ls-quant-picker");
    picker.hidden = true;
    picker.replaceChildren();
  }

  async function openQuantPicker(repo, gated) {
    const picker = $("ls-quant-picker");
    quantChoice = { repo, gated, quants: [], mmproj: [], selected: null };
    picker.hidden = false;
    replace(picker, el("p", { "aria-live": "polite", text: "Listing files in " + repo + "..." }));
    if (searchResults) renderSearchResults();
    picker.scrollIntoView({ block: "nearest" });
    let files;
    try {
      const response = await fetch(HF + "/api/models/" + hfRepoPath(repo) + "/tree/main?recursive=true");
      if (!response.ok) throw new Error("HTTP " + response.status);
      files = await response.json();
      if (!Array.isArray(files)) throw new Error("unexpected response");
    } catch (ex) {
      replace(picker, el("p", { class: "ls-error", text: "Could not list files for " + repo + ": " + ex.message }));
      return;
    }
    if (!quantChoice || quantChoice.repo !== repo) return;
    const grouped = groupQuants(files);
    quantChoice.quants = grouped.quants;
    quantChoice.mmproj = grouped.mmproj;
    if (!grouped.quants.length) {
      replace(picker, el("p", { text: "No GGUF model files found in " + repo + "." }));
      return;
    }
    const preferred = grouped.quants.find((q) => q.quant === DEFAULT_QUANT) || grouped.quants[0];
    quantChoice.selected = preferred.quant;

    const installedIds = new Set((status && status.models ? status.models : []).map((m) => m.id.toUpperCase()));
    const list = el("div", { class: "ls-quant-list" });
    grouped.quants.forEach((q, i) => {
      const id = "ls-quant-" + i;
      const extra = [];
      if (q.files > 1) extra.push(q.files + " files");
      if (q.quant === DEFAULT_QUANT) extra.push("llama-server's default");
      if (installedIds.has((repo + ":" + q.quant).toUpperCase())) extra.push("installed");
      list.append(
        el(
          "label",
          { for: id },
          el("input", {
            type: "radio",
            name: "ls-quant",
            id,
            value: q.quant,
            checked: q.quant === preferred.quant,
            onchange: () => {
              quantChoice.selected = q.quant;
              updateQuantWarning();
            },
          }),
          " ",
          el("code", { text: q.quant }),
          " ",
          formatBytes(q.size),
          extra.length ? el("span", { class: "ls-muted", text: " (" + extra.join(", ") + ")" }) : null
        )
      );
    });

    const children = [
      el("h3", {}, "Install ", el("span", { class: "ls-model-id", text: repo })),
      el("fieldset", {}, el("legend", { text: "Quantization" }), list),
    ];
    if (grouped.mmproj.length) {
      children.push(
        el("p", {
          class: "ls-muted",
          text:
            "This model can read images. llama-server also downloads its vision projector (" +
            grouped.mmproj[0].path + ", " + formatBytes(grouped.mmproj[0].size) + "), included in the total below.",
        })
      );
    }
    if (gated) {
      children.push(
        el("p", {
          class: "ls-warning",
          text: "This repository is gated: accept its terms on Hugging Face and set HF_TOKEN in the environment Datasette runs in, or the download will fail.",
        })
      );
    }
    children.push(
      el("p", { id: "ls-quant-total" }),
      el("p", { id: "ls-quant-warning", class: "ls-warning", role: "alert" }),
      el(
        "p",
        { class: "ls-actions" },
        el("button", { type: "button", id: "ls-quant-install", text: "Install", onclick: installChosen }),
        el("button", { type: "button", text: "Cancel", onclick: () => { closeQuantPicker(); if (searchResults) renderSearchResults(); } })
      )
    );
    replace(picker, children);
    updateQuantWarning();
    const checked = picker.querySelector('input[type="radio"]:checked');
    if (checked) checked.focus({ preventScroll: true });
    picker.scrollIntoView({ block: "nearest" });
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
    totalLine.textContent =
      "Download: " + formatBytes(chosen.total) + " as " + quantChoice.repo + ":" + chosen.quant.quant;
    const free = tooBig(chosen.total);
    warning.textContent =
      free === null
        ? ""
        : "Not enough disk space: this download needs " + formatBytes(chosen.total) +
          " but only " + formatBytes(free) + " is free on the volume holding the Hugging Face cache.";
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

  $("ls-show-all").addEventListener("change", () => {
    if (searchResults) renderSearchResults();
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
