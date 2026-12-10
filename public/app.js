"use strict";

const API_BASE = `${window.location.origin}/api/v1`;
const API_ROOT = window.location.origin;

const PRESET_PROMPTS = {
  fact: "What is the speed of light in vacuum in km/s?",
  code: "Write a clean Python async context manager with retry backoff and unit test example.",
  arch: "Analyze and compare event-driven microservices vs modular monolith architecture trade-offs for a multi-tenant AI gateway.",
  pii: "Contact john.doe@example.com or call 555-234-5678 using key sk-testsecret1234567890 to reset the account.",
};

const BYOK_STORAGE_KEYS = {
  google: { storage: "qchat_key_google", header: "X-Google-Key", inputId: "key-google" },
  groq: { storage: "qchat_key_groq", header: "X-Groq-Key", inputId: "key-groq" },
  openrouter: { storage: "qchat_key_openrouter", header: "X-OpenRouter-Key", inputId: "key-openrouter" },
  huggingface: { storage: "qchat_key_hf", header: "X-HF-Key", inputId: "key-hf" },
};

let cachedModels = [];
let cachedTemplates = [];
let activeSessionId = null;
let chatHistory = [];
let chatAbortController = null;
let codeBlockCounter = 0;
let metricsRefreshTimer = null;

function getStoredApiKey() {
  return window.sessionStorage.getItem("qchat_api_key") || "";
}

function buildHeaders(includeJson = false) {
  const headers = {};
  if (includeJson) headers["Content-Type"] = "application/json";
  const key = getStoredApiKey().trim();
  if (key) headers["X-API-Key"] = key;

  for (const cfg of Object.values(BYOK_STORAGE_KEYS)) {
    const val = (window.sessionStorage.getItem(cfg.storage) || "").trim();
    if (val) headers[cfg.header] = val;
  }
  return headers;
}

function clearElement(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
}

function setStatus(elementId, message, isError = false) {
  const el = document.getElementById(elementId);
  if (!el) return;
  el.textContent = message;
  el.classList.toggle("error", isError);
}

/* ============================
 * COPY BUTTONS (Invoker + Fallback)
 * ============================ */
const copyTimers = new WeakMap();
let lastCopyAnnouncement = "";

function legacyCopy(text) {
  const previousFocus = document.activeElement;
  const field = Object.assign(document.createElement("textarea"), { value: text });
  field.setAttribute("readonly", "");
  field.className = "sr-only";
  document.body.append(field);
  field.select();
  try {
    return document.execCommand("copy");
  } finally {
    field.remove();
    previousFocus?.focus({ preventScroll: true });
  }
}

function reportCopy(button, ok) {
  const tip = button.nextElementSibling;
  if (!tip) return;
  clearTimeout(copyTimers.get(button));
  button.removeAttribute("data-copied");
  button.removeAttribute("data-failed");

  let message = ok ? "Copied" : "Copy failed";
  if (message === lastCopyAnnouncement) message += "\u00A0";
  lastCopyAnnouncement = message;

  tip.textContent = "";
  void button.offsetWidth;
  button.setAttribute(ok ? "data-copied" : "data-failed", "");
  requestAnimationFrame(() => {
    tip.textContent = message;
  });

  copyTimers.set(
    button,
    setTimeout(() => {
      button.removeAttribute("data-copied");
      button.removeAttribute("data-failed");
      tip.textContent = "";
    }, 2000),
  );
}

async function performCopy(button, target) {
  const text = target.matches("input, textarea") ? target.value : target.innerText.trim();
  if (!text) return;
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text);
    } else if (!legacyCopy(text)) {
      throw new Error("Copy failed");
    }
    reportCopy(button, true);
  } catch {
    if (legacyCopy(text)) reportCopy(button, true);
    else reportCopy(button, false);
  }
}

document.addEventListener(
  "command",
  (event) => {
    if (event.command === "--copy" && event.target) {
      performCopy(event.source, event.target);
    }
  },
  true,
);

if (!("CommandEvent" in window)) {
  document.addEventListener("click", (event) => {
    if (event.defaultPrevented) return;
    const button = event.target.closest('button[command="--copy"]');
    if (!button) return;
    const target = document.getElementById(button.getAttribute("commandfor") || "");
    if (target) performCopy(button, target);
  });
}

/* ============================
 * TAB WORKSPACE
 * ============================ */
const tabButtons = Array.from(document.querySelectorAll('[role="tab"]'));
const tabPanels = new Map([
  ["tab-btn-chat", document.getElementById("panel-chat")],
  ["tab-btn-lab", document.getElementById("panel-lab")],
  ["tab-btn-providers", document.getElementById("panel-providers")],
  ["tab-btn-metrics", document.getElementById("panel-metrics")],
  ["tab-btn-models", document.getElementById("panel-models")],
]);

function activateTab(selectedBtn) {
  for (const btn of tabButtons) {
    const isSelected = btn === selectedBtn;
    btn.setAttribute("aria-selected", String(isSelected));
    btn.toggleAttribute("focusgroupstart", isSelected);

    const panel = tabPanels.get(btn.id);
    if (panel) {
      panel.hidden = !isSelected;
      if (isSelected) panel.setAttribute("tabindex", "0");
      else panel.removeAttribute("tabindex");
    }
  }
  selectedBtn.scrollIntoView({ block: "nearest", inline: "nearest" });

  if (selectedBtn.id === "tab-btn-providers") loadProvidersStatus();
  else if (selectedBtn.id === "tab-btn-metrics") loadMetrics();
  else if (selectedBtn.id === "tab-btn-models") loadModels();
}

tabButtons.forEach((btn, idx) => {
  btn.addEventListener("click", () => activateTab(btn));
  btn.addEventListener("keydown", (e) => {
    if (Object.hasOwn(HTMLElement.prototype, "focusGroup")) return;
    let targetIdx = null;
    if (e.key === "ArrowRight") targetIdx = (idx + 1) % tabButtons.length;
    else if (e.key === "ArrowLeft") targetIdx = (idx - 1 + tabButtons.length) % tabButtons.length;
    else if (e.key === "Home") targetIdx = 0;
    else if (e.key === "End") targetIdx = tabButtons.length - 1;
    if (targetIdx !== null) {
      e.preventDefault();
      tabButtons[targetIdx].focus();
    }
  });
});

/* ============================
 * HEALTH, MODELS & TEMPLATES
 * ============================ */
async function checkHealth() {
  const statusEl = document.getElementById("health-status");
  const dot = document.getElementById("status-dot");
  const apiKeyBar = document.getElementById("api-key-bar");
  try {
    const res = await fetch(`${API_ROOT}/health`);
    if (!res.ok) {
      statusEl.textContent = "Gateway degraded";
      dot.className = "status-dot error";
      return { auth_required: false };
    }
    const data = await res.json();
    const byokLive = Object.entries(BYOK_STORAGE_KEYS)
      .filter(([, cfg]) => (window.sessionStorage.getItem(cfg.storage) || "").trim())
      .map(([name]) => name);
    const live = Array.from(new Set([...(data.live_providers || []), ...byokLive]));
    const openCircuits = (data.open_circuits || []).length;

    let label = live.length > 0 ? `Online (${live.join(", ")})` : "Online (Mock Mode)";
    if (openCircuits > 0) label += ` · ${openCircuits} open circuit`;
    statusEl.textContent = label;
    dot.className = openCircuits > 0 ? "status-dot" : "status-dot healthy";
    if (apiKeyBar) apiKeyBar.hidden = !data.auth_required;
    return data;
  } catch {
    statusEl.textContent = "Gateway unreachable";
    dot.className = "status-dot error";
    return { auth_required: false };
  }
}

async function fetchModels() {
  const res = await fetch(`${API_BASE}/models`, { headers: buildHeaders(false) });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  cachedModels = await res.json();
  return cachedModels;
}

async function populateModelSelects() {
  const targets = [
    { id: "chat-model", defaultLabel: "Auto-Route (Smart Router)" },
    { id: "preferred-model", defaultLabel: "Auto-Route (Smart Router)" },
    { id: "shadow-model", defaultLabel: "Auto-Pick Runner-Up" },
  ];
  try {
    const models = await fetchModels();
    for (const cfg of targets) {
      const sel = document.getElementById(cfg.id);
      if (!sel) continue;
      const prevVal = sel.value;
      clearElement(sel);
      const first = document.createElement("option");
      first.value = "";
      first.textContent = cfg.defaultLabel;
      sel.appendChild(first);

      for (const m of models) {
        const opt = document.createElement("option");
        opt.value = m.id;
        opt.textContent = `${m.display_name} (${m.provider} · ${m.tier})`;
        sel.appendChild(opt);
      }
      if (prevVal && models.some((m) => m.id === prevVal)) sel.value = prevVal;
    }
  } catch (err) {
    setStatus("form-status", `Failed to load models: ${err.message}`, true);
  }
}

async function loadTemplates() {
  const select = document.getElementById("template-select");
  if (!select) return;
  try {
    const res = await fetch(`${API_BASE}/templates`, { headers: buildHeaders(false) });
    if (!res.ok) return;
    cachedTemplates = await res.json();
    clearElement(select);

    const blank = document.createElement("option");
    blank.value = "";
    blank.textContent = "Custom Prompt";
    select.appendChild(blank);

    for (const t of cachedTemplates) {
      const opt = document.createElement("option");
      opt.value = t.id;
      opt.textContent = `${t.name} (${t.category})`;
      select.appendChild(opt);
    }
  } catch {
    // Non-fatal
  }
}

function applyTemplateVariables(template) {
  const varsBox = document.getElementById("template-vars-box");
  const promptInput = document.getElementById("prompt-input");
  const policySelect = document.getElementById("routing-policy");

  if (!template) {
    varsBox.hidden = true;
    clearElement(varsBox);
    return;
  }

  if (template.default_policy && policySelect) {
    policySelect.value = template.default_policy;
  }

  const vars = template.variables || [];
  clearElement(varsBox);
  if (vars.length === 0) {
    varsBox.hidden = true;
    promptInput.value = template.content;
    return;
  }

  const values = {};
  const render = () => {
    let out = template.content;
    for (const v of vars) {
      const replacement = values[v] || `{{${v}}}`;
      out = out.replaceAll(`{{${v}}}`, replacement);
    }
    promptInput.value = out;
  };

  for (const v of vars) {
    const wrap = document.createElement("div");
    wrap.className = "field";

    const lbl = document.createElement("label");
    lbl.htmlFor = `tpl-var-${v}`;
    lbl.textContent = v;

    const inp = document.createElement("input");
    inp.type = "text";
    inp.id = `tpl-var-${v}`;
    inp.placeholder = `Enter ${v}`;
    inp.addEventListener("input", () => {
      values[v] = inp.value;
      render();
    });

    wrap.append(lbl, inp);
    varsBox.appendChild(wrap);
  }
  varsBox.hidden = false;
  render();
}

/* ============================
 * SAFE MESSAGE CONTENT RENDERER
 * ============================ */
function createCopyIconSvg() {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("width", "16");
  svg.setAttribute("height", "16");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("fill", "none");
  svg.setAttribute("stroke", "currentColor");
  svg.setAttribute("stroke-width", "2");
  svg.setAttribute("aria-hidden", "true");

  const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
  rect.setAttribute("x", "9");
  rect.setAttribute("y", "9");
  rect.setAttribute("width", "13");
  rect.setAttribute("height", "13");
  rect.setAttribute("rx", "2");

  const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
  path.setAttribute("d", "M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1");

  svg.append(rect, path);
  return svg;
}

function renderMessageContent(container, text) {
  clearElement(container);
  const parts = String(text || "").split(/```([^\n]*)\n([\s\S]*?)```/g);
  for (let i = 0; i < parts.length; i += 3) {
    const prose = parts[i];
    if (prose && prose.trim()) {
      const p = document.createElement("p");
      p.textContent = prose.trim();
      container.appendChild(p);
    }
    if (i + 2 < parts.length) {
      const codeContent = parts[i + 2];
      const codeId = `code-block-${++codeBlockCounter}`;

      const copyable = document.createElement("div");
      copyable.className = "copyable";

      const copyWrap = document.createElement("span");
      copyWrap.className = "copy";

      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "copy-button";
      btn.setAttribute("command", "--copy");
      btn.setAttribute("commandfor", codeId);
      btn.setAttribute("aria-label", "Copy code block");
      btn.appendChild(createCopyIconSvg());

      const tip = document.createElement("span");
      tip.className = "tip";
      tip.setAttribute("role", "status");

      copyWrap.append(btn, tip);

      const pre = document.createElement("pre");
      pre.setAttribute("tabindex", "0");
      const code = document.createElement("code");
      code.id = codeId;
      code.textContent = codeContent.replace(/\n$/, "");
      pre.appendChild(code);

      copyable.append(copyWrap, pre);
      container.appendChild(copyable);
    }
  }
}

/* ============================
 * TAB 1: CHAT STUDIO
 * ============================ */
function appendChatBubble(role, content, metaText = "") {
  const thread = document.getElementById("chat-thread");
  const empty = document.getElementById("chat-empty");
  if (empty) empty.hidden = true;

  const bubble = document.createElement("article");
  bubble.className = `chat-msg ${role}`;

  const header = document.createElement("div");
  header.className = "chat-msg-header";

  const roleLabel = document.createElement("strong");
  roleLabel.textContent = role === "user" ? "You" : "Assistant";

  const metaEl = document.createElement("span");
  metaEl.className = "mono";
  metaEl.textContent = metaText;

  header.append(roleLabel, metaEl);

  const body = document.createElement("div");
  body.className = "chat-msg-body";
  renderMessageContent(body, content);

  bubble.append(header, body);
  thread.appendChild(bubble);
  thread.scrollTop = thread.scrollHeight;
  return { bubble, body, metaEl };
}

async function refreshSessionsList() {
  const list = document.getElementById("sessions-list");
  clearElement(list);
  try {
    const res = await fetch(`${API_BASE}/sessions`, { headers: buildHeaders(false) });
    if (!res.ok) return;
    const sessions = await res.json();

    if (sessions.length === 0) {
      const hint = document.createElement("p");
      hint.className = "hint";
      hint.textContent = "No saved sessions yet.";
      list.appendChild(hint);
      return;
    }

    for (const s of sessions) {
      const row = document.createElement("div");
      row.className = "session-item";

      const selectBtn = document.createElement("button");
      selectBtn.type = "button";
      selectBtn.className = "session-select-btn";
      if (s.id === activeSessionId) selectBtn.setAttribute("aria-current", "true");

      const title = document.createElement("span");
      title.className = "session-title";
      title.textContent = s.title;

      const meta = document.createElement("span");
      meta.className = "session-meta";
      meta.textContent = `${s.message_count} msgs · ${s.routing_policy}`;

      selectBtn.append(title, meta);
      selectBtn.addEventListener("click", () => loadSession(s.id));

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "session-delete-btn";
      delBtn.setAttribute("aria-label", `Delete ${s.title}`);
      delBtn.textContent = "×";
      delBtn.addEventListener("click", () => deleteSession(s.id));

      row.append(selectBtn, delBtn);
      list.appendChild(row);
    }
  } catch {
    // Non-fatal
  }
}

async function createSessionIfNeeded() {
  if (activeSessionId) return activeSessionId;
  const sysPrompt = document.getElementById("chat-system-prompt").value.trim();
  const policy = document.getElementById("chat-policy").value;
  const pref = document.getElementById("chat-model").value || null;

  const res = await fetch(`${API_BASE}/sessions`, {
    method: "POST",
    headers: buildHeaders(true),
    body: JSON.stringify({
      title: "New Chat",
      system_prompt: sysPrompt,
      preferred_model: pref,
      routing_policy: policy,
    }),
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const data = await res.json();
  activeSessionId = data.id;
  return activeSessionId;
}

async function loadSession(sessionId) {
  try {
    const res = await fetch(`${API_BASE}/sessions/${encodeURIComponent(sessionId)}`, {
      headers: buildHeaders(false),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const sess = await res.json();

    activeSessionId = sess.id;
    document.getElementById("chat-system-prompt").value = sess.system_prompt || "";
    document.getElementById("chat-policy").value = sess.routing_policy || "balanced";
    document.getElementById("chat-model").value = sess.preferred_model || "";

    const thread = document.getElementById("chat-thread");
    clearElement(thread);
    const empty = document.createElement("div");
    empty.id = "chat-empty";
    empty.className = "empty-state";
    empty.hidden = sess.messages.length > 0;
    const p = document.createElement("p");
    p.textContent = "No messages in this session yet.";
    empty.appendChild(p);
    thread.appendChild(empty);

    chatHistory = [];
    for (const m of sess.messages) {
      chatHistory.push({ role: m.role, content: m.content });
      const meta = m.model_used
        ? `${m.model_used} · ${m.latency_ms.toFixed(0)}ms · $${m.cost_estimate.toFixed(6)}`
        : "";
      appendChatBubble(m.role, m.content, meta);
    }
    refreshSessionsList();
  } catch (err) {
    setStatus("chat-status", `Could not load session: ${err.message}`, true);
  }
}

async function deleteSession(sessionId) {
  try {
    await fetch(`${API_BASE}/sessions/${encodeURIComponent(sessionId)}`, {
      method: "DELETE",
      headers: buildHeaders(false),
    });
    if (activeSessionId === sessionId) resetChatUI();
    refreshSessionsList();
  } catch (err) {
    setStatus("chat-status", `Delete failed: ${err.message}`, true);
  }
}

function resetChatUI() {
  activeSessionId = null;
  chatHistory = [];
  const thread = document.getElementById("chat-thread");
  clearElement(thread);
  const empty = document.createElement("div");
  empty.id = "chat-empty";
  empty.className = "empty-state";
  const p = document.createElement("p");
  p.textContent =
    "Start a multi-turn conversation across Google Gemini, Groq, OpenRouter, Hugging Face, or your locally downloaded models.";
  empty.appendChild(p);
  thread.appendChild(empty);
  setStatus("chat-status", "");
}

async function handleChatSubmit(e) {
  e.preventDefault();
  const input = document.getElementById("chat-input");
  const text = input.value.trim();
  if (!text) {
    input.setCustomValidity("Enter a message.");
    input.reportValidity();
    return;
  }
  input.setCustomValidity("");

  const sendBtn = document.getElementById("chat-send-btn");
  const stopBtn = document.getElementById("chat-stop-btn");
  const stream = document.getElementById("chat-stream-toggle").checked;
  const policy = document.getElementById("chat-policy").value;
  const preferredModel = document.getElementById("chat-model").value || null;
  const sysPrompt = document.getElementById("chat-system-prompt").value.trim();

  sendBtn.disabled = true;
  stopBtn.hidden = !stream;
  setStatus("chat-status", stream ? "Streaming response..." : "Routing request...");

  let pushedUserTurn = false;
  try {
    const sessionId = await createSessionIfNeeded();
    appendChatBubble("user", text);
    chatHistory.push({ role: "user", content: text });
    pushedUserTurn = true;
    input.value = "";

    const payloadMessages = [];
    if (sysPrompt) payloadMessages.push({ role: "system", content: sysPrompt });
    payloadMessages.push(...chatHistory);

    const body = {
      messages: payloadMessages,
      session_id: sessionId,
      routing_policy: policy,
      stream,
    };
    if (preferredModel) body.preferred_model = preferredModel;

    if (!stream) {
      const res = await fetch(`${API_BASE}/chat/completions`, {
        method: "POST",
        headers: buildHeaders(true),
        body: JSON.stringify(body),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${res.status}`);
      }
      const data = await res.json();
      const assistantText = data.message.content;
      chatHistory.push({ role: "assistant", content: assistantText });
      appendChatBubble(
        "assistant",
        assistantText,
        `${data.selected_model} · ${data.latency_ms.toFixed(0)}ms · $${data.estimated_cost.toFixed(6)}`,
      );
      setStatus("chat-status", `Completed via ${data.selected_model}.`);
    } else {
      chatAbortController = new AbortController();
      const res = await fetch(`${API_BASE}/chat/completions`, {
        method: "POST",
        headers: buildHeaders(true),
        body: JSON.stringify(body),
        signal: chatAbortController.signal,
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${res.status}`);
      }

      const { body: msgBody, metaEl } = appendChatBubble("assistant", "", "connecting...");
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let accumulated = "";
      let selectedModel = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        const frames = buffer.split("\n\n");
        buffer = frames.pop() || "";

        for (const frame of frames) {
          let eventType = "message";
          let dataLine = "";
          for (const line of frame.split("\n")) {
            if (line.startsWith("event:")) eventType = line.slice(6).trim();
            else if (line.startsWith("data:")) dataLine += line.slice(5).trim();
          }
          if (!dataLine) continue;
          const parsed = JSON.parse(dataLine);

          if (eventType === "meta") {
            selectedModel = parsed.selected_model;
            const flags = (parsed.guardrail_flags || []).length
              ? ` · guard:${parsed.guardrail_flags.join(",")}`
              : "";
            metaEl.textContent = `${selectedModel} · ${parsed.intent} (${parsed.complexity})${flags}`;
          } else if (eventType === "delta") {
            accumulated += parsed.content || "";
            renderMessageContent(msgBody, accumulated);
            const thread = document.getElementById("chat-thread");
            thread.scrollTop = thread.scrollHeight;
          } else if (eventType === "done") {
            metaEl.textContent = `${selectedModel} · ${parsed.latency_ms.toFixed(0)}ms · ${parsed.tokens_per_second} tok/s · $${parsed.estimated_cost.toFixed(6)}`;
            setStatus("chat-status", `Streamed via ${selectedModel}.`);
          } else if (eventType === "error") {
            throw new Error(parsed.error || "Stream failed");
          }
        }
      }
      if (accumulated) chatHistory.push({ role: "assistant", content: accumulated });
    }

    refreshSessionsList();
    checkHealth();
  } catch (err) {
    if (err.name === "AbortError") {
      setStatus("chat-status", "Generation stopped.");
    } else {
      if (pushedUserTurn && chatHistory.length && chatHistory[chatHistory.length - 1].role === "user") {
        chatHistory.pop();
        input.value = text;
      }
      setStatus("chat-status", `Chat failed: ${err.message}`, true);
    }
  } finally {
    chatAbortController = null;
    sendBtn.disabled = false;
    stopBtn.hidden = true;
  }
}

/* ============================
 * TAB 2: ROUTING & ARENA LAB
 * ============================ */
function renderScoreBreakdown(scores) {
  const container = document.getElementById("score-breakdown");
  clearElement(container);

  for (const c of scores || []) {
    const row = document.createElement("div");
    row.className = `score-row${c.selected ? " selected" : ""}`;

    const top = document.createElement("div");
    top.className = "score-row-top";

    const title = document.createElement("strong");
    title.className = "mono";
    title.textContent = `${c.selected ? "★ " : ""}${c.model_id}`;

    const scoreBadge = document.createElement("span");
    scoreBadge.className = "mono";
    scoreBadge.textContent = `Total: ${c.total_score.toFixed(3)} · ${c.circuit_state.toUpperCase()}`;

    top.append(title, scoreBadge);

    const progress = document.createElement("progress");
    progress.className = "score-progress";
    progress.max = 100;
    progress.value = Math.max(5, Math.min(100, Math.round(c.total_score * 80)));
    progress.setAttribute("aria-label", `${c.model_id} routing score ${c.total_score.toFixed(3)}`);

    const sub = document.createElement("div");
    sub.className = "score-sub";
    sub.textContent = `${c.provider} (${c.tier}) · Cap ${c.capability_score.toFixed(2)} · Speed ${c.speed_score.toFixed(2)} · Cost ${c.cost_score.toFixed(2)}`;

    row.append(top, progress, sub);
    container.appendChild(row);
  }
}

async function handleAnalyzeSubmit(e) {
  e.preventDefault();
  const promptEl = document.getElementById("prompt-input");
  const prompt = promptEl.value.trim();
  if (!prompt) {
    promptEl.setCustomValidity("Please enter a prompt.");
    promptEl.reportValidity();
    promptEl.focus();
    setStatus("form-status", "Please enter a prompt before submitting.", true);
    return;
  }
  promptEl.setCustomValidity("");

  const submitBtn = document.getElementById("submit-btn");
  const arenaBtn = document.getElementById("arena-btn");
  const emptyEl = document.getElementById("results-empty");
  const loadingEl = document.getElementById("results-loading");
  const contentEl = document.getElementById("results-content");
  const arenaEl = document.getElementById("arena-content");
  const shadowBox = document.getElementById("shadow-box");

  setStatus("form-status", "Analyzing prompt and executing...");
  submitBtn.disabled = true;
  arenaBtn.disabled = true;
  emptyEl.hidden = true;
  contentEl.hidden = true;
  arenaEl.hidden = true;
  shadowBox.hidden = true;
  loadingEl.hidden = false;

  try {
    const maxTokens = parseInt(document.getElementById("max-tokens").value, 10) || 1024;
    const temperature = parseFloat(document.getElementById("temperature").value);
    const preferredModel = document.getElementById("preferred-model").value;
    const routingPolicy = document.getElementById("routing-policy").value;
    const guardrailsMode = document.getElementById("guardrails-mode").value;
    const maxCostRaw = document.getElementById("max-cost").value.trim();
    const semanticCache = document.getElementById("semantic-cache").checked;
    const shadowMode = document.getElementById("shadow-mode").checked;
    const shadowModel = document.getElementById("shadow-model").value;

    const payload = {
      prompt,
      routing_policy: routingPolicy,
      guardrails_mode: guardrailsMode,
      max_tokens: maxTokens,
      temperature: Number.isNaN(temperature) ? 0.7 : temperature,
      semantic_cache: semanticCache,
      shadow_mode: shadowMode,
    };
    if (preferredModel) payload.preferred_model = preferredModel;
    if (maxCostRaw) payload.max_cost_usd = parseFloat(maxCostRaw);
    if (shadowMode && shadowModel) payload.shadow_model = shadowModel;

    const res = await fetch(`${API_BASE}/routing/analyze`, {
      method: "POST",
      headers: buildHeaders(true),
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const errBody = await res.json().catch(() => ({}));
      throw new Error(errBody.detail || `HTTP ${res.status}`);
    }
    const data = await res.json();

    document.getElementById("res-model").textContent = data.selected_model;
    document.getElementById("res-strategy").textContent = data.strategy_used;
    document.getElementById("res-latency").textContent = `${data.latency_ms.toFixed(1)} ms (${data.tokens_per_second} tok/s)`;
    document.getElementById("res-cost").textContent = `$${data.estimated_cost.toFixed(6)}`;
    document.getElementById("res-tokens").textContent = `${data.prompt_tokens} / ${data.completion_tokens}`;

    let modeLabel = data.is_mock ? "Mock" : "Live";
    if (data.cache_hit) {
      const sim = data.cache_type === "semantic" ? ` (${(data.cache_similarity * 100).toFixed(0)}%)` : "";
      modeLabel = `${data.cache_type.toUpperCase()} CACHE${sim}`;
    }
    if ((data.guardrail_flags || []).length > 0) {
      modeLabel += ` · Redacted(${data.redacted_count}): ${data.guardrail_flags.join(",")}`;
    }
    if (data.fallback_triggered) {
      modeLabel += ` · Fallback from ${data.fallback_from}`;
    }

    document.getElementById("res-mode").textContent = modeLabel;
    document.getElementById("res-text").textContent = data.response_text || "(Empty response)";

    renderScoreBreakdown(data.candidate_scores);

    if (data.shadow_comparison) {
      const s = data.shadow_comparison;
      document.getElementById("shadow-meta").textContent =
        `${s.model_id} · ${s.latency_ms.toFixed(1)} ms · $${s.estimated_cost.toFixed(6)}`;
      document.getElementById("shadow-text").textContent = s.response_text;
      shadowBox.hidden = false;
    }

    contentEl.hidden = false;
    setStatus("form-status", `Executed via ${data.selected_model}.`);
    checkHealth();
  } catch (err) {
    emptyEl.hidden = false;
    setStatus("form-status", `Request failed: ${err.message}`, true);
  } finally {
    loadingEl.hidden = true;
    submitBtn.disabled = false;
    arenaBtn.disabled = false;
  }
}

async function handleArenaRun() {
  const promptEl = document.getElementById("prompt-input");
  const prompt = promptEl.value.trim();
  if (!prompt) {
    promptEl.setCustomValidity("Please enter a prompt.");
    promptEl.reportValidity();
    return;
  }

  const submitBtn = document.getElementById("submit-btn");
  const arenaBtn = document.getElementById("arena-btn");
  const emptyEl = document.getElementById("results-empty");
  const loadingEl = document.getElementById("results-loading");
  const contentEl = document.getElementById("results-content");
  const arenaEl = document.getElementById("arena-content");
  const arenaGrid = document.getElementById("arena-grid");

  setStatus("form-status", "Running 3-model concurrent Arena benchmark...");
  submitBtn.disabled = true;
  arenaBtn.disabled = true;
  emptyEl.hidden = true;
  contentEl.hidden = true;
  arenaEl.hidden = true;
  loadingEl.hidden = false;

  try {
    const maxTokens = parseInt(document.getElementById("max-tokens").value, 10) || 512;
    const temperature = parseFloat(document.getElementById("temperature").value);
    const guardrailsMode = document.getElementById("guardrails-mode").value;

    const res = await fetch(`${API_BASE}/routing/arena`, {
      method: "POST",
      headers: buildHeaders(true),
      body: JSON.stringify({
        prompt,
        max_tokens: maxTokens,
        temperature: Number.isNaN(temperature) ? 0.7 : temperature,
        guardrails_mode: guardrailsMode,
      }),
    });
    if (!res.ok) {
      const errBody = await res.json().catch(() => ({}));
      throw new Error(errBody.detail || `HTTP ${res.status}`);
    }
    const data = await res.json();

    document.getElementById("arena-fastest").textContent = `Fastest: ${data.fastest_model || "—"}`;
    document.getElementById("arena-cheapest").textContent = `Cheapest: ${data.cheapest_model || "—"}`;

    clearElement(arenaGrid);
    for (const r of data.results || []) {
      const card = document.createElement("article");
      card.className = "arena-card";

      const top = document.createElement("div");
      top.className = "badge-row";

      const modelName = document.createElement("strong");
      modelName.className = "mono";
      modelName.textContent = r.model_id;

      const stats = document.createElement("span");
      stats.className = "badge";
      stats.textContent = `${r.latency_ms.toFixed(1)} ms · ${r.tokens_per_second} tok/s · $${r.estimated_cost.toFixed(6)}`;

      top.append(modelName, stats);

      const pre = document.createElement("pre");
      pre.className = "response-text";
      pre.textContent = r.response_text;

      card.append(top, pre);
      arenaGrid.appendChild(card);
    }

    arenaEl.hidden = false;
    setStatus("form-status", `Arena completed across ${data.results.length} models.`);
  } catch (err) {
    emptyEl.hidden = false;
    setStatus("form-status", `Arena failed: ${err.message}`, true);
  } finally {
    loadingEl.hidden = true;
    submitBtn.disabled = false;
    arenaBtn.disabled = false;
  }
}

async function handleSaveTemplate() {
  const nameEl = document.getElementById("new-template-name");
  const content = document.getElementById("prompt-input").value.trim();
  const name = nameEl.value.trim();
  const policy = document.getElementById("routing-policy").value;

  if (!name || content.length < 5) {
    setStatus("form-status", "Enter both a template name and a prompt (5+ chars) to save.", true);
    return;
  }

  try {
    const res = await fetch(`${API_BASE}/templates`, {
      method: "POST",
      headers: buildHeaders(true),
      body: JSON.stringify({
        name,
        category: "custom",
        description: "User-saved prompt template",
        content,
        default_policy: policy,
      }),
    });
    if (!res.ok) {
      const errBody = await res.json().catch(() => ({}));
      throw new Error(errBody.detail || `HTTP ${res.status}`);
    }
    nameEl.value = "";
    await loadTemplates();
    setStatus("form-status", `Saved template "${name}".`);
  } catch (err) {
    setStatus("form-status", `Could not save template: ${err.message}`, true);
  }
}

/* ============================
 * TAB 3: PROVIDERS & LOCAL
 * ============================ */
async function loadProvidersStatus() {
  const grid = document.getElementById("providers-status-grid");
  clearElement(grid);
  try {
    const res = await fetch(`${API_BASE}/models/providers`, { headers: buildHeaders(false) });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const items = await res.json();

    for (const p of items) {
      const card = document.createElement("div");
      card.className = "overview-card";

      const top = document.createElement("div");
      top.className = "badge-row";

      const title = document.createElement("strong");
      title.textContent = p.provider.toUpperCase();

      const badge = document.createElement("span");
      badge.className = `badge ${p.active ? "ok" : ""}`;
      badge.textContent = p.active ? "ACTIVE" : "MOCK / IDLE";

      top.append(title, badge);

      const countEl = document.createElement("div");
      countEl.className = "overview-label";
      countEl.textContent = `${p.model_count} models · ${p.endpoint_hint}`;

      card.append(top, countEl);
      grid.appendChild(card);
    }
  } catch (err) {
    setStatus("providers-status", `Failed to load providers: ${err.message}`, true);
  }
}

async function handleScanLocalModels(e) {
  e.preventDefault();
  const urlInput = document.getElementById("local-url-input");
  const btn = document.getElementById("scan-local-btn");
  const list = document.getElementById("local-discovered-list");
  const customUrl = urlInput.value.trim() || null;

  btn.disabled = true;
  setStatus("providers-status", "Scanning local Ollama / LM Studio runners...");
  clearElement(list);

  try {
    const res = await fetch(`${API_BASE}/models/local/discover`, {
      method: "POST",
      headers: buildHeaders(true),
      body: JSON.stringify({ local_base_url: customUrl }),
    });
    if (!res.ok) {
      const errBody = await res.json().catch(() => ({}));
      throw new Error(errBody.detail || `HTTP ${res.status}`);
    }
    const data = await res.json();

    if (data.discovered_count === 0) {
      const msg = document.createElement("p");
      msg.className = "hint";
      msg.textContent = "No running local model servers found on Ollama (11434) or LM Studio (1234). Start one and re-scan.";
      list.appendChild(msg);
      setStatus("providers-status", "Scan completed: 0 local models found.");
    } else {
      for (const m of data.models) {
        const badge = document.createElement("div");
        badge.className = "stat-row";
        const name = document.createElement("span");
        name.className = "mono";
        name.textContent = m.id;
        const tier = document.createElement("strong");
        tier.textContent = m.tier.toUpperCase();
        badge.append(name, tier);
        list.appendChild(badge);
      }
      setStatus("providers-status", `Discovered ${data.discovered_count} local downloaded model(s)!`);
    }

    await populateModelSelects();
    await loadProvidersStatus();
    await checkHealth();
  } catch (err) {
    setStatus("providers-status", `Local scan error: ${err.message}`, true);
  } finally {
    btn.disabled = false;
  }
}

async function handleCreateCustomModel(e) {
  e.preventDefault();
  const provider = document.getElementById("custom-provider").value;
  const tier = document.getElementById("custom-tier").value;
  const modelId = document.getElementById("custom-model-id").value.trim();
  const displayName = document.getElementById("custom-display-name").value.trim() || null;
  const cost = parseFloat(document.getElementById("custom-cost").value) || 0.0;
  const baseUrl = document.getElementById("custom-base-url").value.trim() || null;

  if (modelId.length < 2) {
    setStatus("providers-status", "Enter a valid Model ID.", true);
    return;
  }

  try {
    const payload = {
      provider,
      model_id: modelId,
      display_name: displayName,
      tier,
      cost_per_1k_tokens: cost,
    };
    if (baseUrl) payload.base_url = baseUrl;

    const res = await fetch(`${API_BASE}/models/custom`, {
      method: "POST",
      headers: buildHeaders(true),
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const errBody = await res.json().catch(() => ({}));
      throw new Error(errBody.detail || `HTTP ${res.status}`);
    }
    const created = await res.json();
    document.getElementById("custom-model-id").value = "";
    document.getElementById("custom-display-name").value = "";
    setStatus("providers-status", `Registered custom model ${created.id}.`);
    await populateModelSelects();
    await loadProvidersStatus();
  } catch (err) {
    setStatus("providers-status", `Could not add model: ${err.message}`, true);
  }
}

/* ============================
 * TAB 4: OBSERVABILITY & SVG CHART
 * ============================ */
function createOverviewCard(label, valueText) {
  const card = document.createElement("div");
  card.className = "overview-card";
  const value = document.createElement("div");
  value.className = "overview-value";
  value.textContent = valueText;
  const lbl = document.createElement("div");
  lbl.className = "overview-label";
  lbl.textContent = label;
  card.append(value, lbl);
  return card;
}

function renderLatencyChart(perModelStats) {
  const wrap = document.getElementById("metrics-chart-wrap");
  clearElement(wrap);
  const entries = Object.entries(perModelStats || {});
  if (entries.length === 0) {
    const msg = document.createElement("p");
    msg.className = "hint";
    msg.textContent = "Run requests to populate per-model latency chart.";
    wrap.appendChild(msg);
    return;
  }

  const maxLat = Math.max(...entries.map(([, s]) => s.avg_latency_ms || 1), 1);
  const rowHeight = 36;
  const width = 760;
  const height = entries.length * rowHeight + 20;
  const labelWidth = 240;
  const barMaxWidth = 400;

  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("class", "chart-svg");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", "Average latency per model bar chart");

  entries.forEach(([modelId, stat], idx) => {
    const y = 12 + idx * rowHeight;
    const barW = Math.max(8, Math.round((stat.avg_latency_ms / maxLat) * barMaxWidth));

    const label = document.createElementNS("http://www.w3.org/2000/svg", "text");
    label.setAttribute("x", "4");
    label.setAttribute("y", String(y + 18));
    label.setAttribute("class", "chart-label");
    label.textContent = modelId.split("/").pop().slice(0, 28);

    const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    rect.setAttribute("x", String(labelWidth));
    rect.setAttribute("y", String(y + 4));
    rect.setAttribute("width", String(barW));
    rect.setAttribute("height", "20");
    rect.setAttribute("rx", "5");
    rect.setAttribute("class", "chart-bar");

    const val = document.createElementNS("http://www.w3.org/2000/svg", "text");
    val.setAttribute("x", String(labelWidth + barW + 10));
    val.setAttribute("y", String(y + 18));
    val.setAttribute("class", "chart-value");
    val.textContent = `${stat.avg_latency_ms.toFixed(0)} ms (${stat.requests} req)`;

    svg.append(label, rect, val);
  });

  wrap.appendChild(svg);
}

async function loadMetrics() {
  const overview = document.getElementById("metrics-overview");
  const circuitsGrid = document.getElementById("circuits-grid");
  const perModel = document.getElementById("per-model-stats");
  const tbody = document.getElementById("recent-logs-body");
  const budgetCard = document.getElementById("budget-card");

  setStatus("metrics-status", "Loading telemetry...");
  clearElement(overview);
  clearElement(circuitsGrid);
  clearElement(perModel);
  clearElement(tbody);

  try {
    const res = await fetch(`${API_BASE}/monitoring/metrics`, { headers: buildHeaders(false) });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    setStatus("metrics-status", "");

    overview.append(
      createOverviewCard("Total Requests", data.total_requests.toLocaleString()),
      createOverviewCard("Success Rate", `${(data.success_rate * 100).toFixed(1)}%`),
      createOverviewCard("P50 / P95 Latency", `${data.p50_latency_ms.toFixed(0)} / ${data.p95_latency_ms.toFixed(0)} ms`),
      createOverviewCard("Avg Throughput", `${data.avg_tokens_per_sec.toFixed(1)} tok/s`),
      createOverviewCard("Cache Hit (Sem)", `${(data.cache_hit_rate * 100).toFixed(1)}% (${data.semantic_cache_hits})`),
      createOverviewCard("Fallback Rate", `${(data.fallback_rate * 100).toFixed(1)}%`),
      createOverviewCard("Today Spend", `$${data.daily_spend_usd.toFixed(6)}`),
      createOverviewCard("Total Est. Cost", `$${data.total_cost.toFixed(6)}`),
    );

    if (data.daily_budget_usd && data.daily_budget_usd > 0) {
      const pct = Math.min(100, Math.round((data.daily_spend_usd / data.daily_budget_usd) * 100));
      document.getElementById("budget-label").textContent =
        `$${data.daily_spend_usd.toFixed(4)} / $${data.daily_budget_usd.toFixed(4)} (${pct}%)`;
      document.getElementById("budget-progress").value = pct;
      budgetCard.hidden = false;
    } else {
      budgetCard.hidden = true;
    }

    renderLatencyChart(data.per_model_stats);

    for (const [modelId, cs] of Object.entries(data.circuit_states || {})) {
      const card = document.createElement("div");
      card.className = "circuit-pill-card";

      const row = document.createElement("div");
      row.className = "badge-row";

      const name = document.createElement("strong");
      name.className = "mono";
      name.textContent = modelId.split("/").pop();

      const badge = document.createElement("span");
      const cls = cs.state === "closed" ? "ok" : cs.state === "open" ? "err" : "warn";
      badge.className = `badge ${cls}`;
      badge.textContent = cs.state.toUpperCase();

      row.append(name, badge);

      const meta = document.createElement("span");
      meta.className = "hint";
      meta.textContent = `Failures: ${cs.failure_count}`;

      card.append(row, meta);
      circuitsGrid.appendChild(card);
    }

    const statsEntries = Object.entries(data.per_model_stats || {});
    if (statsEntries.length === 0) {
      const msg = document.createElement("p");
      msg.className = "hint";
      msg.textContent = "No requests logged yet.";
      perModel.appendChild(msg);
    } else {
      for (const [modelId, s] of statsEntries) {
        const card = document.createElement("div");
        card.className = "stat-card";

        const title = document.createElement("strong");
        title.className = "mono";
        title.textContent = modelId;

        const r1 = document.createElement("div");
        r1.className = "stat-row";
        const r1k = document.createElement("span");
        r1k.textContent = "Requests";
        const r1v = document.createElement("strong");
        r1v.textContent = String(s.requests);
        r1.append(r1k, r1v);

        const r2 = document.createElement("div");
        r2.className = "stat-row";
        const r2k = document.createElement("span");
        r2k.textContent = "Avg Latency / Speed";
        const r2v = document.createElement("strong");
        r2v.textContent = `${s.avg_latency_ms.toFixed(0)} ms · ${s.avg_tokens_per_sec.toFixed(0)} tok/s`;
        r2.append(r2k, r2v);

        const r3 = document.createElement("div");
        r3.className = "stat-row";
        const r3k = document.createElement("span");
        r3k.textContent = "Total Cost";
        const r3v = document.createElement("strong");
        r3v.textContent = `$${s.total_cost.toFixed(6)}`;
        r3.append(r3k, r3v);

        card.append(title, r1, r2, r3);
        perModel.appendChild(card);
      }
    }

    for (const log of data.recent_requests || []) {
      const tr = document.createElement("tr");
      const th = document.createElement("th");
      th.className = "mono";
      th.textContent = log.request_id;
      tr.appendChild(th);

      const cacheOrGuard = [
        log.cache_hit ? `${log.cache_type.toUpperCase()} HIT` : log.fallback_triggered ? "FALLBACK" : "DIRECT",
        log.guardrail_flags ? `G:${log.guardrail_flags}` : "",
      ]
        .filter(Boolean)
        .join(" · ");

      const cells = [
        log.selected_model,
        log.routing_policy,
        `${log.intent} (${log.complexity})`,
        `${log.latency_ms.toFixed(1)} ms`,
        `$${log.cost_estimate.toFixed(6)}`,
        cacheOrGuard,
        log.status,
      ];
      cells.forEach((val, idx) => {
        const td = document.createElement("td");
        if (idx === 0 || idx === 4) td.className = "mono";
        td.textContent = val;
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    }
  } catch (err) {
    setStatus("metrics-status", `Failed to load metrics: ${err.message}`, true);
  }
}

async function downloadExport(fmt) {
  try {
    const res = await fetch(`${API_BASE}/monitoring/export?fmt=${encodeURIComponent(fmt)}`, {
      headers: buildHeaders(false),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `qchat-telemetry.${fmt}`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  } catch (err) {
    setStatus("metrics-status", `Export failed: ${err.message}`, true);
  }
}

async function resetCircuits() {
  try {
    const res = await fetch(`${API_BASE}/monitoring/circuits/reset`, {
      method: "POST",
      headers: buildHeaders(false),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    setStatus("metrics-status", "All circuit breakers reset.");
    loadMetrics();
    checkHealth();
  } catch (err) {
    setStatus("metrics-status", `Reset failed: ${err.message}`, true);
  }
}

/* ============================
 * TAB 5: MODELS REGISTRY
 * ============================ */
function renderModelsGrid() {
  const grid = document.getElementById("models-grid");
  const query = (document.getElementById("models-search")?.value || "").trim().toLowerCase();
  const provider = document.getElementById("models-provider-filter")?.value || "";
  clearElement(grid);

  const filtered = cachedModels.filter((m) => {
    if (provider && m.provider !== provider) return false;
    if (!query) return true;
    return (
      m.id.toLowerCase().includes(query) ||
      m.display_name.toLowerCase().includes(query) ||
      m.description.toLowerCase().includes(query) ||
      m.tier.toLowerCase().includes(query) ||
      m.provider.toLowerCase().includes(query)
    );
  });

  if (filtered.length === 0) {
    const msg = document.createElement("p");
    msg.className = "hint";
    msg.textContent = "No models match your filter.";
    grid.appendChild(msg);
    return;
  }

  for (const m of filtered) {
    const card = document.createElement("article");
    card.className = "model-card";

    const badgeRow = document.createElement("div");
    badgeRow.className = "badge-row";

    const tierBadge = document.createElement("span");
    tierBadge.className = "badge";
    tierBadge.textContent = `${m.provider.toUpperCase()} · ${m.tier.toUpperCase()}`;

    const circuitBadge = document.createElement("span");
    const cCls = m.circuit_state === "closed" ? "ok" : m.circuit_state === "open" ? "err" : "warn";
    circuitBadge.className = `badge ${cCls}`;
    circuitBadge.textContent = `CIRCUIT ${m.circuit_state.toUpperCase()}`;

    badgeRow.append(tierBadge, circuitBadge);

    const title = document.createElement("h3");
    title.textContent = m.display_name;

    const idEl = document.createElement("p");
    idEl.className = "mono";
    idEl.textContent = m.id;

    const desc = document.createElement("p");
    desc.textContent = m.description;

    const caps = [];
    if (m.supports_code) caps.push("Code");
    if (m.supports_reasoning) caps.push("Reasoning");
    if (m.is_custom) caps.push("Custom");
    if (m.is_local_discovered) caps.push("Local Auto-Discovered");

    const meta = document.createElement("p");
    meta.textContent = `Max: ${m.max_tokens.toLocaleString()} · $${m.cost_per_1k_tokens.toFixed(5)}/1K · ~${m.avg_latency_ms}ms${caps.length ? ` · ${caps.join(", ")}` : ""}`;

    const actions = document.createElement("div");
    actions.className = "form-actions";

    const testBtn = document.createElement("button");
    testBtn.type = "button";
    testBtn.className = "btn-secondary btn-compact";
    testBtn.textContent = "Test in Lab";
    testBtn.addEventListener("click", () => {
      document.getElementById("preferred-model").value = m.id;
      activateTab(document.getElementById("tab-btn-lab"));
      document.getElementById("prompt-input").focus();
    });
    actions.appendChild(testBtn);

    if (m.is_custom) {
      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "btn-secondary btn-compact";
      delBtn.textContent = "Remove";
      delBtn.addEventListener("click", async () => {
        await fetch(`${API_BASE}/models/custom/${encodeURIComponent(m.id)}`, {
          method: "DELETE",
          headers: buildHeaders(false),
        });
        await loadModels();
        await populateModelSelects();
      });
      actions.appendChild(delBtn);
    }

    card.append(badgeRow, title, idEl, desc, meta, actions);
    grid.appendChild(card);
  }
}

async function loadModels() {
  setStatus("models-status", "Loading models...");
  try {
    await fetchModels();
    setStatus("models-status", "");
    renderModelsGrid();
  } catch (err) {
    setStatus("models-status", `Failed to load models: ${err.message}`, true);
  }
}

/* ============================
 * INIT
 * ============================ */
document.addEventListener("DOMContentLoaded", () => {
  const apiKeyInput = document.getElementById("api-key-input");
  if (apiKeyInput) {
    apiKeyInput.value = getStoredApiKey();
    apiKeyInput.addEventListener("input", () => {
      window.sessionStorage.setItem("qchat_api_key", apiKeyInput.value);
    });
    apiKeyInput.addEventListener("change", () => {
      populateModelSelects();
      loadTemplates();
      refreshSessionsList();
    });
  }

  // Hydrate BYOK fields & bind form
  for (const cfg of Object.values(BYOK_STORAGE_KEYS)) {
    const el = document.getElementById(cfg.inputId);
    if (el) el.value = window.sessionStorage.getItem(cfg.storage) || "";
  }
  document.getElementById("byok-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    for (const cfg of Object.values(BYOK_STORAGE_KEYS)) {
      const el = document.getElementById(cfg.inputId);
      if (el) window.sessionStorage.setItem(cfg.storage, el.value.trim());
    }
    setStatus("providers-status", "Session API keys saved.");
    await checkHealth();
    await loadProvidersStatus();
  });
  document.getElementById("clear-byok-btn").addEventListener("click", async () => {
    for (const cfg of Object.values(BYOK_STORAGE_KEYS)) {
      window.sessionStorage.removeItem(cfg.storage);
      const el = document.getElementById(cfg.inputId);
      if (el) el.value = "";
    }
    setStatus("providers-status", "Session API keys cleared.");
    await checkHealth();
    await loadProvidersStatus();
  });

  // Local discovery & custom model forms
  document.getElementById("local-discover-form").addEventListener("submit", handleScanLocalModels);
  document.getElementById("custom-model-form").addEventListener("submit", handleCreateCustomModel);

  // Chat Studio events
  const chatForm = document.getElementById("chat-form");
  const chatInput = document.getElementById("chat-input");
  chatInput.addEventListener("input", () => chatInput.setCustomValidity(""));
  chatInput.addEventListener("keydown", (e) => {
    if (e.isComposing) return;
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      chatForm.requestSubmit();
    }
  });
  chatForm.addEventListener("submit", handleChatSubmit);
  document.getElementById("chat-stop-btn").addEventListener("click", () => {
    chatAbortController?.abort();
  });
  document.getElementById("new-session-btn").addEventListener("click", () => {
    resetChatUI();
    refreshSessionsList();
    chatInput.focus();
  });

  // Routing & Arena Lab events
  const analyzeForm = document.getElementById("analyze-form");
  const promptInput = document.getElementById("prompt-input");
  promptInput.addEventListener("input", () => promptInput.setCustomValidity(""));
  promptInput.addEventListener("keydown", (e) => {
    if (e.isComposing) return;
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
      e.preventDefault();
      analyzeForm.requestSubmit();
    }
  });
  analyzeForm.addEventListener("submit", handleAnalyzeSubmit);
  document.getElementById("arena-btn").addEventListener("click", handleArenaRun);
  document.getElementById("save-template-btn").addEventListener("click", handleSaveTemplate);
  document.getElementById("template-select").addEventListener("change", (e) => {
    const found = cachedTemplates.find((t) => t.id === e.target.value) || null;
    applyTemplateVariables(found);
  });
  document.getElementById("clear-btn").addEventListener("click", () => {
    promptInput.value = "";
    promptInput.setCustomValidity("");
    setStatus("form-status", "");
    document.getElementById("results-content").hidden = true;
    document.getElementById("arena-content").hidden = true;
    document.getElementById("results-empty").hidden = false;
    promptInput.focus();
  });
  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.dataset.preset;
      if (PRESET_PROMPTS[key]) {
        promptInput.value = PRESET_PROMPTS[key];
        promptInput.focus();
      }
    });
  });

  // Observability events
  document.getElementById("refresh-metrics-btn").addEventListener("click", loadMetrics);
  document.getElementById("export-csv-btn").addEventListener("click", () => downloadExport("csv"));
  document.getElementById("export-json-btn").addEventListener("click", () => downloadExport("json"));
  document.getElementById("reset-circuits-btn").addEventListener("click", resetCircuits);
  document.getElementById("auto-refresh-toggle").addEventListener("change", (e) => {
    if (metricsRefreshTimer) {
      clearInterval(metricsRefreshTimer);
      metricsRefreshTimer = null;
    }
    if (e.target.checked) {
      metricsRefreshTimer = setInterval(loadMetrics, 10000);
    }
  });

  // Models Registry filter events
  const filterForm = document.getElementById("models-filter-form");
  filterForm.addEventListener("submit", (e) => e.preventDefault());
  document.getElementById("models-search").addEventListener("input", renderModelsGrid);
  document.getElementById("models-provider-filter").addEventListener("change", renderModelsGrid);

  // Bootstrap protected resources once health confirms whether API key is needed
  checkHealth().then((health) => {
    if (health?.auth_required && !getStoredApiKey().trim()) {
      setStatus("chat-status", "Enter X-API-Key in the top bar to authenticate.");
      setStatus("form-status", "Enter X-API-Key in the top bar to authenticate.");
      return;
    }
    populateModelSelects();
    loadTemplates();
    refreshSessionsList();
  });
});
