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

const LOCAL_SESSIONS_KEY = "qchat_sessions_mirror_v1";
const REMEMBER_BYOK_KEY = "qchat_remember_byok";

let cachedModels = [];
let cachedTemplates = [];
let activeSessionId = null;
let chatHistory = [];
let chatAbortController = null;
let codeBlockCounter = 0;
let metricsRefreshTimer = null;
let gatewayEnv = { isServerless: false, databaseEphemeral: false };
let lastCompositionEndAt = null;

function clearElement(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
}

function setStatus(elementId, message, isError = false) {
  const el = document.getElementById(elementId);
  if (!el) return;
  el.textContent = message;
  el.classList.toggle("error", isError);
}

function safeStorageGet(store, key) {
  try {
    return store.getItem(key) || "";
  } catch {
    return "";
  }
}

function safeStorageSet(store, key, val) {
  try {
    store.setItem(key, val);
  } catch {
    /* Storage disabled */
  }
}

function safeStorageRemove(store, key) {
  try {
    store.removeItem(key);
  } catch {
    /* Storage disabled */
  }
}

function shouldRememberByok() {
  return safeStorageGet(window.localStorage, REMEMBER_BYOK_KEY) === "1";
}

function getByokValue(storageKey) {
  if (shouldRememberByok()) {
    return safeStorageGet(window.localStorage, storageKey) || safeStorageGet(window.sessionStorage, storageKey);
  }
  return safeStorageGet(window.sessionStorage, storageKey);
}

function setByokValue(storageKey, value) {
  safeStorageSet(window.sessionStorage, storageKey, value);
  if (shouldRememberByok()) {
    safeStorageSet(window.localStorage, storageKey, value);
  } else {
    safeStorageRemove(window.localStorage, storageKey);
  }
}

function getStoredApiKey() {
  return safeStorageGet(window.sessionStorage, "qchat_api_key");
}

function buildHeaders(includeJson = false) {
  const headers = {};
  if (includeJson) headers["Content-Type"] = "application/json";
  const key = getStoredApiKey().trim();
  if (key) headers["X-API-Key"] = key;

  for (const cfg of Object.values(BYOK_STORAGE_KEYS)) {
    const val = getByokValue(cfg.storage).trim();
    if (val) headers[cfg.header] = val;
  }
  return headers;
}

/* ============================
 * COLOR SCHEME TOGGLE
 * ============================ */
const systemSchemeQuery = window.matchMedia("(prefers-color-scheme: dark)");

function getSystemScheme() {
  return systemSchemeQuery.matches ? "dark" : "light";
}

function getRenderedScheme() {
  const saved = safeStorageGet(window.localStorage, "qchat_color_scheme");
  if (saved === "light" || saved === "dark") return saved;
  return getSystemScheme();
}

function applyThemeMeta(contentValue) {
  const meta = document.querySelector('meta[name="color-scheme"]');
  if (meta) meta.setAttribute("content", contentValue);
}

function toggleColorScheme() {
  const target = getRenderedScheme() === "dark" ? "light" : "dark";
  if (target === getSystemScheme()) {
    safeStorageRemove(window.localStorage, "qchat_color_scheme");
    applyThemeMeta("light dark");
  } else {
    safeStorageSet(window.localStorage, "qchat_color_scheme", target);
    applyThemeMeta(target);
  }
}

window.addEventListener("storage", (e) => {
  if (e.key === "qchat_color_scheme") {
    const val = e.newValue === "light" || e.newValue === "dark" ? e.newValue : "light dark";
    applyThemeMeta(val);
  }
});

/* ============================
 * SIDEBAR & MOBILE DRAWER
 * ============================ */
const mobileQuery = window.matchMedia("(max-width: 900px)");

function isMobileViewport() {
  return mobileQuery.matches;
}

function openMobileDrawer() {
  const main = document.getElementById("main-workspace");
  const backdrop = document.getElementById("drawer-backdrop");
  const openBtn = document.getElementById("sidebar-open-btn");
  const sidebar = document.getElementById("app-sidebar");

  document.body.classList.add("drawer-open");
  if (backdrop) backdrop.hidden = false;
  if (main) main.inert = true;
  if (sidebar) sidebar.setAttribute("role", "dialog");
  if (sidebar) sidebar.setAttribute("aria-modal", "true");
  openBtn?.setAttribute("aria-expanded", "true");
  document.getElementById("new-session-btn")?.focus();
}

function closeMobileDrawer(restoreFocus = false) {
  const main = document.getElementById("main-workspace");
  const backdrop = document.getElementById("drawer-backdrop");
  const openBtn = document.getElementById("sidebar-open-btn");
  const sidebar = document.getElementById("app-sidebar");

  document.body.classList.remove("drawer-open");
  if (backdrop) backdrop.hidden = true;
  if (main) main.inert = false;
  sidebar?.removeAttribute("role");
  sidebar?.removeAttribute("aria-modal");
  openBtn?.setAttribute("aria-expanded", "false");
  if (restoreFocus) openBtn?.focus();
}

function toggleDesktopSidebar() {
  const collapsed = document.body.classList.toggle("sidebar-collapsed");
  document.getElementById("sidebar-collapse-btn")?.setAttribute("aria-expanded", String(!collapsed));
  document.getElementById("sidebar-open-btn")?.setAttribute("aria-expanded", String(!collapsed));
  if (collapsed) {
    document.getElementById("sidebar-open-btn")?.focus();
  }
}

mobileQuery.addEventListener("change", (e) => {
  if (!e.matches) closeMobileDrawer(false);
});

/* ============================
 * CLIENT SESSION MIRROR
 * ============================ */
function readMirroredSessions() {
  try {
    const raw = window.localStorage.getItem(LOCAL_SESSIONS_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === "object" ? parsed : {};
  } catch {
    return {};
  }
}

function writeMirroredSessions(map) {
  try {
    const entries = Object.values(map).sort((a, b) => (b.updated_at || "").localeCompare(a.updated_at || ""));
    const trimmed = {};
    for (const s of entries.slice(0, 15)) {
      trimmed[s.id] = s;
    }
    window.localStorage.setItem(LOCAL_SESSIONS_KEY, JSON.stringify(trimmed));
  } catch {
    /* Ignore quota errors */
  }
}

function syncMirroredSession(sessionObj) {
  if (!sessionObj || !sessionObj.id) return;
  const map = readMirroredSessions();
  map[sessionObj.id] = {
    id: sessionObj.id,
    title: sessionObj.title || "New Chat",
    system_prompt: sessionObj.system_prompt || "",
    routing_policy: sessionObj.routing_policy || "balanced",
    preferred_model: sessionObj.preferred_model || null,
    messages: sessionObj.messages || [],
    updated_at: sessionObj.updated_at || new Date().toISOString(),
  };
  writeMirroredSessions(map);
}

function deleteMirroredSession(sessionId) {
  const map = readMirroredSessions();
  if (map[sessionId]) {
    delete map[sessionId];
    writeMirroredSessions(map);
  }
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
 * WORKSPACE VIEW NAVIGATION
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
  if (!selectedBtn) return;
  for (const btn of tabButtons) {
    const isSelected = btn === selectedBtn;
    btn.setAttribute("aria-selected", String(isSelected));
    const panel = tabPanels.get(btn.id);
    if (panel) {
      panel.hidden = !isSelected;
      if (isSelected) panel.setAttribute("tabindex", "0");
      else panel.removeAttribute("tabindex");
    }
  }

  if (isMobileViewport()) closeMobileDrawer(false);

  if (selectedBtn.id === "tab-btn-providers") loadProvidersStatus();
  else if (selectedBtn.id === "tab-btn-metrics") loadMetrics();
  else if (selectedBtn.id === "tab-btn-models") loadModels();
}

tabButtons.forEach((btn, idx) => {
  btn.addEventListener("click", () => activateTab(btn));
  btn.addEventListener("keydown", (e) => {
    let targetIdx = null;
    if (e.key === "ArrowDown" || e.key === "ArrowRight") targetIdx = (idx + 1) % tabButtons.length;
    else if (e.key === "ArrowUp" || e.key === "ArrowLeft") targetIdx = (idx - 1 + tabButtons.length) % tabButtons.length;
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
  const demoBtn = document.getElementById("demo-cta-btn");
  const demoBanner = document.getElementById("chat-demo-banner");
  const cloudNotice = document.getElementById("cloud-local-notice");
  const localDetails = document.getElementById("local-scanner-details");
  const keysHint = document.getElementById("sidebar-keys-hint");

  try {
    const res = await fetch(`${API_ROOT}/health`);
    if (!res.ok) {
      if (statusEl) statusEl.textContent = "Gateway degraded";
      if (dot) dot.className = "status-dot error";
      return { auth_required: false };
    }
    const data = await res.json();
    gatewayEnv = {
      isServerless: Boolean(data.is_serverless),
      databaseEphemeral: Boolean(data.database_ephemeral),
    };

    const byokLive = Object.entries(BYOK_STORAGE_KEYS)
      .filter(([, cfg]) => getByokValue(cfg.storage).trim())
      .map(([name]) => name);
    const live = Array.from(new Set([...(data.live_providers || []), ...byokLive]));
    const openCircuits = (data.open_circuits || []).length;

    const label = live.length > 0 ? `Live: ${live.join(", ")}` : "Demo Mode (Mock)";
    if (statusEl) {
      statusEl.textContent = openCircuits > 0 ? `${label} · ${openCircuits} open` : label;
    }
    if (dot) dot.className = openCircuits > 0 ? "status-dot" : "status-dot healthy";
    if (keysHint) {
      keysHint.textContent = live.length > 0 ? `${live.length} active provider(s)` : "Connect providers (Demo)";
    }

    const isMockOnly = live.length === 0;
    if (demoBtn) demoBtn.hidden = !isMockOnly;
    if (demoBanner) demoBanner.hidden = !isMockOnly;
    if (apiKeyBar) apiKeyBar.hidden = !data.auth_required;
    if (cloudNotice) cloudNotice.hidden = !gatewayEnv.isServerless;
    if (localDetails && gatewayEnv.isServerless) {
      localDetails.open = false;
    }

    return data;
  } catch {
    if (statusEl) statusEl.textContent = "Gateway unreachable";
    if (dot) dot.className = "status-dot error";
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
        opt.textContent = `${m.display_name} (${m.provider})`;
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
 * SAFE RICH MARKDOWN DOM RENDERER
 * ============================ */
function createCopyIconSvg() {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("width", "15");
  svg.setAttribute("height", "15");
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

function appendInlineNodes(target, lineText) {
  const tokenRegex = /(`[^`]+`|\*\*[^*]+\*\*)/g;
  let lastIndex = 0;
  let match;
  while ((match = tokenRegex.exec(lineText)) !== null) {
    if (match.index > lastIndex) {
      target.appendChild(document.createTextNode(lineText.slice(lastIndex, match.index)));
    }
    const token = match[0];
    if (token.startsWith("`") && token.endsWith("`") && token.length > 2) {
      const code = document.createElement("code");
      code.className = "inline-code";
      code.textContent = token.slice(1, -1);
      target.appendChild(code);
    } else if (token.startsWith("**") && token.endsWith("**") && token.length > 4) {
      const strong = document.createElement("strong");
      strong.textContent = token.slice(2, -2);
      target.appendChild(strong);
    } else {
      target.appendChild(document.createTextNode(token));
    }
    lastIndex = match.index + token.length;
  }
  if (lastIndex < lineText.length) {
    target.appendChild(document.createTextNode(lineText.slice(lastIndex)));
  }
}

function appendProseBlock(container, proseText) {
  const lines = proseText.split(/\r?\n/);
  let listEl = null;
  let listType = null;
  let paraBuffer = [];

  const flushPara = () => {
    if (paraBuffer.length === 0) return;
    const p = document.createElement("p");
    paraBuffer.forEach((line, idx) => {
      if (idx > 0) p.appendChild(document.createElement("br"));
      appendInlineNodes(p, line);
    });
    container.appendChild(p);
    paraBuffer = [];
  };

  const flushList = () => {
    if (listEl) {
      container.appendChild(listEl);
      listEl = null;
      listType = null;
    }
  };

  for (const rawLine of lines) {
    const trimmed = rawLine.trim();
    if (!trimmed) {
      flushPara();
      flushList();
      continue;
    }

    const headingMatch = trimmed.match(/^(#{1,3})\s+(.+)$/);
    if (headingMatch) {
      flushPara();
      flushList();
      const level = Math.min(3, headingMatch[1].length);
      const h = document.createElement(`h${level === 1 ? 2 : 3}`);
      appendInlineNodes(h, headingMatch[2]);
      container.appendChild(h);
      continue;
    }

    const bulletMatch = trimmed.match(/^[-*]\s+(.+)$/);
    if (bulletMatch) {
      flushPara();
      if (listType !== "ul") {
        flushList();
        listEl = document.createElement("ul");
        listType = "ul";
      }
      const li = document.createElement("li");
      appendInlineNodes(li, bulletMatch[1]);
      listEl.appendChild(li);
      continue;
    }

    const numMatch = trimmed.match(/^\d+\.\s+(.+)$/);
    if (numMatch) {
      flushPara();
      if (listType !== "ol") {
        flushList();
        listEl = document.createElement("ol");
        listType = "ol";
      }
      const li = document.createElement("li");
      appendInlineNodes(li, numMatch[1]);
      listEl.appendChild(li);
      continue;
    }

    flushList();
    paraBuffer.push(trimmed);
  }

  flushPara();
  flushList();
}

function renderMessageContent(container, text) {
  clearElement(container);
  const raw = String(text || "");
  if (!raw.trim()) return;

  const parts = raw.split(/```([^\n]*)\n([\s\S]*?)```/g);
  for (let i = 0; i < parts.length; i += 3) {
    const prose = parts[i];
    if (prose && prose.trim()) {
      appendProseBlock(container, prose);
    }
    if (i + 2 < parts.length) {
      const lang = (parts[i + 1] || "").trim() || "code";
      const codeContent = parts[i + 2];
      const codeId = `code-block-${++codeBlockCounter}`;

      const copyable = document.createElement("div");
      copyable.className = "copyable";

      const langBar = document.createElement("div");
      langBar.className = "code-lang-bar mono";

      const langSpan = document.createElement("span");
      langSpan.textContent = lang;

      const copyWrap = document.createElement("span");
      copyWrap.className = "copy";

      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "copy-button";
      btn.setAttribute("command", "--copy");
      btn.setAttribute("commandfor", codeId);
      btn.setAttribute("aria-label", `Copy ${lang} block`);
      btn.appendChild(createCopyIconSvg());

      const tip = document.createElement("span");
      tip.className = "tip";
      tip.setAttribute("role", "status");

      copyWrap.append(btn, tip);
      langBar.append(langSpan, copyWrap);

      const pre = document.createElement("pre");
      pre.setAttribute("tabindex", "0");
      const code = document.createElement("code");
      code.id = codeId;
      code.textContent = codeContent.replace(/\n$/, "");
      pre.appendChild(code);

      copyable.append(langBar, pre);
      container.appendChild(copyable);
    }
  }
}

/* ============================
 * TAB 1: CHAT STUDIO
 * ============================ */
function clearChatBubbles() {
  const thread = document.getElementById("chat-thread");
  for (const el of Array.from(thread.querySelectorAll("article.chat-msg"))) {
    el.remove();
  }
  const empty = document.getElementById("chat-empty");
  if (empty) empty.hidden = false;
}

function appendChatBubble(role, content, metaSummary = "", traceDetail = "", triggerPrompt = "") {
  const thread = document.getElementById("chat-thread");
  const empty = document.getElementById("chat-empty");
  if (empty) empty.hidden = true;

  const bubble = document.createElement("article");
  bubble.className = `chat-msg ${role}`;

  if (role === "user") {
    const pill = document.createElement("div");
    pill.className = "user-bubble";
    pill.textContent = content;
    bubble.appendChild(pill);
    thread.appendChild(bubble);
    thread.scrollTop = thread.scrollHeight;
    return { bubble };
  }

  const head = document.createElement("div");
  head.className = "assistant-head";

  const orb = document.createElement("img");
  orb.src = "favicon.svg";
  orb.width = 22;
  orb.height = 22;
  orb.alt = "";
  orb.setAttribute("aria-hidden", "true");
  orb.className = "assistant-orb";

  const trace = document.createElement("details");
  trace.className = "trace-chip";

  const traceSummary = document.createElement("summary");
  traceSummary.className = "mono num";
  traceSummary.textContent = metaSummary || "Routing...";

  const traceBody = document.createElement("div");
  traceBody.className = "trace-meta-grid mono";
  traceBody.textContent = traceDetail || "Waiting for model metadata...";

  trace.append(traceSummary, traceBody);
  head.append(orb, trace);

  const prose = document.createElement("div");
  prose.className = "assistant-prose";
  const replyId = `assistant-msg-${++codeBlockCounter}`;
  prose.id = replyId;

  if (content) {
    renderMessageContent(prose, content);
  } else {
    const typing = document.createElement("span");
    typing.className = "typing-dots";
    typing.textContent = "Routing & generating response...";
    prose.appendChild(typing);
  }

  const actions = document.createElement("div");
  actions.className = "msg-actions-row";

  const copyWrap = document.createElement("span");
  copyWrap.className = "copy";

  const copyBtn = document.createElement("button");
  copyBtn.type = "button";
  copyBtn.className = "msg-action-btn";
  copyBtn.setAttribute("command", "--copy");
  copyBtn.setAttribute("commandfor", replyId);
  copyBtn.textContent = "Copy";

  const tip = document.createElement("span");
  tip.className = "tip";
  tip.setAttribute("role", "status");
  copyWrap.append(copyBtn, tip);
  actions.appendChild(copyWrap);

  if (triggerPrompt) {
    const arenaCompareBtn = document.createElement("button");
    arenaCompareBtn.type = "button";
    arenaCompareBtn.className = "msg-action-btn";
    arenaCompareBtn.textContent = "Compare in Arena";
    arenaCompareBtn.addEventListener("click", () => {
      document.getElementById("prompt-input").value = triggerPrompt;
      activateTab(document.getElementById("tab-btn-lab"));
      handleArenaRun();
    });
    actions.appendChild(arenaCompareBtn);
  }

  bubble.append(head, prose, actions);
  thread.appendChild(bubble);
  thread.scrollTop = thread.scrollHeight;
  return { bubble, prose, traceSummary, traceBody };
}

async function refreshSessionsList() {
  const list = document.getElementById("sessions-list");
  clearElement(list);

  let serverSessions = [];
  try {
    const res = await fetch(`${API_BASE}/sessions`, { headers: buildHeaders(false) });
    if (res.ok) serverSessions = await res.json();
  } catch {
    // Fallback to client mirror
  }

  const mirrorMap = readMirroredSessions();
  const mergedMap = new Map();
  for (const s of serverSessions) {
    mergedMap.set(s.id, s);
  }
  for (const ms of Object.values(mirrorMap)) {
    if (!mergedMap.has(ms.id)) {
      mergedMap.set(ms.id, {
        id: ms.id,
        title: ms.title,
        routing_policy: ms.routing_policy,
        preferred_model: ms.preferred_model,
        message_count: (ms.messages || []).length,
        updated_at: ms.updated_at || "",
      });
    }
  }

  const sessions = Array.from(mergedMap.values()).sort((a, b) =>
    (b.updated_at || "").localeCompare(a.updated_at || ""),
  );

  if (sessions.length === 0) {
    const hint = document.createElement("p");
    hint.className = "hint";
    hint.textContent = "No conversations yet.";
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
  syncMirroredSession(data);
  return activeSessionId;
}

async function loadSession(sessionId) {
  try {
    let sess = null;
    const res = await fetch(`${API_BASE}/sessions/${encodeURIComponent(sessionId)}`, {
      headers: buildHeaders(false),
    });
    if (res.ok) {
      sess = await res.json();
      syncMirroredSession(sess);
    } else {
      const mirror = readMirroredSessions()[sessionId];
      if (!mirror) throw new Error(`HTTP ${res.status}`);
      sess = mirror;
    }

    activeSessionId = sess.id;
    document.getElementById("chat-system-prompt").value = sess.system_prompt || "";
    document.getElementById("chat-policy").value = sess.routing_policy || "balanced";
    document.getElementById("chat-model").value = sess.preferred_model || "";

    activateTab(document.getElementById("tab-btn-chat"));
    clearChatBubbles();
    chatHistory = [];
    let prevUser = "";
    for (const m of sess.messages || []) {
      chatHistory.push({ role: m.role, content: m.content });
      if (m.role === "user") {
        prevUser = m.content;
        appendChatBubble("user", m.content);
      } else {
        const meta = m.model_used
          ? `${m.model_used} · ${(m.latency_ms || 0).toFixed(0)}ms · $${(m.cost_estimate || 0).toFixed(6)}`
          : "Assistant";
        const detail = m.strategy_used ? `Strategy: ${m.strategy_used}` : "";
        appendChatBubble("assistant", m.content, meta, detail, prevUser);
      }
    }
    setStatus("chat-status", "");
    refreshSessionsList();
  } catch (err) {
    setStatus("chat-status", `Could not load session: ${err.message}`, true);
  }
}

async function deleteSession(sessionId) {
  deleteMirroredSession(sessionId);
  try {
    await fetch(`${API_BASE}/sessions/${encodeURIComponent(sessionId)}`, {
      method: "DELETE",
      headers: buildHeaders(false),
    });
  } catch {
    // Non-fatal
  }
  if (activeSessionId === sessionId) resetChatUI();
  refreshSessionsList();
}

function resetChatUI() {
  activeSessionId = null;
  chatHistory = [];
  clearChatBubbles();
  setStatus("chat-status", "");
}

function persistLocalTurnSnapshot(titleFallback, sysPrompt, policy, pref, assistantMetaObj) {
  if (!activeSessionId) return;
  const mirror = readMirroredSessions()[activeSessionId] || {
    id: activeSessionId,
    title: titleFallback.slice(0, 60) + (titleFallback.length > 60 ? "..." : ""),
    system_prompt: sysPrompt,
    routing_policy: policy,
    preferred_model: pref,
    messages: [],
  };
  if (!mirror.title || mirror.title === "New Chat") {
    mirror.title = titleFallback.slice(0, 60) + (titleFallback.length > 60 ? "..." : "");
  }
  mirror.system_prompt = sysPrompt;
  mirror.routing_policy = policy;
  mirror.preferred_model = pref;
  mirror.messages = chatHistory.map((m, idx) =>
    idx === chatHistory.length - 1 && m.role === "assistant" && assistantMetaObj
      ? { ...m, ...assistantMetaObj }
      : m,
  );
  mirror.updated_at = new Date().toISOString();
  syncMirroredSession(mirror);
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
  sendBtn.hidden = true;
  stopBtn.hidden = !stream;
  if (!stream) {
    sendBtn.hidden = false;
  }
  setStatus("chat-status", stream ? "Streaming via gateway..." : "Routing request...");

  let pushedUserTurn = false;
  let userBubbleRef = null;
  let assistantRef = null;

  try {
    const sessionId = await createSessionIfNeeded();
    userBubbleRef = appendChatBubble("user", text);
    chatHistory.push({ role: "user", content: text });
    pushedUserTurn = true;
    input.value = "";
    if (input.parentNode?.dataset) input.parentNode.dataset.replicatedValue = "";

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
        `Strategy: ${data.strategy_used} · Intent: ${data.intent} (${data.complexity}) · Tokens: ${data.prompt_tokens}→${data.completion_tokens}`,
        text,
      );
      persistLocalTurnSnapshot(text, sysPrompt, policy, preferredModel, {
        model_used: data.selected_model,
        strategy_used: data.strategy_used,
        latency_ms: data.latency_ms,
        cost_estimate: data.estimated_cost,
      });
      setStatus("chat-status", "");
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

      assistantRef = appendChatBubble("assistant", "", "Connecting to provider...", "", text);
      const { prose, traceSummary, traceBody } = assistantRef;
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let accumulated = "";
      let selectedModel = "";
      let strategyInfo = "";
      let doneMeta = null;

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        const frames = buffer.split(/\r?\n\r?\n/);
        buffer = frames.pop() || "";

        for (const frame of frames) {
          let eventType = "message";
          const dataLines = [];
          for (const line of frame.split(/\r?\n/)) {
            if (line.startsWith("event:")) eventType = line.slice(6).trim();
            else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
          }
          if (dataLines.length === 0) continue;
          const parsed = JSON.parse(dataLines.join("\n"));

          if (eventType === "meta") {
            selectedModel = parsed.selected_model;
            strategyInfo = `${parsed.strategy_used} · Intent: ${parsed.intent} (${parsed.complexity})`;
            const flags = (parsed.guardrail_flags || []).length
              ? ` · Guard: ${parsed.guardrail_flags.join(",")}`
              : "";
            traceSummary.textContent = `${selectedModel} · ${parsed.intent} (${parsed.complexity})`;
            traceBody.textContent = `${strategyInfo}${flags}`;
          } else if (eventType === "delta") {
            accumulated += parsed.content || "";
            renderMessageContent(prose, accumulated);
            const thread = document.getElementById("chat-thread");
            thread.scrollTop = thread.scrollHeight;
          } else if (eventType === "done") {
            doneMeta = parsed;
            traceSummary.textContent = `${selectedModel} · ${parsed.latency_ms.toFixed(0)}ms · ${parsed.tokens_per_second} tok/s · $${parsed.estimated_cost.toFixed(6)}`;
            traceBody.textContent = `${strategyInfo} · Tokens: ${parsed.prompt_tokens}→${parsed.completion_tokens} · ${parsed.is_mock ? "Simulated Mock" : "Live API"}`;
            setStatus("chat-status", "");
          } else if (eventType === "error") {
            throw new Error(parsed.error || "Stream failed");
          }
        }
      }
      if (accumulated) {
        chatHistory.push({ role: "assistant", content: accumulated });
        persistLocalTurnSnapshot(text, sysPrompt, policy, preferredModel, {
          model_used: selectedModel,
          strategy_used: strategyInfo,
          latency_ms: doneMeta?.latency_ms || 0,
          cost_estimate: doneMeta?.estimated_cost || 0,
        });
      }
    }

    refreshSessionsList();
    checkHealth();
  } catch (err) {
    if (err.name === "AbortError") {
      setStatus("chat-status", "Generation stopped.");
    } else {
      if (assistantRef && !assistantRef.prose.querySelector("p, pre, ul, ol, h2, h3")) {
        assistantRef.bubble.remove();
      }
      if (pushedUserTurn && chatHistory.length && chatHistory[chatHistory.length - 1].role === "user") {
        chatHistory.pop();
        userBubbleRef?.bubble.remove();
        if (chatHistory.length === 0) {
          const empty = document.getElementById("chat-empty");
          if (empty) empty.hidden = false;
        }
        input.value = text;
        if (input.parentNode?.dataset) input.parentNode.dataset.replicatedValue = text;
      }
      setStatus("chat-status", `Chat failed: ${err.message}`, true);
    }
  } finally {
    chatAbortController = null;
    sendBtn.disabled = false;
    sendBtn.hidden = false;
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
    scoreBadge.className = "mono num";
    scoreBadge.textContent = `Total: ${c.total_score.toFixed(3)} · ${c.circuit_state.toUpperCase()}`;

    top.append(title, scoreBadge);

    const progress = document.createElement("progress");
    progress.className = "score-progress";
    progress.max = 100;
    progress.value = Math.max(5, Math.min(100, Math.round(c.total_score * 80)));
    progress.setAttribute("aria-label", `${c.model_id} routing score ${c.total_score.toFixed(3)}`);

    const sub = document.createElement("div");
    sub.className = "score-sub num";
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

    let modeLabel = data.is_mock ? "Mock Demo" : "Live";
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
    setStatus("form-status", `Executed via ${data.selected_model}.`, data.status !== "success");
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
      stats.className = "badge num";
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
    if (!res.ok) {
      const errBody = await res.json().catch(() => ({}));
      throw new Error(errBody.detail || `HTTP ${res.status}`);
    }
    const items = await res.json();

    for (const p of items) {
      const card = document.createElement("div");
      card.className = "overview-card";

      const top = document.createElement("div");
      top.className = "badge-row";

      const title = document.createElement("strong");
      title.textContent = p.provider.toUpperCase();

      const badge = document.createElement("span");
      const isCloudLocalDisabled = p.provider === "local" && gatewayEnv.isServerless && !p.active;
      badge.className = `badge ${p.active ? "ok" : isCloudLocalDisabled ? "warn" : ""}`;
      badge.textContent = p.active ? "ACTIVE" : isCloudLocalDisabled ? "LOCALHOST ONLY" : "MOCK / DEMO";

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

async function handleTestProviderKey(providerName, buttonEl) {
  const cfg = BYOK_STORAGE_KEYS[providerName];
  if (cfg) {
    const inp = document.getElementById(cfg.inputId);
    if (inp) setByokValue(cfg.storage, inp.value.trim());
  }

  buttonEl.disabled = true;
  const orig = buttonEl.textContent;
  buttonEl.textContent = "...";
  setStatus("providers-status", `Verifying ${providerName.toUpperCase()} key...`);

  try {
    const res = await fetch(`${API_BASE}/models/providers/test`, {
      method: "POST",
      headers: buildHeaders(true),
      body: JSON.stringify({ provider: providerName }),
    });
    if (!res.ok) {
      const errBody = await res.json().catch(() => ({}));
      throw new Error(errBody.detail || `HTTP ${res.status}`);
    }
    const data = await res.json();
    setStatus("providers-status", data.message, !data.ok);
    await checkHealth();
    await loadProvidersStatus();
  } catch (err) {
    setStatus("providers-status", `Key test failed: ${err.message}`, true);
  } finally {
    buttonEl.disabled = false;
    buttonEl.textContent = orig;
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
      msg.textContent = gatewayEnv.isServerless
        ? "0 models found — cloud Vercel containers cannot access localhost on your computer. Run QChat locally via start.bat for Ollama/LM Studio."
        : "No running local model servers found on Ollama (11434) or LM Studio (1234). Start one and re-scan.";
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
 * TAB 4: OBSERVABILITY & TELEMETRY
 * ============================ */
function createOverviewCard(label, valueText) {
  const card = document.createElement("div");
  card.className = "overview-card";
  const value = document.createElement("div");
  value.className = "overview-value num";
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
    msg.textContent = "Run requests to populate per-model latency bars.";
    wrap.appendChild(msg);
    return;
  }

  const maxLat = Math.max(...entries.map(([, s]) => s.avg_latency_ms || 1), 1);

  for (const [modelId, stat] of entries) {
    const row = document.createElement("div");
    row.className = "latency-bar-row";

    const name = document.createElement("span");
    name.className = "mono";
    name.textContent = modelId.split("/").pop();

    const progress = document.createElement("progress");
    progress.className = "score-progress";
    progress.max = 100;
    progress.value = Math.max(4, Math.round((stat.avg_latency_ms / maxLat) * 100));
    progress.setAttribute("aria-label", `${modelId} avg latency ${stat.avg_latency_ms.toFixed(0)} ms`);

    const val = document.createElement("span");
    val.className = "mono num";
    val.textContent = `${stat.avg_latency_ms.toFixed(0)} ms (${stat.requests} req)`;

    row.append(name, progress, val);
    wrap.appendChild(row);
  }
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
    if (!res.ok) {
      const errBody = await res.json().catch(() => ({}));
      throw new Error(errBody.detail || `HTTP ${res.status}`);
    }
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
      meta.className = "hint num";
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
        r1.className = "stat-row num";
        const r1k = document.createElement("span");
        r1k.textContent = "Requests";
        const r1v = document.createElement("strong");
        r1v.textContent = String(s.requests);
        r1.append(r1k, r1v);

        const r2 = document.createElement("div");
        r2.className = "stat-row num";
        const r2k = document.createElement("span");
        r2k.textContent = "Avg Latency / Speed";
        const r2v = document.createElement("strong");
        r2v.textContent = `${s.avg_latency_ms.toFixed(0)} ms · ${s.avg_tokens_per_sec.toFixed(0)} tok/s`;
        r2.append(r2k, r2v);

        const r3 = document.createElement("div");
        r3.className = "stat-row num";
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
        if (idx === 0 || idx === 3 || idx === 4) td.className = "mono num";
        td.textContent = val;
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    }
  } catch (err) {
    setStatus("metrics-status", `Failed to load metrics: ${err.message}`, true);
  }
}

async function loadPrometheusPreview() {
  const pre = document.getElementById("prom-preview-text");
  pre.textContent = "Fetching /metrics...";
  try {
    const res = await fetch(`${API_ROOT}/metrics`, { headers: buildHeaders(false) });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    pre.textContent = await res.text();
  } catch (err) {
    pre.textContent = `Could not load /metrics: ${err.message}`;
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
    circuitBadge.textContent = m.circuit_state.toUpperCase();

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
    if (m.is_local_discovered) caps.push("Local");

    const meta = document.createElement("p");
    meta.className = "num";
    meta.textContent = `Max: ${m.max_tokens.toLocaleString()} · $${m.cost_per_1k_tokens.toFixed(5)}/1K · ~${m.avg_latency_ms}ms${caps.length ? ` · ${caps.join(", ")}` : ""}`;

    const actions = document.createElement("div");
    actions.className = "form-actions";

    const useChatBtn = document.createElement("button");
    useChatBtn.type = "button";
    useChatBtn.className = "btn-subtle btn-compact";
    useChatBtn.textContent = "Use in Chat";
    useChatBtn.addEventListener("click", () => {
      document.getElementById("chat-model").value = m.id;
      activateTab(document.getElementById("tab-btn-chat"));
      setStatus("chat-status", `Selected model: ${m.display_name}`);
      document.getElementById("chat-input").focus();
    });
    actions.appendChild(useChatBtn);

    const testBtn = document.createElement("button");
    testBtn.type = "button";
    testBtn.className = "btn-subtle btn-compact";
    testBtn.textContent = "Test in Lab";
    testBtn.addEventListener("click", () => {
      document.getElementById("preferred-model").value = m.id;
      activateTab(document.getElementById("tab-btn-lab"));
      setStatus("form-status", `Model override set to ${m.display_name}`);
      document.getElementById("prompt-input").focus();
    });
    actions.appendChild(testBtn);

    if (m.is_custom) {
      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "btn-ghost btn-compact";
      delBtn.textContent = "Remove";
      delBtn.addEventListener("click", async () => {
        try {
          const res = await fetch(`${API_BASE}/models/custom/${encodeURIComponent(m.id)}`, {
            method: "DELETE",
            headers: buildHeaders(false),
          });
          if (!res.ok) throw new Error(`HTTP ${res.status}`);
          await loadModels();
          await populateModelSelects();
        } catch (err) {
          setStatus("models-status", `Failed to remove model: ${err.message}`, true);
        }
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
    setStatus("models-status", `Showing ${cachedModels.length} registered models.`);
    renderModelsGrid();
  } catch (err) {
    setStatus("models-status", `Failed to load models: ${err.message}`, true);
  }
}

/* ============================
 * INIT
 * ============================ */
document.addEventListener("DOMContentLoaded", () => {
  // Sidebar & Drawer bindings
  document.getElementById("sidebar-collapse-btn")?.addEventListener("click", () => {
    if (isMobileViewport()) closeMobileDrawer(true);
    else toggleDesktopSidebar();
  });
  document.getElementById("sidebar-open-btn")?.addEventListener("click", () => {
    if (isMobileViewport()) openMobileDrawer();
    else toggleDesktopSidebar();
  });
  document.getElementById("drawer-backdrop")?.addEventListener("click", () => closeMobileDrawer(true));
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && document.body.classList.contains("drawer-open")) {
      closeMobileDrawer(true);
    }
  });

  // Theme & Demo / Provider shortcut CTA bindings
  document.getElementById("theme-toggle-btn")?.addEventListener("click", toggleColorScheme);
  document.getElementById("footer-keys-btn")?.addEventListener("click", () => {
    activateTab(document.getElementById("tab-btn-providers"));
  });
  document.getElementById("demo-cta-btn")?.addEventListener("click", () => {
    activateTab(document.getElementById("tab-btn-providers"));
  });
  document.getElementById("hero-connect-keys-btn")?.addEventListener("click", () => {
    activateTab(document.getElementById("tab-btn-providers"));
  });

  // Starter chips in empty Chat hero
  document.querySelectorAll(".starter-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      const prompt = chip.dataset.starter;
      const input = document.getElementById("chat-input");
      if (prompt && input) {
        input.value = prompt;
        if (input.parentNode?.dataset) input.parentNode.dataset.replicatedValue = prompt;
        document.getElementById("chat-form").requestSubmit();
      }
    });
  });

  // Gateway API Key bar
  const apiKeyInput = document.getElementById("api-key-input");
  if (apiKeyInput) {
    apiKeyInput.value = getStoredApiKey();
    apiKeyInput.addEventListener("input", () => {
      safeStorageSet(window.sessionStorage, "qchat_api_key", apiKeyInput.value);
    });
    apiKeyInput.addEventListener("change", () => {
      populateModelSelects();
      loadTemplates();
      refreshSessionsList();
    });
  }

  // Hydrate BYOK fields & bindings
  const rememberToggle = document.getElementById("byok-remember-toggle");
  if (rememberToggle) {
    rememberToggle.checked = shouldRememberByok();
    rememberToggle.addEventListener("change", () => {
      if (rememberToggle.checked) safeStorageSet(window.localStorage, REMEMBER_BYOK_KEY, "1");
      else safeStorageRemove(window.localStorage, REMEMBER_BYOK_KEY);
      for (const cfg of Object.values(BYOK_STORAGE_KEYS)) {
        const el = document.getElementById(cfg.inputId);
        if (el) setByokValue(cfg.storage, el.value.trim());
      }
    });
  }

  for (const cfg of Object.values(BYOK_STORAGE_KEYS)) {
    const el = document.getElementById(cfg.inputId);
    if (el) el.value = getByokValue(cfg.storage);
  }

  document.getElementById("byok-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    for (const cfg of Object.values(BYOK_STORAGE_KEYS)) {
      const el = document.getElementById(cfg.inputId);
      if (el) setByokValue(cfg.storage, el.value.trim());
    }
    setStatus(
      "providers-status",
      shouldRememberByok()
        ? "API keys saved in browser localStorage."
        : "API keys saved for this browser session.",
    );
    await checkHealth();
    await loadProvidersStatus();
  });

  document.getElementById("clear-byok-btn").addEventListener("click", async () => {
    for (const cfg of Object.values(BYOK_STORAGE_KEYS)) {
      safeStorageRemove(window.sessionStorage, cfg.storage);
      safeStorageRemove(window.localStorage, cfg.storage);
      const el = document.getElementById(cfg.inputId);
      if (el) el.value = "";
    }
    setStatus("providers-status", "All saved API keys cleared.");
    await checkHealth();
    await loadProvidersStatus();
  });

  document.querySelectorAll(".test-key-btn").forEach((btn) => {
    btn.addEventListener("click", () => handleTestProviderKey(btn.dataset.provider, btn));
  });

  // Local discovery & custom model forms
  document.getElementById("local-discover-form").addEventListener("submit", handleScanLocalModels);
  document.getElementById("custom-model-form").addEventListener("submit", handleCreateCustomModel);

  // Chat Studio events (auto-fit textarea + IME-safe Enter submit)
  const chatForm = document.getElementById("chat-form");
  const chatInput = document.getElementById("chat-input");
  const supportsFieldSizing = CSS.supports("field-sizing", "content");

  chatInput.addEventListener("input", () => {
    chatInput.setCustomValidity("");
    if (!supportsFieldSizing && chatInput.parentNode?.dataset) {
      chatInput.parentNode.dataset.replicatedValue = chatInput.value;
    }
  });
  chatInput.addEventListener("compositionend", (e) => {
    lastCompositionEndAt = e.timeStamp;
  });
  chatInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (e.isComposing) return;
      if (lastCompositionEndAt !== null && Math.abs(e.timeStamp - lastCompositionEndAt) < 50) {
        return;
      }
      chatForm.requestSubmit();
    }
  });
  chatForm.addEventListener("submit", handleChatSubmit);
  document.getElementById("chat-stop-btn").addEventListener("click", () => {
    chatAbortController?.abort();
  });
  document.getElementById("new-session-btn").addEventListener("click", () => {
    activateTab(document.getElementById("tab-btn-chat"));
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
  document.getElementById("load-prom-btn").addEventListener("click", loadPrometheusPreview);
  document.getElementById("prom-preview-details").addEventListener("toggle", (e) => {
    if (e.target.open && !document.getElementById("prom-preview-text").textContent.trim()) {
      loadPrometheusPreview();
    }
  });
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
