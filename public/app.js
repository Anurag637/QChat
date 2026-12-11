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
const WORKBENCH_OPEN_KEY = "qchat_workbench_open";
const DLG_BYOK_INPUTS = {
  google: "dlg-key-google",
  groq: "dlg-key-groq",
  openrouter: "dlg-key-openrouter",
  huggingface: "dlg-key-hf",
};
const MAX_ATTACHMENTS = 5;
const MAX_FILE_BYTES = 3500000;
const MAX_TEXT_CHARS = 100000;
const ALLOWED_IMAGE_MIMES = new Set(["image/png", "image/jpeg", "image/jpg", "image/webp", "image/gif"]);

let cachedModels = [];
let cachedTemplates = [];
let cachedSessions = [];
let cachedAgents = [];
let sessionsFetchSeq = 0;
let activeSessionId = null;
let chatHistory = [];
let pendingAttachments = [];
let editingTurnIndex = null;
let chatAbortController = null;
let codeBlockCounter = 0;
let metricsRefreshTimer = null;
let gatewayEnv = { isServerless: false, databaseEphemeral: false };
let lastCompositionEndAt = null;
let authState = { authenticated: false, user: null, google_oauth_enabled: false, vault_keys: [] };
let authMode = "login";
let activeSessionIsPublic = false;
let isSharedViewerMode = false;

const VAULT_PROVIDERS = [
  { id: "google", label: "Google Gemini", placeholder: "AIza..." },
  { id: "groq", label: "Groq", placeholder: "gsk_..." },
  { id: "openrouter", label: "OpenRouter", placeholder: "sk-or-..." },
  { id: "huggingface", label: "Hugging Face", placeholder: "hf_..." },
];

function currentMirroredSessionsKey() {
  return authState.authenticated && authState.user?.id
    ? `qchat_sessions_mirror_${authState.user.id}`
    : LOCAL_SESSIONS_KEY;
}

function isSafeImageDataUrl(rawUrl) {
  return /^data:image\/(png|jpeg|jpg|webp|gif);base64,[A-Za-z0-9+/=]+$/i.test(String(rawUrl || "").trim());
}

function isLikelyTextFile(file) {
  const name = (file.name || "").toLowerCase();
  const mime = (file.type || "").toLowerCase();
  if (mime.startsWith("text/")) return true;
  if (mime === "application/json" || mime === "application/yaml" || mime === "application/x-yaml" || mime === "application/sql") {
    return true;
  }
  return /\.(txt|md|markdown|csv|tsv|json|ya?ml|py|js|mjs|cjs|ts|tsx|jsx|sql|html?|css|sh|bash|xml|log|ini|toml|env|cfg)$/i.test(name);
}

function selectValueIfValid(selectEl, value, fallback = "") {
  if (!selectEl) return;
  const target = value || fallback;
  const exists = Array.from(selectEl.options).some((opt) => opt.value === target);
  selectEl.value = exists ? target : fallback;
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
    const raw = window.localStorage.getItem(currentMirroredSessionsKey());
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
    window.localStorage.setItem(currentMirroredSessionsKey(), JSON.stringify(trimmed));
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
  ["tab-btn-agents", document.getElementById("panel-agents")],
  ["tab-btn-lab", document.getElementById("panel-lab")],
  ["tab-btn-providers", document.getElementById("panel-providers")],
  ["tab-btn-metrics", document.getElementById("panel-metrics")],
  ["tab-btn-models", document.getElementById("panel-models")],
]);

function setWorkbenchExpanded(expanded, persist = true) {
  const toggle = document.getElementById("dev-mode-toggle");
  const nav = document.getElementById("workbench-nav");
  if (nav) nav.hidden = !expanded;
  if (toggle) toggle.setAttribute("aria-expanded", String(Boolean(expanded)));
  if (persist) safeStorageSet(window.localStorage, WORKBENCH_OPEN_KEY, expanded ? "1" : "0");
}

function activateTab(selectedBtn) {
  if (!selectedBtn) return;
  if (selectedBtn.closest("#workbench-nav")) {
    setWorkbenchExpanded(true, false);
  }
  for (const btn of tabButtons) {
    const isSelected = btn === selectedBtn;
    btn.setAttribute("aria-selected", String(isSelected));
    const panel = tabPanels.get(btn.id);
    if (panel) {
      panel.hidden = !isSelected;
      if (isSelected) {
        panel.setAttribute("tabindex", "0");
        if (panel.classList.contains("workspace-scroll")) panel.scrollTop = 0;
      } else {
        panel.removeAttribute("tabindex");
      }
    }
  }

  if (isMobileViewport()) closeMobileDrawer(false);

  if (selectedBtn.id === "tab-btn-providers") loadProvidersStatus();
  else if (selectedBtn.id === "tab-btn-metrics") loadMetrics();
  else if (selectedBtn.id === "tab-btn-models") loadModels();
  else if (selectedBtn.id === "tab-btn-agents") loadAgentsWorkspace();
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
    const vaultLive = (authState.vault_keys || []).filter((k) => k.configured).map((k) => k.provider);
    const live = Array.from(new Set([...(data.live_providers || []), ...byokLive, ...vaultLive]));
    const openCircuits = (data.open_circuits || []).length;

    const label = live.length > 0 ? `Live: ${live.join(", ")}` : "Demo Mode (Mock)";
    if (statusEl) {
      statusEl.textContent = openCircuits > 0 ? `${label} · ${openCircuits} open` : label;
    }
    if (dot) dot.className = openCircuits > 0 || live.length === 0 ? "status-dot" : "status-dot healthy";
    if (keysHint) {
      keysHint.textContent = live.length > 0 ? `${live.length} active provider(s)` : "Connect providers (Demo)";
    }

    const isMockOnly = live.length === 0;
    if (demoBtn) demoBtn.hidden = !isMockOnly;
    if (demoBanner) demoBanner.hidden = !isMockOnly;
    if (apiKeyBar) apiKeyBar.hidden = !data.auth_required;
    if (cloudNotice) cloudNotice.hidden = !gatewayEnv.isServerless;
    const localUrlInput = document.getElementById("local-url-input");
    const scanLocalBtn = document.getElementById("scan-local-btn");
    if (localUrlInput) localUrlInput.disabled = gatewayEnv.isServerless;
    if (scanLocalBtn) {
      scanLocalBtn.disabled = gatewayEnv.isServerless;
      scanLocalBtn.title = gatewayEnv.isServerless ? "Localhost runners require running QChat locally." : "";
    }
    if (localDetails && gatewayEnv.isServerless) {
      localDetails.open = false;
    }
    for (const selId of ["chat-policy", "routing-policy", "profile-routing-policy"]) {
      const sel = document.getElementById(selId);
      const opt = sel?.querySelector('option[value="local_first"]');
      if (opt) opt.hidden = gatewayEnv.isServerless;
      if (gatewayEnv.isServerless && sel && sel.value === "local_first") sel.value = "balanced";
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
    { id: "profile-preferred-model", defaultLabel: "Auto-Route (Smart Router)" },
    { id: "agent-planner-model", defaultLabel: "Auto-Route (Smart Router)" },
    { id: "agent-synth-model", defaultLabel: "Auto-Route (Smart Router)" },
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

    document.querySelectorAll(".msg-retry-select").forEach((sel) => {
      clearElement(sel);
      const first = document.createElement("option");
      first.value = "";
      first.textContent = "Switch model...";
      sel.appendChild(first);
      for (const m of models) {
        const opt = document.createElement("option");
        opt.value = m.id;
        opt.textContent = `${m.display_name} (${m.provider})`;
        sel.appendChild(opt);
      }
    });
  } catch (err) {
    setStatus("form-status", `Failed to load models: ${err.message}`, true);
  }
}

function updateDeleteTemplateBtn() {
  const delBtn = document.getElementById("delete-template-btn");
  const sel = document.getElementById("template-select");
  if (!delBtn || !sel) return;
  const found = cachedTemplates.find((t) => t.id === sel.value) || null;
  delBtn.hidden = !(found && !found.is_builtin);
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
    updateDeleteTemplateBtn();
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

function isSafeHttpUrl(rawUrl) {
  try {
    const parsed = new URL(rawUrl, window.location.origin);
    return parsed.protocol === "http:" || parsed.protocol === "https:";
  } catch {
    return false;
  }
}

function appendInlineNodes(target, lineText) {
  const tokenRegex = /(`[^`]+`|\[[^\]\n]+\]\(([^)\s]+)\)|\*\*[^*\n]+\*\*|~~[^~\n]+~~|\*[^*\n]+\*)/g;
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
    } else if (token.startsWith("[") && match[2]) {
      const closeBracket = token.indexOf("](");
      const label = closeBracket > 1 ? token.slice(1, closeBracket) : token;
      const href = match[2];
      if (isSafeHttpUrl(href)) {
        const a = document.createElement("a");
        a.href = href;
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        a.textContent = label;
        target.appendChild(a);
      } else {
        target.appendChild(document.createTextNode(token));
      }
    } else if (token.startsWith("**") && token.endsWith("**") && token.length > 4) {
      const strong = document.createElement("strong");
      strong.textContent = token.slice(2, -2);
      target.appendChild(strong);
    } else if (token.startsWith("~~") && token.endsWith("~~") && token.length > 4) {
      const del = document.createElement("del");
      del.textContent = token.slice(2, -2);
      target.appendChild(del);
    } else if (token.startsWith("*") && token.endsWith("*") && token.length > 2) {
      const em = document.createElement("em");
      em.textContent = token.slice(1, -1);
      target.appendChild(em);
    } else {
      target.appendChild(document.createTextNode(token));
    }
    lastIndex = match.index + token.length;
  }
  if (lastIndex < lineText.length) {
    target.appendChild(document.createTextNode(lineText.slice(lastIndex)));
  }
}

function splitTableRow(rowLine) {
  let trimmed = rowLine.trim();
  if (trimmed.startsWith("|")) trimmed = trimmed.slice(1);
  if (trimmed.endsWith("|")) trimmed = trimmed.slice(0, -1);
  return trimmed.split("|").map((cell) => cell.trim());
}

function isTableSeparatorLine(line) {
  const t = line.trim();
  return t.includes("|") && /^\|?(\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?$/.test(t);
}

function appendHighlightedCode(codeEl, rawText) {
  if (!rawText || rawText.length > 40000) {
    codeEl.textContent = rawText;
    return;
  }
  const tokenRe =
    /(#[^\n]*|\/\/[^\n]*|\/\*[\s\S]*?\*\/)|("(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')|(\b\d+(?:\.\d+)?\b)|(\b(?:async|await|break|case|class|const|continue|def|default|del|elif|else|enum|except|export|extends|false|False|finally|for|from|function|if|import|in|interface|is|lambda|let|match|None|not|null|or|pass|raise|return|SELECT|FROM|WHERE|INSERT|UPDATE|DELETE|JOIN|GROUP|ORDER|BY|LIMIT|switch|throw|true|True|try|type|typeof|undefined|var|while|with|yield)\b)/g;

  let lastIndex = 0;
  let match;
  while ((match = tokenRe.exec(rawText)) !== null) {
    if (match.index > lastIndex) {
      codeEl.appendChild(document.createTextNode(rawText.slice(lastIndex, match.index)));
    }
    const span = document.createElement("span");
    if (match[1]) span.className = "tok-cmt";
    else if (match[2]) span.className = "tok-str";
    else if (match[3]) span.className = "tok-num";
    else span.className = "tok-kw";
    span.textContent = match[0];
    codeEl.appendChild(span);
    lastIndex = match.index + match[0].length;
  }
  if (lastIndex < rawText.length) {
    codeEl.appendChild(document.createTextNode(rawText.slice(lastIndex)));
  }
}

function appendProseBlock(container, proseText) {
  const lines = proseText.split(/\r?\n/);
  let listEl = null;
  let listType = null;
  let quoteBuffer = [];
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

  const flushQuote = () => {
    if (quoteBuffer.length === 0) return;
    const bq = document.createElement("blockquote");
    const p = document.createElement("p");
    quoteBuffer.forEach((line, idx) => {
      if (idx > 0) p.appendChild(document.createElement("br"));
      appendInlineNodes(p, line);
    });
    bq.appendChild(p);
    container.appendChild(bq);
    quoteBuffer = [];
  };

  for (let i = 0; i < lines.length; i += 1) {
    const trimmed = lines[i].trim();
    if (!trimmed) {
      flushPara();
      flushList();
      flushQuote();
      continue;
    }

    if (/^(?:---|\*\*\*|___)$/.test(trimmed)) {
      flushPara();
      flushList();
      flushQuote();
      container.appendChild(document.createElement("hr"));
      continue;
    }

    if (trimmed.includes("|") && i + 1 < lines.length && isTableSeparatorLine(lines[i + 1])) {
      flushPara();
      flushList();
      flushQuote();
      const wrap = document.createElement("div");
      wrap.className = "md-table-wrap";
      const table = document.createElement("table");
      table.className = "md-table";

      const thead = document.createElement("thead");
      const headRow = document.createElement("tr");
      const headers = splitTableRow(trimmed);
      for (const hText of headers) {
        const th = document.createElement("th");
        appendInlineNodes(th, hText);
        headRow.appendChild(th);
      }
      thead.appendChild(headRow);
      table.appendChild(thead);

      const tbody = document.createElement("tbody");
      i += 2;
      while (i < lines.length && lines[i].trim().includes("|")) {
        const bodyRow = document.createElement("tr");
        const cells = splitTableRow(lines[i].trim());
        headers.forEach((_, colIdx) => {
          const td = document.createElement("td");
          appendInlineNodes(td, cells[colIdx] || "");
          bodyRow.appendChild(td);
        });
        tbody.appendChild(bodyRow);
        i += 1;
      }
      i -= 1;
      table.appendChild(tbody);
      wrap.appendChild(table);
      container.appendChild(wrap);
      continue;
    }

    const quoteMatch = trimmed.match(/^>\s?(.*)$/);
    if (quoteMatch) {
      flushPara();
      flushList();
      quoteBuffer.push(quoteMatch[1]);
      continue;
    }
    flushQuote();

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
  flushQuote();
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
      appendHighlightedCode(code, codeContent.replace(/\n$/, ""));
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

function renderAttachmentsTray() {
  const tray = document.getElementById("attachments-tray");
  if (!tray) return;
  clearElement(tray);
  if (pendingAttachments.length === 0) {
    tray.hidden = true;
    return;
  }
  tray.hidden = false;

  pendingAttachments.forEach((att, idx) => {
    const chip = document.createElement("div");
    chip.className = "att-chip";

    if (att.data_url && isSafeImageDataUrl(att.data_url)) {
      const img = document.createElement("img");
      img.className = "att-thumb";
      img.src = att.data_url;
      img.alt = att.name;
      chip.appendChild(img);
    }

    const nameSpan = document.createElement("span");
    nameSpan.className = "att-name";
    nameSpan.textContent = att.name;

    const removeBtn = document.createElement("button");
    removeBtn.type = "button";
    removeBtn.className = "att-remove";
    removeBtn.setAttribute("aria-label", `Remove ${att.name}`);
    removeBtn.textContent = "×";
    removeBtn.addEventListener("click", () => {
      pendingAttachments.splice(idx, 1);
      renderAttachmentsTray();
    });

    chip.append(nameSpan, removeBtn);
    tray.appendChild(chip);
  });
}

function readFileAsDataUrl(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => reject(new Error(`Could not read ${file.name}`));
    reader.readAsDataURL(file);
  });
}

async function addAttachmentFiles(fileList) {
  const files = Array.from(fileList || []);
  if (files.length === 0) return;

  const perFileLimit = gatewayEnv.isServerless ? 2.5 * 1024 * 1024 : MAX_FILE_BYTES;
  for (const file of files) {
    if (pendingAttachments.length >= MAX_ATTACHMENTS) {
      setStatus("chat-status", `Maximum ${MAX_ATTACHMENTS} attachments per message.`, true);
      break;
    }
    if (file.size > perFileLimit) {
      setStatus(
        "chat-status",
        `${file.name} exceeds ${gatewayEnv.isServerless ? "2.5 MB cloud upload" : "3.5 MB attachment"} limit.`,
        true,
      );
      continue;
    }

    const mime = (file.type || "").toLowerCase();
    if (ALLOWED_IMAGE_MIMES.has(mime)) {
      try {
        const dataUrl = await readFileAsDataUrl(file);
        pendingAttachments.push({ name: file.name || "image.png", mime_type: mime, data_url: dataUrl });
      } catch (err) {
        setStatus("chat-status", err.message, true);
      }
      continue;
    }

    if (mime.startsWith("image/")) {
      setStatus("chat-status", `Unsupported image format for ${file.name}. Use PNG, JPEG, WEBP, or GIF.`, true);
      continue;
    }

    if (!isLikelyTextFile(file)) {
      setStatus("chat-status", `Unsupported file type for ${file.name}. Attach images or plain-text/code/CSV files.`, true);
      continue;
    }

    try {
      const rawText = await file.text();
      if (rawText.includes("\u0000")) {
        setStatus("chat-status", `${file.name} appears to contain binary data and was skipped.`, true);
        continue;
      }
      let textContent = rawText;
      if (rawText.length > MAX_TEXT_CHARS) {
        const sliced = rawText.slice(0, MAX_TEXT_CHARS);
        if ((file.name || "").toLowerCase().endsWith(".csv")) {
          const lastNl = sliced.lastIndexOf("\n");
          textContent = lastNl > 0 ? sliced.slice(0, lastNl) : sliced;
        } else {
          textContent = `${sliced}\n\n[Truncated to ${MAX_TEXT_CHARS} chars]`;
        }
      }
      pendingAttachments.push({
        name: file.name || "snippet.txt",
        mime_type: mime || "text/plain",
        text_content: textContent,
      });
    } catch {
      setStatus("chat-status", `Could not read ${file.name} as text.`, true);
    }
  }

  renderAttachmentsTray();
}

function clearEditMode() {
  editingTurnIndex = null;
  const banner = document.getElementById("edit-banner");
  if (banner) banner.hidden = true;
}

function startEditMessage(turnIndex) {
  const entry = chatHistory[turnIndex];
  if (!entry || entry.role !== "user") return;
  editingTurnIndex = turnIndex;
  const input = document.getElementById("chat-input");
  const banner = document.getElementById("edit-banner");
  if (input) {
    input.value = entry.content || "";
    if (input.parentNode?.dataset) input.parentNode.dataset.replicatedValue = input.value;
    input.focus();
  }
  pendingAttachments = Array.isArray(entry.attachments) ? entry.attachments.map((a) => ({ ...a })) : [];
  renderAttachmentsTray();
  if (banner) banner.hidden = false;
  setStatus("chat-status", "Editing previous turn — submit to resend cleanly.");
}

async function submitChatFeedback(requestId, rating, upBtn, downBtn, turnIndex) {
  if (!requestId) return;
  try {
    const res = await fetch(`${API_BASE}/chat/feedback`, {
      method: "POST",
      headers: buildHeaders(true),
      body: JSON.stringify({ request_id: requestId, rating }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `HTTP ${res.status}`);
    }
    if (chatHistory[turnIndex]) chatHistory[turnIndex].feedback = rating;
    upBtn.classList.toggle("active-fb", rating === "up");
    downBtn.classList.toggle("active-fb", rating === "down");
    upBtn.setAttribute("aria-pressed", String(rating === "up"));
    downBtn.setAttribute("aria-pressed", String(rating === "down"));
  } catch (err) {
    setStatus("chat-status", `Feedback error: ${err.message}`, true);
  }
}

function renderChatThreadFromHistory() {
  clearChatBubbles();
  let prevUser = "";
  chatHistory.forEach((m, idx) => {
    if (m.role === "user") {
      prevUser = m.content || "";
      appendChatBubble("user", m.content, "", "", "", {
        attachments: m.attachments || [],
        turnIndex: idx,
      });
    } else {
      const meta = m.model_used
        ? `${m.model_used} · ${(m.latency_ms || 0).toFixed(0)}ms · $${(m.cost_estimate || 0).toFixed(6)}`
        : "Assistant";
      const detail = m.strategy_used ? `Strategy: ${m.strategy_used}` : "";
      appendChatBubble("assistant", m.content, meta, detail, prevUser, {
        turnIndex: idx,
        requestId: m.request_id || null,
        feedback: m.feedback || null,
      });
    }
  });
}

function appendChatBubble(role, content, metaSummary = "", traceDetail = "", triggerPrompt = "", options = {}) {
  const thread = document.getElementById("chat-thread");
  const empty = document.getElementById("chat-empty");
  if (empty) empty.hidden = true;

  const turnIndex = Number.isInteger(options.turnIndex) ? options.turnIndex : -1;
  const bubble = document.createElement("article");
  bubble.className = `chat-msg ${role}`;

  if (role === "user") {
    const atts = Array.isArray(options.attachments) ? options.attachments : [];
    if (atts.length > 0) {
      const attRow = document.createElement("div");
      attRow.className = "user-attachments-row";
      for (const att of atts) {
        if (att.data_url && isSafeImageDataUrl(att.data_url)) {
          const img = document.createElement("img");
          img.className = "user-att-img";
          img.src = att.data_url;
          img.alt = att.name || "Attached image";
          attRow.appendChild(img);
        } else {
          const badge = document.createElement("span");
          badge.className = "user-att-badge mono";
          badge.textContent = att.name || "file";
          attRow.appendChild(badge);
        }
      }
      bubble.appendChild(attRow);
    }

    const pill = document.createElement("div");
    pill.className = "user-bubble";
    pill.textContent = content;
    bubble.appendChild(pill);

    if (turnIndex >= 0) {
      const uActions = document.createElement("div");
      uActions.className = "user-msg-actions";
      const editBtn = document.createElement("button");
      editBtn.type = "button";
      editBtn.className = "msg-action-btn msg-edit-btn";
      editBtn.textContent = "Edit";
      editBtn.addEventListener("click", () => startEditMessage(turnIndex));
      uActions.appendChild(editBtn);
      bubble.appendChild(uActions);
    }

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

  const regenBtn = document.createElement("button");
  regenBtn.type = "button";
  regenBtn.className = "msg-action-btn msg-regen-btn";
  regenBtn.textContent = "Regenerate";
  regenBtn.hidden = turnIndex < 1;
  regenBtn.addEventListener("click", () => {
    const idx = Number.isInteger(bubble._turnIndex) ? bubble._turnIndex : turnIndex;
    regenerateTurn(idx, null);
  });
  actions.appendChild(regenBtn);

  const switchSel = document.createElement("select");
  switchSel.className = "msg-retry-select";
  switchSel.setAttribute("aria-label", "Retry with another model");
  switchSel.hidden = turnIndex < 1;
  const switchPlaceholder = document.createElement("option");
  switchPlaceholder.value = "";
  switchPlaceholder.textContent = "Switch model...";
  switchSel.appendChild(switchPlaceholder);
  for (const m of cachedModels) {
    const opt = document.createElement("option");
    opt.value = m.id;
    opt.textContent = `${m.display_name} (${m.provider})`;
    switchSel.appendChild(opt);
  }
  switchSel.addEventListener("change", () => {
    const targetModel = switchSel.value;
    switchSel.value = "";
    if (!targetModel) return;
    const idx = Number.isInteger(bubble._turnIndex) ? bubble._turnIndex : turnIndex;
    regenerateTurn(idx, targetModel);
  });
  actions.appendChild(switchSel);

  let currentRequestId = options.requestId || null;
  const upBtn = document.createElement("button");
  upBtn.type = "button";
  upBtn.className = `msg-action-btn msg-feedback-btn${options.feedback === "up" ? " active-fb" : ""}`;
  upBtn.textContent = "👍";
  upBtn.setAttribute("aria-label", "Good response");
  upBtn.setAttribute("aria-pressed", String(options.feedback === "up"));

  const downBtn = document.createElement("button");
  downBtn.type = "button";
  downBtn.className = `msg-action-btn msg-feedback-btn${options.feedback === "down" ? " active-fb" : ""}`;
  downBtn.textContent = "👎";
  downBtn.setAttribute("aria-label", "Needs improvement");
  downBtn.setAttribute("aria-pressed", String(options.feedback === "down"));

  const syncFeedbackVisibility = () => {
    const hasId = Boolean(currentRequestId);
    upBtn.hidden = !hasId;
    downBtn.hidden = !hasId;
  };
  syncFeedbackVisibility();

  upBtn.addEventListener("click", () => {
    const idx = Number.isInteger(bubble._turnIndex) ? bubble._turnIndex : turnIndex;
    submitChatFeedback(currentRequestId, "up", upBtn, downBtn, idx);
  });
  downBtn.addEventListener("click", () => {
    const idx = Number.isInteger(bubble._turnIndex) ? bubble._turnIndex : turnIndex;
    submitChatFeedback(currentRequestId, "down", upBtn, downBtn, idx);
  });
  actions.append(upBtn, downBtn);

  if (triggerPrompt) {
    const arenaCompareBtn = document.createElement("button");
    arenaCompareBtn.type = "button";
    arenaCompareBtn.className = "msg-action-btn msg-arena-btn";
    arenaCompareBtn.textContent = "Compare in Arena";
    arenaCompareBtn.addEventListener("click", () => {
      document.getElementById("prompt-input").value = triggerPrompt;
      activateTab(document.getElementById("tab-btn-lab"));
      handleArenaRun();
    });
    actions.appendChild(arenaCompareBtn);
  }

  const timelineDetails = document.createElement("details");
  timelineDetails.className = "agent-timeline-box";
  timelineDetails.hidden = true;
  const timelineSummary = document.createElement("summary");
  timelineSummary.textContent = "Agent Steps & Sources";
  const timelineList = document.createElement("ol");
  timelineList.className = "agent-steps-list";
  timelineDetails.append(timelineSummary, timelineList);

  const extrasSlot = document.createElement("div");
  extrasSlot.className = "agent-extras-slot";

  const addAgentStep = (titleText, previewText = "", badgeText = "", citations = []) => {
    timelineDetails.hidden = false;
    timelineDetails.open = true;
    const li = document.createElement("li");
    li.className = "agent-step-item";

    const headRow = document.createElement("div");
    headRow.className = "agent-step-head";
    if (badgeText) {
      const b = document.createElement("span");
      b.className = "badge";
      b.textContent = badgeText;
      headRow.appendChild(b);
    }
    const labelEl = document.createElement("strong");
    labelEl.textContent = titleText;
    headRow.appendChild(labelEl);
    li.appendChild(headRow);

    if (previewText) {
      const pre = document.createElement("div");
      pre.className = "agent-step-preview";
      pre.textContent = previewText;
      li.appendChild(pre);
    }

    if (Array.isArray(citations) && citations.length > 0) {
      const citRow = document.createElement("div");
      citRow.className = "agent-citations-row";
      for (const c of citations.slice(0, 6)) {
        if (!c?.url && !c?.title) continue;
        if (c.url && isSafeHttpUrl(c.url)) {
          const a = document.createElement("a");
          a.className = "agent-citation-link";
          a.href = c.url;
          a.target = "_blank";
          a.rel = "noopener noreferrer";
          a.textContent = c.title || c.url;
          citRow.appendChild(a);
        } else if (c.title) {
          const span = document.createElement("span");
          span.className = "badge";
          span.textContent = c.title;
          citRow.appendChild(span);
        }
      }
      if (citRow.childElementCount > 0) li.appendChild(citRow);
    }

    timelineList.appendChild(li);
    thread.scrollTop = thread.scrollHeight;
  };

  const renderAgentChart = (chartPayload) => {
    if (!chartPayload || !Array.isArray(chartPayload.series) || chartPayload.series.length === 0) return;
    const card = document.createElement("div");
    card.className = "agent-chart-card";
    const heading = document.createElement("strong");
    heading.textContent = chartPayload.title || "Dataset Chart";
    card.appendChild(heading);

    const nums = chartPayload.series.map((s) => Number(s.value) || 0);
    const mags = nums.map((n) => Math.abs(n));
    const maxMag = Math.max(...mags, 1e-9);
    const hasPositive = nums.some((n) => n > 0);
    for (let i = 0; i < chartPayload.series.length; i++) {
      const pt = chartPayload.series[i];
      const rawVal = nums[i];
      const row = document.createElement("div");
      row.className = "agent-chart-row";
      const lbl = document.createElement("span");
      lbl.textContent = String(pt.label || "");
      const bar = document.createElement("progress");
      bar.className = "score-progress";
      bar.max = maxMag;
      bar.value = hasPositive ? Math.max(0, rawVal) : Math.abs(rawVal);
      const valSpan = document.createElement("span");
      valSpan.className = "mono num";
      valSpan.textContent = String(pt.value);
      row.append(lbl, bar, valSpan);
      card.appendChild(row);
    }
    extrasSlot.appendChild(card);
    thread.scrollTop = thread.scrollHeight;
  };

  const renderApprovalPrompt = (approvalData, onDecision) => {
    const card = document.createElement("div");
    card.className = "agent-approval-card";
    const title = document.createElement("strong");
    title.textContent = `Approval Required: ${approvalData.tool_name}`;
    const desc = document.createElement("span");
    desc.className = "hint";
    desc.textContent = approvalData.reason || "Approve this action to let the agent continue.";
    const pre = document.createElement("pre");
    pre.className = "mono";
    pre.textContent = JSON.stringify(approvalData.arguments || {}, null, 2);

    const btnRow = document.createElement("div");
    btnRow.className = "form-actions";
    const approveBtn = document.createElement("button");
    approveBtn.type = "button";
    approveBtn.className = "btn-accent btn-compact";
    approveBtn.textContent = "Approve & Run";
    const declineBtn = document.createElement("button");
    declineBtn.type = "button";
    declineBtn.className = "btn-ghost btn-compact";
    declineBtn.textContent = "Decline";

    const decide = async (ok) => {
      approveBtn.disabled = true;
      declineBtn.disabled = true;
      await onDecision(ok, card);
    };
    approveBtn.addEventListener("click", () => decide(true));
    declineBtn.addEventListener("click", () => decide(false));

    btnRow.append(approveBtn, declineBtn);
    card.append(title, desc, pre, btnRow);
    extrasSlot.appendChild(card);
    thread.scrollTop = thread.scrollHeight;
  };

  bubble._turnIndex = turnIndex;
  const attachRuntimeMetadata = (finalTurnIdx, requestId) => {
    bubble._turnIndex = finalTurnIdx;
    currentRequestId = requestId || currentRequestId;
    regenBtn.hidden = finalTurnIdx < 1;
    switchSel.hidden = finalTurnIdx < 1;
    syncFeedbackVisibility();
  };

  bubble.append(head, timelineDetails, extrasSlot, prose, actions);
  thread.appendChild(bubble);
  thread.scrollTop = thread.scrollHeight;
  return {
    bubble,
    prose,
    traceSummary,
    traceBody,
    attachRuntimeMetadata,
    addAgentStep,
    renderAgentChart,
    renderApprovalPrompt,
  };
}

function renderSessionsList() {
  const list = document.getElementById("sessions-list");
  const query = (document.getElementById("sessions-search")?.value || "").trim().toLowerCase();
  clearElement(list);

  const filtered = cachedSessions.filter((s) => {
    if (!query) return true;
    return (
      (s.title || "").toLowerCase().includes(query) ||
      (s.routing_policy || "").toLowerCase().includes(query)
    );
  });

  if (filtered.length === 0) {
    const hint = document.createElement("p");
    hint.className = "hint";
    hint.textContent = cachedSessions.length === 0 ? "No conversations yet." : "No matching conversations.";
    list.appendChild(hint);
    return;
  }

  for (const s of filtered) {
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

    const rowActions = document.createElement("div");
    rowActions.className = "session-actions";

    const renameBtn = document.createElement("button");
    renameBtn.type = "button";
    renameBtn.className = "session-rename-btn";
    renameBtn.setAttribute("aria-label", `Rename ${s.title}`);
    renameBtn.textContent = "✎";
    renameBtn.addEventListener("click", () => {
      const inp = document.createElement("input");
      inp.type = "text";
      inp.className = "session-rename-input";
      inp.value = s.title;
      inp.setAttribute("aria-label", "Conversation title");
      let done = false;
      const finish = async (save) => {
        if (done) return;
        done = true;
        const nextTitle = inp.value.trim();
        if (save && nextTitle && nextTitle !== s.title) {
          await renameSession(s.id, nextTitle);
        } else {
          renderSessionsList();
        }
      };
      inp.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter") {
          ev.preventDefault();
          finish(true);
        } else if (ev.key === "Escape") {
          ev.preventDefault();
          finish(false);
        }
      });
      inp.addEventListener("blur", () => finish(true));
      clearElement(row);
      row.appendChild(inp);
      inp.focus();
      inp.select();
    });

    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "session-delete-btn";
    delBtn.setAttribute("aria-label", `Delete ${s.title}`);
    delBtn.textContent = "×";
    delBtn.addEventListener("click", () => deleteSession(s.id));

    rowActions.append(renameBtn, delBtn);
    row.append(selectBtn, rowActions);
    list.appendChild(row);
  }
}

async function renameSession(sessionId, newTitle) {
  const clean = newTitle.trim().slice(0, 200);
  if (!clean) {
    renderSessionsList();
    return;
  }
  const map = readMirroredSessions();
  if (map[sessionId]) {
    map[sessionId].title = clean;
    writeMirroredSessions(map);
  }
  try {
    await fetch(`${API_BASE}/sessions/${encodeURIComponent(sessionId)}`, {
      method: "PATCH",
      headers: buildHeaders(true),
      body: JSON.stringify({ title: clean }),
    });
  } catch {
    // Fallback mirror already updated
  }
  await refreshSessionsList();
}

async function refreshSessionsList() {
  const reqSeq = ++sessionsFetchSeq;
  let serverSessions = [];
  try {
    const res = await fetch(`${API_BASE}/sessions`, { headers: buildHeaders(false) });
    if (res.ok) serverSessions = await res.json();
  } catch {
    // Fallback to client mirror
  }
  if (reqSeq !== sessionsFetchSeq) return;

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

  cachedSessions = Array.from(mergedMap.values()).sort((a, b) =>
    (b.updated_at || "").localeCompare(a.updated_at || ""),
  );
  renderSessionsList();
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
    if (isSharedViewerMode) {
      exitSharedViewerMode(false);
    }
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
    activeSessionIsPublic = Boolean(sess.is_public);
    clearEditMode();
    document.getElementById("chat-system-prompt").value = sess.system_prompt || "";
    selectValueIfValid(document.getElementById("chat-policy"), sess.routing_policy, "balanced");
    selectValueIfValid(document.getElementById("chat-model"), sess.preferred_model, "");

    activateTab(document.getElementById("tab-btn-chat"));
    chatHistory = (sess.messages || []).map((m) => ({
      role: m.role,
      content: m.content,
      model_used: m.model_used || null,
      strategy_used: m.strategy_used || "",
      latency_ms: m.latency_ms || 0,
      cost_estimate: m.cost_estimate || 0,
      request_id: m.request_id || null,
      feedback: m.feedback || null,
    }));
    renderChatThreadFromHistory();
    updateShareButtons();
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
  activeSessionIsPublic = false;
  chatHistory = [];
  pendingAttachments = [];
  renderAttachmentsTray();
  clearEditMode();
  clearChatBubbles();
  const sysEl = document.getElementById("chat-system-prompt");
  const modelEl = document.getElementById("chat-model");
  const policyEl = document.getElementById("chat-policy");
  if (sysEl) sysEl.value = "";
  const user = authState.authenticated ? authState.user : null;
  selectValueIfValid(modelEl, user?.preferred_model || "", "");
  selectValueIfValid(policyEl, user?.routing_policy || "balanced", "balanced");
  updateShareButtons();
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

async function runChatTurn(opts = {}) {
  const input = document.getElementById("chat-input");
  const sendBtn = document.getElementById("chat-send-btn");
  const stopBtn = document.getElementById("chat-stop-btn");
  if (sendBtn.disabled) return;

  const reuseLastUser = Boolean(opts.reuseLastUser);
  const replaceHistory = Boolean(opts.replaceHistory);
  const stream = document.getElementById("chat-stream-toggle").checked;
  const policy = document.getElementById("chat-policy").value;
  const preferredModel = opts.modelOverride || document.getElementById("chat-model").value || null;
  const sysPrompt = document.getElementById("chat-system-prompt").value.trim();

  const text = reuseLastUser
    ? chatHistory[chatHistory.length - 1]?.content || ""
    : opts.userText || "";
  const msgAttachments = reuseLastUser
    ? chatHistory[chatHistory.length - 1]?.attachments || []
    : opts.userAttachments || [];

  sendBtn.disabled = true;
  sendBtn.hidden = true;
  stopBtn.hidden = !stream;
  if (!stream) sendBtn.hidden = false;
  setStatus("chat-status", stream ? "Streaming via gateway..." : "Routing request...");

  let pushedUserTurn = false;
  let userBubbleRef = null;
  let assistantRef = null;
  const hadSessionBeforeSend = Boolean(activeSessionId);

  try {
    if (gatewayEnv.isServerless && msgAttachments.length > 0) {
      const approxBytes = JSON.stringify(msgAttachments).length;
      if (approxBytes > 3.6 * 1024 * 1024) {
        throw new Error("Attachments exceed Vercel's 3.6 MB serverless payload budget. Remove or shrink a file.");
      }
    }
    const sessionId = await createSessionIfNeeded();
    if (!reuseLastUser) {
      const userTurnIdx = chatHistory.length;
      chatHistory.push({
        role: "user",
        content: text,
        ...(msgAttachments.length ? { attachments: msgAttachments } : {}),
      });
      userBubbleRef = appendChatBubble("user", text, "", "", "", {
        attachments: msgAttachments,
        turnIndex: userTurnIdx,
      });
      pushedUserTurn = true;
      input.value = "";
      if (input.parentNode?.dataset) input.parentNode.dataset.replicatedValue = "";
      pendingAttachments = [];
      renderAttachmentsTray();
    }

    const payloadMessages = [];
    if (sysPrompt) payloadMessages.push({ role: "system", content: sysPrompt });
    for (const m of chatHistory) {
      const item = { role: m.role, content: m.content };
      if (Array.isArray(m.attachments) && m.attachments.length > 0) {
        item.attachments = m.attachments;
      }
      payloadMessages.push(item);
    }

    const modeSelection = document.getElementById("chat-mode-select")?.value || "";
    if (modeSelection) {
      const selectedCustomAgent = modeSelection.startsWith("agent:")
        ? cachedAgents.find((a) => `agent:${a.id}` === modeSelection)
        : null;
      const effectiveAgentMode = selectedCustomAgent ? selectedCustomAgent.mode : modeSelection;
      const csvAtt = msgAttachments.find(
        (a) => a.text_content && ((a.name || "").toLowerCase().endsWith(".csv") || effectiveAgentMode === "analyst"),
      );
      const agentPayload = {
        prompt: text,
        session_id: sessionId,
        routing_policy: policy,
        stream,
        replace_history: replaceHistory,
        ...(replaceHistory ? { prior_messages: payloadMessages } : {}),
        ...(sysPrompt ? { system_prompt: sysPrompt } : {}),
        ...(modeSelection.startsWith("agent:")
          ? { agent_id: modeSelection.slice(6) }
          : { mode: modeSelection }),
        ...(preferredModel ? { preferred_model: preferredModel } : {}),
        ...(csvAtt ? { csv_attachment_name: csvAtt.name, csv_attachment_text: csvAtt.text_content } : {}),
      };

      const renderCompletedAgentMeta = (ref, stepData, startStepIndex = 1) => {
        for (const st of stepData.steps || []) {
          if ((st.step_index || 0) < startStepIndex) continue;
          ref.addAgentStep(
            st.tool_name || st.step_type,
            st.output_preview || "",
            st.model_used || st.step_type,
            st.citations || [],
          );
        }
        if (stepData.chart_payload) {
          ref.renderAgentChart(stepData.chart_payload);
        }
      };

      if (!stream) {
        const res = await fetch(`${API_BASE}/agents/run`, {
          method: "POST",
          headers: buildHeaders(true),
          body: JSON.stringify(agentPayload),
        });
        if (!res.ok) {
          const err = await res.json().catch(() => ({}));
          throw new Error(err.detail || `HTTP ${res.status}`);
        }
        const runData = await res.json();
        const ans = runData.final_answer || (runData.pending_approval ? "Awaiting approval..." : "Completed.");
        const idx = chatHistory.length;
        chatHistory.push({
          role: "assistant",
          content: ans,
          model_used: `agent:${runData.mode}`,
          strategy_used: `${runData.total_steps} steps`,
          latency_ms: runData.total_latency_ms || 0,
          cost_estimate: runData.total_cost || 0,
        });
        const ref = appendChatBubble(
          "assistant",
          ans,
          `Agent (${runData.mode}) · ${runData.total_steps} steps · ${(runData.total_latency_ms || 0).toFixed(0)}ms · $${(runData.total_cost || 0).toFixed(6)}`,
          `Run ID: ${runData.run_id} · Status: ${runData.status}`,
          text,
          { turnIndex: idx },
        );
        renderCompletedAgentMeta(ref, runData, 1);

        const attachSyncApprovalHandler = (currentRunData) => {
          if (!currentRunData.pending_approval) return;
          const prevSteps = Number(currentRunData.total_steps || 0);
          ref.renderApprovalPrompt(currentRunData.pending_approval, async (ok, cardEl) => {
            try {
              const apRes = await fetch(
                `${API_BASE}/agents/runs/${encodeURIComponent(currentRunData.run_id)}/approve`,
                {
                  method: "POST",
                  headers: buildHeaders(true),
                  body: JSON.stringify({ approved: ok }),
                },
              );
              const resumed = await apRes.json().catch(() => ({}));
              if (!apRes.ok) {
                throw new Error(resumed.detail || `HTTP ${apRes.status}`);
              }
              cardEl.remove();
              renderCompletedAgentMeta(ref, resumed, prevSteps + 1);
              renderMessageContent(ref.prose, resumed.final_answer || "");
              ref.traceSummary.textContent = `Agent (${resumed.mode}) · ${resumed.total_steps} steps · ${(resumed.total_latency_ms || 0).toFixed(0)}ms · $${(resumed.total_cost || 0).toFixed(6)}`;
              ref.traceBody.textContent = `Run ID: ${resumed.run_id} · Status: ${resumed.status}`;
              chatHistory[idx].content = resumed.final_answer || "";
              chatHistory[idx].latency_ms = resumed.total_latency_ms || 0;
              chatHistory[idx].cost_estimate = resumed.total_cost || 0;
              persistLocalTurnSnapshot(text, sysPrompt, policy, preferredModel, chatHistory[idx]);
              if (resumed.pending_approval) {
                attachSyncApprovalHandler(resumed);
              } else {
                setStatus("chat-status", "");
                refreshSessionsList();
                checkHealth();
                updateShareButtons();
              }
            } catch (err) {
              cardEl.querySelectorAll("button").forEach((b) => {
                b.disabled = false;
              });
              setStatus("chat-status", `Approval failed: ${err.message}`, true);
            }
          });
        };
        attachSyncApprovalHandler(runData);
        persistLocalTurnSnapshot(text, sysPrompt, policy, preferredModel, chatHistory[idx]);
        if (!runData.pending_approval) setStatus("chat-status", "");
      } else {
        chatAbortController = new AbortController();
        const res = await fetch(`${API_BASE}/agents/run`, {
          method: "POST",
          headers: buildHeaders(true),
          body: JSON.stringify(agentPayload),
          signal: chatAbortController.signal,
        });
        if (!res.ok) {
          const err = await res.json().catch(() => ({}));
          throw new Error(err.detail || `HTTP ${res.status}`);
        }
        assistantRef = appendChatBubble("assistant", "", `Agent (${modeSelection}) starting...`, "", text, {
          turnIndex: -1,
        });

        let accumulated = "";
        let doneMeta = null;
        let selectedModel = `agent:${modeSelection}`;
        let turnFinalized = false;

        const finalizeStreamedAgentTurn = () => {
          if (turnFinalized || !accumulated) return;
          turnFinalized = true;
          const assistantTurnIdx = chatHistory.length;
          chatHistory.push({
            role: "assistant",
            content: accumulated,
            model_used: doneMeta?.selected_model || selectedModel,
            strategy_used: `agent:${modeSelection}`,
            latency_ms: doneMeta?.total_latency_ms || 0,
            cost_estimate: doneMeta?.total_cost || 0,
            request_id: doneMeta?.request_id || null,
          });
          assistantRef.attachRuntimeMetadata?.(assistantTurnIdx, doneMeta?.request_id || null);
          persistLocalTurnSnapshot(text, sysPrompt, policy, preferredModel, chatHistory[assistantTurnIdx]);
          refreshSessionsList();
          checkHealth();
          updateShareButtons();
        };

        const runAgentStream = async (responseObj) => {
          await streamSseFrames(responseObj, async (eventType, parsed) => {
            if (eventType === "meta") {
              selectedModel = parsed.selected_model || selectedModel;
              assistantRef.traceSummary.textContent = `Agent (${parsed.mode || modeSelection}) · ${selectedModel}`;
              assistantRef.traceBody.textContent = `Run ID: ${parsed.run_id}`;
            } else if (eventType === "agent_plan") {
              assistantRef.addAgentStep(
                "Research Plan",
                `Queries: ${(parsed.queries || []).join(" | ")}`,
                parsed.model_used || "planner",
              );
            } else if (eventType === "tool_start") {
              setStatus("chat-status", `Agent running ${parsed.tool}...`);
              assistantRef.addAgentStep(
                `Calling ${parsed.tool}`,
                JSON.stringify(parsed.arguments || {}),
                parsed.model_used || "tool",
              );
            } else if (eventType === "tool_result") {
              assistantRef.addAgentStep(
                `Result: ${parsed.tool}`,
                parsed.preview || "",
                parsed.ok ? `${parsed.latency_ms || 0}ms` : "Error",
                parsed.citations || [],
              );
            } else if (eventType === "chart_data") {
              assistantRef.renderAgentChart(parsed);
            } else if (eventType === "approval_required") {
              setStatus("chat-status", "Awaiting your tool approval...");
              assistantRef.renderApprovalPrompt(parsed, async (ok, cardEl) => {
                try {
                  chatAbortController = new AbortController();
                  sendBtn.disabled = true;
                  sendBtn.hidden = true;
                  stopBtn.hidden = false;
                  setStatus("chat-status", ok ? "Running approved tool..." : "Declining tool and continuing...");
                  const apRes = await fetch(
                    `${API_BASE}/agents/runs/${encodeURIComponent(parsed.run_id)}/approve?stream=true`,
                    {
                      method: "POST",
                      headers: buildHeaders(true),
                      body: JSON.stringify({ approved: ok }),
                      signal: chatAbortController.signal,
                    },
                  );
                  if (!apRes.ok) {
                    const err = await apRes.json().catch(() => ({}));
                    throw new Error(err.detail || `HTTP ${apRes.status}`);
                  }
                  cardEl.remove();
                  await runAgentStream(apRes);
                  finalizeStreamedAgentTurn();
                } catch (err) {
                  if (err.name === "AbortError") {
                    setStatus("chat-status", "Approval execution stopped.");
                  } else {
                    cardEl.querySelectorAll("button").forEach((b) => {
                      b.disabled = false;
                    });
                    setStatus("chat-status", `Approval failed: ${err.message}`, true);
                  }
                } finally {
                  chatAbortController = null;
                  sendBtn.disabled = false;
                  sendBtn.hidden = false;
                  stopBtn.hidden = true;
                }
              });
            } else if (eventType === "delta") {
              accumulated += parsed.content || "";
              renderMessageContent(assistantRef.prose, accumulated);
              const thread = document.getElementById("chat-thread");
              thread.scrollTop = thread.scrollHeight;
            } else if (eventType === "done") {
              doneMeta = parsed;
              if (parsed.status === "completed") {
                assistantRef.traceSummary.textContent = `${parsed.selected_model || selectedModel} · ${parsed.total_steps} steps · ${(parsed.total_latency_ms || 0).toFixed(0)}ms · $${(parsed.total_cost || 0).toFixed(6)}`;
                setStatus("chat-status", "");
              }
            } else if (eventType === "error") {
              throw new Error(parsed.error || "Agent stream failed");
            }
          });
        };

        await runAgentStream(res);
        finalizeStreamedAgentTurn();
      }

      refreshSessionsList();
      checkHealth();
      updateShareButtons();
      return;
    }

    const body = {
      messages: payloadMessages,
      session_id: sessionId,
      routing_policy: policy,
      stream,
      replace_history: replaceHistory,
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
      const assistantTurnIdx = chatHistory.length;
      chatHistory.push({
        role: "assistant",
        content: assistantText,
        model_used: data.selected_model,
        strategy_used: data.strategy_used,
        latency_ms: data.latency_ms,
        cost_estimate: data.estimated_cost,
        request_id: data.request_id,
      });
      appendChatBubble(
        "assistant",
        assistantText,
        `${data.selected_model} · ${data.latency_ms.toFixed(0)}ms · $${data.estimated_cost.toFixed(6)}`,
        `Strategy: ${data.strategy_used} · Intent: ${data.intent} (${data.complexity}) · Tokens: ${data.prompt_tokens}→${data.completion_tokens}`,
        text,
        { turnIndex: assistantTurnIdx, requestId: data.request_id },
      );
      persistLocalTurnSnapshot(text, sysPrompt, policy, preferredModel, {
        model_used: data.selected_model,
        strategy_used: data.strategy_used,
        latency_ms: data.latency_ms,
        cost_estimate: data.estimated_cost,
        request_id: data.request_id,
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

      assistantRef = appendChatBubble("assistant", "", "Connecting to provider...", "", text, {
        turnIndex: -1,
      });
      const { prose, traceSummary, traceBody, attachRuntimeMetadata } = assistantRef;
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let accumulated = "";
      let selectedModel = "";
      let strategyInfo = "";
      let streamReqId = null;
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
            streamReqId = parsed.request_id || streamReqId;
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
            streamReqId = parsed.request_id || streamReqId;
            traceSummary.textContent = `${selectedModel} · ${parsed.latency_ms.toFixed(0)}ms · ${parsed.tokens_per_second} tok/s · $${parsed.estimated_cost.toFixed(6)}`;
            traceBody.textContent = `${strategyInfo} · Tokens: ${parsed.prompt_tokens}→${parsed.completion_tokens} · ${parsed.is_mock ? "Simulated Mock" : "Live API"}`;
            setStatus("chat-status", "");
          } else if (eventType === "error") {
            throw new Error(parsed.error || "Stream failed");
          }
        }
      }
      if (accumulated) {
        const assistantTurnIdx = chatHistory.length;
        chatHistory.push({
          role: "assistant",
          content: accumulated,
          model_used: selectedModel,
          strategy_used: strategyInfo,
          latency_ms: doneMeta?.latency_ms || 0,
          cost_estimate: doneMeta?.estimated_cost || 0,
          request_id: streamReqId,
        });
        attachRuntimeMetadata?.(assistantTurnIdx, streamReqId);
        persistLocalTurnSnapshot(text, sysPrompt, policy, preferredModel, {
          model_used: selectedModel,
          strategy_used: strategyInfo,
          latency_ms: doneMeta?.latency_ms || 0,
          cost_estimate: doneMeta?.estimated_cost || 0,
          request_id: streamReqId,
        });
      }
    }

    refreshSessionsList();
    checkHealth();
    updateShareButtons();
  } catch (err) {
    if (err.name === "AbortError") {
      setStatus("chat-status", "Generation stopped.");
    } else {
      if (assistantRef && !assistantRef.prose.querySelector("p, pre, ul, ol, h2, h3, blockquote, table")) {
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
        pendingAttachments = msgAttachments.map((a) => ({ ...a }));
        renderAttachmentsTray();
      }
      if (!hadSessionBeforeSend && activeSessionId && chatHistory.length === 0) {
        const orphanId = activeSessionId;
        activeSessionId = null;
        deleteMirroredSession(orphanId);
        updateShareButtons();
        fetch(`${API_BASE}/sessions/${encodeURIComponent(orphanId)}`, {
          method: "DELETE",
          headers: buildHeaders(false),
        }).catch(() => {});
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

async function regenerateTurn(assistantTurnIndex, modelOverride = null) {
  if (!Number.isInteger(assistantTurnIndex) || assistantTurnIndex < 1) return;
  if (document.getElementById("chat-send-btn")?.disabled) return;
  if (chatHistory[assistantTurnIndex - 1]?.role !== "user") return;
  chatHistory = chatHistory.slice(0, assistantTurnIndex);
  renderChatThreadFromHistory();
  await runChatTurn({ reuseLastUser: true, replaceHistory: true, modelOverride });
}

async function handleChatSubmit(e) {
  e.preventDefault();
  const input = document.getElementById("chat-input");
  let text = input.value.trim();
  const attachmentsSnapshot = pendingAttachments.map((a) => ({ ...a }));
  if (!text && attachmentsSnapshot.length > 0) {
    text = "Please analyze the attached file(s).";
  }
  if (!text) {
    input.setCustomValidity("Enter a message.");
    input.reportValidity();
    return;
  }
  input.setCustomValidity("");

  let replaceHistory = false;
  if (editingTurnIndex !== null && editingTurnIndex >= 0 && editingTurnIndex < chatHistory.length) {
    chatHistory = chatHistory.slice(0, editingTurnIndex);
    renderChatThreadFromHistory();
    clearEditMode();
    replaceHistory = true;
  }

  await runChatTurn({
    userText: text,
    userAttachments: attachmentsSnapshot,
    replaceHistory,
  });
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
      top.className = "provider-card-header";

      const title = document.createElement("strong");
      title.textContent = p.provider.toUpperCase();

      const badge = document.createElement("span");
      const isCloudLocalDisabled = p.provider === "local" && gatewayEnv.isServerless && !p.active;
      badge.className = `badge ${p.active ? "ok" : isCloudLocalDisabled ? "warn" : ""}`;
      badge.textContent = p.active ? "ACTIVE" : isCloudLocalDisabled ? "LOCAL ONLY" : "MOCK";

      top.append(title, badge);

      const countEl = document.createElement("div");
      countEl.className = "overview-label";
      countEl.textContent = `${p.model_count} model${p.model_count === 1 ? "" : "s"}`;

      const hostEl = document.createElement("span");
      hostEl.className = "provider-host mono";
      hostEl.title = p.endpoint_hint;
      try {
        hostEl.textContent = new URL(p.endpoint_hint).host;
      } catch {
        hostEl.textContent = p.endpoint_hint;
      }

      card.append(top, countEl, hostEl);
      grid.appendChild(card);
    }
  } catch (err) {
    setStatus("providers-status", `Failed to load providers: ${err.message}`, true);
  }
}

async function handleTestProviderKey(providerName, buttonEl, statusElId = "providers-status", customInputId = null) {
  const cfg = BYOK_STORAGE_KEYS[providerName];
  if (cfg) {
    const inp = document.getElementById(customInputId || cfg.inputId);
    if (inp) setByokValue(cfg.storage, inp.value.trim());
  }

  buttonEl.disabled = true;
  const orig = buttonEl.textContent;
  buttonEl.textContent = "...";
  setStatus(statusElId, `Verifying ${providerName.toUpperCase()} key...`);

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
    setStatus(statusElId, data.message, !data.ok);
    await checkHealth();
    await loadProvidersStatus();
  } catch (err) {
    setStatus(statusElId, `Key test failed: ${err.message}`, true);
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
    e.target.reset();
    document.getElementById("custom-provider").value = provider;
    document.getElementById("custom-tier").value = tier;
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
      createOverviewCard(
        "User Feedback",
        data.feedback_count > 0 && data.feedback_positive_rate !== null
          ? `${(data.feedback_positive_rate * 100).toFixed(0)}% + (${data.feedback_count})`
          : "No ratings",
      ),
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
    if (m.supports_vision) caps.push("Vision");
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

function bindLightDismiss(dialog) {
  if (!dialog) return;
  dialog.addEventListener("close", () => {
    dialog.returnValue = "";
  });
  if (!("closedBy" in HTMLDialogElement.prototype)) {
    let downOutside = false;
    const outsideRect = (el, x, y) => {
      const r = el.getBoundingClientRect();
      return x < r.left || x > r.right || y < r.top || y > r.bottom;
    };
    dialog.addEventListener("pointerdown", (ev) => {
      downOutside = outsideRect(dialog, ev.clientX, ev.clientY);
    });
    dialog.addEventListener("pointerup", (ev) => {
      if (downOutside && outsideRect(dialog, ev.clientX, ev.clientY)) {
        dialog.close("dismiss");
      }
      downOutside = false;
    });
  }
}

function updateShareButtons() {
  const shareBtn = document.getElementById("share-session-btn");
  const unshareBtn = document.getElementById("unshare-session-btn");
  const canShare = !isSharedViewerMode && Boolean(activeSessionId) && chatHistory.length > 0;
  if (shareBtn) {
    shareBtn.hidden = !canShare;
    shareBtn.textContent = activeSessionIsPublic ? "Copy Share Link ✓" : "Share Link";
  }
  if (unshareBtn) {
    unshareBtn.hidden = !(canShare && activeSessionIsPublic);
  }
}

async function handleShareActiveSession() {
  if (!activeSessionId) return;
  setStatus("chat-status", "Creating shareable link...");
  try {
    const res = await fetch(`${API_BASE}/sessions/${encodeURIComponent(activeSessionId)}/share`, {
      method: "POST",
      headers: buildHeaders(false),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `HTTP ${res.status}`);
    }
    const data = await res.json();
    activeSessionIsPublic = Boolean(data.is_public);
    updateShareButtons();
    const shareUrl = `${window.location.origin}/?share=${encodeURIComponent(data.share_token)}`;
    let copied = false;
    try {
      if (navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(shareUrl);
        copied = true;
      }
    } catch {
      copied = false;
    }
    if (!copied) copied = legacyCopy(shareUrl);
    setStatus(
      "chat-status",
      copied ? `Share link copied to clipboard: ${shareUrl}` : `Share link ready: ${shareUrl}`,
    );
  } catch (err) {
    setStatus("chat-status", `Share failed: ${err.message}`, true);
  }
}

async function handleUnshareActiveSession() {
  if (!activeSessionId) return;
  try {
    const res = await fetch(`${API_BASE}/sessions/${encodeURIComponent(activeSessionId)}/share`, {
      method: "DELETE",
      headers: buildHeaders(false),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    activeSessionIsPublic = false;
    updateShareButtons();
    setStatus("chat-status", "Public share link revoked.");
  } catch (err) {
    setStatus("chat-status", `Could not revoke link: ${err.message}`, true);
  }
}

async function loadPublicSharedView(shareToken) {
  try {
    const res = await fetch(`${API_BASE}/sessions/public/${encodeURIComponent(shareToken)}`);
    if (!res.ok) throw new Error(`Shared chat unavailable (HTTP ${res.status})`);
    const data = await res.json();

    isSharedViewerMode = true;
    document.body.classList.add("shared-viewer-mode");
    activeSessionId = null;
    activeSessionIsPublic = false;
    const composerDock = document.querySelector(".composer-dock");
    if (composerDock) composerDock.hidden = true;
    const sharedBanner = document.getElementById("shared-view-banner");
    const sharedTitle = document.getElementById("shared-banner-title");
    const sharedAuthor = document.getElementById("shared-banner-author");
    if (sharedTitle) sharedTitle.textContent = data.title || "Shared Conversation";
    if (sharedAuthor) sharedAuthor.textContent = `Shared by ${data.author_name || "QChat User"}`;
    if (sharedBanner) sharedBanner.hidden = false;

    activateTab(document.getElementById("tab-btn-chat"));
    chatHistory = (data.messages || []).map((m) => ({
      role: m.role,
      content: m.content,
      model_used: m.model_used || null,
      strategy_used: m.strategy_used || "",
      latency_ms: m.latency_ms || 0,
      cost_estimate: m.cost_estimate || 0,
    }));
    renderChatThreadFromHistory();
    updateShareButtons();
    setStatus("chat-status", "");
  } catch (err) {
    isSharedViewerMode = false;
    setStatus("chat-status", err.message, true);
  }
}

function exitSharedViewerMode(resetThread = true) {
  isSharedViewerMode = false;
  document.body.classList.remove("shared-viewer-mode");
  const composerDock = document.querySelector(".composer-dock");
  if (composerDock) composerDock.hidden = false;
  const sharedBanner = document.getElementById("shared-view-banner");
  if (sharedBanner) sharedBanner.hidden = true;
  const url = new URL(window.location.href);
  url.searchParams.delete("share");
  window.history.replaceState({}, "", url.pathname + url.search);
  if (resetThread) resetChatUI();
}

/* ============================
 * AUTH, PROFILE PERSONA & CLOUD KEY VAULT
 * ============================ */
function renderVaultKeysList() {
  const container = document.getElementById("vault-keys-list");
  if (!container) return;
  clearElement(container);

  const byProvider = new Map((authState.vault_keys || []).map((item) => [item.provider, item]));
  for (const prov of VAULT_PROVIDERS) {
    const info = byProvider.get(prov.id) || { provider: prov.id, configured: false, key_hint: null };
    const row = document.createElement("div");
    row.className = "vault-key-row";

    const header = document.createElement("div");
    header.className = "badge-row";
    const nameEl = document.createElement("strong");
    nameEl.textContent = prov.label;
    const statusBadge = document.createElement("span");
    statusBadge.className = `badge ${info.configured ? "ok" : ""}`;
    statusBadge.textContent = info.configured ? `Saved (${info.key_hint || "••••"})` : "Not saved";
    header.append(nameEl, statusBadge);

    const inputRow = document.createElement("div");
    inputRow.className = "key-input-row";
    const input = document.createElement("input");
    input.type = "password";
    input.id = `vault-input-${prov.id}`;
    input.placeholder = info.configured ? "Enter new key to rotate..." : prov.placeholder;
    input.autocomplete = "off";
    input.setAttribute("aria-label", `${prov.label} Vault API Key`);

    const saveBtn = document.createElement("button");
    saveBtn.type = "button";
    saveBtn.className = "btn-subtle btn-compact";
    saveBtn.textContent = "Save";
    saveBtn.addEventListener("click", async () => {
      const val = input.value.trim();
      if (!val) {
        setStatus("profile-dialog-status", `Paste a ${prov.label} key first.`, true);
        return;
      }
      saveBtn.disabled = true;
      try {
        const res = await fetch(`${API_BASE}/auth/vault/keys`, {
          method: "PUT",
          headers: buildHeaders(true),
          body: JSON.stringify({ keys: { [prov.id]: val } }),
        });
        if (!res.ok) {
          const err = await res.json().catch(() => ({}));
          throw new Error(err.detail || `HTTP ${res.status}`);
        }
        authState.vault_keys = await res.json();
        input.value = "";
        renderVaultKeysList();
        await fetch(`${API_BASE}/models/providers/sync`, { method: "POST", headers: buildHeaders(false) }).catch(() => {});
        await Promise.all([populateModelSelects(), checkHealth(), loadProvidersStatus()]);
        setStatus("profile-dialog-status", `${prov.label} key encrypted and saved to your vault.`);
      } catch (err) {
        setStatus("profile-dialog-status", `Vault save failed: ${err.message}`, true);
      } finally {
        saveBtn.disabled = false;
      }
    });

    inputRow.append(input, saveBtn);
    if (info.configured) {
      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "btn-ghost btn-compact";
      delBtn.textContent = "Remove";
      delBtn.addEventListener("click", async () => {
        delBtn.disabled = true;
        try {
          const res = await fetch(`${API_BASE}/auth/vault/keys/${encodeURIComponent(prov.id)}`, {
            method: "DELETE",
            headers: buildHeaders(false),
          });
          if (!res.ok) throw new Error(`HTTP ${res.status}`);
          authState.vault_keys = (authState.vault_keys || []).map((k) =>
            k.provider === prov.id ? { provider: prov.id, configured: false, key_hint: null, updated_at: null } : k,
          );
          renderVaultKeysList();
          await Promise.all([populateModelSelects(), checkHealth(), loadProvidersStatus()]);
          setStatus("profile-dialog-status", `${prov.label} key removed from vault.`);
        } catch (err) {
          setStatus("profile-dialog-status", `Remove failed: ${err.message}`, true);
        } finally {
          delBtn.disabled = false;
        }
      });
      inputRow.appendChild(delBtn);
    }

    row.append(header, inputRow);
    container.appendChild(row);
  }
}

function hydrateProfileFormFromState() {
  const user = authState.user;
  if (!user) return;
  const nameEl = document.getElementById("profile-name");
  const aboutEl = document.getElementById("profile-about-me");
  const styleEl = document.getElementById("profile-response-style");
  const modelEl = document.getElementById("profile-preferred-model");
  const policyEl = document.getElementById("profile-routing-policy");
  const subEl = document.getElementById("profile-email-subtitle");

  if (subEl) subEl.textContent = user.email || "";
  if (nameEl) nameEl.value = user.name || "";
  if (aboutEl) aboutEl.value = user.about_me || "";
  if (styleEl) styleEl.value = user.response_style || "";
  selectValueIfValid(modelEl, user.preferred_model, "");
  selectValueIfValid(policyEl, user.routing_policy, "balanced");
  renderVaultKeysList();
}

function applyAuthStateToUI() {
  const avatar = document.getElementById("account-avatar");
  const nameEl = document.getElementById("account-display-name");
  const emailEl = document.getElementById("account-email-hint");
  const pillEl = document.getElementById("account-pill-label");
  const signedActions = document.getElementById("account-signed-actions");
  const headerAccountBtn = document.getElementById("header-account-btn");
  const dlgVaultHint = document.getElementById("dlg-vault-hint");
  const googleBtn = document.getElementById("google-oauth-btn");
  const googleHint = document.getElementById("google-oauth-hint");

  const user = authState.authenticated ? authState.user : null;
  if (user) {
    const initial = (user.name || user.email || "U").trim().charAt(0).toUpperCase() || "U";
    if (avatar) avatar.textContent = initial;
    if (nameEl) nameEl.textContent = user.name || "Account";
    if (emailEl) emailEl.textContent = user.email || "";
    if (pillEl) pillEl.hidden = true;
    if (signedActions) signedActions.hidden = false;
    if (headerAccountBtn) headerAccountBtn.textContent = user.name || "Profile";
    if (dlgVaultHint) dlgVaultHint.hidden = false;

    if (!activeSessionId && !isSharedViewerMode) {
      const chatPolicy = document.getElementById("chat-policy");
      const chatModel = document.getElementById("chat-model");
      if (chatPolicy && user.routing_policy) chatPolicy.value = user.routing_policy;
      if (chatModel && user.preferred_model && cachedModels.some((m) => m.id === user.preferred_model)) {
        chatModel.value = user.preferred_model;
      }
    }
  } else {
    if (avatar) avatar.textContent = "G";
    if (nameEl) nameEl.textContent = "Guest Mode";
    if (emailEl) emailEl.textContent = "Sign in to sync chats & keys";
    if (pillEl) {
      pillEl.hidden = false;
      pillEl.textContent = "Sign In";
    }
    if (signedActions) signedActions.hidden = true;
    if (headerAccountBtn) headerAccountBtn.textContent = "Sign In";
    if (dlgVaultHint) dlgVaultHint.hidden = true;
  }

  if (googleBtn) googleBtn.hidden = !authState.google_oauth_enabled;
  if (googleHint) googleHint.hidden = Boolean(authState.google_oauth_enabled);
}

async function fetchAuthState() {
  try {
    const res = await fetch(`${API_BASE}/auth/me`, { headers: buildHeaders(false) });
    if (res.ok) {
      authState = await res.json();
    }
  } catch {
    authState = { authenticated: false, user: null, google_oauth_enabled: false, vault_keys: [] };
  }
  applyAuthStateToUI();
  return authState;
}

async function syncCloudVaultKeysIfSignedIn(keysMap) {
  if (!authState.authenticated) return false;
  const payloadKeys = {};
  for (const [k, v] of Object.entries(keysMap || {})) {
    const cleaned = String(v || "").trim();
    if (cleaned) payloadKeys[k] = cleaned;
  }
  if (Object.keys(payloadKeys).length === 0) return false;

  const res = await fetch(`${API_BASE}/auth/vault/keys`, {
    method: "PUT",
    headers: buildHeaders(true),
    body: JSON.stringify({ keys: payloadKeys }),
  });
  if (res.ok) {
    authState.vault_keys = await res.json();
    renderVaultKeysList();
    return true;
  }
  return false;
}

async function streamSseFrames(res, onEvent) {
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  const processFrame = async (frame) => {
    let eventType = "message";
    const dataLines = [];
    for (const line of frame.split(/\r?\n/)) {
      if (line.startsWith("event:")) eventType = line.slice(6).trim();
      else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
    }
    if (dataLines.length === 0) return;
    const parsed = JSON.parse(dataLines.join("\n"));
    await onEvent(eventType, parsed);
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const frames = buffer.split(/\r?\n\r?\n/);
    buffer = frames.pop() || "";
    for (const frame of frames) {
      await processFrame(frame);
    }
  }
  if (buffer.trim()) {
    await processFrame(buffer);
  }
}

async function refreshWorkspaceAfterAuthChange() {
  for (const statusId of [
    "form-status",
    "providers-status",
    "metrics-status",
    "models-status",
    "agents-status",
    "chat-status",
    "dialog-keys-status",
    "profile-dialog-status",
  ]) {
    setStatus(statusId, "");
  }
  for (const formId of ["custom-model-form", "agent-builder-form", "rag-doc-form", "memory-add-form", "analyze-form"]) {
    document.getElementById(formId)?.reset();
  }
  const resultsEl = document.getElementById("results-content");
  if (resultsEl) resultsEl.hidden = true;
  const arenaEl = document.getElementById("arena-content");
  if (arenaEl) arenaEl.hidden = true;
  const resultsEmpty = document.getElementById("results-empty");
  if (resultsEmpty) resultsEmpty.hidden = false;
  const varsBox = document.getElementById("template-vars-box");
  if (varsBox) {
    varsBox.replaceChildren();
    varsBox.hidden = true;
  }
  await fetchAuthState();
  await populateModelSelects();
  resetChatUI();
  const hasVault = (authState.vault_keys || []).some((k) => k.configured);
  const hasByok = Object.values(BYOK_STORAGE_KEYS).some((cfg) => getByokValue(cfg.storage).trim());
  if (hasVault || hasByok) {
    await fetch(`${API_BASE}/models/providers/sync`, { method: "POST", headers: buildHeaders(false) }).catch(() => {});
    await populateModelSelects();
  }
  await Promise.all([
    loadTemplates(),
    refreshSessionsList(),
    checkHealth(),
    loadProvidersStatus(),
    loadAgentsWorkspace(),
    loadMetrics(),
  ]);
  applyAuthStateToUI();
}

/* ============================
 * AGENTS, RAG DOCS & MEMORY WORKSPACE
 * ============================ */
async function loadAgentsList() {
  const grid = document.getElementById("agents-list-grid");
  const modeSel = document.getElementById("chat-mode-select");
  try {
    const res = await fetch(`${API_BASE}/agents`, { headers: buildHeaders(false) });
    if (!res.ok) return;
    const agents = await res.json();
    cachedAgents = Array.isArray(agents) ? agents : [];

    if (modeSel) {
      const prev = modeSel.value;
      const customGroupId = "custom-agents-optgroup";
      document.getElementById(customGroupId)?.remove();
      const customAgents = agents.filter((a) => !a.is_builtin);
      if (customAgents.length > 0) {
        const grp = document.createElement("optgroup");
        grp.id = customGroupId;
        grp.label = "My Custom Agents";
        for (const a of customAgents) {
          const opt = document.createElement("option");
          opt.value = `agent:${a.id}`;
          opt.textContent = `${a.name} (${a.mode})`;
          grp.appendChild(opt);
        }
        modeSel.appendChild(grp);
      }
      if (prev && Array.from(modeSel.options).some((o) => o.value === prev)) {
        modeSel.value = prev;
      }
    }

    if (!grid) return;
    clearElement(grid);
    for (const a of agents) {
      const card = document.createElement("div");
      card.className = "model-card";

      const head = document.createElement("div");
      head.className = "badge-row";
      const title = document.createElement("strong");
      title.textContent = a.name;
      const badge = document.createElement("span");
      badge.className = `badge ${a.is_builtin ? "ok" : ""}`;
      badge.textContent = a.is_builtin ? `Built-in · ${a.mode}` : `Custom · ${a.mode}`;
      head.append(title, badge);

      const desc = document.createElement("p");
      desc.className = "hint";
      desc.textContent = a.description || a.system_prompt || "Multi-step autonomous agent";

      const toolsText = document.createElement("div");
      toolsText.className = "overview-label mono";
      toolsText.textContent = `Tools: ${(a.allowed_tools || []).join(", ") || "Debate only"} · Max ${a.max_steps} steps`;

      const actions = document.createElement("div");
      actions.className = "form-actions";
      const useBtn = document.createElement("button");
      useBtn.type = "button";
      useBtn.className = "btn-subtle btn-compact";
      useBtn.textContent = "Use in Chat";
      useBtn.addEventListener("click", () => {
        if (modeSel) {
          modeSel.value = a.is_builtin ? a.mode : `agent:${a.id}`;
        }
        activateTab(document.getElementById("tab-btn-chat"));
        document.getElementById("chat-input")?.focus();
      });
      actions.appendChild(useBtn);

      if (!a.is_builtin) {
        const delBtn = document.createElement("button");
        delBtn.type = "button";
        delBtn.className = "btn-ghost btn-compact";
        delBtn.textContent = "Delete";
        delBtn.addEventListener("click", async () => {
          delBtn.disabled = true;
          try {
            const delRes = await fetch(`${API_BASE}/agents/${encodeURIComponent(a.id)}`, {
              method: "DELETE",
              headers: buildHeaders(false),
            });
            if (!delRes.ok) {
              const err = await delRes.json().catch(() => ({}));
              throw new Error(err.detail || `HTTP ${delRes.status}`);
            }
            setStatus("agents-status", `Deleted agent '${a.name}'.`);
            await loadAgentsList();
          } catch (err) {
            setStatus("agents-status", `Delete failed: ${err.message}`, true);
          } finally {
            delBtn.disabled = false;
          }
        });
        actions.appendChild(delBtn);
      }

      card.append(head, desc, toolsText, actions);
      grid.appendChild(card);
    }
  } catch {
    /* Non-fatal */
  }
}

async function loadDocumentsList() {
  const list = document.getElementById("rag-docs-list");
  if (!list) return;
  try {
    const res = await fetch(`${API_BASE}/agents/documents`, { headers: buildHeaders(false) });
    if (!res.ok) return;
    const docs = await res.json();
    clearElement(list);
    if (docs.length === 0) {
      const p = document.createElement("p");
      p.className = "hint";
      p.textContent = "No private documents uploaded yet.";
      list.appendChild(p);
      return;
    }
    for (const d of docs) {
      const row = document.createElement("div");
      row.className = "vault-key-row";
      const top = document.createElement("div");
      top.className = "badge-row";
      const name = document.createElement("strong");
      name.textContent = d.filename;
      const meta = document.createElement("span");
      meta.className = "badge";
      meta.textContent = `${d.chunk_count} chunks · ${d.char_count} chars`;
      const del = document.createElement("button");
      del.type = "button";
      del.className = "btn-ghost btn-compact";
      del.textContent = "Delete";
      del.addEventListener("click", async () => {
        del.disabled = true;
        try {
          const delRes = await fetch(`${API_BASE}/agents/documents/${encodeURIComponent(d.id)}`, {
            method: "DELETE",
            headers: buildHeaders(false),
          });
          if (!delRes.ok) {
            const err = await delRes.json().catch(() => ({}));
            throw new Error(err.detail || `HTTP ${delRes.status}`);
          }
          setStatus("agents-status", `Removed '${d.filename}' from Knowledge Base.`);
          await loadDocumentsList();
        } catch (err) {
          setStatus("agents-status", `Delete failed: ${err.message}`, true);
        } finally {
          del.disabled = false;
        }
      });
      top.append(name, meta, del);
      row.appendChild(top);
      list.appendChild(row);
    }
  } catch {
    /* Non-fatal */
  }
}

async function loadMemoriesList() {
  const list = document.getElementById("memories-list");
  if (!list) return;
  try {
    const res = await fetch(`${API_BASE}/agents/memories`, { headers: buildHeaders(false) });
    if (!res.ok) return;
    const items = await res.json();
    clearElement(list);
    if (items.length === 0) {
      const p = document.createElement("p");
      p.className = "hint";
      p.textContent = "No persistent memories stored yet.";
      list.appendChild(p);
      return;
    }
    for (const m of items) {
      const row = document.createElement("div");
      row.className = "vault-key-row";
      const top = document.createElement("div");
      top.className = "badge-row";
      const cat = document.createElement("span");
      cat.className = "badge ok";
      cat.textContent = m.category;
      const txt = document.createElement("span");
      txt.textContent = m.content;
      const del = document.createElement("button");
      del.type = "button";
      del.className = "btn-ghost btn-compact";
      del.textContent = "Remove";
      del.addEventListener("click", async () => {
        del.disabled = true;
        try {
          const delRes = await fetch(`${API_BASE}/agents/memories/${encodeURIComponent(m.id)}`, {
            method: "DELETE",
            headers: buildHeaders(false),
          });
          if (!delRes.ok) {
            const err = await delRes.json().catch(() => ({}));
            throw new Error(err.detail || `HTTP ${delRes.status}`);
          }
          setStatus("agents-status", "Removed persistent agent memory.");
          await loadMemoriesList();
        } catch (err) {
          setStatus("agents-status", `Remove failed: ${err.message}`, true);
        } finally {
          del.disabled = false;
        }
      });
      top.append(cat, txt, del);
      row.appendChild(top);
      list.appendChild(row);
    }
  } catch {
    /* Non-fatal */
  }
}

async function loadAgentsWorkspace() {
  await Promise.all([loadAgentsList(), loadDocumentsList(), loadMemoriesList()]);
}

function setAuthDialogMode(mode) {
  authMode = mode === "register" ? "register" : "login";
  const isReg = authMode === "register";
  const title = document.getElementById("auth-dialog-title");
  const nameWrap = document.getElementById("auth-name-field");
  const submitBtn = document.getElementById("auth-submit-btn");
  const passEl = document.getElementById("auth-password");
  document.getElementById("auth-mode-login")?.setAttribute("aria-pressed", String(!isReg));
  document.getElementById("auth-mode-register")?.setAttribute("aria-pressed", String(isReg));
  if (title) title.textContent = isReg ? "Create Your QChat Account" : "Sign In to QChat";
  if (nameWrap) nameWrap.hidden = !isReg;
  if (submitBtn) submitBtn.textContent = isReg ? "Create Account" : "Sign In";
  if (passEl) passEl.autocomplete = isReg ? "new-password" : "current-password";
  setStatus("auth-dialog-status", "");
}

function openAuthDialog(mode = "login") {
  const dlg = document.getElementById("auth-dialog");
  if (!dlg || typeof dlg.showModal !== "function") return;
  setAuthDialogMode(mode);
  dlg.returnValue = "";
  dlg.showModal();
}

function openProfileDialog() {
  if (!authState.authenticated) {
    openAuthDialog("login");
    return;
  }
  const dlg = document.getElementById("profile-dialog");
  if (!dlg || typeof dlg.showModal !== "function") return;
  hydrateProfileFormFromState();
  setStatus("profile-dialog-status", "");
  dlg.returnValue = "";
  dlg.showModal();
}

async function handleLogout() {
  try {
    await fetch(`${API_BASE}/auth/logout`, { method: "POST", headers: buildHeaders(false) });
  } catch {
    /* Non-fatal */
  }
  for (const cfg of Object.values(BYOK_STORAGE_KEYS)) {
    safeStorageRemove(window.sessionStorage, cfg.storage);
    safeStorageRemove(window.localStorage, cfg.storage);
  }
  safeStorageRemove(window.localStorage, REMEMBER_BYOK_KEY);
  safeStorageRemove(window.sessionStorage, "qchat_api_key");
  const apiKeyInputEl = document.getElementById("api-key-input");
  if (apiKeyInputEl) apiKeyInputEl.value = "";
  syncByokInputsFromStorage();
  document.getElementById("profile-dialog")?.close("logout");
  await refreshWorkspaceAfterAuthChange();
  setStatus("chat-status", "Signed out (Guest Mode active; browser provider keys cleared).");
}

function syncByokInputsFromStorage() {
  const remember = shouldRememberByok();
  const remMain = document.getElementById("byok-remember-toggle");
  const remDlg = document.getElementById("dlg-remember-toggle");
  if (remMain) remMain.checked = remember;
  if (remDlg) remDlg.checked = remember;

  for (const [provider, cfg] of Object.entries(BYOK_STORAGE_KEYS)) {
    const val = getByokValue(cfg.storage);
    const mainEl = document.getElementById(cfg.inputId);
    const dlgEl = document.getElementById(DLG_BYOK_INPUTS[provider]);
    if (mainEl) mainEl.value = val;
    if (dlgEl) dlgEl.value = val;
  }
}

/* ============================
 * INIT
 * ============================ */
document.addEventListener("DOMContentLoaded", () => {
  // Workbench toggle state
  setWorkbenchExpanded(safeStorageGet(window.localStorage, WORKBENCH_OPEN_KEY) === "1", false);
  document.getElementById("dev-mode-toggle")?.addEventListener("click", () => {
    const nav = document.getElementById("workbench-nav");
    setWorkbenchExpanded(Boolean(nav?.hidden), true);
  });

  // Sidebar search filter
  document.getElementById("sessions-search")?.addEventListener("input", renderSessionsList);

  // Sidebar & Drawer bindings
  document.getElementById("sidebar-open-btn")?.setAttribute("aria-expanded", String(!isMobileViewport()));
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

  // Native Modals (<dialog>) + shared closedby fallback
  const keysDialog = document.getElementById("keys-quick-dialog");
  const authDialog = document.getElementById("auth-dialog");
  const profileDialog = document.getElementById("profile-dialog");
  bindLightDismiss(keysDialog);
  bindLightDismiss(authDialog);
  bindLightDismiss(profileDialog);

  const openKeysQuickDialog = () => {
    if (!keysDialog || typeof keysDialog.showModal !== "function") {
      activateTab(document.getElementById("tab-btn-providers"));
      return;
    }
    syncByokInputsFromStorage();
    setStatus("dialog-keys-status", "");
    keysDialog.returnValue = "";
    keysDialog.showModal();
  };

  document.getElementById("keys-dialog-close-btn")?.addEventListener("click", () => {
    keysDialog?.close("cancel");
  });
  document.getElementById("dialog-open-full-providers")?.addEventListener("click", () => {
    keysDialog?.close("navigate");
    activateTab(document.getElementById("tab-btn-providers"));
  });

  // Auth & Profile Dialog bindings
  document.getElementById("auth-dialog-close-btn")?.addEventListener("click", () => authDialog?.close("cancel"));
  document.getElementById("auth-guest-btn")?.addEventListener("click", () => authDialog?.close("guest"));
  document.getElementById("auth-mode-login")?.addEventListener("click", () => setAuthDialogMode("login"));
  document.getElementById("auth-mode-register")?.addEventListener("click", () => setAuthDialogMode("register"));
  document.getElementById("profile-dialog-close-btn")?.addEventListener("click", () => profileDialog?.close("cancel"));
  document.getElementById("profile-done-btn")?.addEventListener("click", () => profileDialog?.close("done"));

  const handleOpenAccount = () => {
    if (authState.authenticated) openProfileDialog();
    else openAuthDialog("login");
  };
  document.getElementById("auth-open-btn")?.addEventListener("click", handleOpenAccount);
  document.getElementById("header-account-btn")?.addEventListener("click", handleOpenAccount);
  document.getElementById("profile-open-btn")?.addEventListener("click", openProfileDialog);
  document.getElementById("logout-btn")?.addEventListener("click", handleLogout);
  document.getElementById("profile-logout-btn")?.addEventListener("click", handleLogout);

  document.getElementById("auth-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const email = (document.getElementById("auth-email")?.value || "").trim();
    const password = document.getElementById("auth-password")?.value || "";
    const name = (document.getElementById("auth-name")?.value || "").trim();
    const submitBtn = document.getElementById("auth-submit-btn");

    if (!email || !password) {
      setStatus("auth-dialog-status", "Enter your email and password.", true);
      return;
    }
    if (authMode === "register" && !name) {
      setStatus("auth-dialog-status", "Enter a display name for your account.", true);
      return;
    }

    if (submitBtn) submitBtn.disabled = true;
    setStatus("auth-dialog-status", authMode === "register" ? "Creating account..." : "Signing in...");
    try {
      const endpoint = authMode === "register" ? `${API_BASE}/auth/register` : `${API_BASE}/auth/login`;
      const payload = authMode === "register" ? { email, name, password } : { email, password };
      const res = await fetch(endpoint, {
        method: "POST",
        headers: buildHeaders(true),
        body: JSON.stringify(payload),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);

      authState = data;
      document.getElementById("auth-password").value = "";
      authDialog?.close("authenticated");
      await refreshWorkspaceAfterAuthChange();
      setStatus("chat-status", `Signed in as ${authState.user?.name || email}.`);
    } catch (err) {
      setStatus("auth-dialog-status", err.message || "Authentication failed.", true);
    } finally {
      if (submitBtn) submitBtn.disabled = false;
    }
  });

  document.getElementById("profile-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const name = (document.getElementById("profile-name")?.value || "").trim();
    if (!name) {
      setStatus("profile-dialog-status", "Display name is required.", true);
      return;
    }
    setStatus("profile-dialog-status", "Saving profile...");
    try {
      const payload = {
        name,
        about_me: document.getElementById("profile-about-me")?.value || "",
        response_style: document.getElementById("profile-response-style")?.value || "",
        preferred_model: document.getElementById("profile-preferred-model")?.value || null,
        routing_policy: document.getElementById("profile-routing-policy")?.value || "balanced",
      };
      const res = await fetch(`${API_BASE}/auth/profile`, {
        method: "PATCH",
        headers: buildHeaders(true),
        body: JSON.stringify(payload),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      authState.user = data;
      applyAuthStateToUI();
      setStatus("profile-dialog-status", "Profile & persona preferences saved.");
    } catch (err) {
      setStatus("profile-dialog-status", `Save failed: ${err.message}`, true);
    }
  });

  document.getElementById("share-session-btn")?.addEventListener("click", handleShareActiveSession);
  document.getElementById("unshare-session-btn")?.addEventListener("click", handleUnshareActiveSession);
  document.getElementById("shared-new-chat-btn")?.addEventListener("click", exitSharedViewerMode);

  // Theme & Demo / Provider shortcut CTA bindings
  document.getElementById("theme-toggle-btn")?.addEventListener("click", toggleColorScheme);
  document.getElementById("footer-keys-btn")?.addEventListener("click", openKeysQuickDialog);
  document.getElementById("demo-cta-btn")?.addEventListener("click", openKeysQuickDialog);
  document.getElementById("hero-connect-keys-btn")?.addEventListener("click", openKeysQuickDialog);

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
  const apiKeyBar = document.getElementById("api-key-bar");
  apiKeyBar?.addEventListener("submit", (e) => e.preventDefault());
  const apiKeyInput = document.getElementById("api-key-input");
  if (apiKeyInput) {
    apiKeyInput.value = getStoredApiKey();
    apiKeyInput.addEventListener("input", () => {
      safeStorageSet(window.sessionStorage, "qchat_api_key", apiKeyInput.value);
    });
    apiKeyInput.addEventListener("change", () => {
      checkHealth();
      populateModelSelects();
      loadTemplates();
      loadProvidersStatus();
      loadAgentsWorkspace();
      refreshSessionsList();
    });
  }

  // Hydrate BYOK fields & bindings (tab + quick dialog synced)
  const applyRememberToggle = (checked, sourceIdMap = null) => {
    const draftValues = {};
    for (const [provider, cfg] of Object.entries(BYOK_STORAGE_KEYS)) {
      const primaryId = sourceIdMap ? sourceIdMap[provider] : cfg.inputId;
      const primaryEl = document.getElementById(primaryId);
      if (primaryEl) draftValues[provider] = primaryEl.value;
    }
    if (checked) safeStorageSet(window.localStorage, REMEMBER_BYOK_KEY, "1");
    else safeStorageRemove(window.localStorage, REMEMBER_BYOK_KEY);
    for (const [, cfg] of Object.entries(BYOK_STORAGE_KEYS)) {
      const storedVal = getByokValue(cfg.storage).trim();
      setByokValue(cfg.storage, storedVal);
    }
    syncByokInputsFromStorage();
    for (const [provider, val] of Object.entries(draftValues)) {
      const primaryId = sourceIdMap ? sourceIdMap[provider] : BYOK_STORAGE_KEYS[provider].inputId;
      const primaryEl = document.getElementById(primaryId);
      if (primaryEl && val && !primaryEl.value) {
        primaryEl.value = val;
      }
    }
  };

  document.getElementById("byok-remember-toggle")?.addEventListener("change", (e) => {
    applyRememberToggle(e.target.checked, null);
  });
  document.getElementById("dlg-remember-toggle")?.addEventListener("change", (e) => {
    applyRememberToggle(e.target.checked, DLG_BYOK_INPUTS);
  });

  syncByokInputsFromStorage();

  async function syncAndVerifyAllKeys(statusId) {
    setStatus(statusId, "Verifying keys & syncing live models...");
    try {
      const res = await fetch(`${API_BASE}/models/providers/sync`, {
        method: "POST",
        headers: buildHeaders(false),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${res.status}`);
      }
      const data = await res.json();
      await populateModelSelects();
      await checkHealth();
      await loadProvidersStatus();

      if (!data.results || data.results.length === 0) {
        setStatus(statusId, "Saved (Demo Mode — add at least one provider key to go live).");
        return data;
      }
      const summary = data.results
        .map((r) =>
          r.ok
            ? `${r.provider.toUpperCase()} ✓ (${r.synced_count} models)`
            : `${r.provider.toUpperCase()} ✕ (${r.message})`,
        )
        .join(" · ");
      const anyFailed = data.results.some((r) => !r.ok);
      setStatus(statusId, summary, anyFailed);
      return data;
    } catch (err) {
      setStatus(statusId, `Sync failed: ${err.message}`, true);
      return null;
    }
  }

  function collectByokFromIds(providerIdMap) {
    const collected = {};
    for (const [provider, cfg] of Object.entries(BYOK_STORAGE_KEYS)) {
      const targetId = providerIdMap ? providerIdMap[provider] : cfg.inputId;
      const el = document.getElementById(targetId);
      if (el) {
        const val = el.value.trim();
        setByokValue(cfg.storage, val);
        if (val) collected[provider] = val;
      }
    }
    syncByokInputsFromStorage();
    return collected;
  }

  document.getElementById("byok-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const collected = collectByokFromIds(null);
    await syncCloudVaultKeysIfSignedIn(collected);
    await syncAndVerifyAllKeys("providers-status");
  });

  document.getElementById("verify-all-keys-btn")?.addEventListener("click", async () => {
    const collected = collectByokFromIds(null);
    await syncCloudVaultKeysIfSignedIn(collected);
    await syncAndVerifyAllKeys("providers-status");
  });

  document.getElementById("keys-dialog-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const collected = collectByokFromIds(DLG_BYOK_INPUTS);
    await syncCloudVaultKeysIfSignedIn(collected);
    const syncRes = await syncAndVerifyAllKeys("dialog-keys-status");
    const allOk = !syncRes?.results?.some((r) => !r.ok);
    if (allOk) {
      keysDialog?.close("saved");
      setStatus("chat-status", syncRes?.results?.length ? "Provider API keys verified & live models synced." : "Saved.");
    }
  });

  const clearAllByokKeys = async (statusId) => {
    for (const [provider, cfg] of Object.entries(BYOK_STORAGE_KEYS)) {
      safeStorageRemove(window.sessionStorage, cfg.storage);
      safeStorageRemove(window.localStorage, cfg.storage);
      const mainEl = document.getElementById(cfg.inputId);
      const dlgEl = document.getElementById(DLG_BYOK_INPUTS[provider]);
      if (mainEl) mainEl.value = "";
      if (dlgEl) dlgEl.value = "";
    }
    setStatus(
      statusId,
      authState.authenticated
        ? "Browser BYOK keys cleared (Cloud Key Vault keys remain managed under Persona & Vault)."
        : "All saved browser API keys cleared.",
    );
    await checkHealth();
    await loadProvidersStatus();
  };

  document.getElementById("clear-byok-btn").addEventListener("click", () => clearAllByokKeys("providers-status"));
  document.getElementById("dlg-clear-keys-btn")?.addEventListener("click", () => clearAllByokKeys("dialog-keys-status"));

  document.querySelectorAll(".test-key-btn").forEach((btn) => {
    btn.addEventListener("click", () => handleTestProviderKey(btn.dataset.provider, btn));
  });
  document.querySelectorAll(".dlg-test-key-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = btn.dataset.dlgProvider;
      handleTestProviderKey(p, btn, "dialog-keys-status", DLG_BYOK_INPUTS[p]);
    });
  });

  // Multimodal attachments & edit mode bindings
  document.getElementById("attach-btn")?.addEventListener("click", () => {
    document.getElementById("chat-file-input")?.click();
  });
  document.getElementById("chat-file-input")?.addEventListener("change", async (e) => {
    await addAttachmentFiles(e.target.files);
    e.target.value = "";
  });
  document.getElementById("edit-cancel-btn")?.addEventListener("click", () => {
    clearEditMode();
    const input = document.getElementById("chat-input");
    if (input) {
      input.value = "";
      if (input.parentNode?.dataset) input.parentNode.dataset.replicatedValue = "";
    }
    pendingAttachments = [];
    renderAttachmentsTray();
    setStatus("chat-status", "");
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
  chatInput.addEventListener("paste", async (e) => {
    const files = e.clipboardData?.files;
    if (files && files.length > 0) {
      await addAttachmentFiles(files);
    }
  });
  chatForm.addEventListener("dragover", (e) => {
    e.preventDefault();
  });
  chatForm.addEventListener("drop", async (e) => {
    e.preventDefault();
    if (e.dataTransfer?.files?.length) {
      await addAttachmentFiles(e.dataTransfer.files);
    }
  });
  chatForm.addEventListener("submit", handleChatSubmit);
  document.getElementById("chat-stop-btn").addEventListener("click", () => {
    chatAbortController?.abort();
  });
  document.getElementById("new-session-btn").addEventListener("click", () => {
    activateTab(document.getElementById("tab-btn-chat"));
    if (isSharedViewerMode) exitSharedViewerMode(true);
    else resetChatUI();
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
    updateDeleteTemplateBtn();
  });
  document.getElementById("delete-template-btn")?.addEventListener("click", async () => {
    const sel = document.getElementById("template-select");
    const tplId = sel?.value;
    const found = cachedTemplates.find((t) => t.id === tplId && !t.is_builtin);
    if (!found) return;
    try {
      const res = await fetch(`${API_BASE}/templates/${encodeURIComponent(tplId)}`, {
        method: "DELETE",
        headers: buildHeaders(false),
      });
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({}));
        throw new Error(errBody.detail || `HTTP ${res.status}`);
      }
      applyTemplateVariables(null);
      await loadTemplates();
      setStatus("form-status", `Deleted template "${found.name}".`);
    } catch (err) {
      setStatus("form-status", `Could not delete template: ${err.message}`, true);
    }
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
  document.querySelector('a[href="/metrics"]')?.addEventListener("click", (e) => {
    if (!getStoredApiKey().trim()) return;
    e.preventDefault();
    const details = document.getElementById("prom-preview-details");
    if (details) details.open = true;
    loadPrometheusPreview();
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

  // Agents, RAG Documents & Memory Workbench bindings
  document.getElementById("refresh-agents-btn")?.addEventListener("click", loadAgentsWorkspace);
  document.getElementById("agent-builder-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const name = (document.getElementById("agent-name-input")?.value || "").trim();
    if (!name) {
      setStatus("agents-status", "Agent name is required.", true);
      return;
    }
    const checkedTools = Array.from(document.querySelectorAll("#agent-tools-checkboxes input:checked")).map(
      (cb) => cb.value,
    );
    const payload = {
      name,
      mode: document.getElementById("agent-mode-select")?.value || "react",
      description: document.getElementById("agent-desc-input")?.value || "",
      system_prompt: document.getElementById("agent-sys-input")?.value || "",
      planner_model: document.getElementById("agent-planner-model")?.value || null,
      synthesizer_model: document.getElementById("agent-synth-model")?.value || null,
      allowed_tools: checkedTools,
    };
    try {
      const res = await fetch(`${API_BASE}/agents`, {
        method: "POST",
        headers: buildHeaders(true),
        body: JSON.stringify(payload),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        setStatus("agents-status", data.detail || `HTTP ${res.status}`, true);
        return;
      }
      e.target.reset();
      setStatus("agents-status", `Custom agent '${data.name}' created.`);
      await loadAgentsList();
    } catch (err) {
      setStatus("agents-status", `Create agent failed: ${err.message}`, true);
    }
  });

  document.getElementById("rag-file-picker")?.addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const text = await file.text();
    const nameEl = document.getElementById("rag-doc-name");
    const contentEl = document.getElementById("rag-doc-content");
    if (nameEl) nameEl.value = file.name;
    if (contentEl) contentEl.value = text.slice(0, 240000);
  });

  document.getElementById("rag-doc-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const filename = (document.getElementById("rag-doc-name")?.value || "").trim();
    const content = document.getElementById("rag-doc-content")?.value || "";
    if (!filename || !content.trim()) {
      setStatus("agents-status", "Document name and content are required.", true);
      return;
    }
    try {
      const res = await fetch(`${API_BASE}/agents/documents`, {
        method: "POST",
        headers: buildHeaders(true),
        body: JSON.stringify({ filename, content }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        setStatus("agents-status", data.detail || `HTTP ${res.status}`, true);
        return;
      }
      e.target.reset();
      setStatus("agents-status", `Indexed '${data.filename}' (${data.chunk_count} chunks) into your Knowledge Base.`);
      await loadDocumentsList();
    } catch (err) {
      setStatus("agents-status", `Upload failed: ${err.message}`, true);
    }
  });

  document.getElementById("memory-add-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const category = (document.getElementById("memory-category-input")?.value || "general").trim();
    const content = (document.getElementById("memory-content-input")?.value || "").trim();
    if (!content) {
      setStatus("agents-status", "Memory text is required.", true);
      return;
    }
    try {
      const res = await fetch(`${API_BASE}/agents/memories`, {
        method: "POST",
        headers: buildHeaders(true),
        body: JSON.stringify({ category, content }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        setStatus("agents-status", data.detail || `HTTP ${res.status}`, true);
        return;
      }
      e.target.reset();
      const catEl = document.getElementById("memory-category-input");
      if (catEl) catEl.value = category;
      setStatus("agents-status", "Saved persistent agent memory.");
      await loadMemoriesList();
    } catch (err) {
      setStatus("agents-status", `Save memory failed: ${err.message}`, true);
    }
  });

  // Bootstrap auth state + protected resources once health confirms whether API key is needed
  const urlParams = new URLSearchParams(window.location.search);
  const shareTokenParam = urlParams.get("share");
  const authErrorParam = urlParams.get("auth_error");
  if (authErrorParam) {
    urlParams.delete("auth_error");
    const nextSearch = urlParams.toString();
    window.history.replaceState({}, "", window.location.pathname + (nextSearch ? `?${nextSearch}` : ""));
  }

  Promise.all([checkHealth(), fetchAuthState()]).then(async ([health]) => {
    if (health?.auth_required && !getStoredApiKey().trim()) {
      setStatus("chat-status", "Enter X-API-Key in the top bar to authenticate.");
      setStatus("form-status", "Enter X-API-Key in the top bar to authenticate.");
      if (shareTokenParam) {
        await loadPublicSharedView(shareTokenParam);
      }
      return;
    }
    const hasByok = Object.values(BYOK_STORAGE_KEYS).some((cfg) => getByokValue(cfg.storage).trim());
    const hasVault = (authState.vault_keys || []).some((k) => k.configured);
    const hasServerLive = Array.isArray(health?.live_providers) && health.live_providers.length > 0;
    if (hasByok || hasVault || hasServerLive) {
      await fetch(`${API_BASE}/models/providers/sync`, { method: "POST", headers: buildHeaders(false) }).catch(() => {});
    }
    await populateModelSelects();
    applyAuthStateToUI();
    await checkHealth();
    loadTemplates();
    loadAgentsWorkspace();
    refreshSessionsList();
    if (shareTokenParam) {
      await loadPublicSharedView(shareTokenParam);
    } else if (authErrorParam) {
      openAuthDialog("login");
      setStatus("auth-dialog-status", `Google sign-in failed: ${authErrorParam}`, true);
    }
  });

  // Progressive Web App (PWA) installability & static app-shell registration
  let deferredInstallPrompt = null;
  const installBtn = document.getElementById("install-app-btn");
  const installGuideDialog = document.getElementById("install-guide-dialog");
  const installGuideNote = document.getElementById("install-guide-note");
  bindLightDismiss(installGuideDialog);

  const isStandalone = window.matchMedia("(display-mode: standalone)").matches || window.navigator.standalone === true;
  const openInstallGuide = () => {
    if (!installGuideDialog || typeof installGuideDialog.showModal !== "function") return;
    if (installGuideNote) {
      installGuideNote.textContent =
        "One-click browser popup is paused (for example after a recent uninstall or on this browser). You can still install anytime using the menu below:";
    }
    installGuideDialog.returnValue = "";
    installGuideDialog.showModal();
  };

  document.getElementById("install-guide-close-btn")?.addEventListener("click", () => {
    installGuideDialog?.close("cancel");
  });
  document.getElementById("install-guide-done-btn")?.addEventListener("click", () => {
    installGuideDialog?.close("done");
  });

  if (installBtn) {
    if (isStandalone) {
      installBtn.hidden = true;
    } else {
      installBtn.hidden = false;
      window.addEventListener("beforeinstallprompt", (e) => {
        e.preventDefault();
        deferredInstallPrompt = e;
        installBtn.hidden = false;
      });
      installBtn.addEventListener("click", async () => {
        if (!deferredInstallPrompt) {
          openInstallGuide();
          return;
        }
        installBtn.disabled = true;
        try {
          await deferredInstallPrompt.prompt();
          const choice = await deferredInstallPrompt.userChoice;
          if (choice?.outcome === "accepted") {
            installBtn.hidden = true;
          }
        } catch {
          openInstallGuide();
        } finally {
          deferredInstallPrompt = null;
          installBtn.disabled = false;
        }
      });
      window.addEventListener("appinstalled", () => {
        deferredInstallPrompt = null;
        installBtn.hidden = true;
        installGuideDialog?.close("installed");
      });
    }
  }

  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("/sw.js").catch(() => {});
  }
});
