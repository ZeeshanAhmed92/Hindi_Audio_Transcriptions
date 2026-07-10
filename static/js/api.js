/* Shared helpers: fetch wrappers, toasts, formatting, bell polling. */

async function apiGet(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error || `HTTP ${r.status}`);
  return r.json();
}

async function apiSend(url, method, body) {
  const r = await fetch(url, {
    method,
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error || `HTTP ${r.status}`);
  return r.json();
}
const apiPost = (u, b) => apiSend(u, "POST", b);
const apiPatch = (u, b) => apiSend(u, "PATCH", b);
const apiDelete = (u, b) => apiSend(u, "DELETE", b);

function toast(msg, kind = "") {
  const wrap = document.getElementById("toast-wrap");
  const el = document.createElement("div");
  el.className = `toast ${kind}`;
  el.textContent = msg;
  wrap.appendChild(el);
  setTimeout(() => el.remove(), 4200);
}

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, c => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}

/* Highlight every occurrence of each variant inside text (escaped output). */
function highlight(text, variants) {
  let out = esc(text);
  const seen = new Set();
  for (const v of (variants || [])) {
    const ev = esc(v);
    if (!ev || seen.has(ev)) continue;
    seen.add(ev);
    const re = new RegExp(ev.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"), "g");
    out = out.replace(re, m => `<mark>${m}</mark>`);
  }
  return out;
}

/* "2026-06-12 18:03:30" -> {time12: "6:03:30 PM", dateStr: "12 Jun 2026"} */
const MONTHS = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"];
function fmtAir(air) {
  if (!air) return { time12: "—", dateStr: "" };
  const [d, t] = air.split(" ");
  const [Y, M, D] = d.split("-").map(Number);
  let [h, m, s] = (t || "00:00:00").split(":").map(Number);
  const ap = h >= 12 ? "PM" : "AM";
  const h12 = h % 12 === 0 ? 12 : h % 12;
  const pad = n => String(n).padStart(2, "0");
  return {
    time12: `${h12}:${pad(m)}:${pad(s || 0)} ${ap}`,
    dateStr: `${D} ${MONTHS[(M || 1) - 1]} ${Y}`,
  };
}

function fmtDur(sec) {
  sec = Math.round(sec || 0);
  if (sec < 60) return `${sec} Sec`;
  const m = Math.floor(sec / 60), s = sec % 60;
  return s ? `${m} Min ${s} Sec` : `${m} Min`;
}

function secToHms(sec) {
  sec = Math.max(0, Math.floor(sec || 0));
  const h = Math.floor(sec / 3600), m = Math.floor((sec % 3600) / 60), s = sec % 60;
  const pad = n => String(n).padStart(2, "0");
  return `${pad(h)}:${pad(m)}:${pad(s)}`;
}

const SEV_ORDER = { high: 3, medium: 2, low: 1 };
function sevBadge(sev) {
  const s = (sev || "medium").toLowerCase();
  const label = s.charAt(0).toUpperCase() + s.slice(1);
  return `<span class="badge sev-${s}">${label}</span>`;
}

function chanLogo(slug, name) {
  const initial = esc((name || slug || "?").charAt(0).toUpperCase());
  return `<span class="chan-logo-wrap">
    <img class="chan-logo" src="/api/dash/channels/${encodeURIComponent(slug)}/logo"
         onerror="this.outerHTML='<div class=&quot;chan-logo ph&quot;>${initial}</div>'" alt="">
    <span class="chan-dot" style="background:${chanColor(slug)}" title="${esc(name || slug)}"></span>
  </span>`;
}

/* Deterministic per-channel identity color — stable across reloads,
   picked from a palette kept clear of severity/brand hues (blue-violet-
   pink-cyan family only). */
const CHAN_PALETTE = [
  "var(--chan-0)", "var(--chan-1)", "var(--chan-2)", "var(--chan-3)",
  "var(--chan-4)", "var(--chan-5)", "var(--chan-6)", "var(--chan-7)",
];
function chanColor(slug) {
  const s = String(slug || "");
  let h = 0;
  for (let i = 0; i < s.length; i++) h = (h * 31 + s.charCodeAt(i)) >>> 0;
  return CHAN_PALETTE[h % CHAN_PALETTE.length];
}

/* Small lime pulsing "LIVE" marker — only for channels currently recording. */
function livePulse() {
  return `<span class="live-pulse"><span class="dot-wrap"></span>Live</span>`;
}

/* ---- unread-alerts bell ---- */
async function refreshBell() {
  try {
    const { count } = await apiGet("/api/dash/alerts/unread_count");
    const b = document.getElementById("bell-badge");
    if (!b) return;
    b.textContent = count > 99 ? "99+" : count;
    b.classList.toggle("hidden", !count);
  } catch (e) { /* recorder/app hiccup — badge just stays stale */ }
}
document.addEventListener("DOMContentLoaded", () => {
  refreshBell();
  setInterval(refreshBell, 30000);
});

/* ---- generic multi-select dropdown ----
   makeDropdown(container, {label, items: [{value, label}], onChange, allLabel}) */
function makeDropdown(container, opts) {
  const state = { selected: new Set() };
  container.classList.add("dd");
  container.innerHTML = `
    <div class="filter-control is-placeholder" tabindex="0">
      <span class="dd-text">${esc(opts.allLabel)}</span><span class="chev">&#9662;</span>
    </div>
    <div class="dd-menu"></div>`;
  const ctl = container.querySelector(".filter-control");
  const menu = container.querySelector(".dd-menu");

  function renderMenu() {
    menu.innerHTML = (opts.items || []).map(it => `
      <label class="dd-item">
        <input type="checkbox" value="${esc(it.value)}" ${state.selected.has(String(it.value)) ? "checked" : ""}>
        <span>${esc(it.label)}</span>
      </label>`).join("") || `<div class="dd-item muted">No options</div>`;
  }
  function renderText() {
    const n = state.selected.size;
    ctl.classList.toggle("is-placeholder", n === 0);
    ctl.querySelector(".dd-text").textContent = n === 0 ? opts.allLabel
      : n === 1 ? (opts.items.find(i => String(i.value) === [...state.selected][0])?.label || opts.allLabel)
      : `${n} selected`;
  }
  ctl.addEventListener("click", () => {
    document.querySelectorAll(".dd.open").forEach(d => d !== container && d.classList.remove("open"));
    container.classList.toggle("open");
  });
  menu.addEventListener("change", e => {
    const v = e.target.value;
    e.target.checked ? state.selected.add(v) : state.selected.delete(v);
    renderText();
    opts.onChange && opts.onChange([...state.selected]);
  });
  renderMenu(); renderText();
  return {
    setItems(items) { opts.items = items; renderMenu(); renderText(); },
    getSelected() { return [...state.selected]; },
    clear() { state.selected.clear(); renderMenu(); renderText(); },
  };
}
document.addEventListener("click", e => {
  if (!e.target.closest(".dd")) document.querySelectorAll(".dd.open").forEach(d => d.classList.remove("open"));
});
