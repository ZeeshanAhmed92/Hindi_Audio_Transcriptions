/* Story alerts (demo for the client, 2026-11-15). Keywords -> translated news stories found the way the Search page
   finds them, re-checked every few seconds for NEW stories by the story engine, each with the tone the 12B gave the
   story when the stories were split. Level 1: keywords with their counts by tone. Level 2: one keyword's stories,
   in tabs All / Positive / Negative / Neutral, rows like the Search page's. The page polls; new stories flash in. */
const SA = `${location.protocol}//${location.hostname}:${window.STORY_ENGINE_PORT || 5014}/api/story_alerts`;
const sa = { view: "keywords", kw: null, tone: "", sort: "newest", page: 1, size: 50, state: null, totals: {}, seen: new Set(), next: 0 };
const TONES = ["positive", "negative", "neutral"];
// The menu's Alerts badge counts the production alerts; on this page it counts the new story alerts (set in renderKeywords).
refreshAlertBadge = async function () {};

async function saGet(path) { const r = await fetch(SA + path); if (!r.ok) throw new Error(r.status); return r.json(); }
async function saPost(path, data) {
  const r = await fetch(SA + path, { method: "POST", body: new URLSearchParams(data || {}) }); return r.json();
}
function fmtClock(t) { if (!t) return "–"; const a = fmtAir(t); return `${a.dateStr} ${a.time12}`; }
function toneChip(t) { return `<span class="sa-tone ${esc(t)}" title="Tone of this news story (Gemma 4 12B, given when the stories were split)">${esc(t)}</span>`; }
function toneBar(tn, total) {
  if (!total) return "";
  return `<div class="sa-bar">${TONES.map(t => tn[t] ? `<span class="${t}" style="width:${(100 * tn[t] / total).toFixed(1)}%" title="${tn[t]} ${t}"></span>` : "").join("")}</div>`;
}

/* ---- the live strip ---- */
function renderLive() {
  const s = sa.state; if (!s) return;
  document.getElementById("sa-cycle").textContent = Math.round(s.cycle_s);
  document.getElementById("sa-dot").classList.toggle("busy", !!s.busy);
  const left = Math.max(0, Math.round((sa.next - Date.now()) / 1000));
  document.getElementById("sa-next").innerHTML = s.busy ? `checking <b>${esc(s.busy)}</b>…`
    : `next check in <b>${left} s</b>${s.last_check ? ` · last check found <b>${s.last_found || 0}</b> new` : ""}`;
  document.getElementById("sa-upto").innerHTML = `stories up to <b>${esc(fmtClock(s.clock))}</b> · ${s.released.toLocaleString()} news stories checked`;
  document.getElementById("sa-demo").innerHTML = s.mode === "replay"
    ? `<span title="For the demo, the 14 Nov stories arrive in broadcast order, a few minutes of air time per check, as they would from the live pipeline">Demo: 14 Nov stories arriving in air-time order${s.finished ? " (all arrived)" : ""}</span>
       <button class="btn ghost" id="sa-replay" style="margin-left:8px">Restart demo</button>` : "";
  const b = document.getElementById("sa-replay");
  if (b) b.onclick = async () => { if (!confirm("Clear the alerts and let the stories arrive again from the start?")) return;
                                   await saPost("/replay"); sa.seen.clear(); toast("Demo restarted"); poll(); };
}
setInterval(renderLive, 1000);

/* ---- level 1: keywords ---- */
function renderKeywords() {
  const s = sa.state, body = document.getElementById("sa-kw-body");
  const kws = (s && s.keywords) || [];
  const total = kws.reduce((a, k) => a + k.total, 0), fresh = kws.reduce((a, k) => a + k.new, 0);
  document.getElementById("sa-count").textContent = `${total.toLocaleString()} stories across ${kws.length} keyword${kws.length === 1 ? "" : "s"}`;
  const badge = document.getElementById("nav-alert-count");
  if (badge) { badge.textContent = fresh > 99 ? "99+" : String(fresh); badge.classList.toggle("hidden", !fresh); }
  if (sa.view !== "keywords") return;
  if (!kws.length) { body.innerHTML = `<tr><td colspan="6" class="tbl-empty">No keyword yet. Add one above.</td></tr>`; return; }
  body.innerHTML = kws.map(k => `
    <tr data-kw="${k.id}">
      <td><span class="sa-kwtext">${esc(k.text)}</span>${k.new ? `<span class="sa-new">${k.new} new</span>` : ""}
        <span class="sub">${k.checked < (s.released || 0) ? "checking new stories…" : "up to date"}</span></td>
      <td><b>${k.total.toLocaleString()}</b></td>
      <td>${TONES.map(t => k.tones[t] ? `<span class="sa-tone ${t}">${k.tones[t]} ${t}</span>` : "").join("") || '<span class="sub">–</span>'}
          ${toneBar(k.tones, k.total)}</td>
      <td>${k.channels}</td>
      <td>${k.last_story ? esc(fmtClock(k.last_story)) : "–"}</td>
      <td><button class="sa-del" title="Remove this keyword" data-del="${k.id}">&times;</button></td>
    </tr>`).join("");
  body.querySelectorAll("tr[data-kw]").forEach(tr => tr.addEventListener("click", e => {
    if (e.target.closest("[data-del]")) return;
    openKeyword(kws.find(k => String(k.id) === tr.dataset.kw));
  }));
  body.querySelectorAll("[data-del]").forEach(b => b.addEventListener("click", async e => {
    e.stopPropagation(); const k = kws.find(x => String(x.id) === b.dataset.del);
    if (!confirm(`Remove "${k.text}" and its story alerts?`)) return;
    await saPost("/keywords/delete", { id: k.id }); poll();
  }));
}

function setView(v) {
  sa.view = v;
  document.getElementById("sa-kw-view").classList.toggle("hidden", v !== "keywords");
  document.getElementById("sa-tools-kw").classList.toggle("hidden", v !== "keywords");
  ["sa-tabs", "sa-al-view", "sa-tools-al"].forEach(id => document.getElementById(id).classList.toggle("hidden", v !== "alerts"));
  if (v === "keywords") document.getElementById("sa-pager").innerHTML = "";
  const crumb = document.getElementById("sa-crumb");
  crumb.innerHTML = v === "keywords" ? "Keywords"
    : `<a href="#" id="sa-back" style="color:inherit">Keywords</a> &rsaquo; <span style="color:var(--head)">${esc(sa.kw.text)}</span>`;
  const back = document.getElementById("sa-back");
  if (back) back.onclick = e => { e.preventDefault(); setView("keywords"); renderKeywords(); };
}

function openKeyword(k) { sa.kw = k; sa.tone = ""; sa.page = 1; sa.seen.clear(); setView("alerts"); loadAlerts(true); }

/* ---- level 2: one keyword's stories ---- */
function markWords(text, kw) {
  const words = String(kw || "").split(/\s+/).filter(w => w.length >= 3).map(w => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  const safe = esc(text);
  return words.length ? safe.replace(new RegExp(`\\b(${words.join("|")})`, "gi"), "<mark>$1</mark>") : safe;
}

function storyRow(r, fresh) {
  const air = fmtAir(r.air_time);
  return `
    <tr data-story="${esc(r.story_id)}" class="${fresh ? "sa-fresh" : ""}">
      <td class="cell-time">${air.time12}<span class="t-end">– ${fmtAir(r.end_time).time12}</span><span class="sub">${air.dateStr}</span>
        <div>${toneChip(r.tone)}${r.status === "new" ? `<span class="pill st-new" style="margin-left:2px">New</span>` : ""}</div></td>
      <td>
        <div class="alert-text">${markWords(r.text, r.alert_kw)}</div>
        <div class="sa-meta"><span class="sa-kwtag">${esc(r.alert_kw)}</span>
          <span class="sa-score" title="${esc(r.tag_tip || "")}">Match · ${Number(r.rr).toFixed(2)}</span>
          <span>found ${esc(String(r.found_at).slice(11))}</span>
          <span title="Click the row to read the whole story">translated story · ${esc(r.language)}</span></div>
      </td>
      <td><div class="cell-channel">${chanLogo(r.channel_slug, r.channel_name)}
        <div class="chan-name" title="${esc(r.channel_name)}">${esc(r.channel_name)}<span class="sub">${esc(r.language)}</span></div></div></td>
    </tr>`;
}

async function loadAlerts(first) {
  if (sa.view !== "alerts") return;
  const q = new URLSearchParams({ kw: sa.kw.id, tone: sa.tone, sort: sa.sort, page: sa.page, page_size: sa.size });
  let d; try { d = await saGet(`?${q}`); } catch (e) { return; }
  const all = TONES.reduce((a, t) => a + (d.counts[t] || 0), 0);
  document.getElementById("sa-tabs").innerHTML = [["", "All", all], ...TONES.map(t => [t, t[0].toUpperCase() + t.slice(1), d.counts[t] || 0])]
    .map(([t, label, n]) => `<button data-tone="${t}" class="${t === sa.tone ? "active" : ""}">${label}<span class="n">${n.toLocaleString()}</span></button>`).join("");
  document.querySelectorAll("#sa-tabs button").forEach(b => b.onclick = () => { sa.tone = b.dataset.tone; sa.page = 1; loadAlerts(true); });
  const body = document.getElementById("sa-al-body");
  const fresh = new Set(d.rows.filter(r => sa.seen.size && !sa.seen.has(r.story_id)).map(r => r.story_id));
  d.rows.forEach(r => sa.seen.add(r.story_id));
  body.innerHTML = d.rows.length ? d.rows.map(r => storyRow(r, fresh.has(r.story_id))).join("")
    : `<tr><td colspan="3" class="tbl-empty">${sa.state && !sa.state.finished ? "No story yet — new stories are checked every few seconds." : "No story matched."}</td></tr>`;
  body.querySelectorAll("tr[data-story]").forEach(tr => tr.addEventListener("click", async () => {
    tr.classList.toggle("sa-open");
    const pill = tr.querySelector(".pill.st-new");
    if (pill) { pill.remove(); await saPost("/viewed", { kw: sa.kw.id, story: tr.dataset.story }); }
  }));
  if (!first && fresh.size) toast(`${fresh.size} new stor${fresh.size === 1 ? "y" : "ies"} for “${sa.kw.text}”`);
  const pages = Math.ceil(d.total / sa.size);
  document.getElementById("sa-pager").innerHTML = pages > 1 ? `<div style="padding:12px 16px;display:flex;gap:8px;align-items:center;font-size:13px;color:var(--muted)">
      <button class="btn ghost" ${sa.page <= 1 ? "disabled" : ""} id="sa-prev">‹ Prev</button>
      page ${sa.page} of ${pages} · ${d.total.toLocaleString()} stories
      <button class="btn ghost" ${sa.page >= pages ? "disabled" : ""} id="sa-nextp">Next ›</button></div>` : "";
  const pv = document.getElementById("sa-prev"), nx = document.getElementById("sa-nextp");
  if (pv) pv.onclick = () => { sa.page--; loadAlerts(true); };
  if (nx) nx.onclick = () => { sa.page++; loadAlerts(true); };
}

/* ---- polling ---- */
async function poll() {
  try { sa.state = await saGet("/state"); } catch (e) { document.getElementById("sa-next").textContent = "story engine not reachable"; return; }
  sa.next = Date.now() + 1000 * (sa.state.next_check_in || 0);
  renderLive(); renderKeywords();
  if (sa.view === "alerts") {
    const k = sa.state.keywords.find(x => x.id === sa.kw.id);
    if (!k) { setView("keywords"); return renderKeywords(); }
    if (k.total !== sa.totals[k.id]) loadAlerts(false);
    sa.kw = k;
  }
  sa.state.keywords.forEach(k => { sa.totals[k.id] = k.total; });
}

document.getElementById("sa-add").addEventListener("submit", async e => {
  e.preventDefault(); const inp = document.getElementById("sa-add-text"), t = inp.value.trim(); if (!t) return;
  const d = await saPost("/keywords", { text: t });
  if (d.error) return toast(d.error, "error");
  inp.value = ""; toast(`Watching “${d.text}”: stories already in are checked first, then every new one`); poll();
});
document.getElementById("sa-sort").addEventListener("change", e => { sa.sort = e.target.value; sa.page = 1; loadAlerts(true); });
document.getElementById("sa-mark-all").addEventListener("click", async () => {
  const d = await saPost("/viewed", sa.view === "alerts" ? { kw: sa.kw.id } : {});
  toast(`${d.viewed} marked as read`); poll(); if (sa.view === "alerts") loadAlerts(true);
});
setView("keywords");
poll(); setInterval(poll, 5000);
