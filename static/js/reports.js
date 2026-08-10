/* Name corrections: run a paid review, approve what it found, keep the word
   bank. Findings are grouped by wrong->correct pair because the same
   misspelling recurs across many segments and reviewing it once is the point;
   each group gets an "Approve all" that fixes every occurrence at once. */

const state = { page: 1, pageSize: 25, total: 0, status: "pending",
                types: "proper_noun" };
let bar = null;
let allChannels = [];
let jobsTimer = null;

const $ = id => document.getElementById(id);

/* The model returns machine labels; the table shows what they mean. */
const ENTITY_LABELS = { proper_noun: "Name", english_word: "English word" };
const entityLabel = t => ENTITY_LABELS[t] || t || "—";

/* "20260804/2200" -> the recording's date over its hour. The raw slot id is
   one 13-character token with nowhere to break, which is what used to overrun
   the narrow Chunk column; splitting it where it already has a seam reads
   better than letting it wrap mid-number. */
function chunkCell(chunk) {
  const [date, slot] = String(chunk || "").split("/");
  if (!date) return "—";
  const d = date.length === 8
    ? `${date.slice(0, 4)}-${date.slice(4, 6)}-${date.slice(6)}` : date;
  const t = slot && slot.length === 4 ? `${slot.slice(0, 2)}:${slot.slice(2)}` : slot;
  return `${esc(d)}${t ? `<span class="sub">${esc(t)}</span>` : ""}`;
}

/* ---- roman readings ----
   A finding is a pair of Devanagari (or Tamil, or Telugu…) spellings, and
   whoever approves it has to judge which one is the name. An operator who
   does not read the script cannot, so every wrong/right word carries its
   roman reading underneath: कनोडिया -> kanodia. romanSlot and fillRomanSlots
   are shared with the Word Bank page and live in api.js; only the group-head
   pass below is specific to this table. */
async function fillRoman(rows, scope) {
  if (!await fillRomanSlots(rows, scope)) return;   // reloaded under us
  // Plenty of pairs differ only by a mark the reading cannot carry — कनोड़िया
  // vs कनोडिया is a nukta, मोदि vs मोदी a vowel length — and both sides then
  // gloss to the same word. Spelled out twice in the header that reads as
  // "kanodia → kanodia", a change to nothing, so the gloss is stated once,
  // after the pair. The native spellings above it are the ones that differ.
  document.querySelectorAll(`${scope} .group-head`).forEach(head => {
    const [a, b] = head.querySelectorAll(".roman-hint.inline");
    if (a && b && a.textContent && a.textContent === b.textContent) {
      a.textContent = "";
      b.title = "Both spellings read the same — they differ only in marks";
    }
  });
}

const JOB_STATUS_CLASS = {
  completed: "sev-low", running: "st-new", queued: "st-new",
  cancelled: "st-viewed", error: "sev-high",
};

function params(extra = {}) {
  const st = bar ? bar.getState() : { from: "", to: "", channels: [], q: "" };
  const p = new URLSearchParams();
  if (st.from) p.set("from", st.from);
  if (st.to) p.set("to", st.to);
  if (st.channels && st.channels.length) p.set("channels", st.channels.join(","));
  if (st.q) p.set("q", st.q);
  p.set("status", state.status);
  if (state.types) p.set("types", state.types);
  for (const [k, v] of Object.entries(extra)) p.set(k, v);
  return p;
}

/* ---------------- new review ---------------- */

/* The channel picker and the air-time range are the shared controls, so this
   form looks and behaves like the filter bar one section below it. The
   dropdown brings its own type-to-filter box for the ~165 channels, which is
   what the hand-rolled text input used to do. */
let revChannels = null;   // makeDropdown handle
let revRange = null;      // makeDateRange handle

async function loadChannels() {
  let data;
  try {
    data = await apiGet("/api/dash/channels");
  } catch (e) {
    toast(`Could not load channels — ${e.message}`, "error");
    return;
  }
  allChannels = data.channels || data || [];
  // Channels on continuous ingest first: they are the likely picks, and a
  // ● marks them so the ordering is explicable rather than arbitrary.
  allChannels.sort((a, b) => (b.enabled ? 1 : 0) - (a.enabled ? 1 : 0) ||
    String(a.name || a.slug).localeCompare(String(b.name || b.slug)));
  revChannels.setItems(allChannels.map(c => ({
    value: c.slug, label: (c.name || c.slug) + (c.enabled ? " ●" : ""),
  })));
}

/* Offer only the languages that actually have transcripts, and say how many
   segments a review would cover — the operator is about to pay per segment,
   so that number belongs next to the button, not in a log. */
function renderLanguages(langs) {
  const sel = $("rev-language");
  const keep = sel.value;
  const usable = langs.filter(l => l.segments > 0);
  if (!usable.length) {
    sel.innerHTML = `<option value="">No transcripts yet</option>`;
    $("lang-note").textContent = "";
    $("rev-submit").disabled = true;
    return;
  }
  sel.innerHTML = usable.map(l =>
    `<option value="${esc(l.language)}">${esc(l.language)}</option>`).join("");
  // keep the operator's pick across the 5 s poll
  if (usable.some(l => l.language === keep)) sel.value = keep;
  const noteFor = v => {
    const l = usable.find(x => x.language === v);
    $("lang-note").textContent = l
      ? `— ${l.unreviewed.toLocaleString()} of ${l.segments.toLocaleString()} segments not yet reviewed`
      : "";
  };
  noteFor(sel.value);
  sel.onchange = () => noteFor(sel.value);
}

async function submitReview() {
  const btn = $("rev-submit");
  btn.disabled = true;
  try {
    const range = revRange.get();
    const job = await apiPost("/api/dash/reports/jobs", {
      channels: revChannels.getSelected(),
      from: range.from,
      to: range.to,
      language: $("rev-language").value,
    });
    toast(`Review started — ${job.segments_total} segment(s) queued`, "ok");
    loadJobs();
  } catch (e) {
    toast(e.message, "error");
  } finally {
    btn.disabled = false;
  }
}

/* ---------------- review jobs ---------------- */

async function loadJobs() {
  let d;
  try { d = await apiGet("/api/dash/reports/jobs"); }
  catch (e) { $("jobs-refreshed").textContent = e.message; return; }

  const llm = d.llm || {};
  $("llm-status").innerHTML = llm.ok
    ? `Model: <b>${esc(llm.provider)} / ${esc(llm.model)}</b> · ${llm.batch_segments} segments per call.
       Only segments that have never been reviewed are sent.`
    : `⛔ <b>No model configured</b> — ${esc(llm.reason)}.
       Set LLM_PROVIDER / LLM_MODEL / LLM_API_KEY in <span class="mono">.env</span> and restart the dashboard.`;
  $("rev-submit").disabled = !llm.ok;

  renderLanguages(d.languages || []);

  const rows = d.rows || [];
  $("jobs-body").innerHTML = rows.length ? rows.map(j => {
    const pct = j.segments_total
      ? Math.round(100 * j.segments_done / j.segments_total) : 0;
    const live = !["completed", "cancelled", "error"].includes(j.status);
    return `<tr>
      <td><div>${esc(j.label || j.job_id)}</div>
          <span class="faint mono" style="font-size:10.5px;">${esc(j.model || "")}</span></td>
      <td><span class="badge ${JOB_STATUS_CLASS[j.status] || ""}">${esc(j.status)}</span>
          ${j.error_msg ? `<div class="faint" style="font-size:10.5px;">${esc(j.error_msg)}</div>` : ""}</td>
      <td>${j.segments_done} / ${j.segments_total} <span class="faint">(${pct}%)</span></td>
      <td>${j.findings_count}</td>
      <td>${live
        ? `<button class="btn ghost job-cancel" data-id="${esc(j.job_id)}">Cancel</button>`
        : `<button class="btn ghost job-del" data-id="${esc(j.job_id)}"
                   data-label="${esc(j.label || j.job_id)}"
                   data-pending="${j.pending_findings || 0}"
                   data-applied="${j.applied_findings || 0}"
                   data-reviewed="${j.reviewed_segments || 0}">Delete</button>`}</td>
    </tr>`;
  }).join("") : `<tr><td colspan="5" class="tbl-empty">No reviews run yet.</td></tr>`;

  $("jobs-body").querySelectorAll(".job-cancel").forEach(b => b.onclick = async () => {
    try {
      await apiPost(`/api/dash/reports/jobs/${b.dataset.id}/cancel`);
      toast("Cancelling after the current batch…", "ok");
      loadJobs();
    } catch (e) { toast(e.message, "error"); }
  });
  // Deleting a review is not just tidying a list: it releases the segments
  // back to the model, so the confirmation spells out the bill before the
  // click, not after it.
  $("jobs-body").querySelectorAll(".job-del").forEach(b => b.onclick = async () => {
    const { label, pending, applied, reviewed } = b.dataset;
    if (!confirm(
      `Delete review "${label}"?\n\n` +
      `• ${pending} pending finding(s) will be discarded\n` +
      `• ${applied} already-applied finding(s) are kept as history\n` +
      `• ${reviewed} segment(s) become unreviewed — reviewing them again ` +
      `costs money again\n\nTranscripts are not changed.`)) return;
    b.disabled = true;
    try {
      const r = await apiDelete(`/api/dash/reports/jobs/${b.dataset.id}`);
      toast(`Deleted — ${r.findings_deleted} finding(s) dropped, ` +
            `${r.segments_reopened} segment(s) reviewable again.`, "ok");
      loadJobs(); loadFindings();
    } catch (e) { toast(e.message, "error"); b.disabled = false; }
  });
  $("jobs-refreshed").textContent = new Date().toLocaleTimeString();

  // Poll only while something is moving — an idle Reports page shouldn't
  // hit the API every five seconds forever.
  const active = rows.some(j => !["completed", "cancelled", "error"].includes(j.status));
  clearInterval(jobsTimer);
  jobsTimer = null;
  if (active) {
    jobsTimer = setInterval(() => { loadJobs(); loadFindings(); }, 5000);
  }
}

/* ---------------- findings ---------------- */

function findingRow(r) {
  const { time12, dateStr } = fmtAir(r.air_time);
  const acted = r.status !== "pending";
  return `<tr data-seg="${r.segment_id}">
    <td class="cell-time">${esc(time12)}<span class="sub">${esc(dateStr)}</span></td>
    <td><div class="cell-channel">${chanLogo(r.channel_slug, r.channel_name)}
        <div class="chan-name">${esc(r.channel_name || r.channel_slug)}
             <span class="sub">${esc(r.language)}</span></div></div></td>
    <td class="mono faint">${chunkCell(r.chunk)}</td>
    <td><div class="alert-text">${highlight(r.segment_text, [r.wrong_word, r.correct_word])}</div></td>
    <td class="mono">${esc(r.wrong_word)}${romanSlot(r.wrong_word, r.language)}</td>
    <td class="mono">${esc(r.correct_word)}${romanSlot(r.correct_word, r.language)}
        ${r.entity_type ? `<div class="faint">${esc(entityLabel(r.entity_type))}</div>` : ""}</td>
    <td>
      ${acted ? `<span class="badge ${r.status === "applied" ? "sev-low" : "st-viewed"}">${esc(r.status)}</span>`
              : `<button class="btn ghost f-ok" data-id="${r.id}" title="Replace in the transcript and remember the spelling">&#10003;</button>
                 <button class="btn ghost f-no" data-id="${r.id}" title="Reject">&times;</button>`}
      <button class="btn ghost f-play" data-seg="${r.segment_id}" title="Play">&#9658;</button>
    </td>
  </tr>`;
}

function groupHeader(r, n, pending) {
  return `<tr class="group-head">
    <td colspan="7" style="background:rgba(255,255,255,.03);">
      <b class="mono">${esc(r.wrong_word)}</b>
      <span class="roman-hint inline" data-roman="${esc(r.wrong_word)}"
            data-lang="${esc(r.language || "")}"></span> &rarr;
      <b class="mono">${esc(r.correct_word)}</b>
      <span class="roman-hint inline" data-roman="${esc(r.correct_word)}"
            data-lang="${esc(r.language || "")}"></span>
      <span class="faint">· ${n} occurrence${n === 1 ? "" : "s"} on this page</span>
      ${pending ? `<button class="btn ghost pair-ok" style="margin-left:10px;"
          data-wrong="${esc(r.wrong_word)}" data-correct="${esc(r.correct_word)}"
          data-lang="${esc(r.language)}">Approve all pending</button>` : ""}
    </td></tr>`;
}

async function loadFindings() {
  const body = $("findings-body");
  let d;
  try {
    d = await apiGet(`/api/dash/reports/findings?${params(
      { page: state.page, page_size: state.pageSize })}`);
  } catch (e) {
    body.innerHTML = `<tr><td colspan="7" class="tbl-empty">${esc(e.message)}</td></tr>`;
    return;
  }
  state.total = d.total;
  $("findings-count").textContent = `${d.total} finding${d.total === 1 ? "" : "s"}`;
  $("strip-count").textContent = `${d.total} findings`;

  if (!d.rows.length) {
    body.innerHTML = `<tr><td colspan="7" class="tbl-empty">
      Nothing here. Run a review above, or switch the status filter${
        state.types ? ` — “All types” also shows the ordinary-word findings
        older reviews proposed, which are hidden by default` : ""}.</td></tr>`;
  } else {
    // Rows arrive ordered by pair, so a header goes in wherever the pair
    // changes — no client-side regrouping needed.
    const out = [];
    let key = null, run = [];
    const flush = () => {
      if (!run.length) return;
      out.push(groupHeader(run[0], run.length,
                           run.some(r => r.status === "pending")));
      out.push(...run.map(findingRow));
      run = [];
    };
    for (const r of d.rows) {
      const k = `${r.wrong_word}\u0000${r.correct_word}`;
      if (k !== key) { flush(); key = k; }
      run.push(r);
    }
    flush();
    body.innerHTML = out.join("");
    wireFindingActions();
    fillRoman(d.rows, "#findings-body");
  }

  renderPager($("pager"), {
    page: state.page, total: d.total, pageSize: state.pageSize,
    onPage: p => { state.page = p; loadFindings(); },
  });
  const lo = d.total === 0 ? 0 : (state.page - 1) * state.pageSize + 1;
  $("range-label").textContent =
    `${lo} – ${Math.min(state.page * state.pageSize, d.total)} of ${d.total}`;
}

function wireFindingActions() {
  const body = $("findings-body");
  body.querySelectorAll(".f-ok").forEach(b => b.onclick = async e => {
    e.stopPropagation();
    b.disabled = true;
    try {
      const res = await apiPost(`/api/dash/reports/findings/${b.dataset.id}/approve`);
      toast(res.applied ? "Replaced in the transcript and added to the word bank."
                        : `Skipped: ${res.reason}`, res.applied ? "ok" : "");
      loadFindings();
    } catch (err) { toast(err.message, "error"); b.disabled = false; }
  });
  body.querySelectorAll(".f-no").forEach(b => b.onclick = async e => {
    e.stopPropagation();
    try {
      await apiPost(`/api/dash/reports/findings/${b.dataset.id}/reject`);
      loadFindings();
    } catch (err) { toast(err.message, "error"); }
  });
  body.querySelectorAll(".pair-ok").forEach(b => b.onclick = async () => {
    b.disabled = true;
    try {
      const res = await apiPost("/api/dash/reports/pairs/approve", {
        wrong_word: b.dataset.wrong, correct_word: b.dataset.correct,
        language: b.dataset.lang,
      });
      toast(`Applied to ${res.applied} of ${res.total} occurrence(s)` +
            (res.stale ? `, ${res.stale} already changed` : ""), "ok");
      loadFindings();
    } catch (err) { toast(err.message, "error"); b.disabled = false; }
  });
  body.querySelectorAll(".f-play").forEach(b => b.onclick = e => {
    e.stopPropagation();
    Player.open(b.dataset.seg, { title: "PREVIEW" });
  });
}

/* ---------------- wiring ---------------- */

document.addEventListener("DOMContentLoaded", () => {
  bar = makeFilterBar($("filterbar"), {
    dateRange: true, channels: true, searchBox: "Search findings…",
    onChange: () => { state.page = 1; loadFindings(); },
  });
  $("status-filter").addEventListener("change", e => {
    state.status = e.target.value; state.page = 1; loadFindings();
  });
  $("type-filter").addEventListener("change", e => {
    state.types = e.target.value; state.page = 1; loadFindings();
  });
  $("page-size").addEventListener("change", e => {
    state.pageSize = parseInt(e.target.value, 10); state.page = 1; loadFindings();
  });
  // Restored before the first loadFindings() below, so the controls and the
  // table agree on the first paint.
  rememberControl("status-filter", v => { state.status = v; });
  rememberControl("type-filter", v => { state.types = v; });
  rememberControl("page-size", v => { state.pageSize = parseInt(v, 10); });
  revChannels = makeDropdown($("rev-channels"),
    { allLabel: "All Channels", items: [], searchable: true });
  revRange = makeDateRange($("rev-range"), { allLabel: "All time" });
  $("rev-submit").addEventListener("click", submitReview);
  $("btn-export").addEventListener("click", () => {
    window.location = `/api/dash/reports/export.csv?${params()}`;
  });

  loadChannels();
  loadJobs();
  loadFindings();
});
