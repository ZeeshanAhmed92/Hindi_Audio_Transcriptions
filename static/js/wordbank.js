/* Word Bank: the approved wrong->right pairs that are replayed free on every
   new transcript. Its own page because it outlives the review that produced
   it — a review job is a batch of suggestions you work through once, the bank
   is standing configuration that keeps rewriting transcripts for months.

   Nothing here creates a pair. The only way in is approving a finding on the
   Reports page, by hand. */

const state = { rows: [], q: "", enabled: "" };
const $ = id => document.getElementById(id);

const ENTITY_LABELS = { proper_noun: "Name", english_word: "English word" };
const entityLabel = t => ENTITY_LABELS[t] || t || "—";

const sleep = ms => new Promise(r => setTimeout(r, ms));

/* A pair reads the way the corrected transcript reads it — the right spelling
   standing, the replaced one in brackets behind it (wordbank.MARKER_FMT). Two
   columns headed Wrong and Correct made the operator translate between two
   layouts for the same fact; this is the one layout that is also on the page
   they check the correction against. */
const pairText = r =>
  `${esc(r.correct_word)} <span class="faint">(${esc(r.wrong_word)})</span>`;

/* "2026-08-16 23:30:26" -> "4 min ago". The stamps are local wall-clock
   strings from db.now_iso(), so they are parsed as local time, not UTC. */
function ago(ts) {
  if (!ts) return "";
  const t = new Date(ts.replace(" ", "T")).getTime();
  if (!t) return ts;
  const s = Math.max(0, (Date.now() - t) / 1000);
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
  const d = fmtAir(ts);
  return d.dateStr;
}

/* Did "Apply to past" run, and what did it do?

   The stored retro_applied_count cannot answer that on its own: it is a
   running total, so 0 means either "never swept" or "swept and there was
   nothing left to change". Those look identical to an operator who just
   pressed the button, which is why the sweep now stamps its last run onto the
   pair and this cell reads the stamp first. */
function retroCell(r) {
  if (r.retro_running)
    return `<span class="pill st-new">Running…</span>`;
  if (r.retro_last_error)
    return `<span class="pill sev-high" title="${esc(r.retro_last_error)}">Failed</span>
            <span class="pill-sub">${esc(ago(r.retro_last_at))}</span>`;
  if (r.retro_last_at) {
    const segs = r.retro_last_segments || 0, n = r.retro_last_count || 0;
    return segs
      ? `<span class="pill sev-low" title="${esc(r.retro_last_at)} — ${n} replacement${n === 1 ? "" : "s"}">✓ ${segs} chunk${segs === 1 ? "" : "s"}</span>
         <span class="pill-sub">${esc(ago(r.retro_last_at))}</span>`
      : `<span class="pill st-off" title="${esc(r.retro_last_at)} — the sweep ran and found no occurrence left to replace">Nothing to change</span>
         <span class="pill-sub">${esc(ago(r.retro_last_at))}</span>`;
  }
  // Swept before the run stamp existed: the total is all that survives.
  if (r.retro_applied_count)
    return `<span class="pill sev-low" title="Swept before this page recorded run times">✓ ${r.retro_applied_count}</span>
            <span class="pill-sub">earlier run</span>`;
  return `<span class="pill st-off" title="This pair has never been swept through the archive">Not run</span>`;
}

function bankRow(r) {
  const fixed = r.segments_fixed || 0;
  return `
    <tr style="${r.enabled ? "" : "opacity:.45;"}">
      <td class="mono">${pairText(r)}${romanPairSlot(r.correct_word, r.wrong_word, r.language)}</td>
      <td class="faint">${esc(r.language || "—")}</td>
      <td class="faint">${esc(entityLabel(r.entity_type))}</td>
      <td title="${fixed ? `Last one ${esc(r.last_fix_at || "")}`
                         : "Nothing in the archive carries this correction yet"}"
          >${fixed || `<span class="faint">0</span>`}</td>
      <td title="${r.auto_applied_count ? "" : "No newly recorded transcript has contained this word since the pair was added"}"
          >${r.auto_applied_count || `<span class="faint">0</span>`}</td>
      <td id="retro-${r.id}">${retroCell(r)}</td>
      <td>
        <button class="btn ghost bank-retro" data-id="${r.id}"
                ${r.retro_running ? "disabled" : ""}
                title="Replace this word everywhere it appears in past transcripts">
          Apply to past</button>
        <button class="btn ghost bank-toggle" data-id="${r.id}" data-enabled="${r.enabled}"
                title="${r.enabled ? "Stop applying to new transcripts" : "Resume applying"}">
          ${r.enabled ? "Disable" : "Enable"}</button>
        <!-- Worth saying on the control itself: neither Remove nor Disable puts
             back a transcript this pair has already corrected. -->
        <button class="btn ghost bank-del" data-id="${r.id}"
                title="Delete this pair. Transcripts it already corrected stay corrected.">
          Remove</button>
      </td>
    </tr>`;
}

function visible() {
  const q = state.q.trim().toLowerCase();
  return state.rows.filter(r =>
    (state.enabled === "" || String(r.enabled ? 1 : 0) === state.enabled) &&
    (!q || `${r.wrong_word} ${r.correct_word} ${r.language}`.toLowerCase().includes(q)));
}

function render() {
  const rows = visible();
  const total = state.rows.length;
  $("bank-count").textContent = total
    ? `${rows.length === total ? total : `${rows.length} of ${total}`} pair${total === 1 ? "" : "s"}`
    : "";
  $("bank-body").innerHTML = rows.length ? rows.map(bankRow).join("")
    : total
      ? `<tr><td colspan="7" class="tbl-empty">No pair matches this filter.</td></tr>`
      : `<tr><td colspan="7" class="tbl-empty">Empty — approving a finding on the
           <a href="/reports">Reports</a> page adds its spelling here, and every
           future transcript is corrected with it for free.</td></tr>`;
  wire();
  fillRomanSlots(rows, "#bank-body");
}

async function load() {
  try {
    const d = await apiGet("/api/dash/wordbank");
    state.rows = d.rows || [];
  } catch (e) {
    $("bank-body").innerHTML =
      `<tr><td colspan="7" class="tbl-empty">${esc(e.message)}</td></tr>`;
    return;
  }
  render();
}

/* Follow one sweep to its end and say what it did.

   A sweep is a background thread over the whole archive: it can finish before
   the POST response lands or minutes later, so the page polls the one pair
   (cheap — an index read, not the whole table) instead of guessing at a
   delay. Completion is "not running AND the run stamp changed", not just "not
   running": the thread may not have started when the first poll arrives, and
   the previous run's stamp must not be read as this one's result. */
async function watchRetro(id, baseline) {
  const deadline = Date.now() + 20 * 60 * 1000;
  while (Date.now() < deadline) {
    await sleep(1200);
    let r;
    try { r = await apiGet(`/api/dash/wordbank/${id}/status`); }
    catch (e) { continue; }          // a blip must not abandon a live sweep
    const i = state.rows.findIndex(x => x.id === r.id);
    if (i >= 0) state.rows[i] = r;
    const cell = $(`retro-${id}`);
    if (cell) cell.innerHTML = retroCell(r);
    if (!r.retro_running && r.retro_last_at && r.retro_last_at !== baseline)
      return r;
  }
  return null;
}

function wire() {
  const body = $("bank-body");
  // "Apply to past" rewrites the whole archive for this pair, so it says so
  // plainly first — the button beside it only affects future transcripts.
  body.querySelectorAll(".bank-retro").forEach(b => b.onclick = async () => {
    const id = Number(b.dataset.id);
    const row = state.rows.find(x => x.id === id) || {};
    const baseline = row.retro_last_at || null;
    b.disabled = true;
    const cell = $(`retro-${id}`);
    if (cell) cell.innerHTML = retroCell({ ...row, retro_running: true });
    try {
      await apiPost(`/api/dash/wordbank/${id}/retro`);
    } catch (e) { toast(e.message, "error"); b.disabled = false; return; }
    toast("Sweeping past transcripts…", "ok");
    const done = await watchRetro(id, baseline);
    if (!done) { toast("Still running — reload to check on it.", ""); load(); return; }
    if (done.retro_last_error) {
      toast(`Apply to past failed: ${done.retro_last_error}`, "error");
    } else if (done.retro_last_segments) {
      const segs = done.retro_last_segments, n = done.retro_last_count;
      toast(`Applied to ${segs} transcript chunk${segs === 1 ? "" : "s"}`
            + (n !== segs ? ` (${n} replacements).` : "."), "ok");
    } else {
      toast("Nothing to change — that spelling is not in past transcripts.", "");
    }
    load();   // the totals and the ordering both moved
  });
  body.querySelectorAll(".bank-toggle").forEach(b => b.onclick = async () => {
    try {
      await apiPatch(`/api/dash/wordbank/${b.dataset.id}`,
                     { enabled: b.dataset.enabled !== "1" });
      load();
    } catch (e) { toast(e.message, "error"); }
  });
  body.querySelectorAll(".bank-del").forEach(b => b.onclick = async () => {
    if (!confirm("Remove this pair? Transcripts already corrected stay corrected.")) return;
    try { await apiDelete(`/api/dash/wordbank/${b.dataset.id}`); load(); }
    catch (e) { toast(e.message, "error"); }
  });
}

document.addEventListener("DOMContentLoaded", () => {
  $("bank-search").addEventListener("input", e => {
    state.q = e.target.value; render();
  });
  $("state-filter").addEventListener("change", e => {
    state.enabled = e.target.value; render();
  });
  rememberControl("bank-search", v => { state.q = v; });
  rememberControl("state-filter", v => { state.enabled = v; });
  load();
});
