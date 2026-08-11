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

function visible() {
  const q = state.q.trim().toLowerCase();
  return state.rows.filter(r =>
    (state.enabled === "" || String(r.enabled ? 1 : 0) === state.enabled) &&
    (!q || `${r.wrong_word} ${r.correct_word} ${r.language}`.toLowerCase().includes(q)));
}

function bankRow(r) {
  return `
    <tr style="${r.enabled ? "" : "opacity:.45;"}">
      <td class="mono">${esc(r.wrong_word)}${romanSlot(r.wrong_word, r.language)}</td>
      <td class="mono">${esc(r.correct_word)}${romanSlot(r.correct_word, r.language)}</td>
      <td class="faint">${esc(r.language || "—")}</td>
      <td class="faint">${esc(entityLabel(r.entity_type))}</td>
      <td>${r.auto_applied_count}</td>
      <td>${r.retro_applied_count}${r.retro_running ? ` <span class="faint">running…</span>` : ""}</td>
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

function wire() {
  const body = $("bank-body");
  // "Apply to past" rewrites the whole archive for this pair, so it says so
  // plainly first — the button beside it only affects future transcripts.
  body.querySelectorAll(".bank-retro").forEach(b => b.onclick = async () => {
    b.disabled = true;
    try {
      await apiPost(`/api/dash/wordbank/${b.dataset.id}/retro`);
      toast("Rewriting past transcripts — the count updates as it goes.", "ok");
      setTimeout(load, 1500);
    } catch (e) { toast(e.message, "error"); b.disabled = false; }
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
