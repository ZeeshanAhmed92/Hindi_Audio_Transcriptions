/* Word Bank: the approved wrong->right pairs that are replayed free on every
   new transcript. Its own page because it outlives the review that produced
   it — a review job is a batch of suggestions you work through once, the bank
   is standing configuration that keeps rewriting transcripts for months.

   Two ways in: approving a finding on the Reports page one at a time, or the
   Excel upload at the top of this page for a list prepared elsewhere. */

const state = { rows: [], q: "", enabled: "" };
const $ = id => document.getElementById(id);

const ENTITY_LABELS = { proper_noun: "Name", english_word: "English word" };
const entityLabel = t => ENTITY_LABELS[t] || t || "—";

const sleep = ms => new Promise(r => setTimeout(r, ms));

/* One column per spelling, in the order the upload template asks for them:
   wrong, correct, English. The pair used to be printed as one cell reading
   "महिंद्रा (महेंद्र)" — the shape the corrected transcript itself carries —
   which is compact but asks the reader to work out which of the two is which
   from the brackets alone. Three headed columns say it outright, and they are
   the same three headings the spreadsheet has, so a sheet and this table can
   be read against each other line for line.

   Under each spelling, its reading in Latin letters, filled in by the
   transliteration service: the operators watching this page do not all read
   Devanagari, and a pair of Hindi words is otherwise two shapes to compare by
   eye. */
const spellCell = (word, r) =>
  `<td class="mono wb-spell">${esc(word)}${romanPairSlot(word, "", r.language)}</td>`;

/* The English column carries what a person typed in the sheet, and nothing
   else. Blank rather than machine-filled: the reading under the Devanagari is
   already the service's guess, and repeating it here dressed as the English
   spelling would make a guess look like a fact. */
const englishCell = r => r.english_spelling
  ? `<td class="wb-eng">${esc(r.english_spelling)}</td>`
  : `<td class="faint" title="No English spelling was supplied for this pair">—</td>`;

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
  // An undo that happened AFTER the last sweep is the state of the pair now.
  // Checked before the sweep stamps, or a reverted pair would go on claiming
  // the chunks it had already put back.
  if (r.retro_undone_at && r.retro_undone_at >= (r.retro_last_at || ""))
    return `<span class="pill st-off" title="${esc(r.retro_undone_at)} — ${r.retro_undone_count || 0} chunk(s) put back the way they were">↩ Undone</span>
            <span class="pill-sub">${esc(ago(r.retro_undone_at))}</span>`;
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
    <tr class="${r.enabled ? "" : "is-off"}">
      ${spellCell(r.wrong_word, r)}
      ${spellCell(r.correct_word, r)}
      ${englishCell(r)}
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
        <!-- Undo is the only control here that reaches back into transcripts
             that have already been written; it is offered only when there is
             something to put back. Remove and Disable both stop the pair
             going forward and leave what it has already done. -->
        ${fixed ? `<button class="btn ghost bank-undo" data-id="${r.id}"
                title="Put back all ${fixed} transcript chunk${fixed === 1 ? "" : "s"} this pair rewrote, and switch it off">
          Undo</button>` : ""}
        <button class="btn ghost bank-del" data-id="${r.id}"
                title="Delete this pair. Transcripts it already corrected stay corrected.">
          Remove</button>
        <!-- Why an uploaded pair is off: the reason is what to read before
             pressing Enable, so it sits beside the button. -->
        ${!r.enabled && r.review_note
           ? `<div class="wb-hold">Held for review — ${esc(r.review_note)}</div>` : ""}
      </td>
    </tr>`;
}

function visible() {
  const q = state.q.trim().toLowerCase();
  return state.rows.filter(r =>
    (state.enabled === "" ||
     (state.enabled === "held" ? (!r.enabled && !!r.review_note)
                               : String(r.enabled ? 1 : 0) === state.enabled)) &&
    (!q || `${r.wrong_word} ${r.correct_word} ${r.english_spelling || ""} ${r.language}`
             .toLowerCase().includes(q)));
}

function render() {
  const rows = visible();
  const total = state.rows.length;
  $("bank-count").textContent = total
    ? `${rows.length === total ? total : `${rows.length} of ${total}`} pair${total === 1 ? "" : "s"}`
    : "";
  $("bank-body").innerHTML = rows.length ? rows.map(bankRow).join("")
    : total
      ? `<tr><td colspan="9" class="tbl-empty">No pair matches this filter.</td></tr>`
      : `<tr><td colspan="9" class="tbl-empty">Empty — approve a finding on the
           <a href="/reports">Reports</a> page, or upload a list with
           <b>Upload Excel</b> above. Every future transcript is then corrected
           with it for free.</td></tr>`;
  wire();
  // Every row now, not just the ones without an English spelling: the reading
  // sits under the Devanagari in its own column and is no longer the fallback
  // for a missing English one.
  fillRomanSlots(rows, "#bank-body");
}

async function load() {
  try {
    const d = await apiGet("/api/dash/wordbank");
    state.rows = d.rows || [];
  } catch (e) {
    $("bank-body").innerHTML =
      `<tr><td colspan="9" class="tbl-empty">${esc(e.message)}</td></tr>`;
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

/* Follow one pair's undo to its end, counting up on the button itself. Same
   shape as watchRetro: poll the single pair, finish on "not running any more
   AND the undo stamp moved". */
async function watchUndo(id, btn, baseline) {
  const deadline = Date.now() + 30 * 60 * 1000;
  while (Date.now() < deadline) {
    await sleep(900);
    let r;
    try { r = await apiGet(`/api/dash/wordbank/${id}/status`); }
    catch (e) { continue; }
    const u = r.undo_running;
    if (u && btn && u.total)
      btn.textContent = `${Math.round((u.done / u.total) * 100)}%`;
    // The stamp must have MOVED. A pair undone once already carries one, and
    // reading the old stamp would end the watch before this undo had begun.
    if (!u && r.retro_undone_at && r.retro_undone_at !== baseline) return r;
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
    const on = b.dataset.enabled !== "1";
    const row = state.rows.find(x => x.id === Number(b.dataset.id)) || {};
    // Switching on a pair the upload checks held back IS the review, so the
    // reason is put in front of the person once more before it counts.
    if (on && row.review_note && !confirm(
      `This pair was held for review:\n\n${row.review_note}\n\n`
      + `Switch “${row.wrong_word}” → “${row.correct_word}” on? Every new `
      + `transcript is corrected with it from now on.`)) return;
    try {
      await apiPatch(`/api/dash/wordbank/${b.dataset.id}`, { enabled: on });
      load();
    } catch (e) { toast(e.message, "error"); }
  });
  body.querySelectorAll(".bank-undo").forEach(b => b.onclick = async () => {
    const id = Number(b.dataset.id);
    const row = state.rows.find(x => x.id === id) || {};
    const n = row.segments_fixed || 0;
    // Spelled out rather than "are you sure": the operator is about to rewrite
    // transcripts, and which way it goes is the whole question.
    if (!confirm(
      `Put back ${n} transcript chunk${n === 1 ? "" : "s"}?\n\n`
      + `“${row.correct_word}” goes back to “${row.wrong_word}” everywhere this `
      + `pair changed it, and the pair is switched off so it stops correcting `
      + `new transcripts.\n\nChanges other pairs made are left alone.`)) return;
    b.disabled = true;
    b.textContent = "Undoing…";
    try {
      await apiPost(`/api/dash/wordbank/${id}/undo`);
    } catch (e) { toast(e.message, "error"); b.disabled = false; return; }
    // Backgrounded, like a sweep: की → पी carries 395,860 findings and the
    // request must not sit on them.
    const done = await watchUndo(id, b, row.retro_undone_at || null);
    toast(done && done.retro_undone_count
      ? `${nfmt(done.retro_undone_count)} chunk${done.retro_undone_count === 1 ? "" : "s"} put back; pair switched off.`
      : "Nothing left to put back — the pair is switched off.", "ok");
    load();
  });
  body.querySelectorAll(".bank-del").forEach(b => b.onclick = async () => {
    if (!confirm("Remove this pair? Transcripts already corrected stay corrected.")) return;
    try { await apiDelete(`/api/dash/wordbank/${b.dataset.id}`); load(); }
    catch (e) { toast(e.message, "error"); }
  });
}

/* ---- sweep every pair through the archive -----------------------------

   Apply to past, but for the whole bank. It is a long job — each pair is its
   own scan of the archive — so the page follows it rather than waiting on it,
   and picks it back up on reload: the run lives on the server, and this only
   ever reads its state. */

const sweep = { timer: null, dismissed: false };

const nfmt = n => (n || 0).toLocaleString();

function sweepBar(s) {
  const bar = $("sweep-bar");
  if (!s || (!s.running && !s.started_at) || (!s.running && sweep.dismissed)) {
    bar.classList.add("hidden");
    return;
  }
  bar.classList.remove("hidden");
  if (s.running) {
    const pct = s.total ? Math.round((s.done / s.total) * 100) : 0;
    const now = s.current
      ? `<span class="mono">${esc(s.current.wrong)} → ${esc(s.current.correct)}</span>`
      : "starting…";
    const n = s.undoing ? s.undone_segments : s.segments;
    bar.innerHTML = `
      <div class="sweep-track"><div class="sweep-fill" style="width:${pct}%"></div></div>
      <div class="sweep-say">
        <b>${s.undoing ? "Putting back" : "Sweeping"} ${s.done} of ${s.total}</b> — ${now}
        · ${nfmt(n)} chunk${n === 1 ? "" : "s"} ${s.undoing ? "put back" : "changed"} so far
      </div>
      ${s.undoing ? "" : `<button class="btn ghost" id="sweep-cancel"
              title="Stop after the pair running now. What has already been swept stays swept — use Undo for that.">
        Stop</button>`}`;
    // No Stop on an undo: a half-finished restore is a worse place to be
    // standing than a finished one, and it is the cheaper direction anyway.
    const c = $("sweep-cancel");
    if (c) c.onclick = async () => {
      c.disabled = true;
      try { await apiPost("/api/dash/wordbank/retro_all/cancel"); }
      catch (e) { toast(e.message, "error"); }
    };
    return;
  }
  const pairs = (s.swept || []).length;
  const done = `Swept ${s.done} pair${s.done === 1 ? "" : "s"} — `
    + (s.segments
        ? `${nfmt(s.segments)} chunk${s.segments === 1 ? "" : "s"} changed across ${pairs} pair${pairs === 1 ? "" : "s"}.`
        : "nothing in the archive needed changing.");
  const errs = (s.errors || []).length;
  bar.innerHTML = `
    <div class="sweep-say">
      ${s.undone_at ? "↩ " : ""}<b>${esc(done)}</b>
      ${errs ? `<span class="imp-note bad" style="display:inline">${errs} pair${errs === 1 ? "" : "s"} failed.</span>` : ""}
      ${s.undone_at ? `<span class="faint">Put back ${nfmt(s.undone_segments)} of them ${esc(ago(s.undone_at))}.</span>` : ""}
    </div>
    ${s.segments && !s.undone_at
       ? `<button class="btn ghost" id="sweep-undo"
                  title="Put the archive back exactly as this sweep found it. The pairs stay on for new transcripts.">
            Undo this sweep</button>` : ""}
    <button class="btn ghost" id="sweep-dismiss">Dismiss</button>`;
  $("sweep-dismiss").onclick = () => { sweep.dismissed = true; sweepBar(s); };
  const u = $("sweep-undo");
  if (u) u.onclick = async () => {
    if (!confirm(
      `Put back ${nfmt(s.segments)} transcript chunk${s.segments === 1 ? "" : "s"}?\n\n`
      + `Only what THIS sweep changed is reversed. The pairs stay switched on, `
      + `so new transcripts are still corrected with them.`)) return;
    u.disabled = true;
    try {
      await apiPost("/api/dash/wordbank/retro_all/undo");
      sweep.watching = true;
      pollSweep();
    } catch (e) { toast(e.message, "error"); u.disabled = false; }
  };
}

async function pollSweep() {
  let s;
  try { s = await apiGet("/api/dash/wordbank/retro_all/status"); }
  catch (e) { return; }
  sweepBar(s);
  clearTimeout(sweep.timer);
  if (s.running) {
    sweep.timer = setTimeout(pollSweep, 1500);
  } else if (sweep.watching) {
    // The run this page started has just ended: refresh the table once, so
    // every row's "Applied to past" cell agrees with the summary above it.
    sweep.watching = false;
    load();
  }
}

function wireSweep() {
  $("sweep-all").onclick = async () => {
    const on = state.rows.filter(r => r.enabled).length;
    if (!confirm(
      `Apply ${on} enabled pair${on === 1 ? "" : "s"} to transcripts already recorded?\n\n`
      + `Each pair is scanned across the whole archive, so this takes a few `
      + `minutes. You can stop it part-way, and undo it afterwards.`)) return;
    try {
      await apiPost("/api/dash/wordbank/retro_all");
      sweep.dismissed = false;
      sweep.watching = true;
      pollSweep();
    } catch (e) { toast(e.message, "error"); }
  };
  pollSweep();     // a sweep another tab started is still this page's business
}

/* ---- bulk import ------------------------------------------------------
   The same file is posted twice: once to be read (dry_run), once to be
   written. Nothing about the first call touches the database, so the operator
   can read the preview and walk away, and the bank is exactly as they found
   it. Each row carries its own language; the form has none to send. */

const imp = { file: null, report: null, busy: false };

const ACTION_PILL = {
  new:       ["st-new",   "New"],
  update:    ["sev-low",  "Update"],
  unchanged: ["st-off",   "Already there"],
  skipped:   ["sev-high", "Skipped"],
};

function impTally(c) {
  // Zeroes are dropped except for the two that matter when they ARE zero:
  // "nothing new" and "nothing skipped" are both answers.
  const order = ["new", "update", "unchanged", "skipped"];
  return order.map(a => {
    const n = c[a] || 0;
    if (!n && a !== "new" && a !== "skipped") return "";
    const [cls, label] = ACTION_PILL[a];
    return `<span class="pill ${n ? cls : "st-off"}">${n} ${esc(label)}</span>`;
  }).join("")
  + (c.warnings ? `<span class="pill sev-med" title="Rows worth a second look before they are applied to past transcripts">${c.warnings} to check</span>` : "")
  + (c.held ? `<span class="pill sev-med" title="Failed a check against the transcripts: saved switched OFF until someone reads the examples and switches them on">${nfmt(c.held)} held for review</span>` : "");
}

/* The checks each row was tried against (wordbank._check_one). The codes only
   exist to total them in the line above the table; every row carries its own
   reason in words. */
const CHECK_LABELS = {
  common: "everyday word",
  target: "correct spelling not in transcripts",
  more_common: "wrong spelling more common than the correct one",
  big: "would change 20+ chunks",
  caps: "only the capitals differ",
};

// Counting stops at the server's cap, so anything past it reads "5,000+".
function impCount(n, cap) {
  if (n === undefined || n === null) return `<span class="faint">—</span>`;
  return cap && n > cap ? `${nfmt(cap)}+` : nfmt(n);
}

// " — 1,433 Hindi · 1,214 English": each row is filed under its own Language.
function impLangSplit(by) {
  const parts = Object.entries(by || {}).sort((a, b) => b[1] - a[1])
    .map(([l, n]) => `<b>${nfmt(n)}</b> ${esc(l.charAt(0).toUpperCase() + l.slice(1))}`);
  return parts.length ? ` — ${parts.join(" · ")}` : "";
}

function impRowsTable(rows, cap) {
  // Problems first, then the sheet's own order. A 400-row upload is truncated
  // for the DOM's sake, and truncating it in sheet order would hide the one
  // bad line on row 380 — which is the only line worth showing. Held rows
  // follow the skipped ones: they are what somebody now has to read.
  const rank = r => (r.action === "skipped" ? 0 : r.hold ? 1 : r.warn ? 2 : 3);
  const sorted = [...rows].sort((a, b) => rank(a) - rank(b) || a.row - b.row);
  const LIMIT = 300;
  const shown = sorted.slice(0, LIMIT);
  const body = shown.map(r => {
    const [cls, label] = ACTION_PILL[r.action] || ["st-off", r.action];
    const note = [r.reason, r.warn, ...(r.checks || [])].filter(Boolean).join(" · ");
    const ex = (r.hold ? r.examples || [] : [])
      .map(t => `<div class="r-ex">…${esc(t)}…</div>`).join("");
    const inTitle = r.correct_in_transcripts === undefined ? ""
      : `The correct spelling is in ${impCount(r.correct_in_transcripts, cap)} chunk(s)`;
    return `
      <tr class="${r.action === "skipped" ? "is-skipped" : (r.hold || r.warn) ? "is-warn" : ""}">
        <td class="r-no">${r.row}</td>
        <td class="mono">${esc(r.wrong)}</td>
        <td class="mono">${esc(r.correct)}</td>
        <td>${esc(r.english || "")}</td>
        <td>${esc(r.language || "—")}</td>
        <td class="r-num" title="${inTitle}">${impCount(r.in_transcripts, cap)}</td>
        <td class="r-num">${impCount(r.would_change, cap)}</td>
        <td><span class="pill ${cls}">${esc(label)}</span>
            ${r.hold ? `<span class="pill-sub">saved switched off</span>` : ""}</td>
        <td class="r-why">${esc(note)}${ex}</td>
      </tr>`;
  }).join("");
  return `
    <div class="imp-rows">
      <table>
        <thead><tr><th>Row</th><th>Wrong</th><th>Correct</th><th>English</th><th>Language</th>
                   <th title="Transcript chunks in this language that contain the wrong spelling, capitals ignored">In transcripts</th>
                   <th title="Chunks the correction would actually change if it were applied to past transcripts">Would change</th>
                   <th>Action</th><th>Note</th></tr></thead>
        <tbody>${body}</tbody>
      </table>
    </div>
    ${sorted.length > LIMIT
       ? `<p class="imp-more">Showing ${LIMIT} of ${nfmt(sorted.length)} rows —
          skipped rows first, then the ones held for review.</p>` : ""}`;
}

function renderReport(rep) {
  const box = $("imp-report");
  box.classList.remove("hidden");
  if (!rep) {
    box.innerHTML = `<p class="imp-note">Reading the file and trying every row
      against the transcripts — a few hundred rows take seconds, a sheet of
      30,000 about a minute and a half…</p>`;
    return;
  }
  const c = rep.counts, willWrite = (c.new || 0) + (c.update || 0);
  const held = c.held || 0;
  const why = Object.entries(rep.checks || {})
    .sort((a, b) => b[1] - a[1])
    .map(([k, n]) => `${esc(CHECK_LABELS[k] || k)} <b>${nfmt(n)}</b>`).join(" · ");
  box.innerHTML = `
    <div class="imp-tally">${impTally(c)}</div>
    <p class="imp-note">
      ${nfmt(c.rows)} row${c.rows === 1 ? "" : "s"} read from
      <b>${esc(rep.filename || "the file")}</b>${impLangSplit(rep.languages)}.
      Nothing has been saved yet.
    </p>
    ${rep.truncated_at ? `<p class="imp-note bad">The sheet has more than
        ${nfmt(rep.truncated_at)} rows — only the first ${nfmt(rep.truncated_at)}
        were read. Split it into smaller files.</p>` : ""}
    ${held ? `<p class="imp-note warn">${nfmt(held)} row${held === 1 ? "" : "s"}
        failed a check against the transcripts and will be saved <b>switched
        off</b>. They change nothing until someone reads the examples and
        switches them on — after saving, pick <b>Held for review</b> in the
        filter above the pairs.${why ? `<br>${why}` : ""}</p>` : ""}
    ${willWrite > held ? `<p class="imp-note">The rest correct every transcript
        recorded from now on. Transcripts already in the archive are untouched
        until you press <b>Apply to past</b>.</p>` : ""}
    ${c.warnings ? `<p class="imp-note warn">${c.warnings} row${c.warnings === 1 ? " is" : "s are"}
        worth a second look — see the Note column.</p>` : ""}
    ${!willWrite ? `<p class="imp-note bad">Nothing in this file would be added
        or changed.</p>` : ""}
    ${impRowsTable(rep.rows || [], rep.scan_cap)}
    <div class="imp-act">
      <button class="btn primary" id="imp-go" ${willWrite ? "" : "disabled"}>
        ${willWrite ? `Add ${nfmt(willWrite)} pair${willWrite === 1 ? "" : "s"} to the Word Bank`
                      + (held ? ` (${nfmt(held)} switched off)` : "")
                    : "Nothing to add"}</button>
      <button class="btn ghost" id="imp-discard">Discard</button>
    </div>`;
  const go = $("imp-go");
  if (go) go.onclick = commitImport;
  $("imp-discard").onclick = resetImport;
}

function resetImport() {
  imp.file = null; imp.report = null;
  $("imp-file").value = "";
  $("imp-name").textContent = "No file chosen";
  $("imp-report").classList.add("hidden");
  $("imp-report").innerHTML = "";
}

async function postImport(dry) {
  const fd = new FormData();
  fd.append("file", imp.file);
  fd.append("dry_run", dry ? "1" : "0");
  const r = await fetch("/api/dash/wordbank/import", { method: "POST", body: fd });
  const d = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(d.error || `HTTP ${r.status}`);
  return d;
}

async function previewImport() {
  if (!imp.file || imp.busy) return;
  imp.busy = true;
  renderReport(null);
  try {
    imp.report = await postImport(true);
    renderReport(imp.report);
  } catch (e) {
    imp.report = null;
    $("imp-report").innerHTML = `<p class="imp-note bad">${esc(e.message)}</p>`;
  } finally { imp.busy = false; }
}

async function commitImport() {
  if (!imp.file || imp.busy) return;
  const go = $("imp-go");
  imp.busy = true;
  if (go) { go.disabled = true; go.textContent = "Adding…"; }
  try {
    const done = await postImport(false);
    const c = done.counts;
    toast(`${nfmt(done.written)} pair${done.written === 1 ? "" : "s"} added`
          + (c.update ? ` (${nfmt(c.update)} updated)` : "")
          + (c.held ? `; ${nfmt(c.held)} held for review, switched off` : "") + ".", "ok");
    resetImport();
    $("imp-panel").classList.add("hidden");
    // Straight to the rows that now need a person, when there are any.
    if (c.held) { state.enabled = "held"; $("state-filter").value = "held"; }
    load();
  } catch (e) {
    toast(e.message, "error");
    if (go) { go.disabled = false; go.textContent = "Try again"; }
  } finally { imp.busy = false; }
}

function wireImport() {
  const panel = $("imp-panel");
  $("imp-open").onclick = () => {
    panel.classList.toggle("hidden");
    if (!panel.classList.contains("hidden"))
      panel.scrollIntoView({ behavior: "smooth", block: "nearest" });
  };
  $("imp-close").onclick = () => { panel.classList.add("hidden"); resetImport(); };
  $("imp-choose").onclick = () => $("imp-file").click();
  $("imp-file").addEventListener("change", e => {
    const f = e.target.files && e.target.files[0];
    if (!f) return;
    imp.file = f;
    $("imp-name").textContent = f.name;
    previewImport();
  });
}

document.addEventListener("DOMContentLoaded", () => {
  wireImport();
  wireSweep();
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
