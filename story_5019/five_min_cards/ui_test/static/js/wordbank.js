/* Word Bank: the approved wrong->right pairs, ready to be replayed over the
   transcripts — standing configuration, added by hand or from an Excel upload.

   Nothing here rewrites a transcript by itself. A pair is written, checked and
   counted; it changes text when somebody presses "Apply to past" on its row or
   "Apply all to past" over the bank. `state.auto` carries the server switches
   that can put the old unattended behaviour back (wordbank.auto_flags), and
   every line of copy below that promises a rewrite reads them first.

   Pairs come in through the Excel upload at the top of this page. */

/* One page of the bank at a time — the server filters, searches and pages
   (a sheet at the Excel limit makes the bank a million rows, far past what a
   tab can hold). `rows` is only the page on screen. */
const state = { rows: [], q: "", enabled: "", page: 1, per: 100, total: 0, counts: {},
                auto: { ingest: false, upload_sweep: false, enable_sweep: false } };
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
                title="${r.enabled
                  ? (state.auto.ingest ? "Stop applying to new transcripts"
                     : "Take this pair out of Apply all to past")
                  : (state.auto.ingest ? "Resume applying"
                     : "Put this pair back into Apply all to past")}">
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

function render() {
  const rows = state.rows;
  const all = state.counts.total || 0;
  const filtered = state.q.trim() || state.enabled;
  $("bank-count").textContent = all
    ? `${filtered ? `${nfmt(state.total)} of ${nfmt(all)}` : nfmt(all)} pair${all === 1 ? "" : "s"}`
    : "";
  $("bank-body").innerHTML = rows.length ? rows.map(bankRow).join("")
    : all
      ? `<tr><td colspan="9" class="tbl-empty">No pair matches this filter.</td></tr>`
      : `<tr><td colspan="9" class="tbl-empty">Empty — upload a list with
           <b>Upload Excel</b> above. ${state.auto.ingest
             ? `Every future transcript is then corrected with it for free.`
             : `Pairs collect here and change nothing until you apply them.`}</td></tr>`;
  wire();
  // Every row now, not just the ones without an English spelling: the reading
  // sits under the Devanagari in its own column and is no longer the fallback
  // for a missing English one.
  fillRomanSlots(rows, "#bank-body");
  renderPager($("bank-pager"), {
    page: state.page, total: state.total, pageSize: state.per,
    onPage: p => { state.page = p; load(); },
  });
  const lo = state.total ? (state.page - 1) * state.per + 1 : 0;
  $("bank-range").textContent =
    `${nfmt(lo)} – ${nfmt(Math.min(state.page * state.per, state.total))} of ${nfmt(state.total)}`;
}

let loadSeq = 0;
async function load() {
  // Answers can arrive out of order while someone types; only the newest is drawn.
  const seq = ++loadSeq;
  const qs = new URLSearchParams({ page: state.page, per: state.per });
  if (state.q.trim()) qs.set("q", state.q.trim());
  if (state.enabled) qs.set("state", state.enabled);
  try {
    const d = await apiGet(`/api/dash/wordbank?${qs}`);
    if (seq !== loadSeq) return;
    state.rows = d.rows || [];
    state.total = d.total || 0;
    state.counts = d.counts || {};
    state.auto = d.auto || state.auto;
    // The last page can empty under a filter change or a removal: step back.
    const pages = Math.max(1, Math.ceil(state.total / state.per));
    if (state.page > pages) { state.page = pages; return load(); }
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
  // plainly first. It is also the only button here that rewrites anything:
  // the one beside it just switches the pair on and off.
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
    const id = Number(b.dataset.id);
    const row = state.rows.find(x => x.id === id) || {};
    // For a pair the upload checks held back, switching it on IS the review,
    // so the reason is put in front of the person again. What follows depends
    // on the server switches: on by default the toggle only arms the pair.
    if (on && !confirm(
      (row.review_note ? `This pair was held for review:\n\n${row.review_note}\n\n` : "")
      + `Switch “${row.wrong_word}” → “${row.correct_word}” on?\n\n`
      + (state.auto.enable_sweep
         ? `It is applied to past transcripts now, and ` +
           (state.auto.ingest ? `to every new transcript from here on. ` : `stays ready for new ones. `) +
           `Undo on its row puts the past back.`
         : `No transcript changes yet` +
           (state.auto.ingest ? `, past; new transcripts are corrected with it from here on. `
                              : ` — past or new. `) +
           `Press “Apply to past” on its row when you want the archive swept.`))) return;
    let saved;
    try {
      saved = await apiPatch(`/api/dash/wordbank/${id}`, { enabled: on });
    } catch (e) { toast(e.message, "error"); return; }
    if (!saved.sweeping) {
      // Armed, not applied — say so, or the row just quietly flips and the
      // operator is left thinking the archive has been rewritten.
      if (on) toast(`“${row.wrong_word}” is on. Press “Apply to past” on its `
                    + `row to sweep transcripts already recorded.`, "ok");
      load();
      return;
    }
    const i = state.rows.findIndex(x => x.id === id);
    if (i >= 0) state.rows[i] = { ...state.rows[i], ...saved, retro_running: true };
    render();
    toast("Switched on — applying to past transcripts…", "ok");
    const done = await watchRetro(id, row.retro_last_at || null);
    if (done && !done.retro_last_error)
      toast(done.retro_last_segments
        ? `“${done.wrong_word}” applied to ${nfmt(done.retro_last_segments)} past chunk${done.retro_last_segments === 1 ? "" : "s"}.`
        : `“${done.wrong_word}” is on — nothing in past transcripts needed changing.`, "ok");
    else if (done) toast(`Applying to past failed: ${done.retro_last_error}`, "error");
    load();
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
      + `pair changed it, and the pair is switched off`
      + (state.auto.ingest ? ` so it stops correcting new transcripts` : ``)
      + `.\n\nChanges other pairs made are left alone.`)) return;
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

   Apply to past, but for the whole bank — and the run an upload starts by
   itself when it is saved, which is why the bar names the file. It is a long job — each pair is its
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
    const now = !s.current ? "starting…"
      : s.current.checking
        ? `looking for ${nfmt(s.current.checking)} spellings in the archive…`
        : `<span class="mono">${esc(s.current.wrong)} → ${esc(s.current.correct)}</span>`;
    const n = s.undoing ? s.undone_segments : s.segments;
    const doing = s.undoing ? "Putting back"
      : s.origin === "upload" ? `Applying ${s.label ? `“${esc(s.label)}”` : "the upload"} to past transcripts —`
      : "Sweeping";
    bar.innerHTML = `
      <div class="sweep-track"><div class="sweep-fill" style="width:${pct}%"></div></div>
      <div class="sweep-say">
        <b>${doing} ${nfmt(s.done)} of ${nfmt(s.total)}</b> — ${now}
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
  const pairs = s.swept_count ?? (s.swept || []).length;
  const done = (s.origin === "upload"
      ? `Applied ${s.label ? `“${s.label}”` : "the upload"} to past transcripts: ${nfmt(s.done)} pair${s.done === 1 ? "" : "s"} — `
      : `Swept ${nfmt(s.done)} pair${s.done === 1 ? "" : "s"} — `)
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
                  title="Put the archive back exactly as this sweep found it. The pairs themselves stay switched on.">
            Undo this sweep</button>` : ""}
    <button class="btn ghost" id="sweep-dismiss">Dismiss</button>`;
  $("sweep-dismiss").onclick = () => { sweep.dismissed = true; sweepBar(s); };
  const u = $("sweep-undo");
  if (u) u.onclick = async () => {
    if (!confirm(
      `Put back ${nfmt(s.segments)} transcript chunk${s.segments === 1 ? "" : "s"}?\n\n`
      + `Only what THIS sweep changed is reversed. The pairs stay switched on`
      + (state.auto.ingest ? `, so new transcripts are still corrected with them.`
                           : ` and can be applied again.`))) return;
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
    const on = state.counts.enabled || 0;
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
   An upload is a job on the server: posting the file starts it reading and
   checking, the page polls it, and nothing touches the bank until Save. A
   sheet at the Excel limit (1,048,575 rows) takes minutes, so the panel shows
   how far it has got rather than a spinner. Each row carries its own
   language; the form has none to send. */

const imp = { file: null, job: null, report: null, busy: false, timer: null };

const ACTION_PILL = {
  new:       ["st-new",   "New"],
  update:    ["sev-low",  "Update"],
  unchanged: ["st-off",   "Already there"],
  skipped:   ["sev-high", "Skipped"],
};

function impTally(c, rep) {
  // Zeroes are dropped except for the two that matter when they ARE zero:
  // "nothing new" and "nothing skipped" are both answers.
  const order = ["new", "update", "unchanged", "skipped"];
  return order.map(a => {
    const n = c[a] || 0;
    if (!n && a !== "new" && a !== "skipped") return "";
    const [cls, label] = ACTION_PILL[a];
    return `<span class="pill ${n ? cls : "st-off"}">${nfmt(n)} ${esc(label)}</span>`;
  }).join("")
  + (c.warnings ? `<span class="pill sev-med" title="Rows worth a second look before they are applied to past transcripts">${nfmt(c.warnings)} to check</span>` : "")
  + (rep.live ? (state.auto.upload_sweep
      ? `<span class="pill sev-low" title="Pass every check: switched on and applied to past transcripts as soon as you save">${nfmt(rep.live)} applied on save</span>`
      : `<span class="pill sev-low" title="Pass every check: saved switched ON and ready, changing no transcript until you press Apply to past">${nfmt(rep.live)} on, ready to apply</span>`) : "")
  + (c.held ? `<span class="pill sev-med" title="Failed a check against the transcripts: saved switched OFF until someone reads the examples and switches them on">${nfmt(c.held)} held</span>` : "");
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

function impRowsTable(rep) {
  // Problems first, then the sheet's own order — the server has already sorted
  // and cut the list (PREVIEW_ROWS). Truncating in sheet order would hide the
  // one bad line on row 380, which is the only line worth showing. Held rows
  // follow the skipped ones: they are what somebody now has to read.
  const cap = rep.scan_cap, shown = rep.rows || [], all = rep.counts.rows || 0;
  const body = shown.map(r => {
    const [cls, label] = ACTION_PILL[r.action] || ["st-off", r.action];
    const note = [r.reason, r.warn, ...(r.checks || [])].filter(Boolean).join(" · ");
    const ex = (r.hold ? r.examples || [] : [])
      .map(t => `<div class="r-ex">…${esc(t)}…</div>`).join("");
    const inTitle = r.correct_in_transcripts == null ? ""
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
            ${r.hold ? `<span class="pill-sub wb-held-sub">HELD — saved switched off, not applied</span>`
              : r.goes_live ? `<span class="pill-sub">${state.auto.upload_sweep ? "applied to past on save" : "on, ready to apply"}</span>` : ""}</td>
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
    ${all > shown.length
       ? `<p class="imp-more">Showing ${nfmt(shown.length)} of ${nfmt(all)} rows —
          skipped rows first, then the ones held for review.</p>` : ""}`;
}

/* How far a job has got, for the panel while it works. */
function impProgress(j) {
  const pct = (n, of) => of ? Math.min(100, Math.round((n / of) * 100)) : 0;
  let say, fill;
  if (j.phase === "reading") {
    say = `Reading <b>${esc(j.filename)}</b> — ${nfmt(j.read)} rows so far`;
    fill = null;
  } else if (j.phase === "checking") {
    say = j.to_check
      ? `Trying rows against the transcripts — ${nfmt(j.checked)} of ${nfmt(j.to_check)}`
      : `Comparing ${nfmt(j.read)} rows with the Word Bank…`;
    fill = pct(j.checked, j.to_check);
  } else {
    say = `Saving — ${nfmt(j.saved)} of ${nfmt(j.save_total)} pairs`;
    fill = pct(j.saved, j.save_total);
  }
  return `
    <div class="sweep-track imp-track">${fill === null
      ? `<div class="sweep-fill imp-indeterminate"></div>`
      : `<div class="sweep-fill" style="width:${fill}%"></div>`}</div>
    <p class="imp-note">${say} · ${nfmt(j.elapsed)} s. Closing this panel does
      not stop it.</p>`;
}

function renderReport(rep, job) {
  const box = $("imp-report");
  box.classList.remove("hidden");
  if (!rep) {
    box.innerHTML = job ? impProgress(job)
      : `<p class="imp-note">Uploading the file…</p>`;
    return;
  }
  const c = rep.counts, willWrite = (c.new || 0) + (c.update || 0);
  const held = c.held || 0;
  const why = Object.entries(rep.checks || {})
    .sort((a, b) => b[1] - a[1])
    .map(([k, n]) => `${esc(CHECK_LABELS[k] || k)} <b>${nfmt(n)}</b>`).join(" · ");
  const live = rep.live || 0, liveChange = rep.live_would_change || 0;
  box.innerHTML = `
    <div class="imp-tally">${impTally(c, rep)}</div>
    <p class="imp-note">
      ${nfmt(c.rows)} row${c.rows === 1 ? "" : "s"} read from
      <b>${esc(rep.filename || "the file")}</b>${impLangSplit(rep.languages)}.
      Nothing has been saved yet.
    </p>
    ${rep.truncated_at ? `<p class="imp-note bad">The sheet has more than
        ${nfmt(rep.truncated_at)} rows — only the first ${nfmt(rep.truncated_at)}
        were read. Split it into smaller files.</p>` : ""}
    ${rep.review_rows && imp.job ? `<p class="imp-note">
        <a class="btn ghost" href="/api/dash/wordbank/import/${imp.job}/review.xlsx">
          Download the ${nfmt(rep.review_rows)} row${rep.review_rows === 1 ? "" : "s"} to review (.xlsx)</a>
        Held, skipped and warned rows, every one, with reasons and example chunks.</p>` : ""}
    ${held ? `<div class="imp-held">
        <b>${nfmt(held)} row${held === 1 ? "" : "s"} held for review.</b>
        ${held === 1 ? "It" : "They"} failed a check against the transcripts, so
        saving files ${held === 1 ? "it" : "them"} <b>switched off</b>: applied
        to nothing, past or new. They are listed first in the table below, each
        with its reason and example chunks. After saving, the page opens on
        <b>Held for review</b>; switch on the ones that are right${state.auto.enable_sweep
          ? `, and each is applied to past transcripts the moment you do`
          : `, then press <b>Apply to past</b> on a row to sweep it through the archive`}.
        ${why ? `<div class="imp-held-why">${why}</div>` : ""}</div>` : ""}
    ${live ? (state.auto.upload_sweep ? `<p class="imp-note">${nfmt(live)} pair${live === 1 ? "" : "s"} pass
        every check. Saving switches ${live === 1 ? "it" : "them"} on and
        applies ${live === 1 ? "it" : "them"} to <b>past transcripts
        straight away</b>${liveChange ? ` — about ${nfmt(liveChange)} chunk${liveChange === 1 ? "" : "s"} change` : " — nothing in the archive needs changing today"}.</p>`
      : `<p class="imp-note">${nfmt(live)} pair${live === 1 ? "" : "s"} pass
        every check. Saving switches ${live === 1 ? "it" : "them"} on and
        <b>changes no transcript</b>${liveChange ? ` — the ${nfmt(liveChange)} chunk${liveChange === 1 ? "" : "s"} the Would change column counts stay as they are` : " — and nothing in the archive needs changing today anyway"}.
        Use <b>Apply all to past</b>, or Apply to past on a row, when you have
        read what ${live === 1 ? "it" : "they"} would change.</p>`) : ""}
    ${c.warnings ? `<p class="imp-note warn">${c.warnings} row${c.warnings === 1 ? " is" : "s are"}
        worth a second look — see the Note column.</p>` : ""}
    ${!willWrite ? `<p class="imp-note bad">Nothing in this file would be added
        or changed.</p>` : ""}
    ${impRowsTable(rep)}
    <div class="imp-act">
      <button class="btn primary" id="imp-go" ${willWrite ? "" : "disabled"}>
        ${willWrite ? (live ? `Save and apply ${nfmt(live)} pair${live === 1 ? "" : "s"} to past transcripts`
                            : `Save ${nfmt(willWrite)} pair${willWrite === 1 ? "" : "s"}`)
                      + (held ? ` · ${nfmt(held)} held, switched off` : "")
                    : "Nothing to add"}</button>
      <button class="btn ghost" id="imp-discard">Discard</button>
    </div>`;
  const go = $("imp-go");
  if (go) go.onclick = commitImport;
  $("imp-discard").onclick = () => { if (!imp.busy) resetImport(); };
}

function resetImport() {
  clearTimeout(imp.timer);
  // Drop the staged rows now rather than leaving them to expire. Not while a
  // save is running: that one is already the bank's.
  if (imp.job && !imp.busy) apiDelete(`/api/dash/wordbank/import/${imp.job}`).catch(() => {});
  imp.file = null; imp.job = null; imp.report = null;
  $("imp-file").value = "";
  $("imp-name").textContent = "No file chosen";
  $("imp-report").classList.add("hidden");
  $("imp-report").innerHTML = "";
}

/* Poll a job until it leaves the phases in `working`; returns its last state. */
async function followJob(id, working, onTick) {
  for (;;) {
    let j;
    try { j = await apiGet(`/api/dash/wordbank/import/${id}`); }
    catch (e) {
      if (/expired/.test(e.message)) throw e;
      await sleep(2000); continue;          // a blip must not abandon the job
    }
    if (imp.job !== id) return null;         // discarded or replaced meanwhile
    if (!working.includes(j.phase)) return j;
    onTick(j);
    await sleep(1000);
  }
}

async function previewImport() {
  if (!imp.file || imp.busy) return;
  imp.busy = true;
  renderReport(null);
  try {
    const fd = new FormData();
    fd.append("file", imp.file);
    const r = await fetch("/api/dash/wordbank/import", { method: "POST", body: fd });
    const started = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(started.error || `HTTP ${r.status}`);
    imp.job = started.id;
    const j = await followJob(started.id, ["reading", "checking"],
                              jj => renderReport(null, jj));
    if (!j) return;
    if (j.phase === "failed") throw new Error(j.error || "the file could not be checked");
    imp.report = j.report;
    renderReport(imp.report);
  } catch (e) {
    imp.report = null;
    $("imp-report").innerHTML = `<p class="imp-note bad">${esc(e.message)}</p>`;
  } finally { imp.busy = false; }
}

async function commitImport() {
  if (!imp.job || imp.busy) return;
  const go = $("imp-go"), id = imp.job, rep = imp.report;
  imp.busy = true;
  if (go) { go.disabled = true; go.textContent = "Saving…"; }
  try {
    await apiPost(`/api/dash/wordbank/import/${id}/save`);
    const j = await followJob(id, ["saving"], jj => {
      if (go) go.textContent = `Saving ${nfmt(jj.saved)} of ${nfmt(jj.save_total)}…`;
    });
    if (!j) return;
    if (j.phase === "failed") throw new Error(j.error);
    const c = rep.counts, res = j.result || {}, past = res.past || {};
    toast(`${nfmt(res.written)} pair${res.written === 1 ? "" : "s"} saved`
          + (c.update ? ` (${nfmt(c.update)} updated)` : "")
          + (res.live ? (past.skipped
              ? ` — ${nfmt(res.live)} switched on, no transcript changed yet`
              : ` — applying ${nfmt(res.live)} to past transcripts`) : "")
          + (c.held ? `; ${nfmt(c.held)} held for review, switched off` : "") + ".",
          past.error ? "error" : "ok");
    imp.busy = false;
    imp.job = null;               // saved: nothing to discard
    resetImport();
    $("imp-panel").classList.add("hidden");
    // Straight to the rows that now need a person, when there are any.
    state.page = 1;
    if (c.held) { state.enabled = "held"; $("state-filter").value = "held"; }
    // The sweep bar above the table follows the run to its end.
    if (res.live && !past.skipped) {
      sweep.dismissed = false;
      sweep.watching = true;
      pollSweep();
    }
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
  // Closing while a job works only hides it: the job is the server's, and
  // opening the panel again shows it still going.
  $("imp-close").onclick = () => {
    panel.classList.add("hidden");
    if (!imp.busy) resetImport();
  };
  $("imp-choose").onclick = () => { if (!imp.busy) $("imp-file").click(); };
  $("imp-file").addEventListener("change", e => {
    const f = e.target.files && e.target.files[0];
    if (!f) return;
    if (imp.job) apiDelete(`/api/dash/wordbank/import/${imp.job}`).catch(() => {});
    imp.job = null; imp.report = null;
    imp.file = f;
    $("imp-name").textContent = f.name;
    previewImport();
  });
}

document.addEventListener("DOMContentLoaded", () => {
  wireImport();
  wireSweep();
  let typing = null;
  $("bank-search").addEventListener("input", e => {
    state.q = e.target.value; state.page = 1;
    clearTimeout(typing);
    typing = setTimeout(load, 300);
  });
  $("state-filter").addEventListener("change", e => {
    state.enabled = e.target.value; state.page = 1; load();
  });
  rememberControl("bank-search", v => { state.q = v; });
  rememberControl("state-filter", v => { state.enabled = v; });
  load();
});
