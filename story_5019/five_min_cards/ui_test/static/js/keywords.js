/* Keywords: what the alert pipeline watches for.

   Its own page rather than a tab under Settings. A keyword is not a setting —
   it is the working list an operator edits all day, and it never belonged
   behind a tab beside the channel table.

   The page shows the KEYWORDS AND THEIR VARIANTS, and not the spellings
   underneath them. Transliteration still happens on the way in — one keyword
   becomes dozens of generated spellings across the installed languages, and
   those are what the matcher actually runs on — but a panel that listed them
   was nineteen sections of Devanagari between the operator and the two things
   they came to read: the term, and the alternate romanizations filed under it.
   The generated spellings are visible in one place only, on request: the
   corpus scan at the foot of a panel, which proposes forms the ASR really
   wrote. */

/* Filled from /api/dash/languages before the first render, so the corpus scan
   asks about the checkpoints actually installed. The literals are only a
   fallback for the API being unreachable — the four that predate the
   multi-language work, so the page degrades instead of rendering nothing. */
let LANGS = ["hindi", "kannada", "tamil", "telugu"];

async function loadLanguages() {
  try {
    const d = await apiGet("/api/dash/languages");
    const all = (d.languages || []).filter(l => l.available);
    if (!all.length) return;
    // Indic forms only — english has no transliteration and would render an
    // empty section forever.
    LANGS = all.filter(l => l.engine !== "parakeet").map(l => l.name);
  } catch (e) { /* keep the fallback above */ }
}

const SEV_LABEL = s => s[0].toUpperCase() + s.slice(1);

/* ---- what a keyword alerts on ----
   An alert is the keyword's SEARCH now (matcher.py): the spellings the
   transcripts hold, in the Search page's three tabs. They are shown here
   because this is where a wrong one gets taken out — spelling rules cannot
   tell लक्ष्मण (Lakshman) from लक्ष्मी one letter away, a person can. */
const PLAN_TABS = [["exact", "Exact match"], ["close", "Close spellings"],
                   ["distant", "Distant spellings"]];
const PLAN_DISTANT_SHOWN = 40;

function planBlock(k) {
  const p = k.plan || {};
  const tabs = p.tabs || {};
  const counts = p.counts || {};
  const state = p.working ? `<span class="plan-state busy">matching past broadcasts…</span>`
    : p.swept_at ? `<span class="plan-state">archive checked ${esc(p.swept_at.slice(0, 16))}</span>`
    : `<span class="plan-state">not matched yet</span>`;
  const chip = (kid, s, key) => `
    <span class="term-chip plan-chip plan-${key}" data-kid="${kid}" data-spelling="${esc(s.spelling)}"
          title="${esc(s.why || "")}${s.score != null ? ` — reads ${esc(String(s.score))}% like the keyword` : ""}">
      <span class="chip-text">${esc(s.spelling)}</span
      ><span class="chip-x plan-remove" title="Stop alerting on this spelling">&#10005;</span></span>`;
  const groups = PLAN_TABS.map(([key, label]) => {
    const list = tabs[key] || [];
    if (!list.length) return "";
    const shown = key === "distant" ? list.slice(0, PLAN_DISTANT_SHOWN) : list;
    const n = counts[key];
    return `<div class="plan-tab"><span class="plan-tab-label plan-${key}">${label}${
        n != null ? ` · ${Number(n).toLocaleString()} chunks` : ""}</span>
      ${shown.map(s => chip(k.id, s, key)).join("")}${
        list.length > shown.length ? `<span class="faint"> +${list.length - shown.length} more</span>` : ""}</div>`;
  }).join("");
  const removed = (p.removed || []).map(sp => `
    <span class="term-chip plan-chip plan-removed" data-kid="${k.id}" data-spelling="${esc(sp)}"
          title="Removed — alerts no longer use it. ↺ puts it back.">
      <span class="chip-text">${esc(sp)}</span
      ><span class="chip-x plan-restore" title="Alert on this spelling again">&#8634;</span></span>`).join("");
  return `<div class="plan-block">
      <div class="plan-head"><b>${esc(k.keyword)}</b> ${state}</div>
      ${groups || `<span class="faint">No spelling of it in the transcripts yet.</span>`}
      ${removed ? `<div class="plan-tab"><span class="plan-tab-label">Removed</span>${removed}</div>` : ""}
    </div>`;
}

/* Root ids whose corpus-suggestions panel is open — re-fetched after every
   list reload so accepting one suggestion doesn't close the panel. */
const suggestOpen = new Set();
/* Root ids whose panel is expanded. Survives a reload because adding a
   variant reloads the list, and the operator should find the page where
   they left it rather than collapsed. */
const rowsOpen = new Set();

let allKeywords = [];
let filterText = "";

function keywordRow(k) {
  const created = (k.created_at || "").slice(0, 16);
  const children = k.children || [];
  // What the panel holds, which is no longer a spelling count: this cell is
  // the handle for the variants filed under this term.
  const countLabel = children.length
    ? `${children.length} variant${children.length === 1 ? "" : "s"}`
    : "add variant";
  const open = rowsOpen.has(String(k.id));
  return `
    <tr data-id="${k.id}">
      <!-- The tag marks the EXCEPTION. Whole-word matching is the default for
           every keyword and variant now, so a "whole word" badge on every
           row said nothing; a keyword that can match inside a longer word is
           the one worth pointing at. -->
      <td><strong>${esc(k.keyword)}</strong>${k.whole_word ? "" : `<span class="ww-tag" title="This keyword also matches inside longer words — मोदी would catch मोदीजी. Turn on Whole word in the panel to stop that.">partial</span>`}</td>
      <td>
        <select class="input kw-sev" style="min-height:28px;padding:3px 8px;">
          ${["high", "medium", "low"].map(s => `<option value="${s}" ${s === k.severity ? "selected" : ""}>${SEV_LABEL(s)}</option>`).join("")}
        </select>
      </td>
      <td><a href="#" class="kw-expand${open ? " open" : ""}"><span class="chev">&#9662;</span>${countLabel}</a></td>
      <td class="muted">${esc(created)}</td>
      <td>
        <label class="switch">
          <input type="checkbox" class="kw-enabled" ${k.enabled ? "checked" : ""}>
          <span class="track"></span>
        </label>
      </td>
      <td><button class="btn danger-ghost kw-del" style="padding:4px 10px;">Delete</button></td>
    </tr>
    <tr class="kw-variants${open ? "" : " hidden"}" data-for="${k.id}">
      <td colspan="6" style="background:var(--surface-2);">
        <!-- A close control INSIDE the panel. The "N variants" link that
             opened it is one row up and, once a few languages are showing,
             well off the top of the screen. -->
        <div class="kwp-head">
          <span class="kwp-title">Variants and matching for <b>${esc(k.keyword)}</b></span>
          <button type="button" class="btn ghost kw-collapse" data-id="${k.id}">&times; Close</button>
        </div>
        <!-- A span, not a nested <label>: labels cannot nest, and the outer
             one already activates the checkbox inside it — so clicking the
             track or the words both work. -->
        <label class="ww-toggle" title="Match only when the word stands alone — e.g. 'part' without also catching पार्टी">
          <span class="switch">
            <input type="checkbox" class="kw-wholeword" ${k.whole_word ? "checked" : ""}>
            <span class="track"></span>
          </span>
          Whole word only
        </label>
        <!-- The same chips box as the one on the add form above, so a variant
             is added the same way wherever you are on this page: type it, press
             comma. The variants that already exist are chips in the same row —
             a stack of one-per-line blocks with a Remove button each said no
             more than four chips do, and cost a line of the panel per
             spelling. The + button is gone with them. -->
        <div class="sub-keywords">
          <div class="section-label" title="Other spellings of the same term (rupaye for rupai) — each gets its own transliterations; alerts count under this keyword">Variants</div>
          <div class="filter-control chips-control one-line subkw-box">
            <span class="term-chips">
              ${children.map(c => `
                <span class="term-chip" data-kid="${c.id}" title="${esc(c.keyword)} — click × to remove it and its alerts">
                  <span class="chip-text">${esc(c.keyword)}</span
                  ><span class="chip-x subkw-del">&#10005;</span>
                </span>`).join("")}
            </span>
            <input class="subkw-add-input" placeholder="another spelling, comma for the next…"
                   title="A different spelling of the same word — transliterated into every language the archive holds; its alerts show under this keyword">
          </div>
        </div>
        <div class="kw-plan">
          <div class="section-label" title="The spellings this keyword's search finds in the transcripts, in the Search page's tabs. Exact and Close alerts count as new; Distant ones are listed but never counted.">Spellings alerts match</div>
          ${planBlock(k)}${children.map(planBlock).join("")}
        </div>
        <div class="kw-suggest" data-kid="${k.id}">
          <button class="btn kw-suggest-btn" title="Fuzzy-search all transcripts for spellings close to this group's variants">Find corpus spellings</button>
          <div class="kw-suggest-body"></div>
        </div>
      </td>
    </tr>`;
}

async function fetchSuggestions(rootId, cont) {
  const out = cont.querySelector(".kw-suggest-body");
  out.innerHTML = `<span class="faint">Scanning transcripts…</span>`;
  try {
    const d = await apiGet(`/api/dash/keywords/${rootId}/suggestions`);
    const langs = LANGS.filter(l => (d[l] || []).length);
    if (!langs.length) {
      out.innerHTML = `<span class="faint">No new corpus spellings found — the current variants already cover everything close.</span>`;
      return;
    }
    out.innerHTML = langs.map(l => `
      <div class="lang-label">${esc(l)}</div>
      <div class="variant-chips">
        ${d[l].map(s => `
          <span class="suggest-chip" data-lang="${esc(l)}" data-word="${esc(s.word)}" title="Seen in ${s.count} segment${s.count === 1 ? "" : "s"}">
            ${esc(s.word)}<span class="s-count">${s.count}</span>
            <button class="s-accept" title="Add as spelling">&#10003;</button>
            <button class="s-dismiss" title="Dismiss">&times;</button>
          </span>`).join("")}
      </div>`).join("");
    out.querySelectorAll(".s-accept").forEach(b => b.addEventListener("click", async () => {
      const chip = b.closest(".suggest-chip");
      try {
        await apiPost(`/api/dash/keywords/${rootId}/variants`,
                      { language: chip.dataset.lang, variant: chip.dataset.word });
        toast(`Added spelling “${chip.dataset.word}” — matching past broadcasts…`, "ok");
        loadKeywords();
      } catch (e) { toast(`Add failed: ${e.message}`, "error"); }
    }));
    out.querySelectorAll(".s-dismiss").forEach(b => b.addEventListener("click", () =>
      b.closest(".suggest-chip").remove()));
  } catch (e) {
    out.innerHTML = `<span class="faint">Suggestion scan failed: ${esc(e.message)}</span>`;
  }
}

/* Which keywords the filter box admits. Matches the keyword, its
   sub-keywords and its spellings, so typing a Devanagari form found in a
   transcript finds the keyword that already covers it. */
function visible() {
  const q = filterText.trim().toLowerCase();
  if (!q) return allKeywords;
  const hit = k => String(k.keyword || "").toLowerCase().includes(q)
    || Object.values(k.variants || {}).some(vs =>
         vs.some(v => String(v.variant).toLowerCase().includes(q)));
  return allKeywords.filter(k => hit(k) || (k.children || []).some(hit));
}

function render() {
  const body = document.getElementById("keywords-body");
  const rows = visible();
  document.getElementById("keywords-count").textContent = allKeywords.length
    ? `${rows.length === allKeywords.length ? allKeywords.length
        : `${rows.length} of ${allKeywords.length}`} keyword${allKeywords.length === 1 ? "" : "s"}`
    : "";
  if (!allKeywords.length) {
    body.innerHTML = `<tr><td colspan="6" class="tbl-empty">No keywords yet — add one above.</td></tr>`;
    return;
  }
  if (!rows.length) {
    body.innerHTML = `<tr><td colspan="6" class="tbl-empty">No keyword matches that filter.</td></tr>`;
    return;
  }
  body.innerHTML = rows.map(keywordRow).join("");
  bindKeywordRows(body);
  // A sweep runs in the background; look again until it is done, so the tabs
  // and counts on screen are the ones alerts are using.
  const working = allKeywords.some(k => (k.plan || {}).working
    || (k.children || []).some(c => (c.plan || {}).working));
  clearTimeout(render.poll);
  if (working) render.poll = setTimeout(() => loadKeywords(), 5000);
  suggestOpen.forEach(id => {
    const cont = body.querySelector(`.kw-suggest[data-kid="${id}"]`);
    if (cont && rowsOpen.has(String(id))) fetchSuggestions(id, cont);
    else suggestOpen.delete(id);
  });
}

async function loadKeywords(openId) {
  if (openId) rowsOpen.add(String(openId));
  try {
    allKeywords = await apiGet("/api/dash/keywords");
  } catch (e) {
    document.getElementById("keywords-body").innerHTML =
      `<tr><td colspan="6" class="tbl-empty">Failed to load: ${esc(e.message)}</td></tr>`;
    return;
  }
  render();
}

/* Open/close one keyword's panel. The set is the source of truth, so a
   reload triggered by any edit puts the same panels back. */
function setRowOpen(id, open) {
  const body = document.getElementById("keywords-body");
  const vrow = body.querySelector(`.kw-variants[data-for="${id}"]`);
  const link = body.querySelector(`tr[data-id="${id}"] .kw-expand`);
  if (open) rowsOpen.add(String(id)); else rowsOpen.delete(String(id));
  if (vrow) vrow.classList.toggle("hidden", !open);
  if (link) link.classList.toggle("open", open);
}

function bindKeywordRows(body) {
  body.querySelectorAll("tr[data-id]").forEach(tr => {
    const id = tr.dataset.id;
    tr.querySelector(".kw-expand").addEventListener("click", e => {
      e.preventDefault();
      setRowOpen(id, !rowsOpen.has(String(id)));
    });
    const save = async () => {
      try {
        const d = await apiPatch(`/api/dash/keywords/${id}`, {
          severity: tr.querySelector(".kw-sev").value,
          enabled: tr.querySelector(".kw-enabled").checked,
        });
        // Say how many existing alerts the new severity reached. Changing it
        // silently rewrites rows on another page, and an operator who does not
        // know that went looking on Alerts to check whether it had saved.
        const n = d && d.alerts_reseverited;
        toast(n
          ? `Keyword updated — ${n} existing alert${n === 1 ? "" : "s"} moved to `
            + `${tr.querySelector(".kw-sev").value} too.`
          : "Keyword updated (variants follow)", "ok");
      } catch (e) { toast(`Update failed: ${e.message}`, "error"); }
    };
    tr.querySelector(".kw-sev").addEventListener("change", save);
    tr.querySelector(".kw-enabled").addEventListener("change", save);
    tr.querySelector(".kw-del").addEventListener("click", async () => {
      if (!confirm("Delete this keyword, its variants and all of their alerts?")) return;
      try {
        await apiDelete(`/api/dash/keywords/${id}`);
        toast("Keyword deleted", "ok");
        rowsOpen.delete(String(id));
        loadKeywords();
      } catch (e) { toast(`Delete failed: ${e.message}`, "error"); }
    });

    const vrow = body.querySelector(`.kw-variants[data-for="${id}"]`);
    vrow.querySelector(".kw-collapse").addEventListener("click", () => {
      setRowOpen(id, false);
      // Put the operator back on the row they just closed rather than
      // wherever the collapsing content left the viewport.
      tr.scrollIntoView({ block: "nearest" });
    });

    vrow.querySelector(".kw-wholeword").addEventListener("change", async e => {
      try {
        await apiPatch(`/api/dash/keywords/${id}`, { whole_word: e.target.checked });
        toast(`Whole-word matching ${e.target.checked ? "on" : "off"} — applies to new matches`, "ok");
      } catch (err) { toast(`Update failed: ${err.message}`, "error"); }
    });

    /* Spellings the keyword alerts on */
    vrow.querySelectorAll(".plan-remove").forEach(b => b.addEventListener("click", async () => {
      const chip = b.closest(".plan-chip");
      const sp = chip.dataset.spelling;
      if (!confirm(`Stop alerting on “${sp}”?\n\nIts alerts are removed now, and the `
                   + `keyword's search runs again without it.`)) return;
      try {
        const d = await apiPost(`/api/dash/keywords/${chip.dataset.kid}/spellings/remove`, { spelling: sp });
        toast(`“${sp}” removed${d.alerts_removed ? ` with ${d.alerts_removed} alert${d.alerts_removed === 1 ? "" : "s"}` : ""} — re-checking past broadcasts…`, "ok");
        loadKeywords();
      } catch (e) { toast(`Remove failed: ${e.message}`, "error"); }
    }));
    vrow.querySelectorAll(".plan-restore").forEach(b => b.addEventListener("click", async () => {
      const chip = b.closest(".plan-chip");
      try {
        await apiPost(`/api/dash/keywords/${chip.dataset.kid}/spellings/restore`, { spelling: chip.dataset.spelling });
        toast(`“${chip.dataset.spelling}” back — re-checking past broadcasts…`, "ok");
        loadKeywords();
      } catch (e) { toast(`Restore failed: ${e.message}`, "error"); }
    }));

    /* Variants */
    vrow.querySelectorAll(".subkw-del").forEach(b => b.addEventListener("click", async () => {
      const child = b.closest(".term-chip");
      if (!confirm(`Remove the variant “${child.querySelector(".chip-text").textContent}” `
                   + "and its alerts?")) return;
      try {
        await apiDelete(`/api/dash/keywords/${child.dataset.kid}`);
        toast("Variant removed", "ok");
        loadKeywords();
      } catch (e) { toast(`Remove failed: ${e.message}`, "error"); }
    }));
    /* A COMMA, Enter, or the + button all add what is in the box — the same
       three ways the keyword field above accepts a word, because a variant is
       the same kind of thing typed into a different box.
       Commas also SPLIT: "rupaye, rupaiya, rupya" adds three variants in one
       go, which is how a name's spellings are actually written down. Each is a
       separate keyword row on the server, so they are added one at a time and
       the list is reloaded once at the end. */
    const relAdd = vrow.querySelector(".subkw-add-input");
    const addSub = async () => {
      const words = relAdd.value.split(",").map(w => w.trim()).filter(Boolean);
      if (!words.length) { relAdd.focus(); return; }
      relAdd.disabled = true;
      const failed = [];
      for (const keyword of words) {
        try {
          await apiPost("/api/dash/keywords", { keyword, parent_id: parseInt(id, 10) });
        } catch (err) { failed.push(`${keyword} (${err.message})`); }
      }
      const added = words.length - failed.length;
      if (added) {
        toast(`Added ${added} variant${added === 1 ? "" : "s"} — matching past broadcasts…`, "ok");
      }
      // Only the ones that failed are left in the box, so a retry is a retry of
      // exactly what did not land.
      relAdd.value = failed.length ? failed.map(f => f.split(" (")[0]).join(", ") : "";
      if (failed.length) toast(`Not added: ${failed.join("; ")}`, "error");
      relAdd.disabled = false;
      if (added) loadKeywords(id);
    };
    relAdd.addEventListener("keydown", e => {
      // The comma is a separator, not a character: it stays out of the box and
      // adds what is in front of it. Enter does the same.
      if (e.key === "," || e.key === "Enter") { e.preventDefault(); addSub(); }
    });
    // Clicking anywhere in the box puts the cursor in it, which is what makes
    // a row of chips read as a field rather than a list.
    vrow.querySelector(".subkw-box").addEventListener("click", e => {
      if (!e.target.closest(".chip-x")) relAdd.focus();
    });

    /* Corpus suggestions */
    const sug = vrow.querySelector(".kw-suggest");
    sug.querySelector(".kw-suggest-btn").addEventListener("click", () => {
      suggestOpen.add(id);
      fetchSuggestions(id, sug);
    });
  });
}

/* ---- the add form's keyword chips ----
   A COMMA banks the word and clears the box, so a list of terms is typed the
   way it is spoken — "modi, yogi, shah" — and added in one click. Every banked
   word gets the severity and whole-word setting standing in the row when Add
   is pressed. Enter does the same thing and is kept, because it is what the
   Search page uses and no one should have to remember which box wants which
   key. Neither ever submits the form. */
const kwInput = document.getElementById("kw-input");
const kwChips = document.getElementById("kw-chips");
const pending = [];

function renderPending() {
  kwChips.innerHTML = pending.map((t, i) =>
    `<span class="term-chip" title="${esc(t)}"><span class="chip-text">${esc(t)}</span
     ><span class="chip-x" data-i="${i}">&#10005;</span></span>`).join("");
  kwChips.querySelectorAll(".chip-x").forEach(x => x.addEventListener("click", e => {
    e.stopPropagation();
    pending.splice(parseInt(x.dataset.i, 10), 1);
    renderPending();
  }));
}

/* Case-insensitively, because the keyword table is CITEXT: banking Modi after
   modi would only earn a duplicate error from the server.
   Splits on commas, so the separator works whether it is typed a word at a
   time or a whole list is pasted in at once. */
function bankPending(raw) {
  const text = raw === undefined ? kwInput.value : raw;
  text.split(",").forEach(part => {
    const t = part.trim();
    if (t && !pending.some(p => p.toLowerCase() === t.toLowerCase())) pending.push(t);
  });
  kwInput.value = "";
  renderPending();
  // The newest chip is the one just typed, and with the row on a single line
  // it is the one off the right-hand end.
  kwChips.scrollLeft = kwChips.scrollWidth;
}

document.getElementById("kw-control").addEventListener("click", () => kwInput.focus());
kwInput.addEventListener("keydown", e => {
  if (e.key === "," || e.key === "Enter") {
    // The comma banks the word rather than being typed into it; Enter does the
    // same. Neither submits — a key that both banks and submits could only ever
    // add one keyword.
    e.preventDefault();
    bankPending();
  } else if (e.key === "Backspace" && !kwInput.value && pending.length) {
    pending.pop();
    renderPending();
  }
});
/* Pasting "modi, yogi, shah" banks three words rather than one long one. */
kwInput.addEventListener("paste", e => {
  const text = (e.clipboardData || window.clipboardData).getData("text");
  if (!text || !text.includes(",")) return;
  e.preventDefault();
  bankPending(kwInput.value + text);
});

/* ---- the same box again, for the new keyword's variants ----
   One implementation, two lists: a variant chip behaves exactly like a keyword
   chip, and the only difference is what happens to it on Add. */
const kwvInput = document.getElementById("kwv-input");
const kwvChips = document.getElementById("kwv-chips");
const pendingVars = [];

function renderPendingVars() {
  kwvChips.innerHTML = pendingVars.map((t, i) =>
    `<span class="term-chip" title="${esc(t)}"><span class="chip-text">${esc(t)}</span
     ><span class="chip-x" data-i="${i}">&#10005;</span></span>`).join("");
  kwvChips.querySelectorAll(".chip-x").forEach(x => x.addEventListener("click", e => {
    e.stopPropagation();
    pendingVars.splice(parseInt(x.dataset.i, 10), 1);
    renderPendingVars();
  }));
}

function bankVars(raw) {
  const text = raw === undefined ? kwvInput.value : raw;
  text.split(",").forEach(part => {
    const t = part.trim();
    if (t && !pendingVars.some(p => p.toLowerCase() === t.toLowerCase())) pendingVars.push(t);
  });
  kwvInput.value = "";
  renderPendingVars();
  kwvChips.scrollLeft = kwvChips.scrollWidth;
}

document.getElementById("kwv-control").addEventListener("click", () => kwvInput.focus());
kwvInput.addEventListener("keydown", e => {
  if (e.key === "," || e.key === "Enter") { e.preventDefault(); bankVars(); }
  else if (e.key === "Backspace" && !kwvInput.value && pendingVars.length) {
    pendingVars.pop();
    renderPendingVars();
  }
});
kwvInput.addEventListener("paste", e => {
  const text = (e.clipboardData || window.clipboardData).getData("text");
  if (!text || !text.includes(",")) return;
  e.preventDefault();
  bankVars(kwvInput.value + text);
});

document.getElementById("kw-add").addEventListener("click", async () => {
  bankPending();                      // whatever is still in the box counts
  bankVars();
  if (!pending.length) { toast("Type a keyword first", "error"); return; }
  // Refused rather than guessed at: with two keywords in the box there is no
  // answer to "a variant of which one", and filing a spelling under the wrong
  // term is a keyword that quietly matches the wrong broadcasts.
  if (pendingVars.length && pending.length > 1) {
    toast("Variants belong to one keyword — add these keywords one at a time, "
          + "or clear the variants", "error");
    return;
  }
  const btn = document.getElementById("kw-add");
  const status = document.getElementById("kw-add-status");
  const severity = document.getElementById("kw-severity").value;
  const whole_word = document.getElementById("kw-wholeword").checked;
  // Taken off the list up front: the chips are re-added below only for the
  // words that failed, so a half-finished batch cannot be submitted twice.
  const queue = pending.splice(0);
  renderPending();
  btn.disabled = true;
  const failed = [];
  let lastId = null, added = 0;
  // One at a time. Each add transliterates the word into every installed
  // language and then re-matches it against the archive; firing a batch of
  // those in parallel would put the whole list of them on the box at once.
  for (const keyword of queue) {
    status.textContent = `Adding ${added + failed.length + 1} of ${queue.length}: ${keyword}…`;
    try {
      const res = await apiPost("/api/dash/keywords", { keyword, severity, whole_word });
      lastId = res.id;
      added++;
    } catch (e) {
      failed.push(`${keyword} (${e.message})`);
      pending.push(keyword);          // stays a chip, so it can be corrected
      renderPending();
    }
  }
  // The variants, filed under the keyword just created. Only reached when one
  // keyword was asked for, and only when it actually landed — a variant with
  // no parent would become a keyword in its own right, which is the opposite
  // of what was asked for.
  let addedVars = 0;
  if (lastId && added === 1 && pendingVars.length) {
    const vars = pendingVars.splice(0);
    renderPendingVars();
    for (const keyword of vars) {
      status.textContent = `Adding variant ${addedVars + 1} of ${vars.length}: ${keyword}…`;
      try {
        await apiPost("/api/dash/keywords", { keyword, parent_id: lastId });
        addedVars++;
      } catch (e) {
        failed.push(`${keyword} (${e.message})`);
        pendingVars.push(keyword);
        renderPendingVars();
      }
    }
  }
  btn.disabled = false;
  status.textContent = "";
  if (added) {
    const withVars = addedVars ? ` with ${addedVars} variant${addedVars === 1 ? "" : "s"}` : "";
    toast(added === 1 ? `Added “${queue[0]}”${withVars}` : `Added ${added} keywords`, "ok");
    // Corpus spellings are worth a look for ONE new keyword; auto-opening a
    // scan per word for a batch of ten is a page of noise and ten scans.
    if (added === 1 && !failed.length) suggestOpen.add(String(lastId));
    loadKeywords(added === 1 && !failed.length ? lastId : undefined);
  }
  if (failed.length) toast(`Not added: ${failed.join("; ")}`, "error");
});
document.getElementById("kw-search").addEventListener("input", e => {
  filterText = e.target.value;
  render();
});
document.getElementById("kw-collapse-all").addEventListener("click", () => {
  rowsOpen.clear();
  render();
});

rememberControl("kw-search", v => { filterText = v; });

/* Languages first: the renderer reads LANGS at call time, so fetching after
   it would paint the fallback four and leave them there. */
loadLanguages().then(loadKeywords);
