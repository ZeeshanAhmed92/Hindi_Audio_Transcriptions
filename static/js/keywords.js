/* Keywords: what the alert pipeline watches for.

   Its own page rather than a tab under Settings. A keyword is not a setting —
   it is the working list an operator edits all day, and it never belonged
   behind a tab beside the channel table.

   The page shows the KEYWORDS AND THEIR SUB-KEYWORDS, and not the spellings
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

/* Root ids whose corpus-suggestions panel is open — re-fetched after every
   list reload so accepting one suggestion doesn't close the panel. */
const suggestOpen = new Set();
/* Root ids whose panel is expanded. Survives a reload because adding a
   sub-keyword reloads the list, and the operator should find the page where
   they left it rather than collapsed. */
const rowsOpen = new Set();

let allKeywords = [];
let filterText = "";

function keywordRow(k) {
  const created = (k.created_at || "").slice(0, 16);
  const children = k.children || [];
  // What the panel holds, which is no longer a spelling count: this cell is
  // the handle for the sub-keywords filed under this term.
  const countLabel = children.length
    ? `${children.length} sub-keyword${children.length === 1 ? "" : "s"}`
    : "add sub-keyword";
  const open = rowsOpen.has(String(k.id));
  return `
    <tr data-id="${k.id}">
      <!-- The tag marks the EXCEPTION. Whole-word matching is the default for
           every keyword and sub-keyword now, so a "whole word" badge on every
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
          <span class="kwp-title">Sub-keywords and matching for <b>${esc(k.keyword)}</b></span>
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
        <div class="sub-keywords">
          <div class="section-label" title="Alternate romanizations (rupaye for rupai) — each gets its own transliterations; alerts count under this keyword">Sub-keywords</div>
          ${children.map(c => `
            <div class="sub-keyword" data-kid="${c.id}">
              <div class="subkw-head">
                <strong>${esc(c.keyword)}</strong>
                <button class="btn danger-ghost subkw-del" style="padding:2px 8px;">Remove</button>
              </div>
            </div>`).join("")}
          <!-- Reads as one more row in the list above it, dashed to say "not
               filled in yet". The + is its own element and a real button: as
               part of the placeholder it was the first thing the ellipsis ate,
               and it could not be clicked. -->
          <div class="subkw-add">
            <button type="button" class="subkw-add-plus" title="Add this sub-keyword">+</button>
            <input class="subkw-add-input" placeholder="Add a sub-keyword — another spelling of this term"
                   title="A different romanization of the same word — transliterated into every language the archive holds; its alerts show under this keyword">
          </div>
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
        await apiPatch(`/api/dash/keywords/${id}`, {
          severity: tr.querySelector(".kw-sev").value,
          enabled: tr.querySelector(".kw-enabled").checked,
        });
        toast("Keyword updated (sub-keywords follow)", "ok");
      } catch (e) { toast(`Update failed: ${e.message}`, "error"); }
    };
    tr.querySelector(".kw-sev").addEventListener("change", save);
    tr.querySelector(".kw-enabled").addEventListener("change", save);
    tr.querySelector(".kw-del").addEventListener("click", async () => {
      if (!confirm("Delete this keyword, its sub-keywords and all of their alerts?")) return;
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

    /* Sub-keywords */
    vrow.querySelectorAll(".subkw-del").forEach(b => b.addEventListener("click", async () => {
      const child = b.closest(".sub-keyword");
      if (!confirm("Remove this sub-keyword and its alerts?")) return;
      try {
        await apiDelete(`/api/dash/keywords/${child.dataset.kid}`);
        toast("Sub-keyword removed", "ok");
        loadKeywords();
      } catch (e) { toast(`Remove failed: ${e.message}`, "error"); }
    }));
    /* Enter and the + button do the same thing; the + on an empty box just puts
       the cursor in it, so clicking the most obvious target in the row is never
       a dead end. */
    const relAdd = vrow.querySelector(".subkw-add-input");
    const addSub = async () => {
      const keyword = relAdd.value.trim();
      if (!keyword) { relAdd.focus(); return; }
      relAdd.disabled = true;
      try {
        await apiPost("/api/dash/keywords", { keyword, parent_id: parseInt(id, 10) });
        toast(`Added sub-keyword “${keyword}” — matching past broadcasts…`, "ok");
        loadKeywords(id);
      } catch (err) { toast(`Add failed: ${err.message}`, "error"); }
      finally { relAdd.disabled = false; }
    };
    relAdd.addEventListener("keydown", e => { if (e.key === "Enter") addSub(); });
    vrow.querySelector(".subkw-add-plus").addEventListener("click", addSub);

    /* Corpus suggestions */
    const sug = vrow.querySelector(".kw-suggest");
    sug.querySelector(".kw-suggest-btn").addEventListener("click", () => {
      suggestOpen.add(id);
      fetchSuggestions(id, sug);
    });
  });
}

/* ---- the add form's keyword chips ----
   Enter banks the word and clears the box, so a list of terms is typed in one
   go and added in one click. Every banked word gets the severity and
   whole-word setting standing in the row when Add is pressed. */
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
   modi would only earn a duplicate error from the server. */
function bankPending() {
  const t = kwInput.value.trim();
  if (t && !pending.some(p => p.toLowerCase() === t.toLowerCase())) pending.push(t);
  kwInput.value = "";
  renderPending();
}

document.getElementById("kw-control").addEventListener("click", () => kwInput.focus());
kwInput.addEventListener("keydown", e => {
  if (e.key === "Enter") {
    // Never submits: Enter is how the next word gets started, and a form that
    // both banks and submits on the same key can only ever add one keyword.
    e.preventDefault();
    bankPending();
  } else if (e.key === "Backspace" && !kwInput.value && pending.length) {
    pending.pop();
    renderPending();
  }
});

document.getElementById("kw-add").addEventListener("click", async () => {
  bankPending();                      // whatever is still in the box counts
  if (!pending.length) { toast("Type a keyword first", "error"); return; }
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
  btn.disabled = false;
  status.textContent = "";
  if (added) {
    toast(added === 1 ? `Added “${queue[0]}”` : `Added ${added} keywords`, "ok");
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
