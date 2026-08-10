/* Keywords: what the alert pipeline watches for, and every spelling it
   watches for it in.

   Its own page rather than a tab under Settings. A keyword is not a setting —
   it is the working list an operator edits all day, one row of which expands
   into nineteen languages of spellings, sub-keywords and a corpus scan. That
   never belonged behind a tab beside the channel table.

   The expanded panel opens on ONE language and keeps the rest behind a
   toggle. Rendering all of them was the reason a keyword looked like it
   would not close: a root with three sub-keywords painted seventy-six
   language sections, and the link that closes it — the "N variants" cell up
   in the row — was pages above whatever the operator was reading. */

/* Filled from /api/dash/languages before the first render, so the variant
   chips always match the checkpoints actually installed. The literals are
   only a fallback for the API being unreachable — the four that predate the
   multi-language work, so the page degrades instead of rendering nothing. */
let LANGS = ["hindi", "kannada", "tamil", "telugu"];

/* Which language leads the panel. The archive is overwhelmingly Hindi, so
   that is the section worth opening on; anything else falls back to the
   first language this keyword actually has a spelling in. */
const PRIMARY_LANG = "hindi";

async function loadLanguages() {
  try {
    const d = await apiGet("/api/dash/languages");
    const all = (d.languages || []).filter(l => l.available);
    if (!all.length) return;
    // Variant chips are for the transliterated Indic forms only — english
    // has no transliteration and would render an empty section forever.
    LANGS = all.filter(l => l.engine !== "parakeet").map(l => l.name);
  } catch (e) { /* keep the fallback above */ }
}

const SEV_LABEL = s => s[0].toUpperCase() + s.slice(1);

/* Root ids whose corpus-suggestions panel is open — re-fetched after every
   list reload so accepting one suggestion doesn't close the panel. */
const suggestOpen = new Set();
/* Keyword ids (root OR sub) showing their non-primary languages, and root
   ids whose panel is expanded. Both survive a reload for the same reason:
   adding a spelling reloads the list, and the operator should find the page
   where they left it rather than collapsed. */
const langsOpen = new Set();
const rowsOpen = new Set();

let allKeywords = [];
let filterText = "";

/* One language's chips for one keyword (root or sub); data-kid routes chip
   actions to the right keyword. */
function langBlock(k, lang) {
  const vs = (k.variants || {})[lang] || [];
  return `<div class="lang-label">${esc(lang)}</div>
          <div class="variant-chips" data-lang="${esc(lang)}" data-kid="${k.id}">
            ${vs.map(v => `<span class="variant-chip${v.custom ? " custom" : ""}" data-variant="${esc(v.variant)}">${esc(v.variant)}<button class="chip-x" title="Remove this spelling (and its alerts)">&times;</button></span>`).join("")}
            <input class="input chip-add-input" data-lang="${esc(lang)}" placeholder="+ add spelling" title="Add a spelling seen in transcripts that the generator missed (e.g. ट्रमप)">
          </div>`;
}

/* Per-language variant chips for one keyword: the primary language, then the
   rest behind their own show/hide. */
function variantSection(k) {
  // Only languages that actually produced a spelling. With 22 installed,
  // rendering every one would bury the 16 real sections under empty ones —
  // and a language the transliterator cannot spell this word in has nothing
  // useful to show. Hindi always appears so there is somewhere to type a
  // first custom spelling even when the beam returned nothing at all.
  const withVariants = LANGS.filter(l => ((k.variants || {})[l] || []).length);
  const shown = withVariants.length ? withVariants
    : [LANGS.includes(PRIMARY_LANG) ? PRIMARY_LANG : LANGS[0]].filter(Boolean);
  if (!shown.length) return "";
  const primary = shown.includes(PRIMARY_LANG) ? PRIMARY_LANG : shown[0];
  const others = shown.filter(l => l !== primary);
  const open = langsOpen.has(String(k.id));
  if (!others.length) return langBlock(k, primary);
  // The names of the hidden languages ride on the button: "18 other
  // languages" says how much is behind it, the list says whether the one
  // being looked for is in there at all.
  const names = others.slice(0, 4).join(", ") + (others.length > 4 ? ", …" : "");
  return `
    ${langBlock(k, primary)}
    <button type="button" class="lang-toggle${open ? " open" : ""}" data-kid="${k.id}"
            aria-expanded="${open ? "true" : "false"}">
      <span class="chev">&#9662;</span>
      ${open ? "Hide" : "Show"} spellings in ${others.length} other language${others.length === 1 ? "" : "s"}
      <span class="faint">${esc(names)}</span>
    </button>
    <div class="other-langs${open ? "" : " hidden"}" data-kid="${k.id}">
      ${others.map(l => langBlock(k, l)).join("")}
    </div>`;
}

function keywordRow(k) {
  const created = (k.created_at || "").slice(0, 16);
  const children = k.children || [];
  const countLabel = `${k.variant_count} variants${children.length ? ` · ${children.length} sub` : ""}`;
  const open = rowsOpen.has(String(k.id));
  return `
    <tr data-id="${k.id}">
      <td><strong>${esc(k.keyword)}</strong>${k.whole_word ? `<span class="ww-tag" title="Matches only as a whole word">whole word</span>` : ""}</td>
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
          <span class="kwp-title">Spellings for <b>${esc(k.keyword)}</b></span>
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
          Whole word only (suffix forms like मोदीजी stop matching)
        </label>
        ${variantSection(k)}
        <div class="sub-keywords">
          <div class="section-label" title="Alternate romanizations (rupaye for rupai) — each gets its own transliterations; alerts count under this keyword">Sub-keywords</div>
          ${children.map(c => `
            <div class="sub-keyword" data-kid="${c.id}">
              <div class="subkw-head">
                <strong>${esc(c.keyword)}</strong>
                <span class="muted">${c.variant_count} variants</span>
                <button class="btn danger-ghost subkw-del" style="padding:2px 8px;">Remove</button>
              </div>
              ${variantSection(c)}
            </div>`).join("")}
          <input class="input chip-add-input subkw-add-input" placeholder="+ add sub-keyword (e.g. rupaye for rupai)"
                 title="A different romanization of the same word — transliterated into every language the archive holds; its alerts show under this keyword">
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
  document.getElementById("strip-count").textContent = `${rows.length} keywords`;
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

    /* Show/hide the languages other than the primary one. Bound per panel,
       and covering the sub-keywords' toggles inside it too — each carries
       its own keyword id, so they open independently. */
    vrow.querySelectorAll(".lang-toggle").forEach(btn => {
      btn.addEventListener("click", () => {
        const kid = String(btn.dataset.kid);
        const box = vrow.querySelector(`.other-langs[data-kid="${kid}"]`);
        const open = !langsOpen.has(kid);
        if (open) langsOpen.add(kid); else langsOpen.delete(kid);
        box.classList.toggle("hidden", !open);
        btn.classList.toggle("open", open);
        btn.setAttribute("aria-expanded", open ? "true" : "false");
        // Only the verb changes; the count and the language list do not.
        btn.childNodes.forEach(n => {
          if (n.nodeType === 3 && n.textContent.includes("spellings in")) {
            n.textContent = n.textContent.replace(open ? "Show" : "Hide",
                                                  open ? "Hide" : "Show");
          }
        });
      });
    });

    vrow.querySelector(".kw-wholeword").addEventListener("change", async e => {
      try {
        await apiPatch(`/api/dash/keywords/${id}`, { whole_word: e.target.checked });
        toast(`Whole-word matching ${e.target.checked ? "on" : "off"} — applies to new matches`, "ok");
      } catch (err) { toast(`Update failed: ${err.message}`, "error"); }
    });

    /* Spelling chips — data-kid on the chip group routes to root or child. */
    vrow.querySelectorAll(".chip-x").forEach(x => x.addEventListener("click", async () => {
      const chip = x.closest(".variant-chip");
      const group = chip.closest(".variant-chips");
      const variant = chip.dataset.variant;
      if (!confirm(`Remove spelling “${variant}” and any alerts it produced?`)) return;
      try {
        const res = await apiDelete(`/api/dash/keywords/${group.dataset.kid}/variants`,
                                    { language: group.dataset.lang, variant });
        toast(`Removed “${variant}” (${res.alerts_removed} alerts cleaned)`, "ok");
        loadKeywords();
      } catch (e) { toast(`Remove failed: ${e.message}`, "error"); }
    }));
    vrow.querySelectorAll(".variant-chips .chip-add-input").forEach(inp => inp.addEventListener("keydown", async e => {
      if (e.key !== "Enter") return;
      const variant = inp.value.trim();
      if (!variant) return;
      const group = inp.closest(".variant-chips");
      try {
        await apiPost(`/api/dash/keywords/${group.dataset.kid}/variants`,
                      { language: inp.dataset.lang, variant });
        toast(`Added spelling “${variant}” — matching past broadcasts…`, "ok");
        loadKeywords();
      } catch (err) { toast(`Add failed: ${err.message}`, "error"); }
    }));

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
    const relAdd = vrow.querySelector(".subkw-add-input");
    relAdd.addEventListener("keydown", async e => {
      if (e.key !== "Enter") return;
      const keyword = relAdd.value.trim();
      if (!keyword) return;
      relAdd.disabled = true;
      try {
        const res = await apiPost("/api/dash/keywords", { keyword, parent_id: parseInt(id, 10) });
        toast(`Added sub-keyword “${keyword}” — ${res.variant_count} variants (${res.translit_source})`, "ok");
        loadKeywords(id);
      } catch (err) { toast(`Add failed: ${err.message}`, "error"); }
      finally { relAdd.disabled = false; }
    });

    /* Corpus suggestions */
    const sug = vrow.querySelector(".kw-suggest");
    sug.querySelector(".kw-suggest-btn").addEventListener("click", () => {
      suggestOpen.add(id);
      fetchSuggestions(id, sug);
    });
  });
}

document.getElementById("kw-add").addEventListener("click", async () => {
  const input = document.getElementById("kw-input");
  const keyword = input.value.trim();
  if (!keyword) { toast("Enter a keyword first", "error"); return; }
  const btn = document.getElementById("kw-add");
  const status = document.getElementById("kw-add-status");
  btn.disabled = true;
  status.textContent = "Transliterating…";
  try {
    const res = await apiPost("/api/dash/keywords", {
      keyword, severity: document.getElementById("kw-severity").value,
      whole_word: document.getElementById("kw-wholeword").checked,
    });
    input.value = "";
    toast(`Added “${keyword}” — ${res.variant_count} variants (${res.translit_source})`, "ok");
    suggestOpen.add(String(res.id));   // auto-open corpus suggestions
    loadKeywords(res.id);
  } catch (e) {
    toast(`Add failed: ${e.message}`, "error");
  } finally {
    btn.disabled = false;
    status.textContent = "";
  }
});
document.getElementById("kw-input").addEventListener("keydown", e => {
  if (e.key === "Enter") document.getElementById("kw-add").click();
});
document.getElementById("kw-search").addEventListener("input", e => {
  filterText = e.target.value;
  render();
});
document.getElementById("kw-collapse-all").addEventListener("click", () => {
  rowsOpen.clear();
  langsOpen.clear();
  render();
});

rememberControl("kw-search", v => { filterText = v; });

/* Languages first: the renderer reads LANGS at call time, so fetching after
   it would paint the fallback four and leave them there. */
loadLanguages().then(loadKeywords);
