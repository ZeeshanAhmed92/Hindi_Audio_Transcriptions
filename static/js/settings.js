/* Settings page: Channels + Keywords tabs. */

/* Filled from /api/dash/languages before the first render, so both the
   keyword variant chips and the channel ASR dropdown always match the
   checkpoints actually installed. These were hard-coded to four languages,
   which meant a keyword whose variants WERE stored for 16 languages only
   ever showed 4 of them, and a channel could not be set to Marathi at all.

   The literals below are only a fallback for the API being unreachable —
   the four that predate the multi-language work, so the page degrades to
   its old behaviour instead of rendering nothing. */
let LANGS = ["hindi", "kannada", "tamil", "telugu"];
/* Channel ASR languages: english is transcribed by the separate Parakeet
   service, so it belongs in the channel dropdown but has no Indic variant
   chips (english keyword matching is not implemented). */
let CHAN_LANGS = [...LANGS, "english"];

async function loadLanguages() {
  try {
    const d = await apiGet("/api/dash/languages");
    const all = (d.languages || []).filter(l => l.available);
    if (!all.length) return;
    CHAN_LANGS = all.map(l => l.name);
    // Variant chips are for the transliterated Indic forms only — english
    // has no transliteration and would render an empty section forever.
    LANGS = all.filter(l => l.engine !== "parakeet").map(l => l.name);
  } catch (e) { /* keep the fallback above */ }
}

/* ---------------- tabs ---------------- */
document.querySelectorAll(".tabs button").forEach(b => {
  b.addEventListener("click", () => {
    document.querySelectorAll(".tabs button").forEach(x => x.classList.toggle("active", x === b));
    document.getElementById("tab-channels").classList.toggle("hidden", b.dataset.tab !== "channels");
    document.getElementById("tab-keywords").classList.toggle("hidden", b.dataset.tab !== "keywords");
  });
});

/* ---------------- channels ---------------- */
async function loadChannels() {
  const body = document.getElementById("channels-body");
  try {
    const { recorder_ok, channels } = await apiGet("/api/dash/channels");
    document.getElementById("recorder-status").innerHTML = recorder_ok
      ? `<span style="color:var(--low)">● Recorder connected</span>`
      : `<span style="color:var(--high)">● Recorder unreachable — showing cached channels</span>`;
    if (!channels.length) {
      body.innerHTML = `<td colspan="6" class="tbl-empty">No channels. Create sources in the recorder first.</td>`;
      return;
    }
    body.innerHTML = channels.map(c => `
      <tr data-slug="${esc(c.slug)}">
        <td><div class="cell-channel">
          ${chanLogo(c.slug, c.name)}
          <div class="chan-name">${esc(c.name)}<span class="sub">${esc(c.slug)}</span></div>
        </div></td>
        <td><span class="${c.state === "running" ? "" : "muted"}">${esc(c.state || "—")}</span></td>
        <td>${c.wav_export ? `<span class="tag">WAV</span>` : `<span class="faint">—</span>`}</td>
        <td>
          <select class="input chan-lang">
            ${CHAN_LANGS.map(l => `<option value="${l}" ${l === c.language ? "selected" : ""}>${l[0].toUpperCase() + l.slice(1)}</option>`).join("")}
          </select>
        </td>
        <td>
          <label class="switch">
            <input type="checkbox" class="chan-enabled" ${c.enabled ? "checked" : ""}>
            <span class="track"></span>
          </label>
        </td>
        <td class="faint" style="word-break:break-all; font-size:11px;">${esc(c.url || "")}</td>
      </tr>`).join("");

    body.querySelectorAll("tr").forEach(tr => {
      const slug = tr.dataset.slug;
      const save = async () => {
        try {
          const res = await apiPost(`/api/dash/channels/${encodeURIComponent(slug)}`, {
            language: tr.querySelector(".chan-lang").value,
            enabled: tr.querySelector(".chan-enabled").checked,
          });
          toast(`Saved ${slug}` + (res.wav_export_set === false ? " (recorder unreachable — WAV export not enabled)" : ""), "ok");
        } catch (e) { toast(`Save failed: ${e.message}`, "error"); }
      };
      tr.querySelector(".chan-lang").addEventListener("change", save);
      tr.querySelector(".chan-enabled").addEventListener("change", save);
    });
  } catch (e) {
    body.innerHTML = `<td colspan="6" class="tbl-empty">Failed to load: ${esc(e.message)}</td>`;
  }
}

/* ---------------- keywords ---------------- */
const SEV_LABEL = s => s[0].toUpperCase() + s.slice(1);

/* Root ids whose corpus-suggestions panel is open — re-fetched after every
   list reload so accepting one suggestion doesn't close the panel. */
const suggestOpen = new Set();

/* Per-language variant chips + add-spelling input for one keyword (root or
   sub-keyword); data-kid routes chip actions to the right keyword. */
function variantSection(k) {
  // Only languages that actually produced a spelling. With 22 installed,
  // rendering every one would bury the 16 real sections under empty ones —
  // and a language the transliterator cannot spell this word in has nothing
  // useful to show. Hindi always appears so there is somewhere to type a
  // first custom spelling even when the beam returned nothing at all.
  const withVariants = LANGS.filter(l => ((k.variants || {})[l] || []).length);
  const shown = withVariants.length ? withVariants
    : [LANGS.includes("hindi") ? "hindi" : LANGS[0]].filter(Boolean);
  return shown.map(l => {
    const vs = (k.variants || {})[l] || [];
    return `<div class="lang-label">${l}</div>
            <div class="variant-chips" data-lang="${l}" data-kid="${k.id}">
              ${vs.map(v => `<span class="variant-chip${v.custom ? " custom" : ""}" data-variant="${esc(v.variant)}">${esc(v.variant)}<button class="chip-x" title="Remove this spelling (and its alerts)">&times;</button></span>`).join("")}
              <input class="input chip-add-input" data-lang="${l}" placeholder="+ add spelling" title="Add a spelling seen in transcripts that the generator missed (e.g. ट्रमप)">
            </div>`;
  }).join("");
}

function keywordRow(k) {
  const created = (k.created_at || "").slice(0, 16);
  const children = k.children || [];
  const countLabel = `${k.variant_count} variants${children.length ? ` · ${children.length} sub` : ""}`;
  return `
    <tr data-id="${k.id}">
      <td><strong>${esc(k.keyword)}</strong>${k.whole_word ? `<span class="ww-tag" title="Matches only as a whole word">whole word</span>` : ""}</td>
      <td>
        <select class="input kw-sev" style="min-height:28px;padding:3px 8px;">
          ${["high", "medium", "low"].map(s => `<option value="${s}" ${s === k.severity ? "selected" : ""}>${SEV_LABEL(s)}</option>`).join("")}
        </select>
      </td>
      <td><a href="#" class="kw-expand">${countLabel}</a></td>
      <td class="muted">${esc(created)}</td>
      <td>
        <label class="switch">
          <input type="checkbox" class="kw-enabled" ${k.enabled ? "checked" : ""}>
          <span class="track"></span>
        </label>
      </td>
      <td><button class="btn danger-ghost kw-del" style="padding:4px 10px;">Delete</button></td>
    </tr>
    <tr class="kw-variants hidden" data-for="${k.id}">
      <td colspan="6" style="background:var(--surface-2);">
        <label class="ww-toggle" title="Match only when the word stands alone — e.g. 'part' without also catching पार्टी">
          <input type="checkbox" class="kw-wholeword" ${k.whole_word ? "checked" : ""}>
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
      <div class="lang-label">${l}</div>
      <div class="variant-chips">
        ${d[l].map(s => `
          <span class="suggest-chip" data-lang="${l}" data-word="${esc(s.word)}" title="Seen in ${s.count} segment${s.count === 1 ? "" : "s"}">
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

async function loadKeywords(openId) {
  const body = document.getElementById("keywords-body");
  const open = new Set([...body.querySelectorAll(".kw-variants:not(.hidden)")].map(r => r.dataset.for));
  if (openId) open.add(String(openId));
  try {
    const kws = await apiGet("/api/dash/keywords");
    if (!kws.length) {
      body.innerHTML = `<td colspan="6" class="tbl-empty">No keywords yet — add one above.</td>`;
      return;
    }
    body.innerHTML = kws.map(keywordRow).join("");
    bindKeywordRows(body);
    open.forEach(id => body.querySelector(`.kw-variants[data-for="${id}"]`)?.classList.remove("hidden"));
    suggestOpen.forEach(id => {
      const cont = body.querySelector(`.kw-suggest[data-kid="${id}"]`);
      if (cont && open.has(String(id))) fetchSuggestions(id, cont);
      else suggestOpen.delete(id);
    });
  } catch (e) {
    body.innerHTML = `<td colspan="6" class="tbl-empty">Failed to load: ${esc(e.message)}</td>`;
  }
}

function bindKeywordRows(body) {
  body.querySelectorAll("tr[data-id]").forEach(tr => {
    const id = tr.dataset.id;
    tr.querySelector(".kw-expand").addEventListener("click", e => {
      e.preventDefault();
      body.querySelector(`.kw-variants[data-for="${id}"]`).classList.toggle("hidden");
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
        loadKeywords();
      } catch (e) { toast(`Delete failed: ${e.message}`, "error"); }
    });

    const vrow = body.querySelector(`.kw-variants[data-for="${id}"]`);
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

/* Languages first: both renderers read LANGS/CHAN_LANGS at call time, so
   fetching after them would paint the fallback four and leave it there. */
loadLanguages().then(() => { loadChannels(); loadKeywords(); });
