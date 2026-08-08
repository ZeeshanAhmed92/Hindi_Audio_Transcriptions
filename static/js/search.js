/* Search page: on-demand keyword search across ALL transcripts.
   Multi-term OR search: each chip is a term (roman terms are transliterated,
   native-script terms match as typed); a suggestion strip offers fuzzy-close
   corpus words to add as extra chips. */

let state = { page: 1, pageSize: 10, total: 0, variants: [] };
let bar;
let suggestSeq = 0;
let romanSeq = 0;
/* Every redraw of the table is numbered and only the newest may write to it.
   A search's latency is wildly uneven — a warm term answers in milliseconds, a
   cold one waits on the transliteration service and a vocabulary scan — so two
   requests started a moment apart routinely come back out of order, and the
   slower, older answer used to land last and win. That is the "sometimes I get
   results, sometimes I don't, and retyping fixes it" that had nothing to do
   with the query. */
let loadSeq = 0;

/* Rows arrive exact-spellings-first, then progressively looser ones, and only
   air-time-descending WITHIN each of those groups. Without a marker the date
   column looks broken where the groups meet — 24 Jul, 24 Jul, 7 Aug — so the
   change of group is announced. Band 0 needs no label: it is what was typed. */
const BAND_LABEL = { 1: "Close spellings", 2: "Distant spellings" };

function bandRow(band, terms) {
  return `<tr class="band-sep"><td colspan="5">${esc(BAND_LABEL[band] || "Other spellings")}
    of “${esc(terms.join("”, “"))}”</td></tr>`;
}

function resultRow(r) {
  const air = fmtAir(r.air_time);
  // display_text brackets each corrected word with the spelling it replaced
  // (जीशान (जिशान)). Matching runs on it too, so a bracketed original that a
  // variant happens to hit is highlighted like any other word on screen.
  const txt = r.display_text || r.text;
  const words = matchedWords(txt, state.variants);
  // The words are shown in the transcript's own script immediately and grow
  // their roman reading a moment later (fillRoman) — the readings come from a
  // model, and blocking the results on it would make every search feel slow.
  return `
    <tr data-seg="${r.segment_id}">
      <td class="cell-time">${air.time12}<span class="sub">${air.dateStr}</span></td>
      <td><div class="alert-text">${highlight(txt, state.variants)}</div>
        ${words.length ? `<div class="kw-row roman-row" data-seg="${r.segment_id}">Matched:
          ${words.map(w => romanTag(w)).join("")}</div>` : ""}</td>
      <td><div class="cell-channel">
        ${chanLogo(r.channel_slug, r.channel_name)}
        <div class="chan-name">${esc(r.channel_name)}<span class="sub">${esc(r.language)}</span></div>
      </div></td>
      <td class="muted mono">${fmtDur(r.duration_sec)}</td>
      <td><div class="cell-actions">
        <button class="play-btn" title="Play">&#9654;</button>
      </div></td>
    </tr>`;
}

/* Fill in the roman readings once the rows are on screen. One request per
   language present on the page, not one per row: the same names repeat across
   results and the service takes the whole batch in one call. */
async function fillRoman(rows) {
  const seq = ++romanSeq;
  const byLang = new Map();
  for (const r of rows) {
    const words = matchedWords(r.display_text || r.text, state.variants);
    if (!words.length) continue;
    const lang = r.language || "";
    if (!byLang.has(lang)) byLang.set(lang, new Set());
    words.forEach(w => byLang.get(lang).add(w));
  }
  for (const [lang, words] of byLang) {
    const map = await romanize([...words], lang);
    if (seq !== romanSeq) return;      // a newer search already redrew the table
    for (const r of rows) {
      if ((r.language || "") !== lang) continue;
      const cell = document.querySelector(
        `#search-body .roman-row[data-seg="${r.segment_id}"]`);
      if (!cell) continue;
      cell.innerHTML = "Matched: " + matchedWords(r.display_text || r.text, state.variants)
        .map(w => romanTag(w, map[w])).join("");
    }
  }
}

async function loadSuggestions(terms) {
  const strip = document.getElementById("suggest-strip");
  const seq = ++suggestSeq;
  if (!terms.length) { strip.classList.add("hidden"); strip.innerHTML = ""; return; }
  const p = new URLSearchParams();
  terms.forEach(t => p.append("q", t));
  try {
    const d = await apiGet(`/api/dash/search/suggest?${p}`);
    if (seq !== suggestSeq) return; // terms changed while fetching
    if (!d.suggestions.length) { strip.classList.add("hidden"); strip.innerHTML = ""; return; }
    // Chips arrive closest-first. The title carries the edit distance so a
    // near-identical rare word (सीडीए for GDA, 1 segment) reads as a likely
    // misrecognition rather than as the least important thing on the strip.
    strip.innerHTML = `<span class="suggest-label">Also in transcripts:</span>` +
      d.suggestions.map(s => `
        <button class="suggest-chip" data-w="${esc(s.word)}"
                title="Add to search — ${s.distance} character${s.distance === 1 ? "" : "s"} different, ${s.count} segment${s.count === 1 ? "" : "s"}">
          ${esc(s.word)}<span class="s-count">${s.count}</span>
        </button>`).join("");
    strip.classList.remove("hidden");
    strip.querySelectorAll(".suggest-chip").forEach(b =>
      b.addEventListener("click", () => bar.addTerm(b.dataset.w)));
  } catch (e) {
    if (seq === suggestSeq) { strip.classList.add("hidden"); strip.innerHTML = ""; }
  }
}

async function load() {
  const body = document.getElementById("search-body");
  const st = bar.getState();
  const terms = st.terms || [];
  if (!terms.length) {
    body.innerHTML = `<tr><td colspan="5" class="tbl-empty">Type a word above to search all transcripts — Enter adds it as a chip, so you can search several words at once.
      English queries are automatically transliterated into Hindi, Kannada, Tamil and Telugu.</td></tr>`;
    document.getElementById("search-count").textContent = "";
    document.getElementById("strip-count").textContent = "SEARCH RESULTS";
    document.getElementById("variant-note").textContent = "";
    document.getElementById("pager").innerHTML = "";
    document.getElementById("range-label").textContent = "";
    loadSuggestions([]);
    return;
  }
  body.innerHTML = `<tr><td colspan="5" class="tbl-empty">Searching…</td></tr>`;
  const params = filterParams(st, { page: state.page, page_size: state.pageSize });
  const seq = ++loadSeq;
  try {
    const d = await apiGet(`/api/dash/search?${params}`);
    if (seq !== loadSeq) return;      // a newer search is already on screen
    state.total = d.total;
    state.variants = d.variants || [];
    document.getElementById("search-count").textContent = `${d.total} results found`;
    document.getElementById("strip-count").textContent = `${d.total} RESULTS`;
    const shown = state.variants.slice(0, 10).join(" · ");
    let note = state.variants.length
      ? `Searched as: ${shown}${state.variants.length > 10 ? " …" : ""}` : "";
    // Tier-3 hits are approximate, so say so with the score — an operator
    // reading these rows must know they are not literal transcript matches.
    const fuzzy = (d.terms || []).filter(t => t.match_tier === "fuzzy");
    if (fuzzy.length) {
      note += `  ·  no exact match for ${fuzzy.map(t =>
        `“${t.term}” → ${t.fuzzy_variants.join(", ")} (${t.match_score}% similar)`
      ).join("; ")}`;
    }
    document.getElementById("variant-note").textContent = note;
    if (!d.rows.length) {
      // Severity is a property of an ALERT, and most transcript hits never
      // raised one — so say that, rather than leaving the operator to think
      // the term itself found nothing.
      const sevNote = (st.severities || []).length
        ? ` No hit also raised a ${st.severities.join(" / ")} alert — clear the
            Severity chips to search the transcripts themselves.`
        : "";
      body.innerHTML = `<tr><td colspan="5" class="tbl-empty">No matches for “${
        esc(terms.join('”, “'))}”.${esc(sevNote)}</td></tr>`;
    } else {
      // Only when the results actually split across groups. A search whose
      // every hit reads the same way is just newest-first, and labelling the
      // one group it is all of would say nothing — सरकार reads "sarkaar"
      // rather than "sarkar", so every row of it sits in "close" together.
      const grouped = Object.keys(d.bands || {}).length > 1;
      // A page that STARTS inside a looser group is labelled too — otherwise
      // paging straight to page 5 shows the loose matches with no sign of it.
      let prevBand = 0;
      body.innerHTML = d.rows.map((r, i) => {
        const band = r.match_band || 0;
        const sep = grouped && (i === 0 ? band > 0 : band !== prevBand)
          ? bandRow(band, terms) : "";
        prevBand = band;
        return sep + resultRow(r);
      }).join("");
      document.querySelectorAll("#search-body tr[data-seg]").forEach(tr => {
        tr.addEventListener("click", () => {
          document.querySelectorAll("#search-body tr").forEach(x => x.classList.toggle("selected", x === tr));
          Player.open(tr.dataset.seg, { variants: state.variants, title: "PREVIEW" });
        });
      });
      fillRoman(d.rows);
    }
    renderPager(document.getElementById("pager"), {
      page: state.page, total: d.total, pageSize: state.pageSize,
      onPage: p => { state.page = p; load(); },
    });
    const lo = d.total === 0 ? 0 : (state.page - 1) * state.pageSize + 1;
    const hi = Math.min(state.page * state.pageSize, d.total);
    document.getElementById("range-label").textContent = `${lo} – ${hi} of ${d.total}`;
    loadSuggestions(terms);
  } catch (e) {
    // A stale request's failure must not replace a newer request's results.
    if (seq !== loadSeq) return;
    body.innerHTML = `<tr><td colspan="5" class="tbl-empty">Search failed: ${esc(e.message)}</td></tr>`;
  }
}

document.addEventListener("DOMContentLoaded", () => {
  bar = makeFilterBar(document.getElementById("filterbar"), {
    dateRange: true, channels: true,
    // "optional": a search hit need not be an alert at all, so severity
    // starts unset and only narrows once picked.
    searchChips: "Search any keyword…", severity: "optional",
    onChange: () => { state.page = 1; load(); },
  });
  document.getElementById("page-size").addEventListener("change", e => {
    state.pageSize = parseInt(e.target.value, 10); state.page = 1; load();
  });
});
