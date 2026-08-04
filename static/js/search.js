/* Search page: on-demand keyword search across ALL transcripts.
   Multi-term OR search: each chip is a term (roman terms are transliterated,
   native-script terms match as typed); a suggestion strip offers fuzzy-close
   corpus words to add as extra chips. */

let state = { page: 1, pageSize: 10, total: 0, variants: [] };
let bar;
let suggestSeq = 0;

function resultRow(r) {
  const air = fmtAir(r.air_time);
  return `
    <tr data-seg="${r.segment_id}">
      <td class="cell-time">${air.time12}<span class="sub">${air.dateStr}</span></td>
      <td><div class="alert-text">${highlight(r.text, state.variants)}</div></td>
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
  try {
    const d = await apiGet(`/api/dash/search?${params}`);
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
      body.innerHTML = `<tr><td colspan="5" class="tbl-empty">No matches for “${esc(terms.join('”, “'))}”.</td></tr>`;
    } else {
      body.innerHTML = d.rows.map(resultRow).join("");
      document.querySelectorAll("#search-body tr[data-seg]").forEach(tr => {
        tr.addEventListener("click", () => {
          document.querySelectorAll("#search-body tr").forEach(x => x.classList.toggle("selected", x === tr));
          Player.open(tr.dataset.seg, { variants: state.variants, title: "PREVIEW" });
        });
      });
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
    body.innerHTML = `<tr><td colspan="5" class="tbl-empty">Search failed: ${esc(e.message)}</td></tr>`;
  }
}

document.addEventListener("DOMContentLoaded", () => {
  bar = makeFilterBar(document.getElementById("filterbar"), {
    dateRange: true, channels: true,
    searchChips: "Search any keyword…", severity: true,
    onChange: () => { state.page = 1; load(); },
  });
  document.getElementById("page-size").addEventListener("change", e => {
    state.pageSize = parseInt(e.target.value, 10); state.page = 1; load();
  });
});
