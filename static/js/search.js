/* Search page: on-demand keyword search across ALL transcripts.
   Multi-term OR search: each chip is a term (roman terms are transliterated,
   native-script terms match as typed). */

let state = { pageSize: 100, total: 0, matched: 0, variants: [],
              shown: 0, prevBand: 0, grouped: false, asked: [],
              bandLabels: null, busy: false, done: false, autoFrom: 0,
              collapse: true };
let bar;
let suggestSeq = 0;

/* Rows fetched automatically before the operator has to ask for more.

   Counted in ROWS, not batches, because the two costs this trades between
   are both per-row. The server side has stopped mattering: it builds the
   match set once per search and every batch after the first is a lookup by
   primary key — measured at 5 ms whether it is the second hundred rows or
   the hundred-and-fifty-thousandth. What is left is the browser, which has
   to lay out every row that arrives, so the cap is on how much table a
   search may build without being asked. */
const AUTO_ROWS = 500;
/* Rows per automatic continuation request. The operator's "Rows per batch"
   sets how much table the FIRST answer paints, which is a readability
   choice; it should not also decide how many round trips the silent
   backfill takes. At the default 10 it took fifty of them to reach
   AUTO_ROWS, one after another because batches must not interleave — and
   every one of those waits is round-trip latency, not work. */
const AUTO_BATCH = 100;

/* The automatic budget, which is AUTO_ROWS or the operator's batch — whichever
   is larger. Asking for 1000 rows a batch and then being backfilled to 500 is
   a contradiction, and without the max the first paint would already exceed
   the budget while the do-while below still went and fetched one more batch
   on top of it. */
function autoBudget() {
  return Math.max(AUTO_ROWS, state.pageSize);
}

/* Request parameters this page adds to the shared filter state. `collapse=0`
   asks for every matching segment; anything else leaves the server on its
   default fold window. */
function searchExtras(extra) {
  return Object.assign({ page_size: state.pageSize },
                       state.collapse ? {} : { collapse: 0 }, extra);
}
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

/* The server may name the group itself (`band_labels`), and when it does that
   name wins: band 1 means "a close reading of what you typed" for a chip and
   "matched a sub-keyword, not the parent" for a saved keyword, and only the
   server knows which mechanism put a row there. */
function bandRow(band, asked, labels) {
  const named = labels && labels[band];
  if (named) return `<tr class="band-sep"><td colspan="4">${esc(named)}</td></tr>`;
  return `<tr class="band-sep"><td colspan="4">${esc(BAND_LABEL[band] || "Other spellings")}
    of “${esc(asked.join("”, “"))}”</td></tr>`;
}

/* The "Matched:" strip is back, and now carries ONLY the roman reading.
   It was dropped once on the argument that it said nothing the highlight in
   the sentence above it did not already show — which holds only for a reader
   who can read the script. The operators here work in English: a highlighted
   मोदी tells them where to look but not what was found, so the reading IS the
   information. It costs one request per language per batch, issued after the
   rows are painted rather than before. */
function resultRow(r) {
  const air = fmtAir(r.air_time);
  // display_text brackets each corrected word with the spelling it replaced
  // (जीशान (जिशान)). Matching runs on it too, so a bracketed original that a
  // variant happens to hit is highlighted like any other word on screen.
  const txt = String(r.display_text || r.text || "");
  // Scanned ONCE. The sentence's highlight and the "Matched:" strip under it
  // are two readings of the same spans, and a search carrying hundreds of
  // spellings paid for that scan twice on every row of a 500-row table.
  // `apart` means the row was reached by proximity rather than by the phrase
  // (see matchRangesLoose): the words are here, not next to each other, and
  // the highlight is of the words. Left unsaid it looks like a false positive.
  const { ranges, apart } = matchRangesLoose(txt, state.variants);
  const apartTag = apart
    ? `<span class="apart-tag" title="These words appear in this segment but not next to each other — the loosest way a search matches.">words found apart</span>`
    : "";
  // What this row stands in for. A continuous mention is one row now, and the
  // count is how the operator knows it was a run and not a single utterance —
  // folded rows are summarised, never hidden.
  const fold = r.folded > 0
    ? `<span class="fold-tag" title="This channel matched in ${r.folded} more chunk${
         r.folded === 1 ? "" : "s"} within the next couple of minutes — one continuous mention">+${r.folded}</span>`
    : "";
  return `
    <tr data-seg="${r.segment_id}">
      <td class="cell-time">${air.time12}<span class="sub">${air.dateStr}</span>${fold}</td>
      <td>
        <div class="alert-text">${markRanges(txt, ranges)}${apartTag}</div>
        ${matchedRowFrom(wordsFromRanges(txt, ranges), r.language)}
      </td>
      <td><div class="cell-channel">
        ${chanLogo(r.channel_slug, r.channel_name)}
        <div class="chan-name">${esc(r.channel_name)}<span class="sub">${esc(r.language)}</span></div>
      </div></td>
      <td><div class="cell-actions">
        <button class="play-btn" title="Play">&#9654;</button>
      </div></td>
    </tr>`;
}

async function load() {
  const body = document.getElementById("search-body");
  const st = bar.getState();
  const terms = st.terms || [];
  // A saved keyword is a search on its own — it carries the spellings that
  // were worked out when it was created, so it needs no typed word beside it.
  const kws = st.keywords || [];
  if (!terms.length && !kws.length) {
    // No list of languages here. There was one, naming four, and it went out
    // of date the moment a fifth was transcribed: a roman term is spelled into
    // every language the archive actually holds (_present_languages), which is
    // nine today and changes with the channel list. What a search resolved to
    // is reported per search, under the results, where it is always true.
    body.innerHTML = `<tr><td colspan="4" class="tbl-empty">Type a word above to search all transcripts — Enter adds it as a chip, so you can search several words at once.
      Or pick a saved keyword, which searches it together with its sub-keywords.</td></tr>`;
    document.getElementById("search-count").textContent = "";
    document.getElementById("strip-count").textContent = "Search results";
    document.getElementById("variant-note").textContent = "";
    document.getElementById("pager").innerHTML = "";
    document.getElementById("range-label").textContent = "";
    return;
  }
  body.innerHTML = `<tr><td colspan="4" class="tbl-empty">Searching…</td></tr>`;
  // Every search starts the table over: batches only ever append to the
  // search that asked for them.
  state.shown = 0;
  state.prevBand = 0;
  state.done = false;
  state.autoFrom = 0;
  const params = filterParams(st, searchExtras({ page: 1 }));
  const seq = ++loadSeq;
  try {
    const d = await apiGet(`/api/dash/search?${params}`);
    if (seq !== loadSeq) return;      // a newer search is already on screen
    state.total = d.total;
    state.matched = d.matched_segments || d.total;
    state.shown = (d.rows || []).length;
    state.variants = d.variants || [];
    // Two numbers, and the difference between them is the whole point of the
    // grouping: how many moments to look at, out of how many segments matched.
    const folded = state.matched - state.total;
    document.getElementById("search-count").textContent =
      `${d.total.toLocaleString()} results found`;
    document.getElementById("strip-count").textContent =
      folded > 0 ? `${d.total.toLocaleString()} results · ${
        folded.toLocaleString()} repeats grouped`
      : `${d.total.toLocaleString()} results`;
    // Report the spellings the archive actually HAS, not the ones generated
    // for it. A roman term is spelled into every language the archive
    // contains — nine of them — but the generated list arrives in alphabetical
    // language order, so the ten shown here were all Assamese and Bengali
    // (0.1% of the archive between them) and Hindi's first spelling was 67th.
    // That reads as "it only transliterated into one language", and the wrong
    // one. matched_variants is corpus-ordered and only contains spellings that
    // exist, so ten of it is ten useful facts. Falls back to the old list when
    // nothing matched, which is when knowing what was TRIED is the point.
    const reported = (d.matched_variants || []).length
      ? d.matched_variants : state.variants;
    const shown = reported.slice(0, 10).join(" · ");
    let note = reported.length
      ? `Searched as: ${shown}${reported.length > 10 ? " …" : ""}` : "";
    // The one failure that looks exactly like "this word is not in the
    // archive": with the transliteration service down the term is spelled by
    // a mechanical rule instead of the model, and those spellings match
    // almost nothing. The server has always reported it; nothing showed it.
    const degraded = d.translit_source === "rule-based";
    // Tier-3 hits are approximate, so say so with the score — an operator
    // reading these rows must know they are not literal transcript matches.
    const fuzzy = (d.terms || []).filter(t => t.match_tier === "fuzzy");
    if (fuzzy.length) {
      note += `  ·  no exact match for ${fuzzy.map(t =>
        `“${t.term}” → ${t.fuzzy_variants.join(", ")} (${t.match_score}% similar)`
      ).join("; ")}`;
    }
    // Spellings searched IN ADDITION to an exact hit. A different sentence
    // from the one above it: nothing failed, the archive simply also spells
    // the word another way, and those rows sit below under "Distant
    // spellings". Without this the extra rows look like the search drifting.
    const also = (d.terms || []).filter(t => (t.also_fuzzy || []).length);
    if (also.length) {
      note += `  ·  also searching ${also.map(t =>
        `${t.also_fuzzy.join(", ")} (${t.also_score}% similar to “${t.term}”)`
      ).join("; ")}`;
    }
    // Say what a NOT removed. Without this the operator has no way to tell an
    // exclusion that worked from one the parser quietly ignored.
    if ((d.excluded_variants || []).length) {
      note += `  ·  excluding: ${d.excluded_variants.slice(0, 6).join(", ")}${
        d.excluded_variants.length > 6 ? " …" : ""}`;
    }
    const noteEl = document.getElementById("variant-note");
    noteEl.classList.toggle("warn", degraded);
    if (degraded) {
      // Not an error in the search — a report that these particular results
      // were assembled from mechanical spellings. It clears itself: a
      // degraded resolution is deliberately never cached, and the client
      // backs off for 30 s after a failed call, so running the search again
      // shortly is the whole fix. Say that, and offer the button.
      noteEl.innerHTML = esc(
        `Transliteration service did not answer, so “${terms.join("”, “")}” `
        + `was spelled by rule instead of by the model — these results are `
        + `incomplete. Search again in a moment. `) +
        `<button id="retry-search" class="link-btn">Retry</button>`;
      noteEl.querySelector("#retry-search").addEventListener("click", load);
    } else {
      noteEl.textContent = note;
    }
    if (d.query_error) {
      body.innerHTML = `<tr><td colspan="4" class="tbl-empty">${esc(d.query_error)}.<br>
        Use <b>AND</b>, <b>OR</b>, <b>NOT</b> in capitals, "quoted phrases" and ( ) —
        for example <span class="mono">Tech Mahindra OR "Tech M"</span>.</td></tr>`;
      document.getElementById("pager").innerHTML = "";
      document.getElementById("range-label").textContent = "";
      return;
    }
    if (!d.rows.length) {
      // Severity is a property of an ALERT, and most transcript hits never
      // raised one — so say that, rather than leaving the operator to think
      // the term itself found nothing.
      const sevNote = (st.severities || []).length
        ? ` No hit also raised a ${st.severities.join(" / ")} alert — clear the
            Severity chips to search the transcripts themselves.`
        : "";
      // Name what was actually searched. In keyword-only mode `terms` is
      // empty, and interpolating it rendered "No matches for “”".
      const asked = terms.concat((d.keywords || []).map(k => k.keyword));
      body.innerHTML = `<tr><td colspan="4" class="tbl-empty">No matches for “${
        esc(asked.join('”, “'))}”.${esc(sevNote)}</td></tr>`;
    } else {
      // Only when the results actually split across groups. A search whose
      // every hit reads the same way is just newest-first, and labelling the
      // one group it is all of would say nothing — सरकार reads "sarkaar"
      // rather than "sarkar", so every row of it sits in "close" together.
      state.grouped = Object.keys(d.bands || {}).length > 1;
      state.bandLabels = d.band_labels;
      state.asked = terms.concat((d.keywords || []).map(k => k.keyword));
      body.innerHTML = renderRows(d.rows, true);
      bindRows();
      // Not awaited: readings land after the rows are painted, so a slow
      // reading model never holds up the results themselves.
      fillMatchedWords("#search-body");
    }
    // Same end marker as a continuation batch: a first page that did not
    // fill is the whole result set.
    if (state.shown < state.pageSize) state.done = true;
    renderFoot();
    // Only backfill if the first paint left room under the budget — at a batch
    // size of 1000 it already did not, and loadMore's do-while would fetch a
    // further 100 before it ever tested the condition.
    if (!state.done && state.shown < autoBudget()) loadMore();
  } catch (e) {
    // A stale request's failure must not replace a newer request's results.
    if (seq !== loadSeq) return;
    body.innerHTML = `<tr><td colspan="4" class="tbl-empty">Search failed: ${esc(e.message)}</td></tr>`;
  }
}

/* One batch's worth of rows, band separators included. `first` says whether
   this is the start of the table: a batch that STARTS inside a looser group
   is labelled too, or rows that are not what was typed would arrive under no
   heading at all. */
function renderRows(rows, first) {
  return rows.map((r, i) => {
    const band = r.match_band || 0;
    const sep = state.grouped && ((first && i === 0) ? band > 0 : band !== state.prevBand)
      ? bandRow(band, state.asked, state.bandLabels) : "";
    state.prevBand = band;
    return sep + resultRow(r);
  }).join("");
}

/* Rebound after every batch rather than once: rows appended later are new
   elements and carry no handler of their own. Cheap — the listener is added
   to the rows that do not have one yet. */
function bindRows() {
  document.querySelectorAll("#search-body tr[data-seg]:not([data-bound])").forEach(tr => {
    tr.dataset.bound = "1";
    tr.addEventListener("click", () => {
      document.querySelectorAll("#search-body tr").forEach(
        x => x.classList.toggle("selected", x === tr));
      Player.open(tr.dataset.seg, { variants: state.variants, title: "PREVIEW" });
    });
  });
}

/* Append the next batch, starting where the table currently ends. Never more
   than one in flight: batches are ordered and appending them out of order
   would interleave the bands. */
async function loadMore(size) {
  if (state.busy || state.done) return;
  const seq = loadSeq;
  state.busy = true;
  const btn = document.getElementById("load-more");
  if (btn) { btn.disabled = true; btn.textContent = "Loading…"; }
  // The backfill LOOPS rather than recursing. Recursion had to hand `busy`
  // over to the next call, and the outer frame's finally then cleared it
  // while that call was still in flight — a window in which a second batch
  // could start and interleave with the first. Here the flag is held from
  // the first request to the last.
  // The first request honours the size asked for — a click on "Load 10 more"
  // delivers ten — and everything the loop pulls after that is a full batch.
  let want = size || AUTO_BATCH;
  try {
    do {
      const params = filterParams(bar.getState(),
        searchExtras({ offset: state.shown, page_size: want }));
      const d = await apiGet(`/api/dash/search?${params}`);
      if (seq !== loadSeq) return;     // the operator searched something else
      state.shown += d.rows.length;
      // A short batch is the end of what can be paged to, and it is the only
      // end marker worth trusting. The count is of everything that MATCHED,
      // while the server keeps an ordered slice of it — on a result set of
      // millions the rows run out first, and without this the footer would go
      // on offering more and delivering nothing.
      if (d.rows.length < want) state.done = true;
      // A row count can shrink under a running ingest; trust the newest.
      state.total = d.total;
      document.getElementById("search-body")
        .insertAdjacentHTML("beforeend", renderRows(d.rows, false));
      bindRows();
      fillMatchedWords("#search-body");
      renderFoot();
      want = AUTO_BATCH;
    } while (!state.done && state.shown - state.autoFrom < autoBudget());
  } catch (e) {
    const el = document.getElementById("pager");
    if (seq === loadSeq && el) {
      el.innerHTML = `<span class="muted">Could not load more: ${esc(e.message)}</span>`;
    }
  } finally {
    state.busy = false;
  }
}

/* The footer says how much is on screen and offers the rest. It replaces the
   numbered pager on this page only: with batches appending to one table there
   is no "page 4" to jump to, and the operator's question is "is there more",
   not "which page". */
function renderFoot() {
  const pager = document.getElementById("pager");
  const left = state.total - state.shown;
  const n = x => x.toLocaleString();
  if (!state.done && left > 0) {
    pager.innerHTML = `<button id="load-more">Load <b class="count-gold">${
      n(Math.min(left, state.pageSize))}</b> more (<b class="count-gold">${
      n(left)}</b> remaining)</button>`;
    pager.querySelector("#load-more").addEventListener("click", () => {
      // An explicit ask re-arms the automatic fetching for another AUTO_ROWS,
      // so one click keeps going rather than buying a single batch. The click
      // itself buys exactly the batch it offered.
      state.autoFrom = state.shown;
      loadMore(state.pageSize);
    });
  } else {
    pager.innerHTML = "";
  }
  // How much is on screen and how much is left — the two numbers an operator
  // checks while a long search fills in, so they carry the accent rather than
  // sitting in the same grey as the label beside them.
  document.getElementById("range-label").innerHTML = state.total
    ? `<b class="count-gold">${n(state.shown)}</b> loaded · <b class="count-gold">${
        n(Math.max(0, left))}</b> remaining <span class="faint">of ${n(state.total)}</span>`
    : "";
}

document.addEventListener("DOMContentLoaded", () => {
  bar = makeFilterBar(document.getElementById("filterbar"), {
    dateRange: true, channels: true, keywords: true,
    // "optional": a search hit need not be an alert at all, so severity
    // starts unset and only narrows once picked.
    searchChips: "Search transcripts…", severity: "optional",
    onChange: load,
  });
  document.getElementById("page-size").addEventListener("change", e => {
    state.pageSize = parseInt(e.target.value, 10); load();
  });
  rememberControl("page-size", v => { state.pageSize = parseInt(v, 10); });
  const collapseBox = document.getElementById("collapse-toggle");
  collapseBox.addEventListener("change", () => {
    state.collapse = collapseBox.checked; load();
  });
  // rememberControl stores .value, which is "on" for a checkbox whether it is
  // ticked or not — so the checked state is remembered separately.
  const collapseStore = stateStore("collapse");
  const savedCollapse = collapseStore.load();
  if (savedCollapse !== null) collapseBox.checked = savedCollapse;
  state.collapse = collapseBox.checked;
  collapseBox.addEventListener("change", () => collapseStore.save(collapseBox.checked));
  // This page had no initial load — with an empty bar there is nothing to
  // search, so the first request only ever came from a keystroke. A restored
  // chip is a search nobody typed, so the results have to be asked for. With
  // nothing restored load() just paints the same "type a word" empty state
  // the markup already carries.
  load();
});
