/* Search page: on-demand keyword search across ALL transcripts.
   Multi-term OR search: each chip is a term (roman terms are transliterated,
   native-script terms match as typed). */

let state = { pageSize: 100, total: 0, matched: 0, variants: [],
              shown: 0, prevBand: 0, grouped: false, asked: [],
              bandLabels: null, busy: false, done: false, autoFrom: 0,
              collapse: true,
              // The "AND / OR / NOT" switch. Off, each typed chip is searched
              // as one phrase (see searchState).
              ops: true,
              rows: [], expanded: [], eqOpen: false, queryVariants: [],
              // {results, repeats, channels} for the WHOLE search, every tab
              // together. Set by the first answer of a query, and again when
              // Group repeats is switched (countedCollapse records which way it
              // was counted), so "load more" and tab clicks never move it.
              summary: null, countedCollapse: null,
              // Which group of readings the table is showing. null means "the
              // search has not answered yet, so we do not know which groups
              // exist"; after the first answer it is always a real band.
              band: null, bandCounts: {},
              // On the Partial tab: the name group picked (null = All) and the
              // groups the server found, e.g. Vivek Joshi 801 (renderWho).
              group: null, whoGroups: [], whoOpen: false,
              // On a Related tab: the abbreviation picked (null = All) and the
              // names the server found in the tab's rows (renderRelNote).
              name: null, nameGroups: [],
              // The meaning search is still running for this query: its tabs
              // arrive later (pollRelated), the word tabs do not wait for it.
              relatedPending: false,
              // The closest chunks are still being ranked (word bonus): "Best
              // matches" arrives after Related (same poll).
              rerankPending: false,
              // A tab was clicked for this search: Best matches then waits to
              // be opened instead of opening itself when it arrives.
              userPicked: false,
              // {"2026-10-21": rows} for the list on screen, for its day headings.
              dayCounts: {}, prevDay: null,
              // {spelling: {reads, score, why}} — why each matched spelling
              // landed in the band it did, shown on hover. See _variant_bands.
              why: {},
              // "keyword" (the default) or "sentence": the Keyword / Sentence switch.
              // Never remembered: a reload starts on Keyword (user, 2026-10-22).
              mode: "keyword",
              // Sentence mode: the service's description of the answer (tiers,
              // notes, names it required) and the tier of the last row drawn.
              sentInfo: null, prevTier: null };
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
                       state.collapse ? {} : { collapse: 0 },
                       // The open tab, so paging happens WITHIN the group. The
                       // groups run one after another in the match set, so
                       // without this the distant readings of a common word sit
                       // ten thousand rows down and no amount of paging in the
                       // browser reaches them.
                       // "All" under Mentions asks for every word band at once.
                       state.band === null ? {}
                         : { band: state.band === "all" ? wordBands().join(",") : state.band },
                       state.band === PARTIAL_BAND && state.group ? { group: state.group } : {},
                       RELATED_BANDS.includes(state.band) && state.name ? { name: state.name } : {},
                       // "Names often here" is for letter-only searches (hfcl), so only they ask for it.
                       RELATED_BANDS.includes(state.band) && lettersOnly() ? { names: 1 } : {},
                       extra);
}
/* The filter state a search request is built from. With the AND / OR / NOT
   switch off, every typed chip goes out in double quotes -- one phrase to both
   engines' parsers -- so "insurance regulatory and development authority of
   india" is not split at its "and". Quotes inside a chip are dropped first; the
   chips on screen stay as typed. */
function searchState(st) {
  if (state.ops) return st;
  const phrase = t => `"${String(t).replace(/"/g, "").trim()}"`;
  return Object.assign({}, st, { terms: (st.terms || []).map(phrase) });
}

/* Plain terms are searched by the cross-script word search (hsearch_app.py,
   same host, port 5010), which answers in this page's own response format --
   the term itself in any language, spelling or sound. Saved keywords and
   and / or / not expressions are evaluated there too. If the service cannot
   be reached, the dashboard's
   search answers instead (for a minute, then the service is tried again), so
   the page never goes dark because a second process is down. */
const ENGINE = `${location.protocol}//${location.hostname}:${window.HSEARCH_PORT || 5010}`;
const WORD_SEARCH = `${ENGINE}/api/dash/search`;
let wordSearchDownUntil = 0;
function usesWordSearch(st) {
  // Every search -- words, phrases, and/or/not expressions, saved keywords.
  return Date.now() > wordSearchDownUntil;
}
async function searchGet(st, params) {
  if (usesWordSearch(st)) {
    try { return await apiGet(`${WORD_SEARCH}?${params}`); }
    catch (e) {
      if (!(e instanceof TypeError)) throw e;     // it answered with an error: show that
      wordSearchDownUntil = Date.now() + 60000;
      toast("Word search is not reachable, so this search used the previous engine. "
            + "It will be tried again in a minute.", "error");
    }
  }
  return apiGet(`/api/dash/search?${params}`);
}

/* Export Excel: the whole search as a workbook -- a sheet per tab (Exact,
   Close, Partial, Distant), all of each tab's rows, not just the ones loaded
   (hsearch_app.dash_export). Built from the same filter state as the table,
   the AND / OR / NOT and Group repeats switches included, so each sheet has
   as many rows as its tab says: grouped, one row per mention with its +N;
   ungrouped, every matching chunk. Fetched rather than linked so the button
   can say it is working: a big search takes as long to export as to run. */
async function exportExcel(btn) {
  const st = bar.getState();
  if (!(st.terms || []).length) {
    toast("Nothing to export — search for something first.", "error");
    return;
  }
  const label = btn.innerHTML;
  btn.disabled = true;
  btn.textContent = "Exporting…";
  try {
    const url = WORD_SEARCH.replace("/api/dash/search", "/api/dash/export.xlsx")
      + "?" + filterParams(searchState(st), state.collapse ? {} : { collapse: 0 });
    const r = await fetch(url);
    if (!r.ok) {
      let msg = `HTTP ${r.status}`;
      try { msg = (await r.json()).error || msg; } catch (e) { /* not JSON */ }
      throw new Error(msg);
    }
    const blob = await r.blob();
    const cd = r.headers.get("Content-Disposition") || "";
    const name = (cd.match(/filename="([^"]+)"/) || [])[1] || "search.xlsx";
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = name;
    document.body.appendChild(a);
    a.click();
    a.remove();
    // Revoked later: revoking at once can cancel the save in some browsers.
    setTimeout(() => URL.revokeObjectURL(a.href), 30000);
    toast(`Exported ${name}`, "ok");
  } catch (e) {
    toast(e instanceof TypeError
      ? "Export needs the word search service, which is not reachable right now."
      : `Export failed: ${e.message}`, "error");
  } finally {
    btn.disabled = false;
    btn.innerHTML = label;
  }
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
const BAND_LABEL = { 1: "Close", 2: "Partial", 3: "Distant" };
/* The same groups as tab names. Band 0 is the word as typed; the rest are how
   far the corpus spelling drifts from it. Short, because they sit in a row. */
const BAND_TAB = { 0: "Exact", 1: "Close", 2: "Partial", 3: "Distant" };

/* Two groups, then the match level inside each (user, 2026-10-21: six equal
   tabs, Related beside Exact, "are not making sense"; show results "more
   hierarchically"). Mentions is every row that SAYS the searched words, Exact
   to Distant. Related coverage is what the meaning search found (bands 4 and
   5), where the words may not be said at all, so it is the second group and
   says so. Within Mentions, "All" is every word row newest first. */
const RELATED_BANDS = [4, 5];
/* Best matches (test, 2026-10-29: word bonus, no AI): the meaning search's
   closest chunks, word rows included, scored by meaning plus a bonus for the
   searched words they say, best first. Copies of rows of the other groups, so
   their counts do not change. */
const RERANK_BAND = 6;
const SUB_LABEL = { 0: "Exact", 1: "Close", 2: "Partial", 3: "Distant", 4: "Strong", 5: "Weaker", 6: "Best first" };
/* The level each row carries in its time cell, so a mixed list stays readable. */
const LEVEL = { 0: "Exact", 1: "Close", 2: "Partial", 3: "Distant", 4: "Topic", 5: "Topic · weak", 6: "Result" };
const LEVEL_TIP = {
  0: "The searched words, as typed or in another script",
  1: "A close spelling of the searched words",
  2: "Only part of the searched words or letters",
  3: "A distant spelling: read before relying on it",
  4: "Found by meaning: about the same thing in other words or another language; the searched words may not appear",
  5: "A weaker meaning match: the searched words may not appear",
  6: "Ranked by closeness of meaning, with a bonus for saying the searched words (a rarer word counts more)"
};
function presentBands() {
  return Object.keys(state.bandCounts).map(Number)
    .filter(b => state.bandCounts[String(b)] > 0).sort((a, b) => a - b);
}
function wordBands() { return presentBands().filter(b => !RELATED_BANDS.includes(b) && b !== RERANK_BAND); }
function relatedBands() { return presentBands().filter(b => RELATED_BANDS.includes(b)); }
function viewGroup() {
  // Story engine (test, 2026-11-15): band 4 = "Your words" (every word of the question in the story, reranker unsure).
  if (state.cards && state.band === 4) return "w";
  // 2026-11-16: band 7 = "Related by context" (only the story's 12B context line matches the question).
  if (state.cards && state.band === 7) return "c";
  return state.band === RERANK_BAND ? "b" : RELATED_BANDS.includes(state.band) ? "r" : "m";
}
function setBand(b) {
  state.band = b;
  state.group = null;
  state.name = null;
  load();
}
/* The word tabs answer without waiting for the meaning search; its counts
   join the cached answer when it finishes. Asked again every 1.5 s (a cache
   read on the server) until they are there, then only the tab row changes:
   the rows being read stay where they are. */
function pollRelated(key, tries) {
  // Keyed by the question, not the request: opening a tab re-asks, and the
  // poll must outlive that.
  const live = () => key === `${state.queryKey}|${state.collapse}`;
  setTimeout(async () => {
    if (state.mode !== "keyword" || !live() || !(state.relatedPending || state.rerankPending)) return;
    let d;
    try {
      d = await searchGet(bar.getState(),
        filterParams(searchState(bar.getState()), searchExtras({ page: 1, page_size: 1 })));
    } catch (e) { d = null; }
    if (!live()) return;
    if (d && d.related_pending && tries < 60) { pollRelated(key, tries + 1); return; }
    // Related is in: its tabs are drawn now, and Best matches (up to ~3 min
    // more) is waited for on its own.
    const was = state.relatedPending;
    state.relatedPending = false;
    state.rerankPending = !!(d && d.rerank_pending) && tries < 150;
    if (d && d.bands) state.bandCounts = d.bands;
    const best = (state.bandCounts[String(RERANK_BAND)] || 0) > 0;
    // Test page: open what has arrived -- Related while nothing is on screen,
    // then Best matches when it is in, unless a tab was clicked meanwhile.
    if (state.band === null && (best || relatedBands().length)) {
      setBand(best ? RERANK_BAND : relatedBands()[0]);
    } else if (best && !state.userPicked && state.band !== RERANK_BAND) {
      setBand(RERANK_BAND);
    } else if (was || !state.rerankPending) {
      renderTabs();
      renderRelNote();
      renderStats();
      if (state.band === null) renderWaiting();
    }
    if (state.rerankPending) pollRelated(key, tries + 1);
  }, 1500);
}

/* Card search (test, user 2026-11-06 "keep on reading ... showing them incrementally on frontend without
   refreshing the page so that user wont have to reread"): while the engine reads on (rerank_pending), ask every 2 s
   for the counts; rows found since are appended at the end of the open tab -- the engine orders rows by the step they
   were found in, so nothing already on the page moves.
   2026-11-23 (user: "show first results as soon as they arrive and then keep on loading"): every 1 s (was 2 s), up to
   600 polls = the same 10 minutes; the engine now answers after its first 32 passages and adds rows every 64. */
function pollCards(key, tries) {
  const live = () => key === `${state.queryKey}|${state.collapse}`;
  setTimeout(async () => {
    if (state.mode !== "keyword" || !live() || !state.rerankPending) return;
    let d = null;
    try {
      d = await searchGet(bar.getState(),
        filterParams(searchState(bar.getState()), searchExtras({ page: 1, page_size: 1 })));
    } catch (e) { d = null; }
    if (!live()) return;
    if (!d) { if (tries < 600) pollCards(key, tries + 1); return; }
    state.rerankPending = !!d.rerank_pending && tries < 600;
    if (d.bands) state.bandCounts = d.bands;
    if (d.cards) state.cards = d.cards;
    if (state.band === null) {
      const present = presentBands();
      if (present.length) { setBand(present.includes(RERANK_BAND) ? RERANK_BAND : present[0]); return; }
      renderWaiting();
    } else if ((state.bandCounts[String(state.band)] || 0) > state.shown) {
      state.done = false;
      if (state.shown < autoBudget()) await loadMore(); else renderFoot();
    }
    renderTabs(); renderStats();
    if (state.rerankPending) pollCards(key, tries + 1);
  }, 1000);
}

/* Test page: the table while neither Best matches nor Related is in. */
function renderWaiting() {
  document.getElementById("search-body").innerHTML = `<tr><td colspan="3" class="tbl-empty">${
    state.relatedPending || state.rerankPending
      ? "Reading your request and finding what it is about…"
      : "No close matches for this search."}</td></tr>`;
  document.getElementById("pager").innerHTML = "";
}

function renderTabs() {
  const host = document.getElementById("srch-tabs");
  const word = wordBands(), rel = relatedBands();
  const best = (state.bandCounts[String(RERANK_BAND)] || 0) > 0;
  // Test page (user, 2026-10-28: "remove mentions tab, only show best and related"): Best matches, then Related.
  if (!best && !rel.length && !state.relatedPending && !state.rerankPending && !(state.cards && (state.bandCounts["7"] || 0) > 0)) {
    host.innerHTML = `<div class="grp-tabs"><button class="grp active"><span class="grp-title">Results</span></button></div>`;
    return;
  }
  const n = x => (x || 0).toLocaleString();
  const count = bs => bs.reduce((a, b) => a + (state.bandCounts[String(b)] || 0), 0);
  const g = viewGroup();
  const grp = (key, title, sub, total, disabled) =>
    `<button class="grp${g === key ? " active" : ""}" data-grp="${key}"${disabled ? " disabled" : ""}>
      <span class="grp-title">${title}<span class="tab-count">${n(total)}</span></span>
      <span class="grp-sub">${sub}</span></button>`;
  let html = `<div class="grp-tabs">`;
  const cs = state.cards && state.cards.secs;
  const cardNote = state.cards ? ` · ${esc(state.cards.coverage)} · ${state.rerankPending
      ? `<b>still reading: ${n(state.cards.checked)} of ${n(state.cards.cap || state.cards.candidates)} checked, new results join at the end</b>`
      : `checked ${n(state.cards.checked)} of ${n(state.cards.candidates)} candidates${
          state.cards.stop === "all checked" ? "" : ` (${esc(state.cards.stop)})`}`} · ${
      Number(cs.embed).toFixed(2)} s + ${Number(cs.rerank).toFixed(2)} s`
      + (state.cards.words ? ` · ${n(state.cards.words.confirmed)} more found by words in the transcripts (${
          Number(cs.words || 0).toFixed(2)} s)` : "")
      + (state.cards.outside_filter ? ` · ${n(state.cards.outside_filter)} outside the date / channel filter` : "") : "";
  const L = (state.cards && state.cards.levels) || {};
  if (best && state.cards && state.cards.v2) {
    const c = state.cards, sc = c.secs || {};
    const note = ` · ${esc(c.coverage)} · ${state.rerankPending ? `<b>judging: ${n(c.judged)} of ${n(c.queued)} candidates, new results join at the end</b>`
      : `judged ${n(c.judged)} of ${n(c.candidates)} candidates${c.not_judged ? ` (${n(c.not_judged)} not judged: queue cap)` : ""}`}`
      + ` · plan ${Number(sc.planner || 0).toFixed(1)} s, recall ${Number(sc.recall || 0).toFixed(1)} s, first rows ${Number(sc.first_rows || 0).toFixed(1)} s`
      + (c.two_hop ? ` · two-hop: ${esc(c.two_hop.terms.join(", "))}` : "");
    html += grp("b", "Direct", `The LLM judge marked these a match (direct, passing mention, context or ASR name)` + note, count([RERANK_BAND]), false);
  } else if (best && state.cards && state.cards.two_tabs) {
    // Two tabs (user 2026-11-16 "instead of showing on 4 tabs show me in 2 tabs"): Direct = Match + Lower + Your words.
    html += grp("b", "Direct", `The story itself is about your question: ${n(L.match)} match · ${n(L.lower)} lower confidence · ${
      n(L.your_words)} your words — each row's level is in its time cell` + cardNote, count([RERANK_BAND]), false);
  } else if (best && state.cards) {
    html += grp("b", "Matches", (state.cards.context_index ? "The story itself matches your question (without its context line), best first"
      : "Confirmed by the reranker, best first") + cardNote, count([RERANK_BAND]), false);
  } else if (best && state.intent) {
    const it = state.intent;
    html += grp("b", "Results", `Understood as <b>${esc(it.subject)}</b>`
      + (it.names && it.names.length ? ` · names: ${it.names.map(esc).join(", ")}` : "")
      + (it.secs ? ` · ${Number(it.secs.total).toFixed(1)} s` : ""), count([RERANK_BAND]), false);
  } else if (best) {
    html += grp("b", "Best matches", "Closest by meaning; chunks that say your words first",
      count([RERANK_BAND]), false);
  } else if (state.rerankPending) {
    html += `<button class="grp grp-pending" data-grp="b" disabled>
      <span class="grp-title">Best matches<span class="tab-count">…</span></span>
      <span class="grp-sub">Ranking the closest chunks…</span></button>`;
  }
  // Card search (test, user 2026-11-04 "lower confidence group ... 0.06 or 0.07 to 0.1"): its own group after Matches.
  if (state.cards && (state.bandCounts["5"] || 0) > 0) {
    html += grp("r", "Lower confidence", `Reranker ${Number(state.cards.rr_low || 0.07).toFixed(2)} to ${Number(state.cards.rr_min || 0.10).toFixed(2)}: about your topic, `
      + "but a part of your question may be missing from it — read before relying on it", count([5]), false);
  }
  // Context-line index (test, user 2026-11-16 "results either direct related to query or related in context wise ...
  // show them at 5019"): stories only their 12B context line ties to the question, after the direct groups.
  if (state.cards && state.cards.v2 && (state.bandCounts["7"] || 0) > 0) {
    html += grp("c", "Related", "The LLM judge marked these indirectly related or partly garbled by translation — read before relying on them", count([7]), false);
  } else if (state.cards && (state.bandCounts["7"] || 0) > 0) {
    html += grp("c", "Related by context", (state.cards.two_tabs ? `${n(L.context_match)} match · ${n(L.context_lower)} lower confidence · ` : "")
      + "The story itself does not say it: only its context line (place · event · names, "
      + "written by the 12B when the story came in) ties it to your question — the line is shown on each row, read before relying on it",
      count([7]), false);
  }
  // Story engine word net (test, user 2026-11-15 "try both changes"): stories that say every word of the question but
  // the reranker did not confirm. On the context-line index only the story's own words count, never the line's.
  if (state.cards && (state.bandCounts["4"] || 0) > 0) {
    html += grp("w", "Your words", "Every word of your question is said in the story, but the reranker did not confirm it: "
      + "it may only mention them, read before relying on it", count([4]), false);
  }
  if (rel.length && !state.intent && !state.cards) {
    html += grp("r", "Related", "Close matches: the searched words, or the same topic in other words"
      + (lettersOnly() ? ` · <b class="grp-warn">weak for letter names</b>` : ""), count(rel), false);
  } else if (state.relatedPending) {
    html += `<button class="grp grp-pending" data-grp="r" disabled>
      <span class="grp-title">Related<span class="tab-count">…</span></span>
      <span class="grp-sub">Searching by meaning…</span></button>`;
  }
  html += `</div>`;
  const subs = g === "m" ? (word.length > 1 ? ["all"].concat(word) : word) : g === "b" || state.cards ? [] : rel;
  if (subs.length) {
    html += `<div class="sub-tabs" role="group" aria-label="Match level">` + subs.map(b => {
      const label = b === "all" ? "All"
        : (b < 4 && state.bandLabels && state.bandLabels[b]) || SUB_LABEL[b] || "Other spellings";
      const total = b === "all" ? count(word) : state.bandCounts[String(b)];
      return `<button data-band="${b}"${String(b) === String(state.band) ? ' class="active"' : ""}>${
        esc(label)}<span class="tab-count">${n(total)}</span></button>`;
    }).join("") + `</div>`;
  }
  if (state.cards && state.cards.v2)
    html += `<div style="margin:8px 0 0"><button class="btn" id="v2-group">${state.v2group ? "Show one row per clip" : "Group by story across channels"}</button></div>`;
  host.innerHTML = html;
  const gb = document.getElementById("v2-group");
  if (gb) gb.addEventListener("click", () => {
    state.v2group = !state.v2group;
    const body = document.getElementById("search-body"); body.innerHTML = renderRows(state.rows, true); bindRows(); renderTabs();
  });
  host.querySelectorAll("button.grp[data-grp]").forEach(btn => {
    btn.addEventListener("click", () => {
      if (btn.dataset.grp === viewGroup()) return;
      const target = btn.dataset.grp === "m" ? (word.length > 1 ? "all" : word[0])
        : btn.dataset.grp === "b" ? RERANK_BAND : btn.dataset.grp === "w" ? 4 : btn.dataset.grp === "c" ? 7
        : btn.dataset.grp === "r" && state.cards ? 5 : rel[0];
      state.userPicked = true;          // Best matches no longer opens by itself when it arrives
      if (target !== undefined) setBand(target);
    });
  });
  host.querySelectorAll(".sub-tabs button[data-band]").forEach(btn => {
    btn.addEventListener("click", () => {
      const b = btn.dataset.band === "all" ? "all" : Number(btn.dataset.band);
      state.userPicked = true;
      if (String(b) !== String(state.band)) setBand(b);
    });
  });
}

/* True when every searched term was read only as letters (hfcl, rbi): the
   meaning search has nothing to go on there but the look of the letters, so
   its rows are mostly other names that look alike (HCL Tech, HDFC Bank). A
   term with a translation or transliteration of its own is a word, not this. */
function lettersOnly() {
  const qv = state.queryVariants || [];
  const bare = s => String(s || "").replace(/[\s.]/g, "").toUpperCase();
  return qv.length > 0 && qv.every(q => {
    const vs = q.variants || [];
    return vs.some(v => v.kind === "letters" && bare(v.of) === bare(q.term))
      && !vs.some(v => (v.kind === "translation" || v.kind === "transliteration")
                       && bare(v.of) === bare(q.term));
  });
}

/* Under Related coverage: what it is, a warning for letter names, and the
   abbreviations its rows name most (the server's name_groups), each a filter
   like the Partial tab's Who chips. */
function renderRelNote() {
  const host = document.getElementById("rel-note");
  if (!host) return;
  if (viewGroup() !== "r" || !relatedBands().length) {
    host.classList.add("hidden");
    host.innerHTML = "";
    return;
  }
  const n = x => (x || 0).toLocaleString();
  const caution = lettersOnly()
    ? `<div class="rel-caution"><b>${esc((state.queryVariants || []).map(q => String(q.term).toUpperCase()).join(", "))} is read as letters.</b>
         The meaning search cannot tell it from names with similar letters, so many of these rows are about
         other names. Mentions is the reliable list for this search.</div>` : "";
  const groups = lettersOnly() ? (state.nameGroups || []) : [];
  const all = state.bandCounts[String(state.band)];
  const chips = groups.length
    ? `<div class="who-chips rel-names"><span class="who-label">Names often here</span>`
      + `<button data-key=""${state.name ? "" : ' class="active"'}>All<span class="tab-count">${n(all)}</span></button>`
      + groups.map(g => `<button data-key="${esc(g.key)}"${g.key === state.name ? ' class="active"' : ""}>${
          esc(g.label)}<span class="tab-count">${n(g.n)}</span></button>`).join("")
      + `</div>` : "";
  host.innerHTML = `<div class="rel-explain"><p>Found by meaning, not by the words: each chunk is about the same
      thing in other words or another language, so the searched words may not appear in it.
      <b>Strong</b> matches are closer than <b>Weaker</b> ones.</p>${caution}</div>${chips}`;
  host.classList.remove("hidden");
  host.querySelectorAll(".rel-names button[data-key]").forEach(btn => {
    btn.addEventListener("click", () => {
      const key = btn.dataset.key || null;
      if (key === state.name) return;
      state.name = key;
      load();
    });
  });
}

/* ---- how the terms were read ----
   One line above the results for an abbreviation: read as letters, and its
   full form. The charts that stood here (mentions per day, top channels) were
   removed on 2026-10-21 (user: "remove charts in search page"). */
const MONTHS_SHORT = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const DAYS_SHORT = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
function dayLabel(k) {
  const [y, m, d] = k.split("-").map(Number);
  const dt = new Date(Date.UTC(y, m - 1, d));
  return `${DAYS_SHORT[dt.getUTCDay()]} ${d} ${MONTHS_SHORT[m - 1]}`;
}
function renderOverview() {
  const host = document.getElementById("srch-overview");
  if (!host) return;
  const s = state.summary;
  const reads = !s || !s.results ? "" : (state.queryVariants || []).map(q => {
    const vs = q.variants || [];
    const lt = vs.find(v => v.kind === "letters");
    const full = [...new Set(vs.filter(v => v.kind === "full form").map(v => v.form))].slice(0, 2);
    if (!lt) return "";
    return `<span class="ov-read"><b>${esc(String(q.term).toUpperCase())}</b> read as letters <b>${
      esc(String(lt.of || q.term).toUpperCase().split("").join(" "))}</b>${
      full.length ? ` · full form <b>${full.map(esc).join("</b> or <b>")}</b>` : ""}</span>`;
  }).filter(Boolean).join("");
  host.innerHTML = reads ? `<div class="ov-reads">${reads}</div>` : "";
  host.classList.toggle("hidden", !reads);
}

/* The Partial tab holds rows where only part of the query matched, and for a
   name that is mostly OTHER people: "dk joshi" -> Vivek Joshi 801, Pralhad
   Joshi 55. The server groups them by the name the transcript writes next to
   the matched word (hybrid_search.label_partials); a chip filters the tab to
   one group. All is the default and nothing is hidden by it. */
const PARTIAL_BAND = 2;
const WHO_SHOWN = 10;
function renderWho() {
  const host = document.getElementById("who-chips");
  if (!host) return;
  const groups = state.whoGroups || [];
  if (state.band !== PARTIAL_BAND || groups.length < 2) {
    host.classList.add("hidden");
    host.innerHTML = "";
    return;
  }
  const n = x => (x || 0).toLocaleString();
  const all = state.bandCounts[String(PARTIAL_BAND)];
  // The biggest WHO_SHOWN groups, Others, and the one picked; the rest behind
  // "+N more" -- a common surname has 30 groups, five lines of chips.
  const others = groups.filter(g => g.key === "_others");
  const named = groups.filter(g => g.key !== "_others");
  const shown = state.whoOpen ? named
    : named.filter((g, i) => i < WHO_SHOWN || g.key === state.group);
  const hidden = named.length - shown.length;
  host.innerHTML = `<span class="who-label">Who</span>`
    + `<button data-key=""${state.group ? "" : ' class="active"'}>All<span class="tab-count">${n(all)}</span></button>`
    + shown.concat(others).map(g => `<button data-key="${esc(g.key)}"${g.key === state.group ? ' class="active"' : ""}
        title="${esc(g.label)}">${esc(g.label)}<span class="tab-count">${n(g.n)}</span></button>`).join("")
    + (hidden > 0 || state.whoOpen
      ? `<button class="who-more" title="Show every name group">${state.whoOpen ? "Fewer" : `+${hidden} more`}</button>` : "");
  host.classList.remove("hidden");
  const more = host.querySelector(".who-more");
  if (more) more.addEventListener("click", () => { state.whoOpen = !state.whoOpen; renderWho(); });
  host.querySelectorAll("button[data-key]").forEach(btn => {
    btn.addEventListener("click", () => {
      const key = btn.dataset.key || null;
      if (key === state.group) return;
      state.group = key;
      load();
    });
  });
}

/* The server may name the group itself (`band_labels`), and when it does that
   name wins: band 1 means "a close reading of what you typed" for a chip and
   "matched a sub-keyword, not the parent" for a saved keyword, and only the
   server knows which mechanism put a row there. */
function bandRow(band, asked, labels) {
  const named = labels && labels[band];
  if (named) return `<tr class="band-sep"><td colspan="3">${esc(named)}</td></tr>`;
  return `<tr class="band-sep"><td colspan="3">${esc(BAND_LABEL[band] || "Other spellings")}
    of “${esc(asked.join("”, “"))}”</td></tr>`;
}

/* The "Matched:" strip is back, and now carries ONLY the roman reading.
   It was dropped once on the argument that it said nothing the highlight in
   the sentence above it did not already show — which holds only for a reader
   who can read the script. The operators here work in English: a highlighted
   मोदी tells them where to look but not what was found, so the reading IS the
   information. It costs one request per language per batch, issued after the
   rows are painted rather than before. */
/* Story test (2026-11-14): Sarvam English stories split by Gemma 4 12B. The row's time is the story's first chunk
   start - last chunk end. No tone here and no story category (user 2026-11-15: tone on the Alerts page only). */
function storyChips(r) {
  if (!r.story_id) return "";
  const chip = (txt, style, tip) => `<span style="display:inline-block;margin:3px 3px 0 0;padding:1px 7px;border-radius:9px;font-size:11px;${style}" title="${esc(tip)}">${esc(txt)}</span>`;
  // tone is shown on the Alerts page only and stories have no category (user 2026-11-15)
  return "<div>"
    + (r.story_type && r.story_type !== "news" ? chip(r.story_type, "background:#eee;color:#555", "Not a news story: greeting, programme part, song or filler") : "")
    + "</div>";
}

/* v2 TEST (developer spec D1/D2, 2026-11-24): show only the related text first -- the judge's quote marked inside the
   best-matching 2-3 sentence window -- with the judge's kind + reason, the story summary, and the full story behind a
   toggle. */
const V2_KIND = { direct: "Direct", passing: "Passing mention", context: "Context", asr_variant: "Possible ASR name match" };
function v2Cell(r) {
  const snip = String(r.snippet || ""), q = String(r.quote || "").trim();
  let shown = esc(snip);
  if (q) {
    const k = snip.toLowerCase().indexOf(q.toLowerCase());
    shown = k >= 0 ? esc(snip.slice(0, k)) + `<mark>${esc(snip.slice(k, k + q.length))}</mark>` + esc(snip.slice(k + q.length))
      : esc(snip) + `<div style="margin-top:3px"><mark>“${esc(q)}”</mark></div>`;
  }
  const kind = V2_KIND[r.kind] || r.kind || "";
  return `<div style="display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin-bottom:4px">${kind ? `<span class="rr-tag ${r.match_band == 6 ? "rr-yes" : "rr-some"}">${esc(kind)}</span>` : ""}${
      r.why ? `<span style="font-size:12px;color:var(--muted)">${esc(r.why)}</span>` : ""}</div>
    <div class="alert-text">${shown}</div>
    ${r.summary ? `<div style="margin-top:4px;font-size:12px;color:var(--muted)">Summary: ${esc(r.summary)}</div>` : ""}
    <details style="margin-top:4px" onclick="event.stopPropagation()"><summary style="cursor:pointer;font-size:12px">Expand full story</summary>
      <div class="alert-text" style="margin-top:4px">${esc(r.text || "")}</div>
      ${r.context ? `<div style="margin-top:4px;font-size:11.5px;color:var(--muted)">Context: ${esc(r.context)}</div>` : ""}</details>`;
}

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
  // r.hl: what THIS row matched, from the server -- the phrase as written
  // here ("मुख्यमंत्री योगी"), not every spelling of the search wherever it
  // stands in the row (user: "CM yogi" lit up each "minister" and योगी).
  const { ranges, apart } = matchRangesLoose(txt, (r.hl && r.hl.length) ? r.hl : state.variants);
  // Related / More related (bands 4 and 5): the same topic in other words, found by meaning, never a row of a word tab.
  // The match level is now the row's coloured edge and a label in its time
  // cell (LEVEL), Related rows included, in place of the "same topic" chip.
  const related = Number(r.match_band) >= 4;
  const lvl = Number(r.match_band) || 0;
  const apartTag = !related && apart
    ? `<span class="apart-tag" title="These words appear in this segment but not next to each other — the loosest way a search matches.">words found apart</span>`
    : "";
  // Best matches: which of the searched words this chunk says (the word bonus).
  const said = r.said || [], of = Number(r.said_of) || 0;
  // Card search (test, 2026-11-01): the tier and the similarity of the card's story to the question.
  const rr = r.tag && state.cards
    ? `<span class="rr-tag ${esc(r.tag_class || "")}" title="${esc(r.tag_tip || "")}">${esc(r.tag)}</span>`
    : r.rr == null ? "" : `<span class="rr-tag ${said.length && said.length === of ? "rr-yes" : said.length ? "rr-some" : "rr-no"}" title="${
    esc(`Score ${Number(r.rr).toFixed(1)}: closeness of meaning, plus a bonus for the searched words said${said.length ? " (" + said.join(", ") + ")" : ""}`)}">${
    state.intent ? (said.length ? `Says ${said.slice(0, 3).join(", ")}` : "Same topic")
      : !of ? "By meaning" : said.length === of ? (of > 1 ? "Says all words" : "Says the word")
      : said.length ? `Says ${said.length} of ${of} words` : "Same topic"}</span>`;
  // What this row stands in for. A continuous mention is one row now, and the
  // count is how the operator knows it was a run and not a single utterance —
  // folded rows are summarised, never hidden.
  const later = state.cards && Number(r.seq) > 0
    ? `<span class="fold-tag" title="Found while the search read on, after the first results">later</span>` : "";
  const fold = r.folded > 0
    ? `<span class="fold-tag" title="This channel matched in ${r.folded} more chunk${
         r.folded === 1 ? "" : "s"} within the next couple of minutes — one continuous mention">+${r.folded}</span>`
    : "";
  return `
    <tr data-seg="${r.segment_id}"${state.cards && r.story_id && r.start_sec != null ? ` data-start="${r.start_sec}"` : ""} class="lvl-${lvl}">
      <td class="cell-time">${air.time12}${r.end_time ? `<span class="t-end">– ${fmtAir(r.end_time).time12}</span>` : ""}<span class="sub">${air.dateStr}</span><span class="lvl-tag lvl-${lvl}" title="${esc(state.cards && lvl === 4 ? "Every word of your question is said in this story; the reranker did not confirm it" : state.cards && lvl === 7 ? "Found through the story's context line; the story itself does not say it" : (LEVEL_TIP[lvl] || ""))}">${esc(state.cards && state.cards.v2 ? (lvl === 6 ? "Match" : "Related") : state.cards && lvl === 5 ? "Lower confidence" : state.cards && lvl === 4 ? "Your words" : state.cards && lvl === 7 ? "By context" : state.cards && lvl === 6 ? "Match" : (LEVEL[lvl] || "Other"))}</span>${rr}${fold}${later}${storyChips(r)}</td>
      <td>${state.cards && state.cards.v2 ? v2Cell(r) : `
        ${r.about ? `<div class="card-about" style="font-weight:600;margin-bottom:4px" title="The card's English summary of this story (Gemma 4 E4B, v13 cards); below it, the original transcript">${esc(r.about)}</div>` : ""}
        <div class="alert-text">${markRanges(txt, ranges)}${apartTag}</div>
        ${r.context ? `<div class="story-ctx" style="margin-top:4px;font-size:11.5px;color:var(--muted)" title="Context line written by Gemma 4 12B when the story was indexed (place · wider event · names). Search reads it together with the story; rows tagged 'via context' were found only because of it.">Context: ${esc(r.context)}</div>` : ""}
        ${(r.mparts && r.mparts.length)
          ? matchedPartsRow(r.mparts, r.language, apart || String(r.match_band) === "3")
          : matchedRowFrom(wordsFromRanges(txt, ranges), r.language)}`}
      </td>
      <td><div class="cell-channel">
        ${chanLogo(r.channel_slug, r.channel_name)}
        <div class="chan-name" title="${esc(r.channel_name)}">${
          esc(r.channel_name)}<span class="sub">${esc(r.language)}</span></div>
      </div></td>
    </tr>`;
}

/* ---- the summary above the results ----
   The server's own figures for the whole search (state.summary), not counts of
   the rows loaded so far: the user wants them to stay put while "load more"
   adds rows. */
function renderStats() {
  const n = x => (x || 0).toLocaleString();
  const set = (id, v) => { document.getElementById(id).textContent = v; };
  renderDateStat();
  // Test page: Related's count, as no word tab is shown here (repeats and
  // channels are counted for word rows only).
  const relN = state.intent || state.cards ? (state.bandCounts[String(RERANK_BAND)] || 0)
    : relatedBands().reduce((a, b) => a + (state.bandCounts[String(b)] || 0), 0);
  const s = state.summary && { results: relN, repeats: null, channels: null };
  if (!s || !s.results) {
    ["st-results", "st-repeats", "st-channels"].forEach(i => set(i, "—"));
    return;
  }
  set("st-results", n(s.results));
  set("st-repeats", s.repeats == null ? "—" : n(s.repeats));
  set("st-channels", s.channels == null ? "—" : n(s.channels));
}

/* The date stat states the FILTER, and so exists only while one is set. Read
   from the bar rather than from the rows: the rows' span is whatever has
   loaded so far and grows as batches arrive, which is not a range anyone
   chose. */
function renderDateStat() {
  const st = bar ? bar.getState() : {};
  const wrap = document.getElementById("stat-range");
  const day = s => fmtAir(s).dateStr;
  const from = st.from, to = st.to;
  wrap.classList.toggle("hidden", !from && !to);
  if (!from && !to) return;
  let text;
  if (from && to) {
    // "6 Aug – 16 Aug 2026", not "6 Aug 2026 – 16 Aug 2026": the row is one
    // line and a repeated year is the first thing that can go from it.
    const a = day(from), b = day(to);
    const sameYear = a.slice(-4) === b.slice(-4);
    text = a === b ? a : `${sameYear ? a.slice(0, -5) : a} – ${b}`;
  } else {
    text = from ? `From ${day(from)}` : `Until ${day(to)}`;
  }
  // The clock only when it says something. A range picked off the calendar
  // runs 12:00 AM to 11:59 PM, which is the days it already names; a range
  // narrowed to an hour of broadcast is the whole reason the operator set it,
  // and dropping it would leave the stat claiming the entire day.
  const clock = s => fmtAir(s).time12.replace(/:\d\d /, " ");
  const wholeDays = (!from || /00:00/.test(from)) && (!to || /23:59/.test(to));
  const times = wholeDays ? "" :
    ` · ${from ? clock(from) : "…"} – ${to ? clock(to) : "…"}`;
  document.getElementById("st-range").textContent = text + times;
  wrap.title = "The range set on the Date & Time filter"
    + (from ? `\nFrom ${day(from)} ${clock(from)}` : "")
    + (to ? `\nTo ${day(to)} ${clock(to)}` : "");
}

/* The spellings the query actually ran as. Collapsed to a handful, because
   the point is "it was widened, and this is roughly how" — the full list runs
   to 34 spellings for a three-letter name. */
const EQ_SHOWN = 5;
/* Chips in the closed row: one per script (two where two languages share it),
   one Latin, plus the typed words -- worked out from SCRIPTS in eqPreview. A
   fixed 9 fitted the nine languages searched until 2026-10-09; with Bengali,
   Odia, Malayalam and Assamese searched too it cut the last scripts reached,
   so Odia never showed for "modi" though its spellings matched. */

/* Latin script, so it can go in the chips. Anything with a letter outside
   Basic Latin / Latin-1 is a native spelling: those are what the search runs
   on internally and what the row highlights show in place. */
const isRoman = s => /^[\x20-\x7EÀ-ɏ]+$/.test(String(s || ""));

/* ---- "Matched:" in English (user, 2026-10-07) ----
   एल के आडवाणी used to read "ell key advani": each word romanized on its own,
   letter names included. The server now says what each row matched, piece by
   piece (r.mparts: [[spelling, letters, own], ...] per phrase), so letter runs print
   as the letters (LK) and every other word as the English the English channels
   write for it (/api/dash/english: आडवाणी -> Advani, सेबी -> SEBI, मैट -> Matt).
   The MATCHED word, not the query: मैट संधु reads "Matt Sandhu". English rows
   show their words as written. data-mw keeps api.js fillMatchedWords off them. */
const WORD_ENGLISH = `${location.protocol}//${location.hostname}:5010/api/dash/english`;
const _englishCache = new Map();          // `${lang}\u0000${word}` -> English

// Words found APART (the Distant tab) are not the phrase: each word is its own
// chip, in the orange of the "words found apart" tag, never one "Kapil Dev"
// chip (user, 2026-10-08: "Matched said Kapil Dev but Kapil and Dev were
// highlighted separately -- show each word separately in an orange card").
function matchedChips(phrases, apart) {
  const items = apart ? phrases.flat() : phrases.map(ws => ws.join(" "));
  const attrs = apart
    ? ` class="matched-word apart" title="Found apart: not next to the other words of the search"`
    : ` class="matched-word"`;
  return [...new Set(items)].map(w => `<span${attrs}>${esc(w)}</span>`).join("");
}
function matchedPartsRow(parts, language, apart) {
  const phrases = parts.map(ph => ph.map(([w, l]) => l || w));
  return `<div class="matched-row matched-parts" data-mw="1" data-lang="${esc(language || "")}"
               data-apart="${apart ? 1 : 0}" data-parts="${esc(JSON.stringify(parts))}">
    <span class="matched-label">Matched:</span>
    <span class="matched-list">${matchedChips(phrases, apart)}</span>
  </div>`;
}

// A piece marked `own` (third element, a Close / Distant row's word that is not
// an exact spelling of the search: Punjabi ਭਾਰਤ for "Bharatiya") is read as
// the transcript writes it -- "Bharat", never the searched word -- so a Close
// row no longer reads like an Exact one (user, 2026-10-12).
async function fillMatchedEnglish(scope, asked) {
  const askedKey = [].concat(asked || []).join("\u0001");
  const rows = [...document.querySelectorAll(`${scope} .matched-parts:not([data-en])`)];
  rows.forEach(el => { el.dataset.en = "1"; });
  const partsOf = el => { try { return JSON.parse(el.dataset.parts || "[]"); } catch (e) { return []; } };
  const key = (lang, w, own) => `${own ? "" : askedKey}\u0002${own ? 1 : 0}\u0002${lang}\u0000${w}`;
  const byLang = new Map();                // `${own}\u0000${lang}` -> words
  for (const el of rows) {
    const lang = el.dataset.lang || "";
    for (const ph of partsOf(el)) for (const [w, l, own] of ph) {
      if (l || isRoman(w) || _englishCache.has(key(lang, w, own))) continue;
      const g = `${own ? 1 : 0}\u0000${lang}`;
      if (!byLang.has(g)) byLang.set(g, new Set());
      byLang.get(g).add(w);
    }
  }
  for (const [g, set] of byLang) {
    const [ownFlag, lang] = g.split("\u0000");
    const own = ownFlag === "1";
    const words = [...set];
    for (let i = 0; i < words.length; i += 100) {
      const chunk = words.slice(i, i + 100);
      const qs = new URLSearchParams({ lang });
      chunk.forEach(w => qs.append("word", w));
      if (!own) [].concat(asked || []).forEach(a => qs.append("asked", a));
      let got = {};
      try {
        const resp = await fetch(`${WORD_ENGLISH}?${qs}`);
        got = (await resp.json()).english || {};
      } catch (e) { /* the words as written stay */ }
      chunk.forEach(w => { if (got[w]) _englishCache.set(key(lang, w, own), got[w]); });
    }
  }
  for (const el of rows) {
    if (!el.isConnected) continue;
    const lang = el.dataset.lang || "";
    // one phrase, one case: "Mad Sandhu", not "mad Sandhu" (as the server's export)
    const nameCase = ws => ws.some(w => /[A-Z]/.test(w))
      ? ws.map(w => /^[a-z]/.test(w) ? w[0].toUpperCase() + w.slice(1) : w) : ws;
    const phrases = partsOf(el).map(ph => nameCase(ph.map(([w, l, own]) =>
      l || (isRoman(w) ? w : (_englishCache.get(key(lang, w, own)) || w)))));
    el.querySelector(".matched-list").innerHTML = matchedChips(phrases, el.dataset.apart === "1");
  }
}

/* Read the native spellings the search matched, in roman, and add them to the
   chips. One request, from the same cached romanize() the "Matched:" strips
   use, so a page full of results pays for each reading once.

   Language comes from the results themselves rather than from the query: a
   roman term is spelled into every language the archive holds, and the one
   that actually matched is the one the rows are in. */
/* {spelling as written: "IRDA"} for the abbreviations the server matched as
   letter names (आई आर डी ए). Shown as the letters, in the chips and under each
   row, instead of a romanization of each letter name ("aaee aar dee aeye"). */
const abbrLetters = () => Object.fromEntries(Object.entries(state.why || {})
  .filter(([, w]) => w && w.letters).map(([k, w]) => [k, w.letters]));

async function addRomanChips(d, terms, seq) {
  const native = (d.matched_variants || []).filter(v => !isRoman(v)).slice(0, 12);
  if (!native.length) return;
  const lang = ((d.rows || [])[0] || {}).language || "hindi";
  const letters = abbrLetters();
  const toRead = native.filter(v => !letters[v]);
  let map = {};
  if (toRead.length) {
    try { map = await romanize(toRead, lang); }
    catch (e) { if (toRead.length === native.length) return; }   // no readings, chips stay as typed
  }
  if (seq !== loadSeq) return;             // a newer search owns the page
  const seen = new Set(state.expanded.map(t => t.toLowerCase()));
  const extra = [];
  native.forEach(v => {
    const r = letters[v] || (map[v] || [])[0];
    if (!r || seen.has(r.toLowerCase())) return;
    seen.add(r.toLowerCase());
    extra.push(r);
  });
  if (!extra.length) return;
  state.expanded = state.expanded.concat(extra);
  renderExpanded();
}

/* Which writing system a spelling is in. Enough to tell the languages of this
   archive apart — Hindi and Marathi share Devanagari and cannot be separated
   here, which is why the preview below allows that script two chips. */
const SCRIPTS = [
  ["deva", /[ऀ-ॿ]/], ["beng", /[ঀ-৿]/],
  ["guru", /[਀-੿]/], ["gujr", /[઀-૿]/],
  ["orya", /[଀-୿]/], ["taml", /[஀-௿]/],
  ["telu", /[ఀ-౿]/], ["knda", /[ಀ-೿]/],
  ["mlym", /[ഀ-ൿ]/],
];
const scriptOf = s => (SCRIPTS.find(([, re]) => re.test(s)) || ["latin"])[0];
/* Scripts two searched languages write in: Hindi and Marathi, Bengali and Assamese. */
const SHARED_SCRIPTS = new Set(["deva", "beng"]);

/* The closed row, which is the one an operator actually reads. Taking the
   first five of the list gave five Hindi spellings of "police" and no sign
   that it had also matched Tamil, Kannada, Punjabi and Bengali — the row's
   whole job is to say how wide the search went, and it was reporting the
   opposite. So the preview takes a spelling from each SCRIPT instead, and the
   expander still opens the full sixty. */
function eqPreview(all, typed) {
  // What was TYPED is never budgeted away. The per-script quota below is about
  // how many SPELLINGS of a word to preview; a second chip is not a spelling
  // of the first, it is half the query. Budgeting them together meant that
  // searching "mahaveer jain" and "chandraprakash" showed the first term and
  // silently dropped the second — one Latin item was the whole Latin quota —
  // so the row read as if the second chip had never been searched. It had:
  // the answer carried 894 spellings for it and matched five of them.
  const out = all.slice(0, typed);
  const per = {};
  const max = SCRIPTS.length + SHARED_SCRIPTS.size + 1;     // + one Latin chip
  for (const t of out) per[scriptOf(t)] = (per[scriptOf(t)] || 0) + 1;
  for (const t of all.slice(typed)) {
    const sc = scriptOf(t);
    per[sc] = (per[sc] || 0) + 1;
    // Devanagari and Bengali twice: each is two of the languages named here.
    if (per[sc] <= (SHARED_SCRIPTS.has(sc) ? 2 : 1)) out.push(t);
    if (out.length >= max + typed) break;
  }
  return out;
}

/* One line saying why a spelling is in the results, for the chip's tooltip.

   A band is a verdict without an argument: an operator who sees ओल under a
   search for "ola" cannot tell a bug from a spelling that genuinely reads
   "oll", and the reading is already computed to decide the band. So it is
   shown rather than kept — "reads as: oll, ol — 80%" answers the question the
   chip otherwise raises. */
function chipTitle(t) {
  const w = (state.why || {})[t];
  if (!w) return "";
  const bits = [];
  if ((w.reads || []).length) bits.push(`reads as: ${w.reads.join(", ")}`);
  if (w.score != null) bits.push(`${Math.round(w.score)}% match`);
  // The note explains itself when there is no reading to show (a translation,
  // or a spelling the model ranked); beside a reading it would just repeat it.
  if (w.why && w.why !== "read back") bits.push(w.why);
  return bits.join(" · ");
}

/* What the QUERY was searched as (user, 2026-10-09: "separate i mean
   transliteration variants and translation variants for query, not matched
   results"): each typed term's transliterations and translations in every
   language, from the server (hybrid_search.query_variants -- the variants the
   search kept, so a translation it dropped is not shown). One chip per
   spelling, named by its languages; closed, a language's first spelling,
   open, all five. An abbreviation's rows are its letters as said in each
   script and its approved full forms' translations and spellings. */
const VARIANT_ROWS = [
  ["full", "Full forms"],
  ["translit", "Transliterations"],
  ["translation", "Translations"],
  ["synonym", "Synonyms"],
];
const LANG_ORDER = ["hindi", "marathi", "gujarati", "punjabi", "bengali", "assamese", "odia",
                    "tamil", "telugu", "kannada", "malayalam", "urdu", "english"];
const langName = l => String(l || "").split("/")
  .map(x => x.charAt(0).toUpperCase() + x.slice(1)).join("/");
const langRank = l => {
  const i = LANG_ORDER.indexOf(String(l || "").split("/")[0]);
  return i < 0 ? LANG_ORDER.length : i;
};
const variantRow = v => v.kind === "full form" || v.kind === "abbreviation" ? "full"
  : v.kind === "translation" ? "translation"
  : v.kind === "synonym" ? "synonym" : "translit";

/* {row: [{form, langs, tip}]} for one term. Closed, each language keeps its
   first spelling of each thing it spells (the term, or each full form). */
function variantChips(vs, open) {
  const rows = Object.fromEntries(VARIANT_ROWS.map(([k]) => [k, new Map()]));
  const firsts = new Set();
  // CM has two full forms: closed, only the first one's ten translations
  const lead = (vs.find(v => v.kind === "full form") || {}).form;
  let total = 0;
  for (const v of vs) {
    const row = variantRow(v);
    const first = `${row}\u0000${v.lang}\u0000${v.of || ""}\u0000${v.kind}`;
    const isFirst = !firsts.has(first) && (!v.of || v.kind === "letters" || row === "full" || v.of === lead);
    firsts.add(first);
    const m = rows[row];
    if (!m.has(v.form)) { m.set(v.form, { form: v.form, langs: [], of: v.of, kind: v.kind, first: false }); total++; }
    const c = m.get(v.form);
    if (v.lang && !c.langs.includes(v.lang)) c.langs.push(v.lang);
    c.first = c.first || isFirst;
  }
  let shown = 0;
  const out = {};
  for (const [k] of VARIANT_ROWS) {
    const list = [...rows[k].values()].filter(c => open || c.first || k === "full");
    list.sort((a, b) => langRank(a.langs[0]) - langRank(b.langs[0]));
    shown += list.length;
    out[k] = list;
  }
  return { rows: out, shown, total };
}

function variantTip(c) {
  const langs = c.langs.map(langName).join(", ");
  if (c.kind === "full form") return `full form of ${c.of}`;
  if (c.kind === "abbreviation") return `abbreviation of ${c.of}`;
  if (c.kind === "letters") return `${c.of} as its letters are said in ${langs}`;
  const what = c.kind === "translation" ? "translation" : c.kind === "synonym" ? "synonym" : "transliteration";
  return `${langs} ${what}${c.of ? ` of ${c.of}` : ""}`;
}

/* The query's variants live behind a button of their own (user, 2026-10-09:
   "give me a drop down separate button to show translation, transliteration
   etc ... also on the synonym"): the expanded query stays the typed words and
   the spellings matched, and the button opens every transliteration,
   translation, synonym and full form the query was searched as, one tab per
   kind. The tab picked is remembered in this browser. */
const EQ_TABS = [["all", "All"], ["translit", "Transliterations"], ["translation", "Translations"],
                 ["synonym", "Synonyms"], ["full", "Full forms"]];
const EQ_TAB_KEY = "search.eqTab";
function eqTab() {
  if (state.eqTab) return state.eqTab;
  try { state.eqTab = localStorage.getItem(EQ_TAB_KEY) || "all"; } catch (e) { state.eqTab = "all"; }
  return state.eqTab;
}

function renderExpanded() {
  const wrap = document.getElementById("expanded-query");
  const chips = document.getElementById("eq-chips");
  const more = document.getElementById("eq-more");
  const all = state.expanded;
  const qv = (state.queryVariants || []).filter(t => (t.variants || []).length);
  // One chip is just the word that was typed, which is already in the field
  // above it — the row earns its space only when it says the query grew.
  wrap.classList.toggle("hidden", all.length < 2 && !qv.length);
  if (all.length < 2 && !qv.length) return;
  wrap.appendChild(more);                  // out of the rows before they are redrawn
  // EVERY typed term is marked as typed, not just the first. With two chips
  // the second one was drawn as though it were a generated spelling of the
  // first, which is the same mistake the preview quota made.
  const typed = state.typedCount || 1;
  const chip = (t, cls, tip, lang) => `<span class="eq-chip${cls}"${tip ? ` title="${esc(tip)}"` : ""}>${
    lang ? `<span class="eq-lang">${esc(lang)}</span>` : ""}${esc(t)}</span>`;
  const line = (key, label, body) => `<div class="eq-line eq-${key}">
    <span class="eq-glabel">${esc(label)}</span><div class="eq-gchips">${body}</div></div>`;

  // The variants, every one: the panel scrolls, so nothing is held back.
  const tab = eqTab();
  const counts = { all: 0, translit: 0, translation: 0, synonym: 0, full: 0 };
  const sections = [];
  for (const t of qv) {
    const { rows: vr } = variantChips(t.variants, true);
    for (const [k, label] of VARIANT_ROWS) {
      counts[k] += vr[k].length;
      if (!vr[k].length || (tab !== "all" && tab !== k)) continue;
      sections.push(line(k, qv.length > 1 ? `${label} · ${t.term}` : label, vr[k].map(c => chip(
        c.kind === "full form" ? `${c.form} (${c.of})` : c.form, "", variantTip(c),
        c.kind === "full form" || c.kind === "abbreviation" ? "" : c.langs.map(langName).join(" · "))).join("")));
    }
  }
  counts.all = counts.translit + counts.translation + counts.synonym + counts.full;
  // Synonyms: the engine searches none while HSEARCH_SYNONYMS is off (it
  // measured 0.929 -> 0.921), and the tab says so rather than being empty.
  if ((tab === "all" || tab === "synonym") && !counts.synonym) {
    sections.push(line("synonym", "Synonyms",
      `<span class="eq-none">${state.synonymsOn ? "none for this search" : "off — not searched"}</span>`));
  }
  const tabs = EQ_TABS.filter(([k]) => k !== "full" || counts.full).map(([k, label]) =>
    `<button type="button" class="eq-tab${k === tab ? " is-on" : ""}" data-tab="${k}">${esc(label)}${
      k === "synonym" && !counts.synonym ? "" : ` <span class="eq-count">${counts[k]}</span>`}</button>`).join("");
  const dd = qv.length ? `<div class="dd eq-dd${state.eqDdOpen ? " open" : ""}">
      <button type="button" class="filter-control eq-dd-btn" aria-expanded="${state.eqDdOpen ? "true" : "false"}"
              title="Every transliteration, translation and synonym the query was searched as">
        Translations &amp; transliterations <span class="eq-count">${counts.all}</span><span class="chev">&#9662;</span></button>
      <div class="dd-menu eq-dd-menu"><div class="eq-tabs">${tabs}</div>
        <div class="dd-list eq-dd-list">${sections.join("") || `<div class="dd-empty">Nothing of this kind for this search.</div>`}</div></div>
    </div>` : "";

  const rows = [line("typed", "Typed", all.slice(0, typed).map(t => chip(t, " is-typed", chipTitle(t))).join("") + dd)];
  // The spellings the search actually FOUND, as before: a chip per script
  // closed, every one open.
  let hidden = 0;
  const matched = all.slice(typed);
  if (matched.length) {
    const shown = state.eqOpen ? matched : eqPreview(all, typed).slice(typed);
    hidden = matched.length - shown.length;
    rows.push(line("matched", "Matched spellings", shown.map(t => chip(t, "", chipTitle(t))).join("")));
  }
  chips.innerHTML = rows.join("");
  // Against what the row actually left out, not a fixed number: an expander
  // offering "all 11" for two more is noise.
  more.classList.toggle("hidden", hidden <= 0 && !state.eqOpen);
  chips.lastElementChild.querySelector(".eq-gchips").appendChild(more);
  // Labelled both ways. A bare "›" said neither how much more there was nor
  // that it would go back — the way out of a sixty-chip row was a chevron that
  // looked like the one that opened it.
  more.classList.toggle("is-open", state.eqOpen);
  more.innerHTML = state.eqOpen
    ? `Show less &#9652;`
    : `+${hidden} more &#9662;`;
  more.title = state.eqOpen ? "Collapse back to one spelling per language"
    : `Show all ${matched.length} matched spellings`;
}

/* Row order is the server's: each tab newest said-time first (user: "always
   show recent date and recent slots first"), so batches only ever append. */
async function load() {
  if (state.mode === "sentence") return loadSentence();
  const body = document.getElementById("search-body");
  const st = bar.getState();
  // A different question gets its groups worked out again; the same question
  // asked with a bigger batch, or with folding turned off, keeps the tab you
  // are reading. Fingerprinted rather than flagged at the call sites, because
  // load() is reached from the filter bar, two toggles, a saved search and the
  // tabs themselves, and any one of them could be missed.
  const qkey = JSON.stringify([st.terms, st.keywords, st.from, st.to, st.channels, state.ops]);
  if (qkey !== state.queryKey) {
    state.queryKey = qkey;
    state.userPicked = false;
    state.band = null;
    state.bandCounts = {};
    state.group = null;
    state.name = null;
  }
  // Group repeats changes the figures but not the question: the open tab
  // stays, and the counts are read again from this answer. Every answer's
  // `bands` (and hsearch's `summary`) describe the whole search, whatever tab
  // it was asked for, so a tab's answer can supply them. Without this the
  // switch changed the rows but left Results Found and the tab counts as they
  // were.
  const recount = state.band === null || state.collapse !== state.countedCollapse;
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
    body.innerHTML = `<tr><td colspan="3" class="tbl-empty">Type a word above to search all transcripts — Enter adds it as a chip, so you can search several words at once.</td></tr>`;
    state.rows = []; state.total = 0; state.matched = 0;
    state.summary = null;
    state.expanded = [];
    state.why = {};
    state.queryVariants = [];
    renderStats(); renderExpanded(); renderOverview();
    document.getElementById("pager").innerHTML = "";
    document.getElementById("range-label").textContent = "";
    return;
  }
  body.innerHTML = `<tr><td colspan="3" class="tbl-empty">Searching…</td></tr>`;
  // Every search starts the table over: batches only ever append to the
  // search that asked for them.
  state.shown = 0;
  state.prevBand = 0;
  state.prevDay = null;
  state.done = false;
  state.autoFrom = 0;
  const params = filterParams(searchState(st), searchExtras({ page: 1 }));
  const seq = ++loadSeq;
  try {
    const d = await searchGet(st, params);
    if (seq !== loadSeq) return;      // a newer search is already on screen
    state.total = d.total;
    state.matched = d.matched_segments || d.total;
    state.shown = (d.rows || []).length;
    // The first answer of a query is unfiltered by tab, so its figures are the
    // whole search's. The previous engine sends no `summary` and no channel
    // count; its first answer's totals stand in.
    if (recount) {
      const whole = Object.values(d.bands || {}).reduce((a, b) => a + b, 0);
      state.summary = d.summary || (state.band === null
        ? { results: d.total, repeats: Math.max(0, state.matched - d.total), channels: null }
        : { results: whole, repeats: null, channels: null });
      state.countedCollapse = state.collapse;
    }
    state.variants = d.variants || [];
    // Two numbers, and the difference between them is the whole point of the
    // grouping: how many moments to look at, out of how many segments matched.
    // Both go to the summary bar (renderStats), which is the only place the
    // page states them now.
    state.rows = [...(d.rows || [])];
    // The chips above the results: what was typed, then what the query widened
    // to — in English. The corpus spellings are native-script by nature (34 of
    // them for "modi") and a row of Devanagari says nothing to an operator
    // working in English, so the native ones are shown by their roman READING
    // instead of being dropped: "modi · modee · maadi" is the same fact in the
    // language the desk works in. Painted twice — typed terms immediately, the
    // readings when the transliteration service answers — so the row never
    // waits on a model.
    // Every spelling the query actually matched, in whatever script the corpus
    // writes it — योगी आदित्यनाथ next to yogi adityanath, and the same for
    // Tamil, Telugu, Kannada, Marathi. The roman-only filter that used to be
    // here answered "what did I type" when the question is "what was searched":
    // a native spelling is what the rows are highlighted on, so leaving it out
    // hid the half of the expansion that did the work. The roman READINGS are
    // still added below, so a desk working in English can read the row either
    // way.
    state.why = d.variant_why || {};
    // what each typed term was searched AS: its own transliterations and
    // translations per language (hybrid_search.query_variants)
    state.queryVariants = d.query_variants || [];
    state.synonymsOn = !!d.synonyms_on;
    state.expanded = terms.concat(
      (d.matched_variants || []).filter(v => !terms.includes(v)));
    // How many leading entries of `expanded` are the query itself.
    state.typedCount = terms.length;
    state.eqOpen = false;
    renderExpanded();
    addRomanChips(d, terms, seq);
    renderStats();
    if (recount) renderOverview();
    // `bands` counts the WHOLE match set however narrow the open tab is, so the
    // tab row keeps stating what else this search found. Only the first answer
    // of a query carries it; a band-filtered answer describes the same set.
    if (recount) {
      state.bandCounts = d.bands || {};
      state.relatedPending = !!d.related_pending;
      state.rerankPending = !!d.rerank_pending;
      // Ask mode (test, 2026-10-30): how the engine read the request.
      state.intent = d.intent || null;
      // Card search (test, 2026-11-01): the 4 hours of cards the engine on :5014 searched.
      state.cards = d.cards || null;
    }
    // Named by whichever engine answered, before the tabs are drawn from them.
    if (d.band_labels) state.bandLabels = d.band_labels;
    // First answer for this query: open the tightest group it found. If that is
    // the only group, the answer in hand IS that group and asking again would
    // fetch the same rows under a narrower name.
    // Test page (user, 2026-10-28: "remove mentions tab, only show best and
    // related"): Best matches first, else Related; while neither is in, the
    // table says so and pollRelated opens one when it arrives.
    const present = presentBands();
    if (state.band === null && (present.includes(RERANK_BAND) || relatedBands().length)) {
      state.band = present.includes(RERANK_BAND) ? RERANK_BAND : relatedBands()[0];
      load(); return;
    }
    renderTabs();
    state.whoGroups = state.band === PARTIAL_BAND ? (d.who_groups || []) : [];
    if (state.group && !state.whoGroups.some(g => g.key === state.group)) state.group = null;
    renderWho();
    state.nameGroups = RELATED_BANDS.includes(state.band) ? (d.name_groups || []) : [];
    if (state.name && !state.nameGroups.some(g => g.key === state.name)) state.name = null;
    renderRelNote();
    state.dayCounts = d.day_counts || {};
    // The "Searched as: बीसीआई · बीसीआर · बीएसआई …" strip that used to run
    // along the top of the results is gone: it listed up to ten native-script
    // spellings of every term, which is the noisiest possible way to say
    // "the query was widened" to operators who work in English. The expanded
    // query chips above say the same thing in one line, in roman.
    //
    // The one thing that strip carried and the chips cannot is a FAILURE, so
    // that part became a toast: with the transliteration service down a term
    // is spelled by mechanical rule instead of by the model, those spellings
    // match almost nothing, and the result looks exactly like "this word is
    // not in the archive". It clears itself — a degraded resolution is never
    // cached — so the message is "search again in a moment".
    if (d.translit_source === "rule-based") {
      toast(`Transliteration service did not answer, so “${terms.join("”, “")}” `
            + `was spelled by rule — these results are incomplete. `
            + `Search again in a moment.`, "error");
    }
    if (d.query_error) {
      body.innerHTML = `<tr><td colspan="3" class="tbl-empty">${esc(d.query_error)}.<br>
        Use <b>AND</b>, <b>OR</b>, <b>NOT</b> in capitals, "quoted phrases" and ( ) —
        for example <span class="mono">Tech Mahindra OR "Tech M"</span>.</td></tr>`;
      document.getElementById("pager").innerHTML = "";
      document.getElementById("range-label").textContent = "";
      return;
    }
    if (state.band === null) {
      // The word answer comes first, and this page shows no word tab.
      state.rows = []; state.shown = 0; state.total = 0; state.done = true;
      renderWaiting();
    } else if (!d.rows.length) {
      // Name what was actually searched. In keyword-only mode `terms` is
      // empty, and interpolating it rendered "No matches for “”".
      // (The severity note that used to hang off this message went with the
      // severity chips: this page filters transcripts, not alerts.)
      const asked = terms.concat((d.keywords || []).map(k => k.keyword));
      body.innerHTML = `<tr><td colspan="3" class="tbl-empty">No matches for “${
        esc(asked.join('”, “'))}”.</td></tr>`;
    } else {
      // Separators only while the table holds more than one group. With a tab
      // open it holds exactly one, and a heading naming the tab you are on says
      // nothing — सरकार reads "sarkaar" rather than "sarkar", so every row of
      // it sits in "close" together.
      state.grouped = state.band === null && Object.keys(d.bands || {}).length > 1;
      state.bandLabels = d.band_labels;
      state.asked = terms.concat((d.keywords || []).map(k => k.keyword));
      body.innerHTML = renderRows(state.rows, true);
      bindRows();
      // Not awaited: readings land after the rows are painted, so a slow
      // reading model never holds up the results themselves.
      fillMatchedWords("#search-body", state.asked, abbrLetters());
      fillMatchedEnglish("#search-body", state.asked);
      // Nothing is opened, and nothing plays, until a row is clicked. The panel
      // used to open the first hit on every answer — including every tab switch
      // and every re-search — which starts an hour-long recording playing at
      // whatever volume the machine is set to, while the operator is still
      // reading the list to decide what they want. Choosing the row is the
      // operator's move.
    }
    // Same end marker as a continuation batch: a first page that did not
    // fill is the whole result set.
    if (state.shown < state.pageSize) state.done = true;
    renderFoot();
    const pollKey = `${state.queryKey}|${state.collapse}`;
    if ((state.relatedPending || state.rerankPending) && state.relPollKey !== pollKey) {
      state.relPollKey = pollKey;
      if (state.cards && state.rerankPending) pollCards(pollKey, 0); else pollRelated(pollKey, 0);
    }
    // Only backfill if the first paint left room under the budget — at a batch
    // size of 1000 it already did not, and loadMore's do-while would fetch a
    // further 100 before it ever tested the condition.
    if (!state.done && state.shown < autoBudget()) loadMore();
  } catch (e) {
    // A stale request's failure must not replace a newer request's results.
    if (seq !== loadSeq) return;
    body.innerHTML = `<tr><td colspan="3" class="tbl-empty">Search failed: ${esc(e.message)}</td></tr>`;
  }
}

/* One batch's worth of rows, band separators included. `first` says whether
   this is the start of the table: a batch that STARTS inside a looser group
   is labelled too, or rows that are not what was typed would arrive under no
   heading at all. */
function renderRows(rows, first) {
  if (state.cards && state.cards.v2 && state.v2group) {        // v2 TEST: one heading per cross-channel story group
    const order = [...rows].sort((a, b) => (a.group_id ?? 1e9) - (b.group_id ?? 1e9) || String(a.air_time).localeCompare(String(b.air_time)));
    let prev = null;
    return order.map(r => {
      const head = r.group_id !== prev ? `<tr class="day-sep"><td colspan="3">${esc(r.group_label || "")}<span>${r.group_n} ${r.group_n === 1 ? "clip" : "clips"} across ${r.group_channels} ${r.group_channels === 1 ? "channel" : "channels"}</span></td></tr>` : "";
      prev = r.group_id; return head + resultRow(r);
    }).join("");
  }
  return rows.map((r, i) => {
    const band = r.match_band || 0;
    const sep = state.grouped && ((first && i === 0) ? band > 0 : band !== state.prevBand)
      ? bandRow(band, state.asked, state.bandLabels) : "";
    state.prevBand = band;
    // Each tab is newest first, so its rows fall into days: one heading per
    // said-day, with that day's count in this list (the server's day_counts).
    const day = String(r.air_time || "").slice(0, 10);
    let dsep = "";
    // Best matches is in the reranker's order, not by day: no day headings.
    if (!state.grouped && state.band !== RERANK_BAND && day && day !== state.prevDay) {
      const c = state.dayCounts[day];
      dsep = `<tr class="day-sep"><td colspan="3">${esc(dayLabel(day))}${
        c ? `<span>${c.toLocaleString()} ${c === 1 ? "result" : "results"}</span>` : ""}</td></tr>`;
    }
    state.prevDay = day || state.prevDay;
    return sep + dsep + resultRow(r);
  }).join("");
}

/* Rebound after every batch rather than once: rows appended later are new
   elements and carry no handler of their own. Cheap — the listener is added
   to the rows that do not have one yet. */
function bindRows() {
  document.querySelectorAll("#search-body tr[data-seg]:not([data-bound])").forEach(tr => {
    tr.dataset.bound = "1";
    tr.addEventListener("click", () => openRow(tr));
  });
}

/* Open one row in the panel. Also what the first paint calls, so "the row
   playing" and "the row you clicked" are one code path and cannot mark
   themselves differently. */
function openRow(tr) {
  if (!tr) return;
  document.querySelectorAll("#search-body tr").forEach(x => {
    x.classList.toggle("selected", x === tr);
    x.classList.toggle("is-playing", x === tr);
  });
  // Story rows (test, 2026-11-15) carry the story's start in the recording: the player opens the database chunk
  // at or just before it and jumps on to where the story begins.
  Player.open(tr.dataset.seg, { variants: state.variants, title: "PREVIEW",
                                startSec: tr.dataset.start != null ? Number(tr.dataset.start) : null });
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
      const sentence = state.mode === "sentence";
      const d = sentence
        ? await sentenceGet(sentenceQuery(), { offset: state.shown, page_size: want })
        : await searchGet(bar.getState(), filterParams(searchState(bar.getState()),
            searchExtras({ offset: state.shown, page_size: want })));
      if (seq !== loadSeq) return;     // the operator searched something else
      state.shown += d.rows.length;
      // A short batch is the end of what can be paged to, and it is the only
      // end marker worth trusting. The count is of everything that MATCHED,
      // while the server keeps an ordered slice of it — on a result set of
      // millions the rows run out first, and without this the footer would go
      // on offering more and delivering nothing.
      if (d.rows.length < want) state.done = true;
      // More rows and nothing else: the counts stay those of the first answer
      // (the server pages the same match set, see hsearch_app.dash_search).
      state.rows.push(...d.rows);
      document.getElementById("search-body")
        .insertAdjacentHTML("beforeend", sentence ? renderSentRows(d.rows) : (state.cards && state.cards.v2 && state.v2group) ? "" : renderRows(d.rows, false));
      if (state.cards && state.cards.v2 && state.v2group) document.getElementById("search-body").innerHTML = renderRows(state.rows, true);
      bindRows();
      if (!sentence) {
        fillMatchedWords("#search-body", state.asked, abbrLetters());
        fillMatchedEnglish("#search-body", state.asked);
      }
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

/* ---- Sentence mode (user, 2026-10-22) ----
   One question in the operator's own words. The search service finds transcript
   chunks by meaning, in every language, reranks them against the whole sentence
   and returns only those that clear its relevance line: Highly relevant, then
   Relevant. No answer is written and nothing below the line is offered, so an
   empty answer says so instead of showing weak matches. None of the keyword
   furniture applies: no match-level tabs, no Mentions / Related split, no AND /
   OR / NOT, no expanded spellings. */
function sentenceQuery() {
  // The chips are one sentence: typed as several, they are read as one.
  return (bar.getState().terms || []).join(" ").replace(/\s+/g, " ").trim();
}
function sentenceGet(q, extra) {
  const st = Object.assign({}, bar.getState(), { terms: [q], keywords: [] });
  return apiGet(`${WORD_SEARCH}?${filterParams(st, Object.assign(
    { mode: "sentence", page_size: state.pageSize }, state.collapse ? {} : { collapse: 0 }, extra))}`);
}
function clearKeywordFurniture() {
  state.band = null; state.bandCounts = {}; state.group = null; state.name = null;
  state.expanded = []; state.queryVariants = []; state.why = {}; state.relatedPending = false;
  state.rerankPending = false;
  state.whoGroups = []; state.nameGroups = [];
  renderExpanded(); renderOverview(); renderWho(); renderRelNote();
}
async function loadSentence() {
  const body = document.getElementById("search-body");
  const q = sentenceQuery();
  clearKeywordFurniture();
  state.shown = 0; state.prevTier = null; state.prevDay = null; state.done = false; state.autoFrom = 0;
  state.rows = []; state.total = 0; state.sentInfo = null; state.summary = null;
  const seq = ++loadSeq;
  if (!q) {
    renderSentHead(); renderSentNote();
    body.innerHTML = `<tr><td colspan="3" class="tbl-empty">Ask a question in your own words, for example
      <i>what did the RBI governor say about inflation</i>, and press Search.<br>
      Transcript chunks are found by meaning in every language and ranked by how relevant they are to the whole question.</td></tr>`;
    renderStats(); renderFoot();
    return;
  }
  renderSentHead(); renderSentNote();
  body.innerHTML = `<tr><td colspan="3" class="tbl-empty">Searching by meaning… the first search of a question can take up to half a minute.</td></tr>`;
  document.getElementById("pager").innerHTML = "";
  document.getElementById("range-label").textContent = "";
  try {
    const d = await sentenceGet(q, { page: 1 });
    if (seq !== loadSeq) return;               // a newer search is already on screen
    if (d.mode !== "sentence") {
      body.innerHTML = `<tr><td colspan="3" class="tbl-empty">Sentence search is not available on the search service right now.
        Switch to <b>Keyword</b> to search.</td></tr>`;
      return;
    }
    state.sentInfo = d.sentence || {};
    state.total = d.total || 0;
    state.rows = [...(d.rows || [])];
    state.shown = state.rows.length;
    state.summary = d.summary || null;
    state.countedCollapse = state.collapse;
    state.variants = d.variants || [];
    state.dayCounts = d.day_counts || {};
    renderStats(); renderSentHead(); renderSentNote(d.warnings);
    if (!state.rows.length) {
      body.innerHTML = `<tr><td colspan="3" class="tbl-empty sent-empty"><b>No sufficiently relevant results</b> for “${esc(q)}”.<br>
        No transcript chunk in this period cleared the relevance threshold, so weak matches are not shown.
        Try rephrasing the question, widening the date range, or switching to <b>Keyword</b>.</td></tr>`;
      state.done = true;
      renderFoot();
      return;
    }
    body.innerHTML = renderSentRows(state.rows);
    bindRows();
    if (state.shown < state.pageSize) state.done = true;
    renderFoot();
    if (!state.done && state.shown < autoBudget()) loadMore();
  } catch (e) {
    if (seq !== loadSeq) return;
    body.innerHTML = `<tr><td colspan="3" class="tbl-empty">Sentence search failed: ${esc(e.message)}</td></tr>`;
  }
}
/* The header of the one result list: what the list is, and how many rows each
   section holds (counted by the service for the whole answer, not the rows
   loaded so far). */
function renderSentHead() {
  const host = document.getElementById("srch-tabs");
  const t = (state.sentInfo || {}).tiers || {};
  const n = x => (x || 0).toLocaleString();
  const counts = state.sentInfo
    ? `<div class="sent-counts">
         <span class="tier-chip tier-hi" title="Chunks the reranker reads as answering the question (relevance 80% or more)">Highly relevant<b>${n(t.high)}</b></span>
         <span class="tier-chip tier-rel" title="Chunks about the question that may not fully answer it (relevance 50-80%)">Relevant<b>${n(t.relevant)}</b></span>
       </div>` : "";
  host.innerHTML = `<div class="sent-head">
      <div class="sent-title">Sentence results<span class="sent-sub">Transcript chunks ranked by relevance to the whole question, found by meaning in every language. No answer is generated.</span></div>
      ${counts}</div>`;
}
/* What the service did with the sentence: a name it required, a name it left to
   meaning, a name not said in this period. Shown once, above the rows. */
function renderSentNote(warnings) {
  const host = document.getElementById("sent-note");
  const info = state.sentInfo || {};
  const notes = (info.notes || []).concat(warnings || []);
  const req = info.required || (info.entities || []).filter(e => e.guard).map(e => e.text);
  const parts = [];
  if (req && req.length) parts.push(`<p><b>Required in or near every chunk:</b> ${req.map(x => esc(String(x))).join(", ")}</p>`);
  notes.forEach(x => parts.push(`<p>${esc(String(x))}</p>`));
  host.innerHTML = parts.join("");
  host.classList.toggle("hidden", !parts.length);
}
/* Rows in relevance order, so the Highly relevant section comes first; a heading
   starts each section, the first one included. */
function renderSentRows(rows) {
  const t = (state.sentInfo || {}).tiers || {};
  return rows.map(r => {
    const tier = Number(r.match_band) === 10 ? "high" : "relevant";
    let sep = "";
    if (tier !== state.prevTier) {
      const c = tier === "high" ? t.high : t.relevant;
      sep = `<tr class="tier-sep tier-${tier === "high" ? "hi" : "rel"}"><td colspan="3">${
        tier === "high" ? "Highly relevant" : "Relevant"}<span>${(c || 0).toLocaleString()} ${c === 1 ? "result" : "results"}</span></td></tr>`;
    }
    state.prevTier = tier;
    return sep + sentenceRow(r, tier);
  }).join("");
}
function sentenceRow(r, tier) {
  const air = fmtAir(r.air_time);
  const txt = String(r.display_text || r.text || "");
  // r.hl: the spellings of a name the service required, as this row says them.
  const { ranges } = matchRangesLoose(txt, (r.hl && r.hl.length) ? r.hl : []);
  const hi = tier === "high";
  const pct = r.relevance == null ? "" : ` · relevance ${Math.round(r.relevance * 100)}%`;
  const fold = r.folded > 0
    ? `<span class="fold-tag" title="This channel matched in ${r.folded} more chunk${
         r.folded === 1 ? "" : "s"} within the next couple of minutes — one continuous mention">+${r.folded}</span>`
    : "";
  return `
    <tr data-seg="${r.segment_id}" class="tier-row tier-${hi ? "hi" : "rel"}">
      <td class="cell-time">${air.time12}<span class="sub">${air.dateStr}</span><span class="tier-tag tier-${hi ? "hi" : "rel"}" title="${
        hi ? "Highly relevant: reads as answering the question" : "Relevant: about the question, may not fully answer it"}${pct}">${
        hi ? "Highly relevant" : "Relevant"}</span>${fold}</td>
      <td>
        <div class="alert-text">${markRanges(txt, ranges)}</div>
        ${r.entity_note ? `<div class="sent-why">${esc(r.entity_note)}</div>` : ""}
      </td>
      <td><div class="cell-channel">
        ${chanLogo(r.channel_slug, r.channel_name)}
        <div class="chan-name" title="${esc(r.channel_name)}">${
          esc(r.channel_name)}<span class="sub">${esc(r.language)}</span></div>
      </div></td>
    </tr>`;
}
/* The switch. Keyword is what the page opens on; Sentence only when chosen. */
function setMode(m) {
  if (m === state.mode) return;
  state.mode = m;
  document.querySelectorAll("#mode-switch .mode-btn").forEach(b => {
    const on = b.dataset.mode === m;
    b.classList.toggle("is-on", on);
    b.setAttribute("aria-checked", on ? "true" : "false");
  });
  document.body.classList.toggle("sent-mode", m === "sentence");
  const input = document.querySelector("#srch-field input");
  if (input) input.placeholder = m === "sentence" ? "Ask a question in your own words…" : "Search transcripts…";
  if (m === "keyword") {
    renderSentNote();
    state.sentInfo = null;
    renderTabs();
  }
  load();
}
/* Offered only when the search service has sentence mode switched on. */
async function offerSentenceMode() {
  try {
    const h = await apiGet(`${ENGINE}/api/health`);
    if (h && h.sentence_mode) document.getElementById("mode-switch").classList.remove("hidden");
  } catch (e) { /* not reachable: Keyword only, as before */ }
}

/* ---- saved searches ----
   The button both saves and re-runs: a saved search nobody can get back to is
   just a row in a table. Names are the key, so refining one and saving it
   again updates it rather than leaving two nearly-identical entries. */
async function refreshSaved(open) {
  const menu = document.getElementById("saved-menu");
  if (!open) { menu.classList.add("hidden"); return; }
  menu.classList.remove("hidden");
  menu.innerHTML = `<div class="saved-empty">Loading…</div>`;
  let rows = [];
  try { rows = (await apiGet("/api/dash/searches")).rows || []; }
  catch (e) { menu.innerHTML = `<div class="saved-empty">${esc(e.message)}</div>`; return; }
  menu.innerHTML =
    `<button class="saved-new">＋ Save this search…</button>` +
    (rows.length ? rows.map(r => `
      <div class="saved-row" data-id="${r.id}">
        <span class="s-name">${esc(r.name)}
          <span class="s-sub">${esc((r.spec.terms || []).join(", ") || "keywords")}</span>
        </span>
        <button class="s-del" title="Delete this saved search">&#10005;</button>
      </div>`).join("")
      : `<div class="saved-empty">Nothing saved yet.</div>`);

  menu.querySelector(".saved-new").onclick = async () => {
    const st = bar.getState();
    if (!(st.terms || []).length && !(st.keywords || []).length) {
      toast("Nothing to save — search for something first.", "error"); return;
    }
    const name = prompt("Name this search:", (st.terms || []).join(", "));
    if (!name) return;
    try {
      await apiPost("/api/dash/searches", { name, spec: bar.snapshot() });
      toast(`Saved “${name}”`, "ok");
      refreshSaved(true);
    } catch (e) { toast(e.message, "error"); }
  };
  menu.querySelectorAll(".saved-row").forEach(row => {
    row.onclick = async () => {
      const r = rows.find(x => String(x.id) === row.dataset.id);
      if (!r) return;
      menu.classList.add("hidden");
      bar.apply(r.spec);          // puts the controls back and re-runs
      apiPost(`/api/dash/searches/${r.id}/used`).catch(() => {});
    };
    row.querySelector(".s-del").onclick = async e => {
      e.stopPropagation();
      try {
        await apiDelete(`/api/dash/searches/${row.dataset.id}`);
        refreshSaved(true);
      } catch (err) { toast(err.message, "error"); }
    };
  });
}

document.addEventListener("DOMContentLoaded", () => {
  bar = makeFilterBar(document.getElementById("filterbar"), {
    // No saved-keyword picker (user, 2026-09-28): the page searches what is typed.
    dateRange: true, channels: true, keywords: false,
    // The range is a stat above the results here, so the control names it
    // instead of spelling it out and stays the width of its neighbours.
    compactDate: true,
    // The query field is the bar at the top of the page, not a cell in the
    // filter row — the filters narrow a search, they are not one of them.
    searchChips: "Search transcripts…",
    chipsHost: document.getElementById("srch-field"),
    onChange: load,
  });

  document.getElementById("srch-go").addEventListener("click", () => bar.commit());
  document.querySelectorAll("#mode-switch .mode-btn").forEach(b =>
    b.addEventListener("click", () => setMode(b.dataset.mode)));
  offerSentenceMode();
  document.getElementById("clear-all").addEventListener("click", () => bar.clear());

  const saveBtn = document.getElementById("save-search");
  saveBtn.addEventListener("click", e => {
    e.stopPropagation();
    refreshSaved(document.getElementById("saved-menu").classList.contains("hidden"));
  });
  document.addEventListener("click", e => {
    if (!e.target.closest(".saved-wrap")) refreshSaved(false);
  });

  document.getElementById("eq-more").addEventListener("click", () => {
    state.eqOpen = !state.eqOpen; renderExpanded();
  });
  document.getElementById("expanded-query").addEventListener("click", e => {
    if (e.target.closest(".eq-dd-btn")) {
      state.eqDdOpen = !state.eqDdOpen; renderExpanded();
    } else if (e.target.closest(".eq-tab")) {
      state.eqTab = e.target.closest(".eq-tab").dataset.tab;
      try { localStorage.setItem(EQ_TAB_KEY, state.eqTab); } catch (err) { /* this browser only */ }
      renderExpanded();
    }
  });
  document.addEventListener("click", e => {
    if (state.eqDdOpen && !e.target.closest(".eq-dd")) { state.eqDdOpen = false; renderExpanded(); }
  });
  document.addEventListener("keydown", e => {
    if (e.key === "Escape" && state.eqDdOpen) { state.eqDdOpen = false; renderExpanded(); }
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
  const exportBtn = document.getElementById("export-xlsx");
  exportBtn.addEventListener("click", () => exportExcel(exportBtn));
  // Remembered the same way as Group repeats.
  const opsBox = document.getElementById("ops-toggle");
  const opsStore = stateStore("ops");
  // Test page (user, 2026-10-28: "dont want and/or/not toggle or make it
  // ineffective"): no operators, every query is one phrase; the switch is hidden.
  opsBox.checked = false;
  state.ops = false;
  opsBox.addEventListener("change", () => {
    state.ops = opsBox.checked;
    opsStore.save(opsBox.checked);
    load();
  });
  // This page had no initial load — with an empty bar there is nothing to
  // search, so the first request only ever came from a keystroke. A restored
  // chip is a search nobody typed, so the results have to be asked for. With
  // nothing restored load() just paints the same "type a word" empty state
  // the markup already carries.
  load();
});
