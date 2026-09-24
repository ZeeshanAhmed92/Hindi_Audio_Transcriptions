/* Search page: on-demand keyword search across ALL transcripts.
   Multi-term OR search: each chip is a term (roman terms are transliterated,
   native-script terms match as typed). */

let state = { pageSize: 100, total: 0, matched: 0, variants: [],
              shown: 0, prevBand: 0, grouped: false, asked: [],
              bandLabels: null, busy: false, done: false, autoFrom: 0,
              collapse: true,
              // Rows are kept, not just painted: the summary counts channels
              // and the date span from them, and Sort by re-orders what is
              // already loaded rather than re-running the search.
              rows: [], sort: "best", expanded: [], eqOpen: false,
              // Which group of readings the table is showing. null means "the
              // search has not answered yet, so we do not know which groups
              // exist"; after the first answer it is always a real band.
              band: null, bandCounts: {},
              // {spelling: {reads, score, why}} — why each matched spelling
              // landed in the band it did, shown on hover. See _variant_bands.
              why: {} };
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
                       state.band === null ? {} : { band: state.band },
                       extra);
}
/* Plain terms are searched by the cross-script word search (hsearch_app.py,
   same host, port 5010), which answers in this page's own response format --
   the term itself in any language, spelling or sound. Saved keywords and
   and / or / not expressions are evaluated there too. If the service cannot
   be reached, the dashboard's
   search answers instead (for a minute, then the service is tried again), so
   the page never goes dark because a second process is down. */
const WORD_SEARCH = `${location.protocol}//${location.hostname}:5010/api/dash/search`;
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

/* One tab per group the search actually found, with the size of each.
   The groups used to be headings inside one long table, which meant reaching
   the distant readings of a common word was a scroll past ten thousand exact
   ones — and the count of each was never stated at all. */
function renderTabs() {
  const host = document.getElementById("srch-tabs");
  const bands = Object.keys(state.bandCounts)
    .map(Number).filter(b => state.bandCounts[String(b)] > 0)
    .sort((a, b) => a - b);
  if (!bands.length) {
    host.innerHTML = `<button class="active">Results</button>`;
    return;
  }
  const n = x => (x || 0).toLocaleString();
  host.innerHTML = bands.map(b => {
    const label = (state.bandLabels && state.bandLabels[b])
      || BAND_TAB[b] || "Other spellings";
    return `<button data-band="${b}"${b === state.band ? ' class="active"' : ""}>${
      esc(label)}<span class="tab-count">${n(state.bandCounts[String(b)])}</span></button>`;
  }).join("");
  host.querySelectorAll("button[data-band]").forEach(btn => {
    btn.addEventListener("click", () => {
      const b = Number(btn.dataset.band);
      if (b === state.band) return;
      state.band = b;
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
        <div class="chan-name" title="${esc(r.channel_name)}">${
          esc(r.channel_name)}<span class="sub">${esc(r.language)}</span></div>
      </div></td>
    </tr>`;
}

/* ---- the summary above the results ----
   Results and repeats are the server's own numbers for the whole match set.
   Channels and the date span are counted from the rows actually loaded — the
   page pulls 500 of them without being asked, and saying "18 channels" about
   a set nobody has read is worse than saying it about the part on screen, so
   both carry that in their tooltip. */
function renderStats() {
  const n = x => (x || 0).toLocaleString();
  const set = (id, v) => { document.getElementById(id).textContent = v; };
  renderDateStat();
  if (!state.total) {
    ["st-results", "st-repeats", "st-channels"].forEach(i => set(i, "—"));
    return;
  }
  set("st-results", n(state.total));
  set("st-repeats", n(Math.max(0, state.matched - state.total)));
  set("st-channels", n(new Set(state.rows.map(r => r.channel_slug)).size));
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
/* Chips in the closed row. One per script plus the typed word, so nine
   languages fit without the row becoming the page. */
const EQ_PREVIEW_MAX = 9;

/* Latin script, so it can go in the chips. Anything with a letter outside
   Basic Latin / Latin-1 is a native spelling: those are what the search runs
   on internally and what the row highlights show in place. */
const isRoman = s => /^[\x20-\x7EÀ-ɏ]+$/.test(String(s || ""));

/* Read the native spellings the search matched, in roman, and add them to the
   chips. One request, from the same cached romanize() the "Matched:" strips
   use, so a page full of results pays for each reading once.

   Language comes from the results themselves rather than from the query: a
   roman term is spelled into every language the archive holds, and the one
   that actually matched is the one the rows are in. */
async function addRomanChips(d, terms, seq) {
  const native = (d.matched_variants || []).filter(v => !isRoman(v)).slice(0, 12);
  if (!native.length) return;
  const lang = ((d.rows || [])[0] || {}).language || "hindi";
  let map;
  try { map = await romanize(native, lang); }
  catch (e) { return; }                    // no readings, chips stay as typed
  if (seq !== loadSeq) return;             // a newer search owns the page
  const seen = new Set(state.expanded.map(t => t.toLowerCase()));
  const extra = [];
  native.forEach(v => {
    const r = (map[v] || [])[0];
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
  for (const t of out) per[scriptOf(t)] = (per[scriptOf(t)] || 0) + 1;
  for (const t of all.slice(typed)) {
    const sc = scriptOf(t);
    per[sc] = (per[sc] || 0) + 1;
    // Devanagari twice: it is two of the languages named here, not one.
    if (per[sc] <= (sc === "deva" ? 2 : 1)) out.push(t);
    if (out.length >= EQ_PREVIEW_MAX + typed) break;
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

function renderExpanded() {
  const wrap = document.getElementById("expanded-query");
  const chips = document.getElementById("eq-chips");
  const more = document.getElementById("eq-more");
  const all = state.expanded;
  // One chip is just the word that was typed, which is already in the field
  // above it — the row earns its space only when it says the query grew.
  wrap.classList.toggle("hidden", all.length < 2);
  if (all.length < 2) return;
  // EVERY typed term is marked as typed, not just the first. With two chips
  // the second one was drawn as though it were a generated spelling of the
  // first, which is the same mistake the preview quota made.
  const typed = state.typedCount || 1;
  const shown = state.eqOpen ? all : eqPreview(all, typed);
  chips.innerHTML = shown.map((t, i) => {
    const tip = chipTitle(t);
    return `<span class="eq-chip${i < typed ? " is-typed" : ""}"${
      tip ? ` title="${esc(tip)}"` : ""}>${esc(t)}</span>`;
  }).join("");
  // Against what the preview actually left out, not a fixed number: with one
  // chip per script the closed row can hold nine of eleven spellings, and an
  // expander offering "all 11" for two more is noise.
  more.classList.toggle("hidden", shown.length >= all.length);
  // Labelled both ways. A bare "›" said neither how much more there was nor
  // that it would go back — the way out of a sixty-chip row was a chevron that
  // looked like the one that opened it.
  more.classList.toggle("is-open", state.eqOpen);
  more.innerHTML = state.eqOpen
    ? `Show less &#9652;`
    : `+${all.length - shown.length} more &#9662;`;
  more.title = state.eqOpen ? "Collapse back to one spelling per language"
    : `Show all ${all.length} matched spellings`;
}

/* Sort applies to the rows already loaded. It cannot be a server order: the
   result set arrives in bands (exactly what you typed, then looser spellings)
   and re-sorting the whole match set by time would throw that away — which is
   why "Best match" is the default and says what it is. */
function sortedRows() {
  const rows = [...state.rows];
  if (state.sort === "new") rows.sort((a, b) => (b.air_time || "").localeCompare(a.air_time || ""));
  else if (state.sort === "old") rows.sort((a, b) => (a.air_time || "").localeCompare(b.air_time || ""));
  return rows;
}

/* Repaint the table from the rows in hand — no request. Band separators are
   dropped once sorted by time, since the groups no longer run in order. */
function repaint() {
  const body = document.getElementById("search-body");
  state.prevBand = 0;
  const timeSorted = state.sort !== "best";
  const wasGrouped = state.grouped;
  if (timeSorted) state.grouped = false;
  body.innerHTML = renderRows(sortedRows(), true);
  state.grouped = wasGrouped;
  bindRows();
  fillMatchedWords("#search-body", state.asked);
  renderStats();
}

async function load() {
  const body = document.getElementById("search-body");
  const st = bar.getState();
  // A different question gets its groups worked out again; the same question
  // asked with a bigger batch, or with folding turned off, keeps the tab you
  // are reading. Fingerprinted rather than flagged at the call sites, because
  // load() is reached from the filter bar, two toggles, a saved search and the
  // tabs themselves, and any one of them could be missed.
  const qkey = JSON.stringify([st.terms, st.keywords, st.from, st.to, st.channels]);
  if (qkey !== state.queryKey) {
    state.queryKey = qkey;
    state.band = null;
    state.bandCounts = {};
  }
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
    body.innerHTML = `<tr><td colspan="3" class="tbl-empty">Type a word above to search all transcripts — Enter adds it as a chip, so you can search several words at once.
      Or pick a saved keyword, which searches it together with its sub-keywords.</td></tr>`;
    state.rows = []; state.total = 0; state.matched = 0;
    state.expanded = [];
    state.why = {};
    renderStats(); renderExpanded();
    document.getElementById("pager").innerHTML = "";
    document.getElementById("range-label").textContent = "";
    return;
  }
  body.innerHTML = `<tr><td colspan="3" class="tbl-empty">Searching…</td></tr>`;
  // Every search starts the table over: batches only ever append to the
  // search that asked for them.
  state.shown = 0;
  state.prevBand = 0;
  state.done = false;
  state.autoFrom = 0;
  const params = filterParams(st, searchExtras({ page: 1 }));
  const seq = ++loadSeq;
  try {
    const d = await searchGet(st, params);
    if (seq !== loadSeq) return;      // a newer search is already on screen
    state.total = d.total;
    state.matched = d.matched_segments || d.total;
    state.shown = (d.rows || []).length;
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
    state.expanded = terms.concat(
      (d.matched_variants || []).filter(v => !terms.includes(v)));
    // How many leading entries of `expanded` are the query itself.
    state.typedCount = terms.length;
    state.eqOpen = false;
    renderExpanded();
    addRomanChips(d, terms, seq);
    renderStats();
    // `bands` counts the WHOLE match set however narrow the open tab is, so the
    // tab row keeps stating what else this search found. Only the first answer
    // of a query carries it; a band-filtered answer describes the same set.
    if (state.band === null) state.bandCounts = d.bands || {};
    // Named by whichever engine answered, before the tabs are drawn from them.
    if (d.band_labels) state.bandLabels = d.band_labels;
    // First answer for this query: open the tightest group it found. If that is
    // the only group, the answer in hand IS that group and asking again would
    // fetch the same rows under a narrower name.
    const present = Object.keys(state.bandCounts).map(Number).sort((a, b) => a - b);
    if (state.band === null && present.length) {
      state.band = present[0];
      if (present.length > 1) { load(); return; }
    }
    renderTabs();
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
    if (!d.rows.length) {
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
      body.innerHTML = renderRows(sortedRows(), true);
      bindRows();
      // Not awaited: readings land after the rows are painted, so a slow
      // reading model never holds up the results themselves.
      fillMatchedWords("#search-body", state.asked);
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
  Player.open(tr.dataset.seg, { variants: state.variants, title: "PREVIEW" });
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
      const d = await searchGet(bar.getState(), params);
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
      state.rows.push(...d.rows);
      if (state.sort === "best") {
        // Appending is what makes the batches cheap; only a time sort has to
        // put a late arrival in the middle, and only then is the table redrawn.
        document.getElementById("search-body")
          .insertAdjacentHTML("beforeend", renderRows(d.rows, false));
        bindRows();
        fillMatchedWords("#search-body", state.asked);
      } else {
        repaint();
      }
      renderStats();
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
    dateRange: true, channels: true, keywords: true,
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

  const sortSel = document.getElementById("sort-by");
  sortSel.addEventListener("change", () => {
    state.sort = sortSel.value;
    if (state.rows.length) repaint();
  });
  rememberControl("sort-by", v => { state.sort = v; });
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
