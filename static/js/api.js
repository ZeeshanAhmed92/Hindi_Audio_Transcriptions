/* Shared helpers: fetch wrappers, toasts, formatting, bell polling. */

async function apiGet(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error || `HTTP ${r.status}`);
  return r.json();
}

async function apiSend(url, method, body) {
  const r = await fetch(url, {
    method,
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error || `HTTP ${r.status}`);
  return r.json();
}
const apiPost = (u, b) => apiSend(u, "POST", b);
const apiPatch = (u, b) => apiSend(u, "PATCH", b);
const apiDelete = (u, b) => apiSend(u, "DELETE", b);

function toast(msg, kind = "") {
  const wrap = document.getElementById("toast-wrap");
  const el = document.createElement("div");
  el.className = `toast ${kind}`;
  el.textContent = msg;
  wrap.appendChild(el);
  setTimeout(() => el.remove(), 4200);
}

/* ---- per-page control memory ----
   Every page is a full document load, so a filter set on Search was gone the
   moment you looked at Alerts and came back. State is kept per PAGE (Search
   keeps Search's filters; nothing one page narrows can silently narrow
   another) and for the life of the TAB (sessionStorage) — a date range set
   this afternoon must not still be hiding today's broadcasts tomorrow.

   Storage can throw: Safari's private mode and a full quota both raise on
   write, and a corrupt value raises on read. None of that may cost the page
   its filter bar, so every path falls back to "nothing remembered". */
const PAGE_KEY = (location.pathname.replace(/\/+$/, "") || "/");

function stateStore(name) {
  const key = `mp:${PAGE_KEY}:${name}`;
  return {
    load() {
      try {
        const raw = sessionStorage.getItem(key);
        return raw === null ? null : JSON.parse(raw);
      } catch (e) { return null; }
    },
    save(v) { try { sessionStorage.setItem(key, JSON.stringify(v)); } catch (e) {} },
    clear() { try { sessionStorage.removeItem(key); } catch (e) {} },
  };
}

/* Remember one plain <select> or <input> across navigation. `apply` receives
   the restored value so the page can put it back into its own state (a
   restored "Rows per page" has to reach state.pageSize before the first
   load, or the control and the table would disagree). */
function rememberControl(id, apply) {
  const el = document.getElementById(id);
  if (!el) return;
  const store = stateStore(`ctl:${id}`);
  const saved = store.load();
  if (saved !== null && saved !== undefined && saved !== "") {
    // Assigning a value no option carries sets selectedIndex to -1, which
    // shows an EMPTY box — so the markup's default is captured first and put
    // back. This stopped being hypothetical when "Rows per batch" dropped
    // 10/25/50 for 100/500/1000: every operator who had ever touched that
    // control had a now-missing value saved, and would have arrived at a
    // blank selector driving a page size they could not see.
    const fallback = el.value;
    el.value = saved;
    if (el.value === saved) {
      if (apply) apply(saved);
    } else {
      el.value = fallback;
      store.save(fallback);
    }
  }
  const remember = () => store.save(el.value);
  el.addEventListener("change", remember);
  el.addEventListener("input", remember);
}

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, c => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}

/* Highlight every occurrence of each variant inside text (escaped output). */
/* Search variants are often prefixes of the word actually spoken (महिंद्र
   matches महिंद्रा, पुल matches पुलिस), so a match frequently ends part-way
   through an Indic syllable. Closing </mark> there strands the trailing matra
   at the start of the next text node with no base consonant to attach to, and
   the browser draws it on a dotted circle — the ◌ा seen in results. The text
   itself is fine; only the split is wrong. So let the match run on to the end
   of the syllable: any combining marks, plus a virama's consonant, which
   belongs to the same cluster. */
const VIRAMAS = "्্੍્୍்్್്";
const CLUSTER_TAIL = `(?:[${VIRAMAS}]\\p{L}|\\p{M})*`;

/* The same problem at the other end: a variant that begins with a combining
   mark (or with the consonant half of a conjunct) opens <mark> on a character
   that has no base to attach to. Search variants are script-validated before
   they get here, but the renderer guarantees this itself rather than trusting
   every producer. Walks back to the start of the syllable the match landed in. */
function clusterStart(s, i) {
  while (i > 0 && (/\p{M}/u.test(s[i]) || VIRAMAS.includes(s[i - 1]))) i--;
  return i;
}

/* Compiling a variant's regex is not free, and a search resolves to hundreds
   of spellings that are then matched against every row of a table that grows
   to 500 — "jyotir aditya scindia" reaches 1,273 of them, so the naive form
   built well over half a million identical RegExp objects per search. They
   depend on nothing but the variant, so they are built once and kept. */
const _reCache = new Map();
const RE_CACHE_MAX = 4096;

function variantRe(v) {
  let re = _reCache.get(v);
  if (!re) {
    // Case-INSENSITIVE ('i'): the FTS tokenizer is unicode61, which folds
    // case, so searching "kanodia" already RETURNS the segment containing
    // "Kanodia" — but this regex used to compare literally and marked
    // nothing, so the result arrived with no highlight and looked like a
    // false positive. Indic scripts are caseless, so the flag costs them
    // nothing and fixes every roman term.
    re = new RegExp(v.replace(/[.*+?^${}()|[\]\\]/g, "\\$&") + CLUSTER_TAIL, "gui");
    if (_reCache.size >= RE_CACHE_MAX) _reCache.clear();
    _reCache.set(v, re);
  }
  re.lastIndex = 0;         // shared object: never resume a previous scan
  return re;
}

/* Variants overlap heavily (टेक महिंद्रा and टेक महिंद्र both match the same
   word), so marking them one after another used to wrap already-marked text
   again — and because `mark` carries a border and padding, a nested pair drew
   a visible box inside a box. Collect every match against the plain text
   first, merge the overlaps, then emit once. Matching before escaping is also
   what makes a variant containing & or < match at all. */
function matchRanges(src, variants) {
  const ranges = [];
  const seen = new Set();
  for (const v of (variants || [])) {
    if (!v || seen.has(v)) continue;
    seen.add(v);
    const re = variantRe(v);
    let m;
    while ((m = re.exec(src)) !== null) {
      if (!m[0]) { re.lastIndex++; continue; }   // never spin on an empty match
      ranges.push([clusterStart(src, m.index), m.index + m[0].length]);
    }
  }
  if (!ranges.length) return [];
  ranges.sort((a, b) => a[0] - b[0] || b[1] - a[1]);
  const merged = [];
  for (const r of ranges) {
    const last = merged[merged.length - 1];
    if (last && r[0] <= last[1]) last[1] = Math.max(last[1], r[1]);
    else merged.push([r[0], r[1]]);
  }
  return merged;
}

/* The marked-up text, from ranges already computed. Split out so a caller
   that also wants the matched WORDS scans the text once instead of twice —
   every search row needs both, and the scan is the expensive half. */
function markRanges(src, merged) {
  if (!merged.length) return esc(src);
  let out = "", pos = 0;
  for (const [s, e] of merged) {
    out += esc(src.slice(pos, s)) + `<mark>${esc(src.slice(s, e))}</mark>`;
    pos = e;
  }
  return out + esc(src.slice(pos));
}

function highlight(text, variants) {
  const src = String(text ?? "");
  return markRanges(src, matchRanges(src, variants));
}

/* The words a row actually matched, as they are written IN THE TEXT — the
   same spans highlight() marks, deduped. Not the variant list: a search for
   "modi" carries dozens of candidate spellings across nineteen scripts and at
   most one or two of them are in any given segment, and it is the spelling on
   screen that the operator needs read back to them. */
function wordsFromRanges(src, merged) {
  return [...new Set(merged.map(([s, e]) => src.slice(s, e).trim()).filter(Boolean))];
}

function matchedWords(text, variants) {
  const src = String(text ?? "");
  return wordsFromRanges(src, matchRanges(src, variants));
}

/* ---- proximity matches ----
   A multi-word spelling can be matched by the server without its words
   touching: _near_exprs loosens "रविंद्र सिंह" to the two words within three
   tokens of each other in EITHER order, and a segment reading "सिंह है
   रविंद्र" is a hit. Everything above matches literally, so such a row used to
   arrive with no <mark> anywhere and no matched words under it — a result with
   nothing on it to explain why it is a result, which reads as a bug in the
   search rather than as the loosest band doing its job.

   The fallback marks the WORDS instead of the phrase, and the caller says so
   on the row. Short words are left out for the same reason the server refuses
   to build a NEAR on them (MIN_NEAR_TOKEN): "है" between two names is not
   evidence of anything. */
const MIN_LOOSE_TOKEN = 3;

// Per variant LIST, not per row: the fallback runs on every row that the
// phrase scan came up empty on, and splitting the same 603 spellings again for
// each of 500 rows is the same waste the regex cache above exists to avoid.
// Weak, so a finished search's tokens go with it.
const _looseCache = new WeakMap();

function looseTokens(variants) {
  if (!variants) return [];
  const hit = _looseCache.get(variants);
  if (hit) return hit;
  const out = new Set();
  for (const v of variants) {
    const toks = String(v || "").split(/\s+/).filter(Boolean);
    if (toks.length < 2 || !toks.every(t => t.length >= MIN_LOOSE_TOKEN)) continue;
    for (const t of toks) out.add(t);
  }
  const list = [...out];
  _looseCache.set(variants, list);
  return list;
}

/* {ranges, apart} — the phrase spans where the phrase is on the page, the word
   spans where it is not. Strictly a fallback: a row that contains a spelling
   verbatim highlights that spelling and reports apart=false, so the looser
   reading can never displace an exact one. */
function matchRangesLoose(src, variants) {
  const ranges = matchRanges(src, variants);
  if (ranges.length) return { ranges, apart: false };
  const loose = matchRanges(src, looseTokens(variants));
  return { ranges: loose, apart: loose.length > 0 };
}

/* ---- roman ("English") readings of native-script words ----
   Devanagari on screen is unreadable to an operator who works in English, so
   Search labels the words it highlights with a roman spelling
   from the transliteration service (मोदी -> modi, कांग्रेस -> congress).
   Answers are cached for the life of the page: the same names recur on every
   page of results and each one costs the model ~80 ms. */
const _romanCache = new Map();     // `${lang}\u0000${word}` -> [form, ...]

async function romanize(words, language) {
  const lang = language || "";
  const want = [...new Set((words || []).map(w => String(w || "").trim())
                                        .filter(Boolean))];
  const miss = want.filter(w => !_romanCache.has(`${lang}\u0000${w}`));
  if (miss.length) {
    const p = new URLSearchParams();
    miss.forEach(w => p.append("w", w));
    if (lang) p.set("language", lang);
    try {
      const d = await apiGet(`/api/dash/romanize?${p}`);
      for (const w of miss) _romanCache.set(`${lang}\u0000${w}`, (d.roman || {})[w] || []);
    } catch (e) {
      // A dead service must not blank the row it was decorating — remember
      // the miss as "no reading" so the page stops asking, and leave the
      // native spelling standing on its own.
      for (const w of miss) _romanCache.set(`${lang}\u0000${w}`, []);
    }
  }
  return Object.fromEntries(want.map(w => [w, _romanCache.get(`${lang}\u0000${w}`) || []]));
}

/* An empty slot for a word's roman reading, to be filled once the service
   answers — written into the markup up front so the table never waits on a
   model. `.roman-hint:empty` keeps an unanswered one from taking up a line. */
function romanSlot(word, language) {
  return `<div class="roman-hint" data-roman="${esc(word)}"
               data-lang="${esc(language || "")}"></div>`;
}

/* One slot for a correction pair, read the way the transcript prints it:
   "mahindra (mahendra)" under महिंद्रा (महेंद्र). Two separate slots would
   have to carry their own brackets in the markup, and those brackets would
   still be there when the service answers with nothing — `.roman-hint:empty`
   only hides a slot that is entirely empty. */
function romanPairSlot(correct, wrong, language) {
  return `<div class="roman-hint" data-roman="${esc(correct)}"
               data-roman2="${esc(wrong)}"
               data-lang="${esc(language || "")}"></div>`;
}

/* Fill every romanSlot under `scope` from rows carrying {wrong_word,
   correct_word, language}. One request per language on the page, not one per
   row. Per-scope sequencing, because two tables on one page refresh on their
   own schedules and a shared counter would let either cancel the other. */
const _romanSeq = new Map();

async function fillRomanSlots(rows, scope) {
  const seq = (_romanSeq.get(scope) || 0) + 1;
  _romanSeq.set(scope, seq);
  const byLang = new Map();
  for (const r of rows || []) {
    const lang = r.language || "";
    if (!byLang.has(lang)) byLang.set(lang, new Set());
    for (const w of [r.wrong_word, r.correct_word]) if (w) byLang.get(lang).add(w);
  }
  for (const [lang, words] of byLang) {
    const map = await romanize([...words], lang);
    if (_romanSeq.get(scope) !== seq) return false;   // reloaded under us
    document.querySelectorAll(`${scope} .roman-hint`).forEach(el => {
      if (el.dataset.lang !== lang) return;
      const forms = map[el.dataset.roman] || [];
      const second = el.dataset.roman2 ? (map[el.dataset.roman2] || []) : [];
      const read = forms.length ? forms[0] : "";
      const alt = second.length ? second[0] : "";
      // Plenty of pairs differ only by a mark the reading cannot carry —
      // कनोड़िया vs कनोडिया is a nukta, मोदि vs मोदी a vowel length — and both
      // sides then gloss to the same word. "kanodia (kanodia)" reads as a
      // change to nothing, so it is said once; the native spellings above it
      // are the ones that differ.
      // An English pair romanises to itself — "Seltos, (Celtas,)" printed
      // under Seltos, (Celtas,). The reading exists for scripts the operator
      // cannot read, so when it just echoes the spelling above it, drop it.
      const echo = read === el.dataset.roman &&
                   (!alt || alt === (el.dataset.roman2 || ""));
      el.textContent = echo ? ""
        : alt && alt !== read ? `${read} (${alt})`.trim() : (read || alt);
      if (alt && alt === read)
        el.title = "Both spellings read the same — they differ only in marks";
      else if (forms.length > 1)
        el.title = `Also read as ${forms.slice(1).join(", ")}`;
    });
  }
  return true;
}

/* ---- "Matched: modi, congress" under a result row ----
   The highlight inside the sentence shows WHERE a match is; this shows WHAT it
   was, in roman, to an operator who does not read the script. A highlighted
   मोदी says nothing to someone working in English, which is why the reading is
   the point of the line rather than a decoration on it.

   Rendered natively first and swapped for the roman reading when the service
   answers, so the table never waits on a model and a dead service degrades to
   the spelling as written instead of to a blank row. */
const MW_SEP = "\u0001";      // never occurs in a transcript

function matchedRowFrom(words, language) {
  if (!words.length) return "";
  return `<div class="matched-row" data-lang="${esc(language || "")}"
               data-words="${esc(words.join(MW_SEP))}">
    <span class="matched-label">Matched:</span>
    <span class="matched-list">${
      words.map(w => `<span class="matched-word">${esc(w)}</span>`).join("")}</span>
  </div>`;
}

function matchedRow(texts, variants, language) {
  return matchedRowFrom([...new Set([].concat(texts).filter(Boolean)
    .flatMap(t => matchedWords(t, variants)))], language);
}

/* Fill every matched-row under `scope` with roman readings. One request per
   LANGUAGE on the page, not one per row. Sequenced per scope so a reload
   cannot be overwritten by the previous batch's answer arriving late.

   Only rows that have never been filled are touched (`:not([data-mw])`).
   Search appends a batch at a time and called this after each one, so the
   whole table was re-read and every matched-list re-rendered per batch: at
   the 500-row auto-load that is 12,750 innerHTML writes to say what the
   first 50 already said. */
const _matchedSeq = new Map();

/* Which of a word's readings to print.

   The service answers with a BEAM, ranked by the model's own phonetic
   likelihood and by nothing else:

     गूगल      -> googal, google, googals, googall
     जेमिनी     -> jemini, jamini, gemini, zemini
     कोचिन     -> kochin, coachin, koechin, cochin

   Printing rank 0 put "googal jemini" under a Hindi sentence that plainly
   says Google Gemini, and "kochin shipyard" under one that says Cochin
   Shipyard — so a correct match read like a matched typo, and the spelling
   the search had actually resolved (गूगल जेमिनी, an EXACT spelling of the
   typed term) was nowhere on the row.

   The operator's own words settle it, because the beam already contains the
   right answer and only the ranking is wrong: when one of a word's readings
   IS a word they asked for, that is what the word says and it is printed the
   way they wrote it.

   Word by word, never phrase by phrase — that is what keeps a DISTANT
   spelling honest. गूगल जेमी is not Google Gemini and must not be labelled as
   it: गूगल reads back as a word that was typed and prints "google", जेमी does
   not and keeps the model's own first guess, so the chip reads "google jemi"
   and the row still says what it really is. */
function _matchedReading(token, forms, asked) {
  const list = forms || [];
  // No reading at all: the word as written beats an empty "Matched:".
  if (!list.length) return token;
  return list.find(f => asked.has(f.toLowerCase())) || list[0];
}

/* `letters`: {spelling as written: "IRDA"} for abbreviations the server matched
   as letter names. Romanized word by word, आई आर डी ए reads "aaee aar dee
   aeye"; the operator wants the abbreviation. Any other word is read as before. */
const _normSpan = s => String(s || "").replace(/\s+/g, " ").trim();

async function fillMatchedWords(scope, asked, letters) {
  const lettersOf = new Map(Object.entries(letters || {}).map(([k, v]) => [_normSpan(k), v]));
  const seq = (_matchedSeq.get(scope) || 0) + 1;
  _matchedSeq.set(scope, seq);
  // What the operator typed, flattened to single words: a reading is one word
  // and is compared against one word.
  const askedWords = new Set([].concat(asked || [])
    .flatMap(t => String(t || "").toLowerCase().split(/\s+/)).filter(Boolean));
  const rows = [...document.querySelectorAll(`${scope} .matched-row:not([data-mw])`)];
  rows.forEach(el => { el.dataset.mw = "1"; });
  const matched = el => (el.dataset.words || "").split(MW_SEP).filter(Boolean);
  const abbr = w => lettersOf.get(_normSpan(w));
  const parts = el => matched(el).filter(w => !abbr(w))
    .map(w => w.split(/\s+/).filter(Boolean));
  const byLang = new Map();
  for (const el of rows) {
    const lang = el.dataset.lang || "";
    if (!byLang.has(lang)) byLang.set(lang, new Set());
    // Each WORD is asked about on its own, so that a phrase whose halves are
    // read from different sources still reads correctly end to end.
    for (const toks of parts(el)) for (const t of toks) byLang.get(lang).add(t);
  }
  for (const [lang, words] of byLang) {
    // A language whose rows matched only abbreviations has nothing to read.
    const map = words.size ? await romanize([...words], lang) : {};
    if (_matchedSeq.get(scope) !== seq) return false;      // reloaded under us
    for (const el of rows) {
      if ((el.dataset.lang || "") !== lang || !el.isConnected) continue;
      const out = [...new Set(matched(el).map(w => abbr(w) || w.split(/\s+/).filter(Boolean)
        .map(t => _matchedReading(t, map[t], askedWords)).join(" ")))];
      el.querySelector(".matched-list").innerHTML =
        out.map(w => `<span class="matched-word">${esc(w)}</span>`).join("");
    }
  }
  return true;
}

/* One chip: the word as written, with its roman reading beside it. Alternate
   readings ride in the tooltip rather than the row — a transliteration is a
   guess, and the second-best guess is often the one that clicks. */
function romanTag(word, forms, cls = "") {
  const list = forms || [];
  const title = list.length > 1
    ? ` title="Also read as ${esc(list.slice(1).join(", "))}"` : "";
  return `<span class="kw-tag ${cls}"${title}>${esc(word)}${
    list.length ? `<span class="kw-roman">${esc(list[0])}</span>` : ""}</span>`;
}

/* "2026-06-12 18:03:30" -> {time12: "6:03:30 PM", dateStr: "12 Jun 2026"} */
const MONTHS = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"];
function fmtAir(air) {
  if (!air) return { time12: "—", dateStr: "" };
  // "2026-08-02T00:00" as readily as "2026-08-02 00:00:00". The filter bar
  // stores the ISO form, and splitting that on a space left the whole time
  // stuck to the day — Number("02T00:00") is NaN, which is how a date range
  // came to read "NaN Aug 2026".
  const [d, t] = String(air).replace("T", " ").split(" ");
  const [Y, M, D] = d.split("-").map(Number);
  let [h, m, s] = (t || "00:00:00").split(":").map(Number);
  const ap = h >= 12 ? "PM" : "AM";
  const h12 = h % 12 === 0 ? 12 : h % 12;
  const pad = n => String(n).padStart(2, "0");
  return {
    time12: `${h12}:${pad(m)}:${pad(s || 0)} ${ap}`,
    dateStr: `${D} ${MONTHS[(M || 1) - 1]} ${Y}`,
  };
}

function fmtDur(sec) {
  sec = Math.round(sec || 0);
  if (sec < 60) return `${sec} Sec`;
  const m = Math.floor(sec / 60), s = sec % 60;
  return s ? `${m} Min ${s} Sec` : `${m} Min`;
}

function secToHms(sec) {
  sec = Math.max(0, Math.floor(sec || 0));
  const h = Math.floor(sec / 3600), m = Math.floor((sec % 3600) / 60), s = sec % 60;
  const pad = n => String(n).padStart(2, "0");
  return `${pad(h)}:${pad(m)}:${pad(s)}`;
}

const SEV_ORDER = { high: 3, medium: 2, low: 1 };
function sevBadge(sev) {
  const s = (sev || "medium").toLowerCase();
  const label = s.charAt(0).toUpperCase() + s.slice(1);
  return `<span class="badge sev-${s}">${label}</span>`;
}

function chanLogo(slug, name) {
  const initial = esc((name || slug || "?").charAt(0).toUpperCase());
  return `<span class="chan-logo-wrap">
    <img class="chan-logo" src="/api/dash/channels/${encodeURIComponent(slug)}/logo"
         onerror="this.outerHTML='<div class=&quot;chan-logo ph&quot;>${initial}</div>'" alt="">
    <span class="chan-dot" style="background:${chanColor(slug)}" title="${esc(name || slug)}"></span>
  </span>`;
}

/* Deterministic per-channel identity color — stable across reloads,
   picked from a palette kept clear of severity/brand hues (blue-violet-
   pink-cyan family only). */
const CHAN_PALETTE = [
  "var(--chan-0)", "var(--chan-1)", "var(--chan-2)", "var(--chan-3)",
  "var(--chan-4)", "var(--chan-5)", "var(--chan-6)", "var(--chan-7)",
];
function chanColor(slug) {
  const s = String(slug || "");
  let h = 0;
  for (let i = 0; i < s.length; i++) h = (h * 31 + s.charCodeAt(i)) >>> 0;
  return CHAN_PALETTE[h % CHAN_PALETTE.length];
}

/* Small lime pulsing "LIVE" marker — only for channels currently recording. */
function livePulse() {
  return `<span class="live-pulse"><span class="dot-wrap"></span>Live</span>`;
}


/* ---- generic multi-select dropdown ----
   makeDropdown(container, {label, items: [{value, label}], onChange, allLabel,
                            searchable})
   A type-to-filter box appears once the list is long enough to be worth
   scanning (165 channels is well past that); `searchable: true|false`
   overrides the threshold either way. Filtering only hides rows — a selection
   made before typing stays selected even while it is filtered out of view,
   which is why the control keeps showing the true "N selected" count. */
const DD_SEARCH_MIN_ITEMS = 8;

/* Open/close a dropdown or date popover — and lift the panel it lives in.

   `.card` carries a backdrop-filter, which makes every card its own stacking
   context: a menu inside one is confined to it however high its z-index, so
   a channel picker opened UNDER the table in the card below it. A
   z-index on the menu cannot cross that boundary; only the card can, so the
   card is raised while it holds an open menu and drops back afterwards. It
   stays below the sticky top nav (z-index 50), which should keep covering it.
*/
function setDdOpen(dd, open) {
  dd.classList.toggle("open", open);
  const host = dd.closest(".card, .filterbar");
  if (!host) return;
  host.classList.toggle("dd-host",
    open || !!host.querySelector(".dd.open"));
}

function makeDropdown(container, opts) {
  const state = { selected: new Set(), q: "" };
  container.classList.add("dd");
  container.innerHTML = `
    <div class="filter-control is-placeholder" tabindex="0">
      <span class="dd-text">${esc(opts.allLabel)}</span><span class="chev">&#9662;</span>
    </div>
    <div class="dd-menu">
      <div class="dd-search hidden">
        <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg>
        <input type="text" autocomplete="off" spellcheck="false">
      </div>
      <div class="dd-list"></div>
    </div>`;
  const ctl = container.querySelector(".filter-control");
  const menu = container.querySelector(".dd-menu");
  const searchWrap = container.querySelector(".dd-search");
  const search = searchWrap.querySelector("input");
  const list = container.querySelector(".dd-list");

  const searchable = () => opts.searchable !== undefined
    ? opts.searchable : (opts.items || []).length >= DD_SEARCH_MIN_ITEMS;

  function renderMenu() {
    const on = searchable();
    searchWrap.classList.toggle("hidden", !on);
    search.placeholder = `Search ${String(opts.allLabel || "options")
      .replace(/^All\s+/i, "").toLowerCase()}…`;
    const q = on ? state.q.trim().toLowerCase() : "";
    const items = (opts.items || []).filter(it =>
      !q || String(it.label ?? "").toLowerCase().includes(q)
         || String(it.value ?? "").toLowerCase().includes(q));
    if (!items.length) {
      // not .dd-item — it isn't selectable, and shouldn't get the row hover.
      // emptyLabel lets a caller say WHY the list is empty ("Pick a channel
      // first"), which is the difference between a dead control and one that
      // tells you what to do next.
      list.innerHTML = `<div class="dd-empty muted">${esc(
        (opts.items || []).length ? "No matches"
          : (opts.emptyLabel || "No options"))}</div>`;
      return;
    }
    list.innerHTML = items.map(it => `
      <label class="dd-item">
        <input type="checkbox" value="${esc(it.value)}" ${state.selected.has(String(it.value)) ? "checked" : ""}>
        <span>${esc(it.label)}</span>
      </label>`).join("");
  }
  function renderText() {
    const n = state.selected.size;
    ctl.classList.toggle("is-placeholder", n === 0);
    // A single pick shows its label — but the items arrive from the API after
    // a restored selection is already in place, and falling back to allLabel
    // then said "All Channels" while exactly one channel was selected, which
    // is not a cosmetic error but a wrong statement about what is filtered.
    // The raw value stands in until the list lands.
    const one = [...state.selected][0];
    ctl.querySelector(".dd-text").textContent = n === 0 ? opts.allLabel
      : n === 1 ? ((opts.items || []).find(i => String(i.value) === one)?.label || one)
      : `${n} selected`;
  }
  ctl.addEventListener("click", () => {
    document.querySelectorAll(".dd.open").forEach(d => d !== container && setDdOpen(d, false));
    const opening = !container.classList.contains("open");
    setDdOpen(container, opening);
    // Reopening always starts from the full list, so a stale filter can never
    // hide options the operator is looking for.
    if (opening) {
      state.q = ""; search.value = "";
      renderMenu();
      if (searchable()) setTimeout(() => search.focus(), 0);
    }
  });
  search.addEventListener("input", () => { state.q = search.value; renderMenu(); });
  search.addEventListener("keydown", e => {
    if (e.key === "Escape") {
      // first Escape clears the filter, a second closes the dropdown
      if (state.q) { state.q = ""; search.value = ""; renderMenu(); }
      else setDdOpen(container, false);
      e.stopPropagation();
    } else if (e.key === "Enter") {
      // no form to submit, and Enter must not close the menu mid-filter
      e.preventDefault();
    }
  });
  menu.addEventListener("change", e => {
    // The filter box lives in this menu too and fires `change` on blur;
    // without this guard its text would be added to the selection as if it
    // were a channel slug. Scoped to the list rather than testing
    // e.target.type, so the intent survives another control being added to
    // the menu later.
    if (!list.contains(e.target)) return;
    const v = e.target.value;
    e.target.checked ? state.selected.add(v) : state.selected.delete(v);
    renderText();
    opts.onChange && opts.onChange([...state.selected]);
  });
  renderMenu(); renderText();
  return {
    setItems(items) { opts.items = items; renderMenu(); renderText(); },
    getSelected() { return [...state.selected]; },
    // Set the selection programmatically (the Queue's "All available" button,
    // restoring a prior pick). Deliberately silent: callers that push a
    // selection in already know about it, and firing onChange here would
    // re-enter whatever handler is doing the pushing.
    setSelected(values) {
      state.selected = new Set((values || []).map(String));
      renderMenu(); renderText();
    },
    clear() { state.selected.clear(); state.q = ""; search.value = ""; renderMenu(); renderText(); },
  };
}
document.addEventListener("click", e => {
  if (!e.target.closest(".dd")) {
    document.querySelectorAll(".dd.open").forEach(d => setDdOpen(d, false));
  }
});

/* ---- unread alerts, on the masthead bell ----
   The count is the one number every page owes the operator regardless of what
   they are looking at, so it lives in the shared header and is filled here
   rather than by any one page's script. Cheap (a single indexed COUNT) and
   polled slowly; hidden entirely at zero, because a badge reading 0 is a badge
   that has to be read to learn nothing. */
const ALERT_BADGE_MS = 60000;

async function refreshAlertBadge() {
  const el = document.getElementById("nav-alert-count");
  if (!el) return;
  try {
    const { count } = await apiGet("/api/dash/alerts/unread_count");
    el.textContent = count > 99 ? "99+" : String(count || 0);
    el.classList.toggle("hidden", !count);
    el.title = `${count} unread alert${count === 1 ? "" : "s"}`;
  } catch (e) {
    el.classList.add("hidden");    // a failed poll must not show a stale count
  }
}

/* ---- back to top ----
   Shared, because every page here is a long list and the controls that act on
   the whole of one — the query, the filters, the page heading — are all at its
   top. Appears once there is a screenful behind you and takes you back in one
   press; goes away when there is nothing to go back to.

   The handler reads scrollY and writes the class only when the answer CHANGES
   — which is a handful of times per page, not once per scroll event. It does
   not schedule the write on an animation frame: scrollY is a cheap read that
   forces no layout, and rAF does not run at all in a backgrounded tab, so
   pinning the state to it means a page that was scrolled while hidden comes
   back with the button in the wrong state. */
const TO_TOP_AFTER = 320;          // ~one screenful of rows

function initToTop() {
  const btn = document.getElementById("to-top");
  if (!btn) return;
  let out = null;                  // last state written; null = never written
  const paint = () => {
    const shouldHide = window.scrollY < TO_TOP_AFTER;
    if (shouldHide === out) return;
    out = shouldHide;
    btn.classList.toggle("is-out", shouldHide);
  };
  window.addEventListener("scroll", paint, { passive: true });
  btn.addEventListener("click", () => {
    window.scrollTo({ top: 0, behavior: "smooth" });
    // Out immediately rather than when the smooth scroll finally reports 0:
    // the button is what was just pressed, and it should not sit under the
    // pointer through a half-second animation.
    btn.classList.add("is-out");
  });
  paint();                          // a page restored mid-scroll starts correct
}

document.addEventListener("DOMContentLoaded", () => {
  refreshAlertBadge();
  setInterval(() => { if (!document.hidden) refreshAlertBadge(); }, ALERT_BADGE_MS);
  initToTop();
});
