"""Keyword-variant matching over transcript segments — three tiers.

Transcripts are native-script text; keyword variants are the transliterated
forms stored at keyword-creation time. Every segment goes through up to
three tiers per keyword; the first tier that hits wins and is recorded on
the alert as match_type:

1. exact    — substring search with boundary rules (below).
2. phonetic — the same search in phonetically-normalized space: nukta,
   candra o/e, i/u vowel length (e/o too for Telugu/Kannada), chandrabindu.
   These are distinctions ASR swaps freely (एम ओ यु vs एम ओ यू), so
   equivalence here is deterministic, not fuzzy. Measured on a 19-hour
   corpus: +2 catches, zero junk.
3. fuzzy    — Levenshtein distance between a variant (space-stripped,
   >=6 cp, top beam ranks) and a 1-5 token window, with a LENGTH-SCALED
   budget (_fuzzy_cap: d1 short -> d4 long) so long multi-word keywords
   whose garbles are several edits out still match (S&P's एसएनपी is d4).
   Guards: first-letter match, exact-beats-fuzzy (a window containing ANY
   keyword's exact variant is that keyword's mention, not a garble of this
   one — kills HFCL≈HPCL), and for d>=2 only, a relative-length gap and an
   all-common-corpus-word reject. Alerts render with an ≈ badge.
   Disable with MATCHER_FUZZY=0.

Boundary rules (tiers 1-2), measured against real broadcast data:
- A match must start at a word boundary. Combining marks count as word
  characters (matras: डि|पार्टमेंट), so the check uses Unicode categories,
  not str.isalpha(). Keywords flagged whole_word close the RIGHT side too
  ("part" without catching पार्टी); without the flag the right side stays open
  so suffixed forms keep matching (मोदीजी, बाजारों, Dravidian case endings).
  Since 2026-08-11 whole_word is the DEFAULT on every new keyword and was
  backfilled onto every existing one — the operator's rule is that a keyword is
  matched as a whole and never as half of a longer word — so the open right
  side is now the per-keyword exception rather than the norm. Recall of
  inflected forms rides on that flag being off, which is why it is still a flag
  and not a constant.
- Variants of >=5 letters also match across spaces, because ASR splits
  compounds (दहशत गर्दी for दहशतगर्दी, வாட்ஸ் அப் for வாட்ஸ்அப்) and
  occasionally breaks a word mid-matra (ಕಂಪನ ಿಗೆ). When a match spans
  spaces, the alert stores the actual text span so highlighting works.

Each segment is matched against BOTH its original text and, when present, its
corrected copy (`segments.corrected_text`, written by the word bank and the
name-correction loop); the per-keyword hits are merged by tier (exact <
phonetic < fuzzy, original wins ties) and the winner records match_source =
'original' | 'corrected'. Matching the original too makes correction strictly
additive — a bad rewrite can never drop a hit.
Repeated FUZZY hits for one keyword on one channel are de-duped within
FUZZY_DEDUP_SEC so a recurring garble doesn't spam the alert list.

At this scale (a few hundred keywords x ~10 variants vs ~12 segments per
slot) the Python loops are fast enough; rapidfuzz does the tier-3 scans
in C.
"""
import collections
import json
import os
import threading
import time
import traceback
import unicodedata

from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

import db
from transliterate import ANUSVARAS_BOUND, VIRAMAS

FUZZY_ENABLED = os.environ.get("MATCHER_FUZZY", "1") == "1"
# Tier-3 anchors must come from the top of the beam: deep-rank variants are
# truncation fuzz whose d=1 neighborhood is unrelated words.
FUZZY_MAX_RANK = int(os.environ.get("MATCHER_FUZZY_MAX_RANK", "5"))
# ...and be long enough that one edit still identifies the word. Short
# anchors drown: सरकार (5cp) is d=1 from every "X कर" verb pair, घटना
# (4cp) from गणना/गिना/पटना — measured ~58 junk alerts; every genuine
# catch (खामनाई, हिनंदुस्तान, இந்தியா) had a >=6cp anchor.
FUZZY_MIN_LEN = int(os.environ.get("MATCHER_FUZZY_MIN_LEN", "6"))
# A word absorbs one edit per ~7 codepoints and still identifies itself, so
# the distance budget scales with anchor length: short keywords stay strict
# (d1), long multi-word ones get room (S&P's on-air एसएनपी is d4 from
# एसएंडपी; Conspiracy Theory / full-form MOU are d2-4). Calibrated on the
# 19-transcript corpus to ~80% precision on the new d>=2 band (residual junk
# is acronym collisions like IARC~IRGC that no string metric can separate).
FUZZY_MAX_DIST = int(os.environ.get("MATCHER_FUZZY_MAX_DIST", "4"))
# Beyond d=1 two extra guards fire (d=1 is already ~99% clean, untouched):
#   - relative length: a garble stays about the same length; a d<=2 length
#     gap blocks pure suffix-drops (इंस्टीट्यूशन for इंस्टीट्यूशनलाइज).
#   - corpus frequency: reject a window whose tokens are ALL common words
#     (the lever that cleaned 86/121 junk in the tier test).
# Jaro-Winkler was evaluated as a prefix-weighted gate and dropped: it shares
# the prefix with the junk too (IARC/IRGC), discriminating nothing.
FUZZY_LEN_DIFF = int(os.environ.get("MATCHER_FUZZY_LEN_DIFF", "2"))
FUZZY_FREQ = int(os.environ.get("MATCHER_FUZZY_FREQ", "5"))
# Require a fuzzy candidate to share the anchor's first letter. This is the
# strongest junk filter (every measured genuine catch kept its first letter),
# but it blocks acronyms the broadcast pronounces as a WORD rather than
# letter-by-letter: HBL's variant एचबीएल (e-ch-b-ee-e-l) can't reach the
# on-air हबल ("Hubble", h-a-b-a-l) because the first letter changed e->h.
# Off (=0) drops that guard — floods junk, use only for measurement.
FUZZY_FIRST_LETTER = os.environ.get("MATCHER_FUZZY_FIRST_LETTER", "1") == "1"
# Once a FUZZY alert fires for a keyword on a channel, suppress further fuzzy
# alerts for that same keyword on that channel for this many seconds — a
# repeated garble shouldn't spam the alert list. 0 disables. Exact/phonetic
# alerts are never de-duped.
FUZZY_DEDUP_SEC = int(os.environ.get("MATCHER_FUZZY_DEDUP_SEC", "180"))

# Tier precedence for merging original- vs corrected-text hits (lower wins).
_TIER_RANK = {"exact": 0, "phonetic": 1, "fuzzy": 2}


def _fuzzy_cap(n: int) -> int:
    """Edit-distance budget for an anchor of n codepoints (capped at
    FUZZY_MAX_DIST)."""
    d = 1 if n <= 7 else 2 if n <= 10 else 3 if n <= 14 else 4
    return min(d, FUZZY_MAX_DIST)

_lock = threading.Lock()
_cache = None  # [(keyword_id, severity, variant, whole_word), ...] enabled kws


def invalidate_cache():
    global _cache
    with _lock:
        _cache = None


def _variants():
    """Rows are (keyword_id, severity, variant, whole_word, rank) where rank
    is the variant's position within its (keyword, language) list — id order
    preserves beam rank. Tier 3 only uses low ranks: deep-rank beam fuzz
    (सड़कर for sarkar) otherwise bridges d=1 to unrelated common words
    (सड़क) — measured at 80+ junk alerts on the production corpus."""
    global _cache
    with _lock:
        if _cache is None:
            rows = db.query(
                """SELECT kv.keyword_id, k.severity, kv.variant,
                          k.whole_word, kv.language
                   FROM keyword_variants kv
                   JOIN keywords k ON k.id = kv.keyword_id
                   WHERE k.enabled = 1
                   ORDER BY kv.keyword_id, kv.language, kv.id""")
            out, counts = [], {}
            for r in rows:
                key = (r["keyword_id"], r["language"])
                rank = counts.get(key, 0)
                counts[key] = rank + 1
                out.append((r["keyword_id"], r["severity"], r["variant"],
                            bool(r["whole_word"]), rank))
            _cache = out
        return list(_cache)


# ---- phonetic normalization (tier 2) ----
# Distinctions ASR swaps freely; the a/aa distinction is deliberately KEPT
# (collapsing it floods homographs). Same table validated in the tier test.
_PHON_MAP = {}
for _a, _b in [
    # Devanagari: nukta (precomposed forms decompose under NFD first),
    # candra o/e, i/u length, chandrabindu
    ("़", ""), ("ऑ", "ओ"), ("ॉ", "ो"), ("ऍ", "ए"), ("ॅ", "े"),
    ("ी", "ि"), ("ई", "इ"), ("ू", "ु"), ("ऊ", "उ"), ("ँ", "ं"),
    # Tamil: i/u length
    ("ீ", "ி"), ("ஈ", "இ"), ("ூ", "ு"), ("ஊ", "உ"),
    # Telugu: i/u/e/o length
    ("ీ", "ి"), ("ఈ", "ఇ"), ("ూ", "ు"), ("ఊ", "ఉ"),
    ("ే", "ె"), ("ఏ", "ఎ"), ("ో", "ొ"), ("ఓ", "ఒ"),
    # Kannada: i/u/e/o length
    ("ೀ", "ಿ"), ("ಈ", "ಇ"), ("ೂ", "ು"), ("ಊ", "ಉ"),
    ("ೇ", "ೆ"), ("ಏ", "ಎ"), ("ೋ", "ೊ"), ("ಓ", "ಒ"),
]:
    _PHON_MAP[_a] = _b
_PHON_TRANS = str.maketrans(_PHON_MAP)
_phon_char_cache = {}


def _phon_char(ch):
    """Normalized form of one character (may be '' or multi-char)."""
    out = _phon_char_cache.get(ch)
    if out is None:
        out = unicodedata.normalize("NFD", ch).translate(_PHON_TRANS)
        _phon_char_cache[ch] = out
    return out


def phon(s: str) -> str:
    return "".join(_phon_char(ch) for ch in s)


def _phon_map_text(text):
    """Normalized copy of text + map normalized-index -> original index."""
    chars, idx = [], []
    for i, ch in enumerate(text):
        for nch in _phon_char(ch):
            chars.append(nch)
            idx.append(i)
    return "".join(chars), idx


def _is_word_char(ch):
    # L* = letters, M* = combining marks (matras/anusvara/virama)
    return unicodedata.category(ch)[0] in ("L", "M")


def _strip_map(text):
    """Whitespace-stripped copy of text + map stripped-index -> original."""
    chars, idx = [], []
    for i, ch in enumerate(text):
        if not ch.isspace():
            chars.append(ch)
            idx.append(i)
    return "".join(chars), idx


def _find_span(text, stripped, idx, variant, whole_word):
    """First valid occurrence of variant -> (start, end) in TEXT coords,
    or None. end is exclusive.

    Virama/anusvara-final variants also require a boundary on the RIGHT:
    their inflected forms are covered by their bare stems by design
    (பாகிஸ்தான் -> பாகிஸ்தான), so an open right side buys no recall and
    lets a short variant swallow unrelated words (இரண் is a prefix of
    இரண்டு, Tamil for "two" — 96 junk segments in the recall audit)."""
    needle = variant.replace(" ", "")
    if len(needle) >= 5:
        hay, to_orig = stripped, idx
    else:
        # too short to safely match across spaces — original text only
        needle, hay, to_orig = variant, text, None
    if not needle:
        return None
    bound_right = whole_word or variant[-1] in VIRAMAS + ANUSVARAS_BOUND
    pos = hay.find(needle)
    while pos != -1:
        if to_orig is None:
            s, e = pos, pos + len(needle)
        else:
            s, e = to_orig[pos], to_orig[pos + len(needle) - 1] + 1
        if ((s == 0 or not _is_word_char(text[s - 1]))
                and (not bound_right or e >= len(text)
                     or not _is_word_char(text[e]))):
            return s, e
        pos = hay.find(needle, pos + 1)
    return None


def _common_vocab(language):
    """Per-segment counts for the segment's language, or None if unknown.
    Lazy import breaks the matcher<->suggest cycle (suggest imports matcher)."""
    if not language:
        return None
    try:
        import suggest
        return suggest._get_vocab().get(language)
    except Exception:
        return None


def match_text(text, variant_rows, all_forms=None, language=None):
    """variant_rows: iterable of (keyword_id, severity, variant, whole_word
    [, rank]). Returns {keyword_id: (severity, matched_span, match_type)} —
    the first matching variant per keyword wins (rows come rank-ordered),
    and the first tier that hits decides match_type.

    all_forms: space-stripped exact variants of ALL enabled keywords, for
    the tier-3 exact-beats-fuzzy guard. Derived from variant_rows when not
    given (correct whenever variant_rows already spans all keywords).

    language: the segment's language, enabling the tier-3 frequency guard
    (rejects a d>=2 window of all-common corpus words). None skips it, so
    the function stays pure for unit tests and ad-hoc calls."""
    stripped, idx = _strip_map(text)
    hits = {}

    # tier 1: exact
    for kid, severity, variant, whole_word, *rest in variant_rows:
        if kid in hits or not variant:
            continue
        span = _find_span(text, stripped, idx, variant, whole_word)
        if span:
            hits[kid] = (severity, text[span[0]:span[1]], "exact")

    # tier 2: phonetic-space exact
    ptext, p_to_orig = _phon_map_text(text)
    pstripped, ps_idx = _strip_map(ptext)
    for kid, severity, variant, whole_word, *rest in variant_rows:
        if kid in hits or not variant:
            continue
        span = _find_span(ptext, pstripped, ps_idx, phon(variant), whole_word)
        if span:
            s, e = p_to_orig[span[0]], p_to_orig[span[1] - 1] + 1
            hits[kid] = (severity, text[s:e], "phonetic")

    # tier 3: fuzzy, length-scaled distance, whole 1-5 token windows,
    # top-rank anchors
    if FUZZY_ENABLED:
        remaining = {}
        for kid, severity, variant, whole_word, *rest in variant_rows:
            if kid in hits or not variant:
                continue
            if rest and rest[0] >= FUZZY_MAX_RANK:
                continue
            a = variant.replace(" ", "")
            if len(a) >= FUZZY_MIN_LEN:
                remaining.setdefault(kid, (severity, []))[1].append(a)
        if remaining:
            if all_forms is None:
                all_forms = {row[2].replace(" ", "")
                             for row in variant_rows if row[2]}
            vocab = _common_vocab(language)
            toks = text.split()
            windows, joined = [], []
            for n in (1, 2, 3, 4, 5):
                for j in range(len(toks) - n + 1):
                    w = toks[j:j + n]
                    joined.append("".join(w))
                    windows.append(" ".join(w))
            for kid, (severity, anchors) in remaining.items():
                found = None
                for a in anchors:
                    for _, d, wi in process.extract(
                            a, joined, scorer=Levenshtein.distance,
                            score_cutoff=_fuzzy_cap(len(a)), limit=10):
                        if d == 0:
                            continue
                        cand = joined[wi]
                        # garbles keep their first letter (measured: every
                        # genuine catch did; वर्कर्-for-सर्कार् did not).
                        # MATCHER_FUZZY_FIRST_LETTER=0 drops this guard.
                        if FUZZY_FIRST_LETTER and cand[0] != a[0]:
                            continue
                        # exact-beats-fuzzy: this window IS some keyword's
                        # exact mention, not a garble of this one
                        if any(v in cand for v in all_forms):
                            continue
                        # d>=2 opens a wider net — two extra guards (d=1 is
                        # already clean and skips both):
                        if d >= 2:
                            # a real garble stays about the same length;
                            # a big gap is a suffix-drop (institution for
                            # institutionalize), not a garble
                            if abs(len(cand) - len(a)) > FUZZY_LEN_DIFF:
                                continue
                            # window of all-common corpus words is not a
                            # garble of a rare keyword
                            if vocab is not None and all(
                                    vocab.get(t, 0) >= FUZZY_FREQ
                                    for t in windows[wi].split()):
                                continue
                        found = windows[wi]
                        break
                    if found:
                        break
                if found:
                    hits[kid] = (severity, found, "fuzzy")
    return hits


def _merge_hits(orig_hits, corr_hits):
    """Merge {kid: (severity, span, match_type)} from the original and the
    corrected transcript into {kid: (severity, span, match_type, source)}.
    Lower tier wins (exact < phonetic < fuzzy); on a tie the original is
    kept (its span aligns with the displayed original text). A corrected
    exact beating an original fuzzy is the headline win."""
    out = {kid: (*hit, "original") for kid, hit in orig_hits.items()}
    for kid, hit in corr_hits.items():
        cur = out.get(kid)
        if cur is None or _TIER_RANK[hit[2]] < _TIER_RANK[cur[2]]:
            out[kid] = (*hit, "corrected")
    return out


def _fuzzy_deduped(con, seg, kid):
    """True if a prior FUZZY alert for this (channel, keyword) already fired
    within FUZZY_DEDUP_SEC before this segment's moment — sees committed and
    same-connection in-flight rows, so segments processed in air-time order
    suppress later repeats."""
    if FUZZY_DEDUP_SEC <= 0:
        return False
    when = "to_char((%s)::timestamp + make_interval(secs => trunc((%s)::numeric)::int), 'YYYY-MM-DD HH24:MI:SS')"
    row = con.execute(
        f"""SELECT 1 FROM alerts
             WHERE channel_slug = %s AND keyword_id = %s AND match_type = 'fuzzy'
               AND air_time <  {when}
               AND air_time >= to_char(({when})::timestamp - make_interval(secs => trunc((%s)::numeric)::int), 'YYYY-MM-DD HH24:MI:SS')
             LIMIT 1""",
        (seg["channel_slug"], kid,
         seg["air_time"], seg["start_sec"],
         seg["air_time"], seg["start_sec"], FUZZY_DEDUP_SEC)).fetchone()
    return row is not None


def _insert_alert(con, seg, kid, severity, matched, match_type,
                  match_source="original"):
    if match_type == "fuzzy" and _fuzzy_deduped(con, seg, kid):
        return 0
    return con.execute(
        """INSERT INTO alerts
             (segment_id, slot_id, keyword_id, matched_variant,
              channel_slug, air_time, offset_sec, severity,
              status, match_type, match_source, created_at)
           VALUES (%s,%s,%s,%s,%s,
                   to_char((%s)::timestamp + make_interval(secs => trunc((%s)::numeric)::int), 'YYYY-MM-DD HH24:MI:SS'),
                   %s,%s, 'new', %s, %s, %s)
               ON CONFLICT DO NOTHING""",
        (seg["id"], seg["slot_id"], kid, matched,
         seg["channel_slug"], seg["air_time"], seg["start_sec"],
         seg["start_sec"], severity, match_type, match_source,
         db.now_iso())).rowcount


def _seg_hits(seg, variants, all_forms=None):
    """Match a segment against `variants` on BOTH its original and (when
    present and different) its corrected text, merged by tier. Returns
    {kid: (severity, span, match_type, source)}."""
    orig = match_text(seg["text"] or "", variants, all_forms=all_forms,
                      language=seg["language"])
    corr_text = seg["corrected_text"]
    if corr_text and corr_text != seg["text"]:
        corr = match_text(corr_text, variants, all_forms=all_forms,
                          language=seg["language"])
    else:
        corr = {}
    return _merge_hits(orig, corr)


def retro_match(keyword_id: int) -> int:
    """Kept for callers of the old name: queue the keyword's archive sweep."""
    request_sweep(keyword_id)
    return 0


# ===========================================================================
# Alerts, matched the way the Search page matches (2026-09-17)
# ===========================================================================
#
# The tiers above tried every spelling generated when a keyword was created —
# ~633 per keyword, some beam junk — then fell back to edit-distance guesses.
# Measured on the live alerts: 1,102 of 1,186 were those guesses (rambola:
# राम लला 648 times, नाम बोल, हम बोला), and the historical sweep for 10 of 11
# keywords never finished (a reboot killed the thread; retro_match loaded all
# five million segments to run it).
#
# Now an alert is exactly what the Search page finds for the keyword's text:
#   * the keyword is RESOLVED once by Search's own resolver
#     (dashboard._resolve_term) into [(tab, FTS query)] and stored in
#     keyword_plans, with the spellings behind each tab — plus the operator's
#     own spellings as Exact, minus the ones they removed;
#   * a new recording is matched by running those queries against its chunks;
#   * the archive is swept with the same queries through the FTS index — the
#     search page's own query, seconds, not a Python pass over every chunk;
#   * the tab is the alert's match_type: exact / close / distant. Distant
#     alerts are filed already seen, so they never count as new (SWFI's
#     Distant tab holds सभी, "all", in 81,024 chunks).
# A background worker re-resolves every keyword every ALERT_PLAN_REFRESH_SEC,
# because the archive keeps producing new spellings, and sweeps again when a
# plan changed. It also picks up any keyword whose sweep never finished, so a
# reboot mid-sweep costs a delay, not the history.

BAND_NAMES = ("exact", "close", "distant")
ALERT_PLAN_REFRESH_SEC = float(os.environ.get("ALERT_PLAN_REFRESH_SEC", str(6 * 3600)))
ALERT_WORKER_DELAY_SEC = float(os.environ.get("ALERT_WORKER_DELAY_SEC", "30"))
_SWEEP_BATCH = 500

_queue = []
_queue_cv = threading.Condition()
_worker = {"started": False, "current": None}


def _log(msg):
    print(f"[alerts] {msg}", flush=True)


def _search():
    # Lazy: dashboard imports ingest, which imports this module.
    import dashboard
    import search_resolve
    return dashboard, search_resolve


def load_plan(kid):
    row = db.query("SELECT * FROM keyword_plans WHERE keyword_id=%s", (kid,), one=True)
    if not row:
        return None
    return {"pairs": json.loads(row["pairs"] or "[]"),
            "spellings": json.loads(row["spellings"] or "{}"),
            "source": row["source"], "resolved_at": row["resolved_at"],
            "swept_at": row["swept_at"]}


def resolve_plan(kid, store=True):
    """Resolve keyword `kid` the way Search resolves a typed term.

    Returns the plan {pairs, spellings, removed, source}, or None for a keyword
    that no longer exists. A plan built while the transliteration service was
    down (the rule-based speller's guess) never replaces one built from the
    model — alerts keep matching on the last good one.
    """
    dash, sr = _search()
    kw = db.query("SELECT id, keyword FROM keywords WHERE id=%s", (kid,), one=True)
    if not kw:
        return None
    removed = [r["spelling"] for r in db.query(
        "SELECT spelling FROM keyword_removed_spellings WHERE keyword_id=%s "
        "ORDER BY spelling", (kid,))]
    gone = set(removed)
    customs = [r["variant"] for r in db.query(
        "SELECT variant FROM keyword_variants WHERE keyword_id=%s AND custom=1 "
        "ORDER BY id", (kid,)) if r["variant"] not in gone]
    res = dash._resolve_term(kw["keyword"], sr.MIN_SCORE, exclude=gone)
    pairs, spellings = [], {}
    if not res.get("error"):
        pairs = [[int(b), e] for b, e in res["pairs"]]
        for v, w in (res["info"].get("variant_why") or {}).items():
            if v not in gone and "band" in w:
                spellings[v] = {"band": int(w["band"]), "why": w.get("why") or "",
                                "score": w.get("score")}
    if customs:
        expr = dash._fts_query(customs)
        if expr:
            pairs.append([0, expr])
        for v in customs:
            spellings[v] = {"band": 0, "why": "added by you", "score": None}
    plan = {"pairs": pairs, "spellings": spellings, "removed": removed,
            "source": res.get("source") or ""}
    info = res.get("info") or {}
    unchecked = (info.get("spelling_check") == "failed"
                 or info.get("english_index") == "building")
    if store:
        prev = load_plan(kid)
        # Neither a rule-based guess nor a plan whose spelling check could not
        # run (it would let other words back into the tabs) replaces a good one.
        if prev and (unchecked or (plan["source"] == "rule-based"
                                   and prev["source"] != "rule-based")):
            prev["removed"] = removed
            return prev
        db.execute(
            """INSERT INTO keyword_plans (keyword_id, pairs, spellings, source, resolved_at)
               VALUES (%s,%s,%s,%s,%s)
               ON CONFLICT (keyword_id) DO UPDATE SET pairs=excluded.pairs,
                   spellings=excluded.spellings, source=excluded.source,
                   resolved_at=excluded.resolved_at""",
            (kid, json.dumps(pairs, ensure_ascii=False),
             json.dumps(spellings, ensure_ascii=False), plan["source"], db.now_iso()))
    return plan


def _spelling_in(text, spellings, band, fallback):
    """The spelling an alert shows: the longest one of this tab or a tighter
    one that the chunk's text contains; the keyword when the index matched
    something a plain substring test does not see (a NEAR phrase)."""
    text = text or ""
    for v in sorted((v for v, s in spellings.items() if s.get("band", 2) <= band),
                    key=len, reverse=True):
        if v in text:
            return v
    return fallback


def _write_alerts(con, kid, keyword, severity, spellings, hits):
    """Insert or re-tab alerts for {segment_id: band}. Returns rows written.

    A new alert in the Exact or Close tab is unread; a Distant one is filed as
    seen. An existing alert keeps its read state and only moves tab.
    """
    ids = list(hits)
    written = 0
    for k in range(0, len(ids), _SWEEP_BATCH):
        chunk = ids[k:k + _SWEEP_BATCH]
        segs = con.execute(
            """SELECT seg.id, seg.slot_id, seg.start_sec, seg.text, sl.channel_slug,
                      sl.air_time
                 FROM segments seg JOIN slots sl ON sl.id = seg.slot_id
                WHERE seg.id = ANY(%s)""", (chunk,)).fetchall()
        for seg in segs:
            band = hits[seg["id"]]
            written += con.execute(
                """INSERT INTO alerts
                     (segment_id, slot_id, keyword_id, matched_variant,
                      channel_slug, air_time, offset_sec, severity,
                      status, match_type, match_source, created_at)
                   VALUES (%s,%s,%s,%s,%s,
                           to_char((%s)::timestamp + make_interval(secs => trunc((%s)::numeric)::int), 'YYYY-MM-DD HH24:MI:SS'),
                           %s,%s,%s,%s,'original',%s)
                   ON CONFLICT (segment_id, keyword_id) DO UPDATE
                      SET match_type = excluded.match_type,
                          matched_variant = excluded.matched_variant
                    WHERE alerts.match_type IS DISTINCT FROM excluded.match_type""",
                (seg["id"], seg["slot_id"], kid,
                 _spelling_in(seg["text"], spellings, band, keyword),
                 seg["channel_slug"], seg["air_time"], seg["start_sec"],
                 seg["start_sec"], severity, "new" if band < 2 else "viewed",
                 BAND_NAMES[band], db.now_iso())).rowcount
        con.commit()
    return written


def match_slot(slot_id: int) -> int:
    """Alerts for one newly transcribed slot: every enabled keyword's Search
    queries, run against this slot's chunks only. Returns rows written."""
    ensure_worker()
    plans = db.query("""SELECT k.id, k.keyword, k.severity, p.pairs, p.spellings
                          FROM keywords k JOIN keyword_plans p ON p.keyword_id = k.id
                         WHERE k.enabled = 1""")
    values, params = [], [slot_id]
    for p in plans:
        for band, expr in json.loads(p["pairs"] or "[]"):
            values.append("(%s::bigint, %s::int, %s::text)")
            params.extend([p["id"], band, expr])
    if not values:
        return 0
    # The chunks are fenced into a subquery (OFFSET 0) so the planner tests the
    # slot's ~200 rows against each query, rather than asking the FTS index for
    # every chunk in the archive that says सभी and then keeping this slot's.
    rows = db.query(
        f"""SELECT seg.id AS segment_id, v.kid, MIN(v.band) AS band
              FROM (SELECT id, tsv FROM segments WHERE slot_id = %s OFFSET 0) seg
              JOIN (VALUES {",".join(values)}) AS v(kid, band, q)
                ON seg.tsv @@ to_tsquery('hindi_fts', v.q)
             GROUP BY seg.id, v.kid""", params)
    if not rows:
        return 0
    by_kid = collections.defaultdict(dict)
    for r in rows:
        by_kid[r["kid"]][r["segment_id"]] = r["band"]
    info = {p["id"]: p for p in plans}
    written = 0
    con = db.get_con()
    try:
        for kid, hits in by_kid.items():
            p = info[kid]
            written += _write_alerts(con, kid, p["keyword"], p["severity"],
                                     json.loads(p["spellings"] or "{}"), hits)
    finally:
        con.close()
    return written


def sweep_keyword(kid, dry_run=False, plan=None):
    """Bring keyword `kid`'s alerts in line with its plan across the archive.

    Every chunk the plan's queries find gets an alert in its tab; an alert the
    plan no longer finds is removed (copied to alerts_removed first). Returns
    {"found", "bands", "add", "retab", "remove"} — segment id lists, so a
    preview can list them; with dry_run nothing is written.
    """
    dash, _sr = _search()
    kw = db.query("SELECT id, keyword, severity FROM keywords WHERE id=%s", (kid,), one=True)
    if not kw:
        return None
    plan = plan or load_plan(kid) or resolve_plan(kid)
    found = {}
    if plan["pairs"]:
        cte, cparams = dash._band_pairs_to_sql([(b, e) for b, e in plan["pairs"]])
        for r in db.query(f"{cte} SELECT id, band FROM matched", cparams):
            found[r["id"]] = r["band"]
    existing = {r["segment_id"]: r["match_type"] for r in db.query(
        "SELECT segment_id, match_type FROM alerts WHERE keyword_id=%s", (kid,))}
    add = [sid for sid in found if sid not in existing]
    retab = [sid for sid in found
             if sid in existing and existing[sid] != BAND_NAMES[found[sid]]]
    remove = [sid for sid in existing if sid not in found]
    out = {"found": len(found), "bands": collections.Counter(found.values()),
           "add": add, "retab": retab, "remove": remove}
    if dry_run:
        return out
    con = db.get_con()
    try:
        for k in range(0, len(remove), _SWEEP_BATCH):
            chunk = remove[k:k + _SWEEP_BATCH]
            con.execute(
                """INSERT INTO alerts_removed
                     (id, segment_id, slot_id, keyword_id, matched_variant, channel_slug,
                      air_time, offset_sec, severity, status, match_type, match_source,
                      created_at, removed_at, removed_reason)
                   SELECT id, segment_id, slot_id, keyword_id, matched_variant, channel_slug,
                          air_time, offset_sec, severity, status, match_type, match_source,
                          created_at, %s, 'no longer found by the keyword''s search'
                     FROM alerts WHERE keyword_id=%s AND segment_id = ANY(%s)""",
                (db.now_iso(), kid, chunk))
            con.execute("DELETE FROM alerts WHERE keyword_id=%s AND segment_id = ANY(%s)",
                        (kid, chunk))
            con.commit()
        _write_alerts(con, kid, kw["keyword"], kw["severity"], plan["spellings"],
                      {sid: found[sid] for sid in add + retab})
        con.execute("UPDATE keyword_plans SET swept_at=%s, sweep_counts=%s WHERE keyword_id=%s",
                    (db.now_iso(), json.dumps({BAND_NAMES[b]: n for b, n in out["bands"].items()}),
                     kid))
        con.commit()
    finally:
        con.close()
    _log(f"swept '{kw['keyword']}': {len(found)} chunks "
         f"({', '.join(f'{BAND_NAMES[b]} {n}' for b, n in sorted(out['bands'].items()))}); "
         f"+{len(add)} new, {len(retab)} re-tabbed, -{len(remove)} removed")
    return out


# ---- the worker ------------------------------------------------------------

def request_sweep(kid):
    """Re-resolve keyword `kid` and sweep the archive, in the background."""
    ensure_worker()
    with _queue_cv:
        if kid not in _queue:
            _queue.append(kid)
        _queue_cv.notify()


def pending_ids():
    with _queue_cv:
        return set(_queue) | ({_worker["current"]} if _worker["current"] else set())


def ensure_worker():
    with _queue_cv:
        if _worker["started"]:
            return
        _worker["started"] = True
    threading.Thread(target=_run_worker, daemon=True, name="alert-plans").start()


def _due():
    """Enabled keywords whose plan is missing, stale, or never swept."""
    stale = time.strftime("%Y-%m-%d %H:%M:%S",
                          time.localtime(time.time() - ALERT_PLAN_REFRESH_SEC))
    return [r["id"] for r in db.query(
        """SELECT k.id FROM keywords k LEFT JOIN keyword_plans p ON p.keyword_id = k.id
            WHERE k.enabled = 1
              AND (p.keyword_id IS NULL OR p.swept_at IS NULL
                   OR p.swept_at < p.resolved_at OR p.resolved_at < %s)
            ORDER BY k.id""", (stale,))]


def _process(kid):
    kw = db.query("SELECT enabled FROM keywords WHERE id=%s", (kid,), one=True)
    if not kw or not kw["enabled"]:
        return
    before = load_plan(kid)
    plan = resolve_plan(kid)
    if plan is None:
        return
    after = load_plan(kid)
    # Judged on the PREVIOUS plan's stamps: resolving just now moved
    # resolved_at, so "swept before resolved" would always be true of `after`.
    if (before is None or before["swept_at"] is None
            or (before["swept_at"] or "") < (before["resolved_at"] or "")
            or json.dumps(before["pairs"]) != json.dumps(after["pairs"])):
        sweep_keyword(kid, plan=after)
    else:
        # Same queries as the last sweep, and ingest has matched every slot
        # since with them: nothing in the archive can have changed tab.
        db.execute("UPDATE keyword_plans SET swept_at=%s WHERE keyword_id=%s",
                   (db.now_iso(), kid))


def _run_worker():
    time.sleep(ALERT_WORKER_DELAY_SEC)
    next_check = 0.0
    while True:
        with _queue_cv:
            if not _queue and time.time() < next_check:
                _queue_cv.wait(timeout=max(1.0, next_check - time.time()))
            kid = _queue.pop(0) if _queue else None
            _worker["current"] = kid
        try:
            if kid is not None:
                _process(kid)
            elif time.time() >= next_check:
                next_check = time.time() + 600
                for due in _due():
                    request_sweep(due)
        except Exception:
            _log(f"keyword {kid}: " + traceback.format_exc())
        finally:
            with _queue_cv:
                _worker["current"] = None
