"""Keyword-variant matching over transcript segments.

Transcripts are native-script text; keyword variants are the transliterated
forms stored at keyword-creation time. Matching is substring search with two
refinements measured against real broadcast data (see the recall audit):

- A match must start at a word boundary. Combining marks count as word
  characters (matras: डि|पार्टमेंट), so the check uses Unicode categories,
  not str.isalpha(). The right side stays open by default so suffixed forms
  keep matching (मोदीजी, बाजारों, Dravidian case endings); keywords flagged
  whole_word close the right side too ("part" without catching पार्टी).
- Variants of >=5 letters also match across spaces, because ASR splits
  compounds (दहशत गर्दी for दहशतगर्दी, வாட்ஸ் அப் for வாட்ஸ்அப்) and
  occasionally breaks a word mid-matra (ಕಂಪನ ಿಗೆ). When a match spans
  spaces, the alert stores the actual text span so highlighting works.

At this scale (a few hundred keywords x ~10 variants vs ~12 segments per
slot) a Python loop is more than fast enough; Aho-Corasick would only matter
at 10^5+ variants.
"""
import threading
import unicodedata

import db
from transliterate import ANUSVARAS_BOUND, VIRAMAS

_lock = threading.Lock()
_cache = None  # [(keyword_id, severity, variant, whole_word), ...] enabled kws


def invalidate_cache():
    global _cache
    with _lock:
        _cache = None


def _variants():
    global _cache
    with _lock:
        if _cache is None:
            rows = db.query(
                """SELECT kv.keyword_id, k.severity, kv.variant, k.whole_word
                   FROM keyword_variants kv
                   JOIN keywords k ON k.id = kv.keyword_id
                   WHERE k.enabled = 1
                   ORDER BY kv.keyword_id, kv.id""")
            _cache = [(r["keyword_id"], r["severity"], r["variant"],
                       bool(r["whole_word"])) for r in rows]
        return list(_cache)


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
    """First valid occurrence of variant -> (start, end) in the ORIGINAL
    text, or None. end is exclusive.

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


def match_text(text, variant_rows):
    """variant_rows: iterable of (keyword_id, severity, variant, whole_word).
    Returns {keyword_id: (severity, matched_span)} — first matching variant
    per keyword wins (rows come rank-ordered from the cache)."""
    stripped, idx = _strip_map(text)
    hits = {}
    for kid, severity, variant, whole_word in variant_rows:
        if kid in hits or not variant:
            continue
        span = _find_span(text, stripped, idx, variant, whole_word)
        if span:
            hits[kid] = (severity, text[span[0]:span[1]])
    return hits


def _insert_alert(con, seg, kid, severity, matched):
    return con.execute(
        """INSERT OR IGNORE INTO alerts
             (segment_id, slot_id, keyword_id, matched_variant,
              channel_slug, air_time, offset_sec, severity,
              status, created_at)
           VALUES (?,?,?,?,?,
                   datetime(?, '+' || CAST(? AS INT) || ' seconds'),
                   ?,?, 'new', ?)""",
        (seg["id"], seg["slot_id"], kid, matched,
         seg["channel_slug"], seg["air_time"], seg["start_sec"],
         seg["start_sec"], severity, db.now_iso())).rowcount


def match_slot(slot_id: int) -> int:
    """Match all enabled keyword variants against a slot's segments.
    Returns the number of alert rows created."""
    variants = _variants()
    if not variants:
        return 0
    segs = db.query(
        """SELECT seg.id, seg.slot_id, seg.start_sec, seg.text,
                  sl.channel_slug, sl.air_time
           FROM segments seg JOIN slots sl ON sl.id = seg.slot_id
           WHERE seg.slot_id = ?""", (slot_id,))
    created = 0
    con = db.get_con()
    try:
        for seg in segs:
            for kid, (severity, matched) in match_text(seg["text"] or "",
                                                       variants).items():
                created += _insert_alert(con, seg, kid, severity, matched)
        con.commit()
    finally:
        con.close()
    return created


def retro_match(keyword_id: int) -> int:
    """Match one (new or changed) keyword against ALL existing segments, so
    freshly created keywords also surface historical alerts. Runs in a
    background thread. Pure-Python matching (not SQL LIKE) because the
    boundary and cross-space rules can't be expressed in LIKE."""
    kw = db.query("SELECT * FROM keywords WHERE id=? AND enabled=1",
                  (keyword_id,), one=True)
    if not kw:
        return 0
    rows = db.query("SELECT variant FROM keyword_variants WHERE keyword_id=? "
                    "ORDER BY id", (keyword_id,))
    variants = [(keyword_id, kw["severity"], r["variant"],
                 bool(kw["whole_word"])) for r in rows]
    if not variants:
        return 0
    segs = db.query(
        """SELECT seg.id, seg.slot_id, seg.start_sec, seg.text,
                  sl.channel_slug, sl.air_time
           FROM segments seg JOIN slots sl ON sl.id = seg.slot_id""")
    created = 0
    con = db.get_con()
    try:
        for seg in segs:
            hit = match_text(seg["text"] or "", variants).get(keyword_id)
            if hit:
                created += _insert_alert(con, seg, keyword_id, hit[0], hit[1])
        con.commit()
    finally:
        con.close()
    return created
