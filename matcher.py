"""Keyword-variant matching over transcript segments.

Transcripts are native-script text; keyword variants are the transliterated
forms stored at keyword-creation time. Matching is plain substring search —
at this scale (a few hundred keywords x ~10 variants vs ~12 segments per
slot) a Python loop is more than fast enough; Aho-Corasick would only matter
at 10^5+ variants.
"""
import threading

import db

_lock = threading.Lock()
_cache = None  # [(keyword_id, severity, variant), ...] for enabled keywords


def invalidate_cache():
    global _cache
    with _lock:
        _cache = None


def _variants():
    global _cache
    with _lock:
        if _cache is None:
            rows = db.query(
                """SELECT kv.keyword_id, k.severity, kv.variant
                   FROM keyword_variants kv
                   JOIN keywords k ON k.id = kv.keyword_id
                   WHERE k.enabled = 1""")
            _cache = [(r["keyword_id"], r["severity"], r["variant"]) for r in rows]
        return list(_cache)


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
            text = seg["text"] or ""
            for kid, severity, variant in variants:
                if variant and variant in text:
                    cur = con.execute(
                        """INSERT OR IGNORE INTO alerts
                             (segment_id, slot_id, keyword_id, matched_variant,
                              channel_slug, air_time, offset_sec, severity,
                              status, created_at)
                           VALUES (?,?,?,?,?,
                                   datetime(?, '+' || CAST(? AS INT) || ' seconds'),
                                   ?,?, 'new', ?)""",
                        (seg["id"], seg["slot_id"], kid, variant,
                         seg["channel_slug"], seg["air_time"], seg["start_sec"],
                         seg["start_sec"], severity, db.now_iso()))
                    created += cur.rowcount
        con.commit()
    finally:
        con.close()
    return created


def _escape_like(s: str) -> str:
    return s.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def retro_match(keyword_id: int) -> int:
    """Match one (new) keyword against ALL existing segments, so freshly
    created keywords also surface historical alerts. Runs in a background
    thread; uses SQL LIKE so we never load the whole corpus into Python."""
    kw = db.query("SELECT * FROM keywords WHERE id=? AND enabled=1",
                  (keyword_id,), one=True)
    if not kw:
        return 0
    variants = db.query("SELECT variant FROM keyword_variants WHERE keyword_id=?",
                        (keyword_id,))
    created = 0
    con = db.get_con()
    try:
        for v in variants:
            variant = v["variant"]
            if not variant:
                continue
            cur = con.execute(
                r"""INSERT OR IGNORE INTO alerts
                      (segment_id, slot_id, keyword_id, matched_variant,
                       channel_slug, air_time, offset_sec, severity,
                       status, created_at)
                    SELECT seg.id, seg.slot_id, ?, ?, sl.channel_slug,
                           datetime(sl.air_time, '+' || CAST(seg.start_sec AS INT) || ' seconds'),
                           seg.start_sec, ?, 'new', ?
                    FROM segments seg JOIN slots sl ON sl.id = seg.slot_id
                    WHERE seg.text LIKE ? ESCAPE '\'""",
                (keyword_id, variant, kw["severity"], db.now_iso(),
                 f"%{_escape_like(variant)}%"))
            created += cur.rowcount
        con.commit()
    finally:
        con.close()
    return created
