"""Dashboard blueprint: UI pages + /api/dash/* JSON APIs.

Pages:   /alerts  /search  /transcripts  /settings
APIs:    channels, keywords, alerts, search, transcripts, playback resolution.
"""
import csv
import io
import os
import threading
import time
from datetime import datetime

from flask import Blueprint, Response, abort, jsonify, render_template, request

import db
import governor
import ingest
import matcher
import queue_jobs as qj
import recorder_client as rec
import search_resolve
import suggest
import sysinfo
import transliterate
from recorder_client import RecorderUnavailable

bp = Blueprint("dashboard", __name__)

# Browser-reachable recorder base for media URLs (may differ from the
# server-to-server RECORDER_BASE_URL when users browse from another machine).
RECORDER_PUBLIC_URL = os.environ.get(
    "RECORDER_PUBLIC_URL", rec.BASE_URL).rstrip("/")

SEVERITIES = ("low", "medium", "high")
# english is transcribed by the Parakeet microservice (english_asr_service/),
# not a local .nemo model — see utils.transcribe_english_remote.
LANGUAGES = ("hindi", "kannada", "tamil", "telugu", "english")
SEV_RANK = {"low": 1, "medium": 2, "high": 3}


# =============================================================
# Pages
# =============================================================

@bp.route("/")
def index():
    return render_template("alerts.html", active_page="alerts")


@bp.route("/alerts")
def alerts_page():
    return render_template("alerts.html", active_page="alerts")


@bp.route("/search")
def search_page():
    return render_template("search.html", active_page="search")


@bp.route("/transcripts")
def transcripts_page():
    return render_template("transcripts.html", active_page="transcripts")


@bp.route("/queue")
def queue_page():
    # Not /jobs — app.py's legacy batch API already owns that path.
    return render_template("jobs.html", active_page="queue")


@bp.route("/settings")
def settings_page():
    return render_template("settings.html", active_page="settings")


# =============================================================
# Channels
# =============================================================

def _sync_channel_cache(sources):
    """Upsert recorder sources into channel_config (new ones disabled)."""
    con = db.get_con()
    try:
        for s in sources:
            con.execute(
                """INSERT INTO channel_config (slug, name, recorder_id, updated_at)
                   VALUES (?,?,?,?)
                   ON CONFLICT(slug) DO UPDATE SET
                     name = excluded.name, recorder_id = excluded.recorder_id""",
                (s["record_folder_name"], s["name"], s["id"], db.now_iso()))
        con.commit()
    finally:
        con.close()


@bp.route("/api/dash/channels")
def api_channels():
    cfg = {c["slug"]: c for c in db.query("SELECT * FROM channel_config")}
    recorder_ok = True
    sources = []
    try:
        sources = rec.list_sources()
        _sync_channel_cache(sources)
    except RecorderUnavailable:
        recorder_ok = False

    out = []
    if sources:
        for s in sources:
            slug = s["record_folder_name"]
            c = cfg.get(slug, {})
            out.append({
                "slug": slug,
                "name": s["name"],
                "recorder_id": s["id"],
                "url": s.get("url"),
                "state": s.get("state"),
                "wav_export": s.get("wav_export", 0),
                "language": c.get("language", "hindi"),
                "enabled": bool(c.get("enabled", 0)),
            })
    else:
        # Recorder down — serve the cached view so the page still works.
        for c in cfg.values():
            out.append({
                "slug": c["slug"], "name": c["name"],
                "recorder_id": c["recorder_id"], "url": None, "state": "unknown",
                "wav_export": None, "language": c["language"],
                "enabled": bool(c["enabled"]),
            })
    return jsonify({"recorder_ok": recorder_ok, "channels": out})


@bp.route("/api/dash/channels/<slug>", methods=["POST"])
def api_channel_update(slug):
    data = request.get_json() or {}
    cur = db.query("SELECT * FROM channel_config WHERE slug=?", (slug,), one=True)
    if not cur:
        return jsonify({"error": "unknown channel"}), 404

    language = data.get("language", cur["language"])
    if language not in LANGUAGES:
        return jsonify({"error": f"language must be one of {LANGUAGES}"}), 400
    enabled = 1 if data.get("enabled", cur["enabled"]) else 0

    db.execute("UPDATE channel_config SET language=?, enabled=?, updated_at=? WHERE slug=?",
               (language, enabled, db.now_iso(), slug))

    wav_ok = None
    if enabled and cur["recorder_id"] is not None:
        try:
            rec.set_wav_export(cur["recorder_id"], True)
            wav_ok = True
        except RecorderUnavailable:
            wav_ok = False  # best-effort; .ts fallback still works
    return jsonify({"ok": True, "wav_export_set": wav_ok})


_logo_cache = {}  # slug -> (expires, bytes, ctype)


@bp.route("/api/dash/channels/<slug>/logo")
def api_channel_logo(slug):
    hit = _logo_cache.get(slug)
    if hit and hit[0] > time.time():
        if hit[1] is None:
            abort(404)
        return Response(hit[1], mimetype=hit[2])
    c = db.query("SELECT recorder_id FROM channel_config WHERE slug=?", (slug,), one=True)
    got = rec.thumbnail(c["recorder_id"]) if c and c["recorder_id"] is not None else None
    if not got:
        _logo_cache[slug] = (time.time() + 300, None, None)
        abort(404)
    _logo_cache[slug] = (time.time() + 3600, got[0], got[1])
    return Response(got[0], mimetype=got[1])


# =============================================================
# Keywords
# =============================================================

def _keyword_payload(rows):
    ids = [r["id"] for r in rows]
    variants = {}
    if ids:
        ph = ",".join("?" * len(ids))
        for v in db.query(f"SELECT keyword_id, language, variant, custom FROM keyword_variants "
                          f"WHERE keyword_id IN ({ph}) ORDER BY language, id", ids):
            variants.setdefault(v["keyword_id"], {}).setdefault(v["language"], []).append(
                {"variant": v["variant"], "custom": bool(v["custom"])})
    out = []
    for r in rows:
        vmap = variants.get(r["id"], {})
        out.append({**r, "enabled": bool(r["enabled"]),
                    "whole_word": bool(r["whole_word"]), "variants": vmap,
                    "variant_count": sum(len(v) for v in vmap.values())})
    return out


@bp.route("/api/dash/keywords")
def api_keywords():
    rows = db.query("SELECT * FROM keywords ORDER BY created_at DESC, id DESC")
    payload = _keyword_payload(rows)
    # Roots only at the top level; children ("related terms") nest under
    # their parent, so the alerts keyword filter naturally lists groups.
    children = {}
    for p in payload:
        if p.get("parent_id"):
            children.setdefault(p["parent_id"], []).append(p)
    roots = []
    for p in payload:
        if not p.get("parent_id"):
            p["children"] = sorted(children.get(p["id"], []), key=lambda c: c["id"])
            roots.append(p)
    return jsonify(roots)


@bp.route("/api/dash/keywords", methods=["POST"])
def api_keyword_create():
    data = request.get_json() or {}
    keyword = (data.get("keyword") or "").strip()
    severity = (data.get("severity") or "medium").lower()
    if not keyword:
        return jsonify({"error": "keyword required"}), 400
    if severity not in SEVERITIES:
        return jsonify({"error": f"severity must be one of {SEVERITIES}"}), 400
    if db.query("SELECT id FROM keywords WHERE keyword=? COLLATE NOCASE", (keyword,), one=True):
        return jsonify({"error": "already exists as a keyword or related term"}), 409

    # A related term (rupaye under rupai) is a full keyword with its own
    # transliterations, but severity/enabled/whole_word come from the parent.
    parent_id = data.get("parent_id")
    parent = None
    if parent_id:
        parent = db.query("SELECT * FROM keywords WHERE id=?", (parent_id,), one=True)
        if not parent:
            return jsonify({"error": "parent keyword not found"}), 404
        if parent["parent_id"]:
            return jsonify({"error": "related terms cannot be nested"}), 400

    variants, translit_source = transliterate.variants_for(keyword)

    whole_word = parent["whole_word"] if parent else (1 if data.get("whole_word") else 0)
    if parent:
        severity = parent["severity"]
    enabled = parent["enabled"] if parent else 1
    kid, _ = db.execute(
        "INSERT INTO keywords (keyword, severity, whole_word, enabled, parent_id, created_at) "
        "VALUES (?,?,?,?,?,?)",
        (keyword, severity, whole_word, enabled, parent_id or None, db.now_iso()))
    con = db.get_con()
    try:
        for lang, vlist in variants.items():
            for v in vlist:
                con.execute("INSERT OR IGNORE INTO keyword_variants (keyword_id, language, variant) "
                            "VALUES (?,?,?)", (kid, lang, v))
        con.commit()
    finally:
        con.close()

    matcher.invalidate_cache()
    if enabled:
        threading.Thread(target=matcher.retro_match, args=(kid,), daemon=True).start()

    row = db.query("SELECT * FROM keywords WHERE id=?", (kid,), one=True)
    return jsonify({**_keyword_payload([row])[0], "translit_source": translit_source}), 201


@bp.route("/api/dash/keywords/<int:kid>", methods=["PATCH"])
def api_keyword_update(kid):
    data = request.get_json() or {}
    row = db.query("SELECT * FROM keywords WHERE id=?", (kid,), one=True)
    if not row:
        return jsonify({"error": "not found"}), 404
    if row["parent_id"]:
        return jsonify({"error": "related terms inherit settings from their parent"}), 400
    severity = (data.get("severity") or row["severity"]).lower()
    if severity not in SEVERITIES:
        return jsonify({"error": f"severity must be one of {SEVERITIES}"}), 400
    enabled = 1 if data.get("enabled", row["enabled"]) else 0
    whole_word = 1 if data.get("whole_word", row["whole_word"]) else 0
    db.execute("UPDATE keywords SET severity=?, enabled=?, whole_word=? WHERE id=? OR parent_id=?",
               (severity, enabled, whole_word, kid, kid))
    matcher.invalidate_cache()
    return jsonify({"ok": True})


@bp.route("/api/dash/keywords/<int:kid>", methods=["DELETE"])
def api_keyword_delete(kid):
    db.execute("DELETE FROM keywords WHERE id=?", (kid,))
    matcher.invalidate_cache()
    return jsonify({"ok": True})


@bp.route("/api/dash/keywords/<int:kid>/variants", methods=["POST"])
def api_keyword_variant_add(kid):
    """Operator-added custom spelling. The variant generator cannot predict
    systematic ASR spellings (Hindi writes Trump as ट्रमप in 36 real
    segments); this makes the observed form a 10-second fix."""
    data = request.get_json() or {}
    language = (data.get("language") or "").strip().lower()
    variant = transliterate._strip_joiners((data.get("variant") or ""))
    if language not in transliterate.LANG_SCRIPTS:
        return jsonify({"error": f"language must be one of {list(transliterate.LANG_SCRIPTS)}"}), 400
    if not variant:
        return jsonify({"error": "variant required"}), 400
    row = db.query("SELECT * FROM keywords WHERE id=?", (kid,), one=True)
    if not row:
        return jsonify({"error": "not found"}), 404
    db.execute("INSERT OR IGNORE INTO keyword_variants (keyword_id, language, variant, custom) "
               "VALUES (?,?,?,1)", (kid, language, variant))
    matcher.invalidate_cache()
    threading.Thread(target=matcher.retro_match, args=(kid,), daemon=True).start()
    row = db.query("SELECT * FROM keywords WHERE id=?", (kid,), one=True)
    return jsonify(_keyword_payload([row])[0]), 201


@bp.route("/api/dash/keywords/<int:kid>/variants", methods=["DELETE"])
def api_keyword_variant_delete(kid):
    """Remove a spelling (generated or custom) — e.g. a variant that turns
    out to collide with an unrelated word. Alerts that stored exactly this
    variant are removed with it; span-based alerts (cross-space matches)
    are left untouched since their source variant isn't recorded."""
    data = request.get_json() or {}
    language = (data.get("language") or "").strip().lower()
    variant = (data.get("variant") or "").strip()
    if not language or not variant:
        return jsonify({"error": "language and variant required"}), 400
    db.execute("DELETE FROM keyword_variants WHERE keyword_id=? AND language=? AND variant=?",
               (kid, language, variant))
    _, deleted = db.execute("DELETE FROM alerts WHERE keyword_id=? AND matched_variant=?",
                            (kid, variant))
    matcher.invalidate_cache()
    return jsonify({"ok": True, "alerts_removed": deleted})


@bp.route("/api/dash/keywords/<int:kid>/suggestions")
def api_keyword_suggestions(kid):
    """Corpus spellings fuzzy-close to the group's variants but not yet
    covered by them — the ASR forms the beam never proposes (rupai ->
    रूपए/रुपये). Computed over the whole group (root + related terms);
    accepting one goes through the normal POST /variants (custom=1)."""
    row = db.query("SELECT * FROM keywords WHERE id=?", (kid,), one=True)
    if not row:
        return jsonify({"error": "not found"}), 404
    root_id = row["parent_id"] or row["id"]
    ids = [root_id] + [r["id"] for r in
                       db.query("SELECT id FROM keywords WHERE parent_id=?", (root_id,))]
    ph = ",".join("?" * len(ids))
    by_lang = {}
    for v in db.query(f"SELECT language, variant FROM keyword_variants "
                      f"WHERE keyword_id IN ({ph}) ORDER BY id", ids):
        by_lang.setdefault(v["language"], []).append(v["variant"])
    return jsonify({lang: suggest.suggest(vlist, lang)
                    for lang, vlist in by_lang.items()})


# =============================================================
# Alerts
# =============================================================

def _alert_filters():
    """Build WHERE clause + params from request args (shared by list, csv,
    mark-all-read)."""
    args = request.args
    where, params = [], []

    def _dt(v):  # "2026-06-12T18:00" -> "2026-06-12 18:00:00"
        v = v.replace("T", " ").strip()
        return v if len(v) > 16 else v + ":00"

    if args.get("from"):
        where.append("a.air_time >= ?"); params.append(_dt(args["from"]))
    if args.get("to"):
        where.append("a.air_time <= ?"); params.append(_dt(args["to"]))
    for key, col in (("channels", "a.channel_slug"),
                     ("severities", "a.severity")):
        vals = [v for v in (args.get(key) or "").split(",") if v]
        if vals:
            where.append(f"{col} IN ({','.join('?' * len(vals))})")
            params.extend(vals)
    # Keyword filter selects groups: a root id also covers its related terms.
    kws = [v for v in (args.get("keywords") or "").split(",") if v]
    if kws:
        ph = ",".join("?" * len(kws))
        where.append(f"a.keyword_id IN (SELECT id FROM keywords "
                     f"WHERE id IN ({ph}) OR parent_id IN ({ph}))")
        params.extend(kws + kws)
    if args.get("q"):
        where.append("(seg.text LIKE ? OR k.keyword LIKE ? OR pk.keyword LIKE ?)")
        params.extend([f"%{args['q']}%"] * 3)
    return " AND ".join(where) or "1=1", params


_ALERT_JOIN = """
    FROM alerts a
    JOIN keywords k  ON k.id = a.keyword_id
    LEFT JOIN keywords pk ON pk.id = k.parent_id
    JOIN segments seg ON seg.id = a.segment_id
    JOIN slots sl    ON sl.id = a.slot_id
"""


def _grouped_segments(where, params, status, order, limit=None, offset=None):
    having = ""
    if status == "new":
        having = "HAVING SUM(a.status = 'new') > 0"
    elif status == "viewed":
        having = "HAVING SUM(a.status = 'new') = 0"
    sql = f"""SELECT a.segment_id, MIN(a.air_time) AS air_time
              {_ALERT_JOIN} WHERE {where}
              GROUP BY a.segment_id {having}
              ORDER BY air_time {order}"""
    if limit is not None:
        sql += " LIMIT ? OFFSET ?"
        params = params + [limit, offset]
    return db.query(sql, params)


@bp.route("/api/dash/alerts")
def api_alerts():
    args = request.args
    page = max(1, args.get("page", 1, type=int))
    page_size = min(100, max(1, args.get("page_size", 10, type=int)))
    order = "ASC" if args.get("sort") == "oldest" else "DESC"
    status = args.get("status", "")

    where, params = _alert_filters()
    seg_rows = _grouped_segments(where, params, status, order)
    total = len(seg_rows)
    page_rows = seg_rows[(page - 1) * page_size: page * page_size]
    seg_ids = [r["segment_id"] for r in page_rows]

    rows = []
    if seg_ids:
        ph = ",".join("?" * len(seg_ids))
        rows = db.query(f"""
            SELECT a.id AS alert_id, a.segment_id, a.slot_id, a.keyword_id,
                   a.matched_variant, a.channel_slug, a.air_time, a.offset_sec,
                   a.severity, a.status, a.match_type, a.match_source,
                   COALESCE(pk.keyword, k.keyword) AS keyword,
                   COALESCE(pk.id, k.id) AS group_id,
                   seg.text, seg.corrected_text, seg.start_sec, seg.end_sec,
                   sl.date, sl.basename, sl.language, sl.source_ref
            {_ALERT_JOIN} WHERE a.segment_id IN ({ph})""", seg_ids)

    names = {c["slug"]: c["name"] for c in db.query("SELECT slug, name FROM channel_config")}
    by_seg = {}
    for r in rows:
        g = by_seg.setdefault(r["segment_id"], {
            "segment_id": r["segment_id"], "slot_id": r["slot_id"],
            "air_time": r["air_time"], "channel_slug": r["channel_slug"],
            "channel_name": names.get(r["channel_slug"], r["channel_slug"]),
            "language": r["language"], "text": r["text"],
            "corrected_text": r["corrected_text"],
            "offset_sec": r["offset_sec"],
            "duration_sec": (r["end_sec"] or 0) - (r["start_sec"] or 0),
            "source_ref": r["source_ref"],
            "keywords": [], "variants": [], "severity": "low", "status": "viewed",
        })
        # A root's custom chip and one of its related terms can both hit a
        # segment (two alert rows) — the group shows one keyword tag.
        if not any(kw["id"] == r["group_id"] for kw in g["keywords"]):
            g["keywords"].append({"id": r["group_id"], "keyword": r["keyword"],
                                  "severity": r["severity"],
                                  "match_type": r["match_type"],
                                  "match_source": r["match_source"]})
        if r["matched_variant"] not in g["variants"]:
            g["variants"].append(r["matched_variant"])
        if SEV_RANK[r["severity"]] > SEV_RANK[g["severity"]]:
            g["severity"] = r["severity"]
        if r["status"] == "new":
            g["status"] = "new"

    ordered = [by_seg[sid] for sid in seg_ids if sid in by_seg]
    return jsonify({"total": total, "page": page, "page_size": page_size,
                    "rows": ordered})


@bp.route("/api/dash/alerts/unread_count")
def api_alerts_unread():
    row = db.query("SELECT COUNT(DISTINCT segment_id) AS c FROM alerts WHERE status='new'",
                   one=True)
    return jsonify({"count": row["c"] if row else 0})


@bp.route("/api/dash/alerts/segment/<int:segment_id>/viewed", methods=["POST"])
def api_alert_viewed(segment_id):
    db.execute("UPDATE alerts SET status='viewed' WHERE segment_id=?", (segment_id,))
    return jsonify({"ok": True})


@bp.route("/api/dash/alerts/mark_all_read", methods=["POST"])
def api_alerts_mark_all():
    where, params = _alert_filters()
    db.execute(f"""UPDATE alerts SET status='viewed' WHERE id IN (
                     SELECT a.id {_ALERT_JOIN} WHERE {where})""", params)
    return jsonify({"ok": True})


@bp.route("/api/dash/alerts/export.csv")
def api_alerts_csv():
    where, params = _alert_filters()
    status = request.args.get("status", "")
    order = "ASC" if request.args.get("sort") == "oldest" else "DESC"
    seg_ids = [r["segment_id"] for r in
               _grouped_segments(where, params, status, order)]
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["Air Time", "Channel", "Severity", "Keywords", "Matched Variants",
                "Transcript", "Corrected Transcript", "Match Source", "Status",
                "Source"])
    if seg_ids:
        ph = ",".join("?" * len(seg_ids))
        rows = db.query(f"""
            SELECT a.segment_id, a.air_time, a.channel_slug, a.severity,
                   a.status, a.matched_variant, a.match_type, a.match_source,
                   seg.text, seg.corrected_text, sl.source_ref,
                   COALESCE(pk.keyword, k.keyword) AS keyword
            {_ALERT_JOIN} WHERE a.segment_id IN ({ph}) ORDER BY a.air_time {order}""",
            seg_ids)
        by_seg = {}
        for r in rows:
            g = by_seg.setdefault(r["segment_id"], {**r, "keywords": set(),
                                                    "variants": set(), "srcs": set(),
                                                    "sev": "low", "st": "viewed"})
            g["keywords"].add(r["keyword"])
            g["variants"].add(("≈ " if r["match_type"] == "fuzzy" else "")
                              + r["matched_variant"])
            g["srcs"].add(r["match_source"])
            if SEV_RANK[r["severity"]] > SEV_RANK[g["sev"]]:
                g["sev"] = r["severity"]
            if r["status"] == "new":
                g["st"] = "new"
        for g in by_seg.values():
            src = "corrected" if g["srcs"] == {"corrected"} else \
                  "mixed" if "corrected" in g["srcs"] else "original"
            w.writerow([g["air_time"], g["channel_slug"], g["sev"],
                        "; ".join(sorted(g["keywords"])),
                        "; ".join(sorted(g["variants"])),
                        g["text"], g["corrected_text"] or "", src, g["st"],
                        g["source_ref"]])
    return Response(buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition":
                             f"attachment; filename=alerts_{datetime.now():%Y%m%d_%H%M%S}.csv"})


# =============================================================
# Search
# =============================================================

def _fts_query(variants):
    """OR of phrase-prefix terms, e.g. '"मोदी"* OR "modi"*'."""
    terms = []
    for v in variants:
        v = v.replace('"', "").strip()
        if v:
            terms.append(f'"{v}"*')
    return " OR ".join(terms)


def _term_variants(term):
    """Matchable forms for one search term. Roman terms expand through
    transliteration; native-script terms cannot (IndicXlit is en->indic only —
    a Devanagari input would just garble), so they expand through the corpus
    instead: search_resolve adds the spellings the ASR actually produced that
    are phonetically identical to what was typed. Without that, a pasted
    बाज़ार never reaches the corpus's बाजार — the nukta is a token character
    for FTS and a plain byte difference for LIKE."""
    if term.isascii():
        vmap, source = transliterate.variants_for(term)
        return list(dict.fromkeys([term] + [v for vl in vmap.values() for v in vl])), source
    variants = [term] + search_resolve.resolve_native(term, suggest.script_lang(term))
    return list(dict.fromkeys(variants)), "verbatim"


def _fuzzy_anchors(term, variants):
    """[(anchor, language)] to fuzz a term against the corpus vocabulary.

    A native-script term anchors on itself. A roman term has no corpus form of
    its own, so it anchors on its transliterations — the top few per script,
    since the beam is ranked and deep candidates are spelling fuzz."""
    lang = suggest.script_lang(term)
    if lang:
        return [(term, lang)]
    per_lang, out = {}, []
    for v in dict.fromkeys(variants):
        vlang = suggest.script_lang(v)
        if not vlang or per_lang.get(vlang, 0) >= 2:
            continue
        per_lang[vlang] = per_lang.get(vlang, 0) + 1
        out.append((v, vlang))
    return out


def _term_segment_ids(variants):
    """Segment ids matching any variant — FTS first, LIKE fallback PER TERM.
    (A global fallback would starve a term whose matches are only mid-word
    whenever another term has FTS hits.)"""
    fts = _fts_query(variants)
    ids = set()
    if fts:
        ids = {r["id"] for r in db.query(
            """SELECT seg.id AS id FROM segments_fts f
               JOIN segments seg ON seg.id = f.rowid
               WHERE segments_fts MATCH ?""", [fts])}
    if not ids:
        likes = " OR ".join(["text LIKE ?"] * len(variants))
        ids = {r["id"] for r in db.query(
            f"SELECT id FROM segments WHERE {likes}",
            [f"%{v}%" for v in variants])}
    return ids


@bp.route("/api/dash/search")
def api_search():
    args = request.args
    terms = list(dict.fromkeys(t for t in (s.strip() for s in args.getlist("q")) if t))
    if not terms:
        return jsonify({"total": 0, "page": 1, "rows": [], "variants": [], "terms": []})
    page = max(1, args.get("page", 1, type=int))
    page_size = min(100, max(1, args.get("page_size", 10, type=int)))

    # Fuzzy floor, as a percentage. Exposed per-request so an operator can
    # tighten a noisy term (min_score=90) without a restart.
    min_score = args.get("min_score", type=float) or search_resolve.MIN_SCORE

    # OR semantics across terms: each chip resolves to its own segment set.
    term_info, seg_ids = [], set()
    translit_source = "indicxlit"
    for t in terms:
        variants, source = _term_variants(t)
        if source == "rule-based":
            translit_source = source
        # Tiers 1 and 2 are searched TOGETHER, not in sequence: the corpus
        # holds both spellings of many words, so stopping at the first exact
        # hit for बाज़ार would return its 3 segments and miss बाजार's 2159.
        # Tier 3 is different — a genuine fallback, reached only when the two
        # of them found nothing, so a term that matches real text is never
        # diluted by near-misses.
        ids = _term_segment_ids(variants)
        lang = suggest.script_lang(t)
        tier = ("exact" if search_resolve.attested(t, lang) else "phonetic") \
            if ids else "none"
        score, fuzzy = (100.0 if ids else 0.0), []
        if not ids:
            for anchor, alang in _fuzzy_anchors(t, variants):
                cands, cscore = search_resolve.fuzzy_variants(anchor, alang, min_score)
                hits = _term_segment_ids(cands) if cands else set()
                if hits:
                    ids, fuzzy, score, tier = hits, cands, cscore, "fuzzy"
                    variants = list(dict.fromkeys(variants + cands))
                    break
        term_info.append({"term": t, "variants": variants,
                          "translit_source": source, "match_tier": tier,
                          "match_score": round(score, 1),
                          "fuzzy_variants": fuzzy})
        seg_ids |= ids
    variants = list(dict.fromkeys(v for ti in term_info for v in ti["variants"]))

    where, params = [], []

    def _dt(v):
        v = v.replace("T", " ").strip()
        return v if len(v) > 16 else v + ":00"

    if args.get("from"):
        where.append("datetime(sl.air_time, '+' || CAST(seg.start_sec AS INT) || ' seconds') >= ?")
        params.append(_dt(args["from"]))
    if args.get("to"):
        where.append("datetime(sl.air_time, '+' || CAST(seg.start_sec AS INT) || ' seconds') <= ?")
        params.append(_dt(args["to"]))
    chans = [v for v in (args.get("channels") or "").split(",") if v]
    if chans:
        where.append(f"sl.channel_slug IN ({','.join('?' * len(chans))})")
        params.extend(chans)
    sevs = [v for v in (args.get("severities") or "").split(",") if v]
    if sevs:
        where.append(f"""EXISTS (SELECT 1 FROM alerts a WHERE a.segment_id = seg.id
                          AND a.severity IN ({','.join('?' * len(sevs))}))""")
        params.extend(sevs)
    extra = (" AND " + " AND ".join(where)) if where else ""

    total, rows = 0, []
    if seg_ids:
        id_list = list(seg_ids)
        base = f"""FROM segments seg JOIN slots sl ON sl.id = seg.slot_id
                   WHERE seg.id IN ({','.join('?' * len(id_list))})"""
        total = db.query(f"SELECT COUNT(*) AS c {base}{extra}",
                         id_list + params, one=True)["c"]
        rows = db.query(f"""
            SELECT seg.id AS segment_id, seg.slot_id, seg.text, seg.corrected_text,
                   seg.start_sec, seg.end_sec,
                   sl.channel_slug, sl.language, sl.source_ref,
                   datetime(sl.air_time, '+' || CAST(seg.start_sec AS INT) || ' seconds') AS air_time
            {base}{extra} ORDER BY air_time DESC LIMIT ? OFFSET ?""",
            id_list + params + [page_size, (page - 1) * page_size])

    names = {c["slug"]: c["name"] for c in db.query("SELECT slug, name FROM channel_config")}
    out = [{**r, "channel_name": names.get(r["channel_slug"], r["channel_slug"]),
            "duration_sec": (r["end_sec"] or 0) - (r["start_sec"] or 0),
            "offset_sec": r["start_sec"]} for r in rows]
    return jsonify({"total": total, "page": page, "page_size": page_size,
                    "rows": out, "variants": variants, "terms": term_info,
                    "translit_source": translit_source})


@bp.route("/api/dash/search/suggest")
def api_search_suggest():
    """Corpus words fuzzy-close to the current search terms but not already
    matched by them — candidates for extra chips ("hakumat" while searching
    hukumat). The variant sets double as the exclusion set, so covered words
    and already-added chips never resurface."""
    terms = list(dict.fromkeys(
        t for t in (s.strip() for s in request.args.getlist("q")) if t))
    if not terms:
        return jsonify({"suggestions": []})
    anchors = {}
    for t in terms:
        if t.isascii():
            vmap, _ = transliterate.variants_for(t)  # cache warm from search
            for lang, vlist in vmap.items():
                anchors.setdefault(lang, []).extend(vlist)
        else:
            lang = suggest.script_lang(t)
            if lang:
                # Same expansion search uses, so the exclusion set reflects
                # what the results already cover — otherwise every phon-equal
                # corpus spelling would resurface as a "new" suggestion.
                anchors.setdefault(lang, []).extend(
                    [t] + search_resolve.resolve_native(t, lang))
    out = []
    for lang, vlist in anchors.items():
        for s in suggest.suggest(list(dict.fromkeys(vlist)), lang, limit=10,
                                 coverage="literal"):
            out.append({**s, "language": lang})
    # Merging per-language lists must preserve suggest()'s closeness-first
    # order — re-sorting on count alone here would re-bury the near-misses it
    # just lifted (see the GDA -> सीडीए case in suggest.suggest).
    out.sort(key=lambda s: (s["distance"], -s["count"], s["word"]))
    return jsonify({"suggestions": out[:12]})


# =============================================================
# Transcripts
# =============================================================

@bp.route("/api/dash/transcripts")
def api_transcripts():
    args = request.args
    page = max(1, args.get("page", 1, type=int))
    page_size = min(100, max(1, args.get("page_size", 25, type=int)))

    where, params = ["1=1"], []

    def _dt(v):
        v = v.replace("T", " ").strip()
        return v if len(v) > 16 else v + ":00"

    if args.get("from"):
        where.append("air_time >= ?"); params.append(_dt(args["from"]))
    if args.get("to"):
        where.append("air_time <= ?"); params.append(_dt(args["to"]))
    chans = [v for v in (args.get("channels") or "").split(",") if v]
    if chans:
        # filters run on the wrapped subquery, where the column has no alias
        where.append(f"channel_slug IN ({','.join('?' * len(chans))})")
        params.extend(chans)
    w = " AND ".join(where)

    # Real severity/keyword data only — surfaced when the segment actually
    # matched a keyword (no fabricated confidence score; NeMo hypothesis
    # confidence isn't computed or stored anywhere in this pipeline).
    sel = """SELECT seg.id AS segment_id, seg.slot_id, seg.text, seg.corrected_text,
                    seg.start_sec, seg.end_sec,
                    sl.channel_slug, sl.language, sl.source_ref, sl.status AS slot_status,
                    datetime(sl.air_time, '+' || CAST(seg.start_sec AS INT) || ' seconds') AS air_time,
                    al.severity AS severity, al.keywords AS matched_keywords,
                    al.variants AS matched_variants
             FROM segments seg
             JOIN slots sl ON sl.id = seg.slot_id
             LEFT JOIN (
                 SELECT a.segment_id,
                        CASE MAX(CASE a.severity WHEN 'high' THEN 3 WHEN 'medium' THEN 2 ELSE 1 END)
                             WHEN 3 THEN 'high' WHEN 2 THEN 'medium' ELSE 'low' END AS severity,
                        GROUP_CONCAT(DISTINCT COALESCE(pk.keyword, k.keyword)) AS keywords,
                        GROUP_CONCAT(DISTINCT a.matched_variant) AS variants
                 FROM alerts a JOIN keywords k ON k.id = a.keyword_id
                 LEFT JOIN keywords pk ON pk.id = k.parent_id
                 GROUP BY a.segment_id
             ) al ON al.segment_id = seg.id"""
    total = db.query(f"""SELECT COUNT(*) AS c FROM (
                           {sel}) t WHERE {w}""", params, one=True)["c"]
    rows = db.query(f"""SELECT * FROM ({sel}) t WHERE {w}
                        ORDER BY air_time DESC LIMIT ? OFFSET ?""",
                    params + [page_size, (page - 1) * page_size])

    names = {c["slug"]: c["name"] for c in db.query("SELECT slug, name FROM channel_config")}
    out = [{**r, "channel_name": names.get(r["channel_slug"], r["channel_slug"]),
            "duration_sec": (r["end_sec"] or 0) - (r["start_sec"] or 0),
            "offset_sec": r["start_sec"],
            "matched_keywords": r["matched_keywords"].split(",") if r["matched_keywords"] else [],
            "matched_variants": r["matched_variants"].split(",") if r["matched_variants"] else []}
           for r in rows]
    return jsonify({"total": total, "page": page, "page_size": page_size, "rows": out})


# =============================================================
# Playback resolution
# =============================================================

def _slot_seconds_of_day(basename: str):
    """'1800' (HHMM) or '180330' (HHMMSS) -> seconds of day."""
    if len(basename) == 4:
        return int(basename[:2]) * 3600 + int(basename[2:]) * 60
    if len(basename) == 6:
        return int(basename[:2]) * 3600 + int(basename[2:4]) * 60 + int(basename[4:])
    if len(basename) == 2:  # legacy HH
        return int(basename) * 3600
    raise ValueError(f"bad slot basename {basename!r}")


@bp.route("/api/dash/play/<int:segment_id>")
def api_play(segment_id):
    seg = db.query("""SELECT seg.*, sl.channel_slug, sl.date, sl.basename,
                             sl.language, sl.source_ref, sl.air_time AS slot_air
                      FROM segments seg JOIN slots sl ON sl.id = seg.slot_id
                      WHERE seg.id=?""", (segment_id,), one=True)
    if not seg:
        return jsonify({"error": "unknown segment"}), 404

    date_dash = f"{seg['date'][:4]}-{seg['date'][4:6]}-{seg['date'][6:]}"
    try:
        secs = _slot_seconds_of_day(seg["basename"])
        slots = rec.recording_slots(seg["channel_slug"], date_dash)
        slot_idx = next((s["slot_idx"] for s in slots if s["slot_start_sec"] == secs), None)
        if slot_idx is None:
            return jsonify({"error": "slot no longer exists on the recorder"}), 404
        play = rec.recording_playback(seg["channel_slug"], date_dash, slot_idx)
    except RecorderUnavailable as e:
        return jsonify({"error": f"recorder unreachable: {e}"}), 502
    except ValueError as e:
        return jsonify({"error": str(e)}), 500

    url = play.get("url")
    if url and url.startswith("/"):
        url = RECORDER_PUBLIC_URL + url

    names = {c["slug"]: c["name"] for c in db.query("SELECT slug, name FROM channel_config")}
    kws = db.query("""SELECT COALESCE(pk.keyword, k.keyword) AS keyword,
                             a.severity, a.matched_variant, a.match_type
                      FROM alerts a JOIN keywords k ON k.id = a.keyword_id
                      LEFT JOIN keywords pk ON pk.id = k.parent_id
                      WHERE a.segment_id=?""", (segment_id,))
    seg_air = db.query(
        "SELECT datetime(?, '+' || CAST(? AS INT) || ' seconds') AS t",
        (seg["slot_air"], seg["start_sec"]), one=True)["t"]

    return jsonify({
        "video_url": url,
        "video_type": play.get("type"),
        "reason": play.get("reason"),
        "snapshot_key": play.get("snapshot_key"),
        "preview_token": play.get("preview_token"),
        "is_live": play.get("is_live", False),
        "seek_sec": seg["start_sec"],
        "seg_start": seg["start_sec"], "seg_end": seg["end_sec"],
        "slot_seconds_of_day": secs,
        "recorder_base": RECORDER_PUBLIC_URL,
        "metadata": {
            "channel": names.get(seg["channel_slug"], seg["channel_slug"]),
            "channel_slug": seg["channel_slug"],
            "language": seg["language"],
            "air_time": seg_air,
            "duration_sec": (seg["end_sec"] or 0) - (seg["start_sec"] or 0),
            "keywords": kws,
            "source_ref": seg["source_ref"],
            "source_url": f"{RECORDER_PUBLIC_URL}/rec/{seg['source_ref']}" if seg["source_ref"] else None,
            "text": seg["text"],
        },
    })


@bp.route("/api/dash/snapshot_status")
def api_snapshot_status():
    key = request.args.get("key", "")
    try:
        st = rec.snapshot_status(key)
    except RecorderUnavailable:
        return jsonify({"state": "error"})
    if st.get("url", "").startswith("/"):
        st["url"] = RECORDER_PUBLIC_URL + st["url"]
    return jsonify(st)


@bp.route("/api/dash/preview_status")
def api_preview_status():
    token = request.args.get("token", "")
    try:
        st = rec.preview_status(token)
    except RecorderUnavailable:
        return jsonify({"state": "error"})
    if st.get("url", "").startswith("/"):
        st["url"] = RECORDER_PUBLIC_URL + st["url"]
    return jsonify(st)


@bp.route("/api/dash/export_clip", methods=["POST"])
def api_export_clip():
    data = request.get_json() or {}
    seg = db.query("""SELECT seg.*, sl.channel_slug, sl.date, sl.basename
                      FROM segments seg JOIN slots sl ON sl.id = seg.slot_id
                      WHERE seg.id=?""", (data.get("segment_id"),), one=True)
    if not seg:
        return jsonify({"error": "unknown segment"}), 404
    secs = _slot_seconds_of_day(seg["basename"])

    def hms(x):
        x = int(x)
        return f"{x // 3600:02d}:{(x % 3600) // 60:02d}:{x % 60:02d}"

    date_dash = f"{seg['date'][:4]}-{seg['date'][4:6]}-{seg['date'][6:]}"
    try:
        job = rec.range_build(seg["channel_slug"], date_dash,
                              hms(secs + seg["start_sec"]),
                              hms(secs + seg["end_sec"]))
    except RecorderUnavailable as e:
        return jsonify({"error": f"recorder unreachable: {e}"}), 502
    return jsonify(job)


@bp.route("/api/dash/export_status")
def api_export_status():
    jid = request.args.get("job_id", "")
    try:
        st = rec.range_status(jid)
    except RecorderUnavailable:
        return jsonify({"state": "error", "error": "recorder unreachable"})
    for f in ("url", "download_url"):
        if (st.get(f) or "").startswith("/"):
            st[f] = RECORDER_PUBLIC_URL + st[f]
    return jsonify(st)


# =============================================================
# Queue jobs
# =============================================================

@bp.route("/api/dash/jobs/dates")
def api_job_dates():
    """Dates the recorder actually has recordings for, for one channel."""
    slug = request.args.get("slug", "")
    if not slug:
        return jsonify({"error": "slug is required"}), 400
    try:
        return jsonify({"dates": rec.recording_dates(slug)})
    except RecorderUnavailable as e:
        return jsonify({"error": f"recorder unreachable: {e}"}), 502


@bp.route("/api/dash/jobs/slots")
def api_job_slots_available():
    """The hour slots for one channel-day, flagged with whether they can be
    queued. Finished recordings only — anything still recording or live is
    offered as unavailable so it can't be picked."""
    slug = request.args.get("slug", "")
    date = request.args.get("date", "")
    if not slug or not date:
        return jsonify({"error": "slug and date are required"}), 400
    try:
        raw = rec.recording_slots(slug, qj._dash(date))
    except RecorderUnavailable as e:
        return jsonify({"error": f"recorder unreachable: {e}"}), 502

    ymd = qj._ymd(date)
    known = {r["basename"]: r for r in db.query(
        "SELECT basename, status FROM slots WHERE channel_slug=? AND date=?",
        (slug, ymd))}
    out = []
    for s in raw:
        basename = ingest._basename_for(s["slot_start_sec"])
        available = bool(s.get("has_file")) and not s.get("in_progress") \
            and not s.get("is_live")
        out.append({
            "basename":     basename,
            "hms":          s.get("slot_start_hms"),
            "duration_sec": s.get("duration_sec"),
            "available":    available,
            "reason":       None if available else (
                "live" if s.get("is_live") else
                "still recording" if s.get("in_progress") else "no file"),
            "status":       (known.get(basename) or {}).get("status"),
        })
    return jsonify({"slug": slug, "date": ymd, "slots": out})


@bp.route("/api/dash/jobs", methods=["GET"])
def api_jobs_list():
    limit = min(request.args.get("limit", 50, type=int), 200)
    return jsonify({"jobs": qj.list_jobs(limit)})


@bp.route("/api/dash/jobs", methods=["POST"])
def api_jobs_create():
    """Queue a transcription job.

    Body: {channels: [...], dates: [...], hours: ["09","10"]?,
           language: "hindi", mode: "skip_done"|"redo", label: "..."?}
    """
    d = request.get_json(silent=True) or {}
    channels = d.get("channels") or ([d["channel"]] if d.get("channel") else [])
    if isinstance(channels, str):
        channels = [channels]
    dates = d.get("dates") or ([d["date"]] if d.get("date") else [])
    if isinstance(dates, str):
        dates = [dates]
    hours = d.get("hours") or d.get("times")
    if isinstance(hours, str):
        hours = [hours]
    language = (d.get("language") or "hindi").lower()

    if not channels or not dates:
        return jsonify({"error": "channels and dates are required"}), 400
    if language not in LANGUAGES:
        return jsonify({"error": f"language must be one of {list(LANGUAGES)}"}), 400

    try:
        job_id, problems = qj.create_job(
            channels, dates, hours, language,
            mode=(d.get("mode") or "skip_done"), label=d.get("label"))
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    if job_id is None:
        return jsonify({"error": "no finished recordings matched",
                        "problems": problems}), 404
    return jsonify({**qj.job_progress(job_id), "problems": problems}), 202


@bp.route("/api/dash/jobs/<job_id>")
def api_job_detail(job_id):
    job = qj.job_progress(job_id)
    if not job:
        return jsonify({"error": "job not found"}), 404
    return jsonify({**job, "slots": qj.job_slots(job_id)})


@bp.route("/api/dash/jobs/<job_id>/cancel", methods=["POST"])
def api_job_cancel(job_id):
    res = qj.cancel_job(job_id)
    if res is None:
        return jsonify({"error": "job not found"}), 404
    return jsonify(res)


# =============================================================
# Queue health
# =============================================================

@bp.route("/api/dash/queue/stats")
def api_queue_stats():
    """Live picture of the transcription queue: how much is in flight vs how
    much we're willing to run, what the backlog looks like, recent throughput,
    and the machine headroom the governor watches."""
    counts = {r["status"]: r["c"] for r in db.query(
        "SELECT status, COUNT(*) c FROM slots GROUP BY status")}

    recent = db.query(
        """SELECT id, channel_slug, date, basename, proc_sec, duration_sec,
                  n_chunks, worker_pid, finished_at
           FROM slots
           WHERE status='done' AND proc_sec IS NOT NULL
           ORDER BY finished_at DESC LIMIT 20""")
    for r in recent:
        r["rtf"] = (round(r["duration_sec"] / r["proc_sec"], 1)
                    if r["duration_sec"] and r["proc_sec"] else None)

    rtfs = [r["rtf"] for r in recent if r["rtf"]]
    procs = [r["proc_sec"] for r in recent if r["proc_sec"]]

    return jsonify({
        "inflight":     ingest.inflight(),
        "target":       ingest.target_inflight(),
        "slots":        counts,
        "backlog":      counts.get("pending", 0),
        "post_backlog": ingest.post_backlog(),
        "recorder":     ingest.recorder_fetch_status(),
        "recent":       recent,
        "mean_rtf":     round(sum(rtfs) / len(rtfs), 1) if rtfs else None,
        "mean_proc_sec": round(sum(procs) / len(procs), 1) if procs else None,
        "governor":     governor.status(),
        "resources":    sysinfo.snapshot(ingest.SPOOL_DIR),
    })
