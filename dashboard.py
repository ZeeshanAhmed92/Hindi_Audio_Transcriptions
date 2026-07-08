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
import matcher
import recorder_client as rec
import transliterate
from recorder_client import RecorderUnavailable

bp = Blueprint("dashboard", __name__)

# Browser-reachable recorder base for media URLs (may differ from the
# server-to-server RECORDER_BASE_URL when users browse from another machine).
RECORDER_PUBLIC_URL = os.environ.get(
    "RECORDER_PUBLIC_URL", rec.BASE_URL).rstrip("/")

SEVERITIES = ("low", "medium", "high")
LANGUAGES = ("hindi", "kannada", "tamil", "telugu")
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
        for v in db.query(f"SELECT keyword_id, language, variant FROM keyword_variants "
                          f"WHERE keyword_id IN ({ph}) ORDER BY language, id", ids):
            variants.setdefault(v["keyword_id"], {}).setdefault(v["language"], []).append(v["variant"])
    out = []
    for r in rows:
        vmap = variants.get(r["id"], {})
        out.append({**r, "enabled": bool(r["enabled"]), "variants": vmap,
                    "variant_count": sum(len(v) for v in vmap.values())})
    return out


@bp.route("/api/dash/keywords")
def api_keywords():
    rows = db.query("SELECT * FROM keywords ORDER BY created_at DESC, id DESC")
    return jsonify(_keyword_payload(rows))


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
        return jsonify({"error": "keyword already exists"}), 409

    variants, translit_source = transliterate.variants_for(keyword)

    kid, _ = db.execute(
        "INSERT INTO keywords (keyword, severity, created_at) VALUES (?,?,?)",
        (keyword, severity, db.now_iso()))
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
    threading.Thread(target=matcher.retro_match, args=(kid,), daemon=True).start()

    row = db.query("SELECT * FROM keywords WHERE id=?", (kid,), one=True)
    return jsonify({**_keyword_payload([row])[0], "translit_source": translit_source}), 201


@bp.route("/api/dash/keywords/<int:kid>", methods=["PATCH"])
def api_keyword_update(kid):
    data = request.get_json() or {}
    row = db.query("SELECT * FROM keywords WHERE id=?", (kid,), one=True)
    if not row:
        return jsonify({"error": "not found"}), 404
    severity = (data.get("severity") or row["severity"]).lower()
    if severity not in SEVERITIES:
        return jsonify({"error": f"severity must be one of {SEVERITIES}"}), 400
    enabled = 1 if data.get("enabled", row["enabled"]) else 0
    db.execute("UPDATE keywords SET severity=?, enabled=? WHERE id=?",
               (severity, enabled, kid))
    matcher.invalidate_cache()
    return jsonify({"ok": True})


@bp.route("/api/dash/keywords/<int:kid>", methods=["DELETE"])
def api_keyword_delete(kid):
    db.execute("DELETE FROM keywords WHERE id=?", (kid,))
    matcher.invalidate_cache()
    return jsonify({"ok": True})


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
                     ("keywords", "a.keyword_id"),
                     ("severities", "a.severity")):
        vals = [v for v in (args.get(key) or "").split(",") if v]
        if vals:
            where.append(f"{col} IN ({','.join('?' * len(vals))})")
            params.extend(vals)
    if args.get("q"):
        where.append("(seg.text LIKE ? OR k.keyword LIKE ?)")
        params.extend([f"%{args['q']}%"] * 2)
    return " AND ".join(where) or "1=1", params


_ALERT_JOIN = """
    FROM alerts a
    JOIN keywords k  ON k.id = a.keyword_id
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
                   a.severity, a.status, k.keyword,
                   seg.text, seg.start_sec, seg.end_sec,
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
            "offset_sec": r["offset_sec"],
            "duration_sec": (r["end_sec"] or 0) - (r["start_sec"] or 0),
            "source_ref": r["source_ref"],
            "keywords": [], "variants": [], "severity": "low", "status": "viewed",
        })
        g["keywords"].append({"id": r["keyword_id"], "keyword": r["keyword"],
                              "severity": r["severity"]})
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
                "Transcript", "Status", "Source"])
    if seg_ids:
        ph = ",".join("?" * len(seg_ids))
        rows = db.query(f"""
            SELECT a.segment_id, a.air_time, a.channel_slug, a.severity,
                   a.status, a.matched_variant, k.keyword, seg.text, sl.source_ref
            {_ALERT_JOIN} WHERE a.segment_id IN ({ph}) ORDER BY a.air_time {order}""",
            seg_ids)
        by_seg = {}
        for r in rows:
            g = by_seg.setdefault(r["segment_id"], {**r, "keywords": set(),
                                                    "variants": set(),
                                                    "sev": "low", "st": "viewed"})
            g["keywords"].add(r["keyword"])
            g["variants"].add(r["matched_variant"])
            if SEV_RANK[r["severity"]] > SEV_RANK[g["sev"]]:
                g["sev"] = r["severity"]
            if r["status"] == "new":
                g["st"] = "new"
        for g in by_seg.values():
            w.writerow([g["air_time"], g["channel_slug"], g["sev"],
                        "; ".join(sorted(g["keywords"])),
                        "; ".join(sorted(g["variants"])),
                        g["text"], g["st"], g["source_ref"]])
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


@bp.route("/api/dash/search")
def api_search():
    args = request.args
    q = (args.get("q") or "").strip()
    if not q:
        return jsonify({"total": 0, "page": 1, "rows": [], "variants": []})
    page = max(1, args.get("page", 1, type=int))
    page_size = min(100, max(1, args.get("page_size", 10, type=int)))

    vmap, translit_source = transliterate.variants_for(q)
    variants = [q] + [v for vl in vmap.values() for v in vl]
    # dedupe, preserve order
    variants = list(dict.fromkeys(variants))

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

    base = """FROM segments_fts f
              JOIN segments seg ON seg.id = f.rowid
              JOIN slots sl ON sl.id = seg.slot_id
              WHERE segments_fts MATCH ?"""
    fts = _fts_query(variants)
    total = db.query(f"SELECT COUNT(*) AS c {base}{extra}", [fts] + params, one=True)["c"]

    rows = []
    if total == 0:
        # LIKE fallback: catches matches inside words that FTS tokens miss.
        likes = " OR ".join(["seg.text LIKE ?"] * len(variants))
        lparams = [f"%{v}%" for v in variants]
        base = f"""FROM segments seg JOIN slots sl ON sl.id = seg.slot_id
                   WHERE ({likes})"""
        total = db.query(f"SELECT COUNT(*) AS c {base}{extra}", lparams + params,
                         one=True)["c"]
        rows = db.query(f"""
            SELECT seg.id AS segment_id, seg.slot_id, seg.text, seg.start_sec, seg.end_sec,
                   sl.channel_slug, sl.language, sl.source_ref,
                   datetime(sl.air_time, '+' || CAST(seg.start_sec AS INT) || ' seconds') AS air_time
            {base}{extra} ORDER BY air_time DESC LIMIT ? OFFSET ?""",
            lparams + params + [page_size, (page - 1) * page_size])
    else:
        rows = db.query(f"""
            SELECT seg.id AS segment_id, seg.slot_id, seg.text, seg.start_sec, seg.end_sec,
                   sl.channel_slug, sl.language, sl.source_ref,
                   datetime(sl.air_time, '+' || CAST(seg.start_sec AS INT) || ' seconds') AS air_time
            {base}{extra} ORDER BY air_time DESC LIMIT ? OFFSET ?""",
            [fts] + params + [page_size, (page - 1) * page_size])

    names = {c["slug"]: c["name"] for c in db.query("SELECT slug, name FROM channel_config")}
    out = [{**r, "channel_name": names.get(r["channel_slug"], r["channel_slug"]),
            "duration_sec": (r["end_sec"] or 0) - (r["start_sec"] or 0),
            "offset_sec": r["start_sec"]} for r in rows]
    return jsonify({"total": total, "page": page, "page_size": page_size,
                    "rows": out, "variants": variants,
                    "translit_source": translit_source})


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
    sel = """SELECT seg.id AS segment_id, seg.slot_id, seg.text, seg.start_sec, seg.end_sec,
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
                        GROUP_CONCAT(DISTINCT k.keyword) AS keywords,
                        GROUP_CONCAT(DISTINCT a.matched_variant) AS variants
                 FROM alerts a JOIN keywords k ON k.id = a.keyword_id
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
    kws = db.query("""SELECT k.keyword, a.severity, a.matched_variant
                      FROM alerts a JOIN keywords k ON k.id = a.keyword_id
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
