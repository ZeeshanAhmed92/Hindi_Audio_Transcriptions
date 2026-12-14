"""Dashboard blueprint: UI pages + /api/dash/* JSON APIs.

Pages:   /  /alerts  /search  /transcripts  /queue  /wordbank  /settings
APIs:    channels, keywords, alerts, search, transcripts, playback resolution,
         queue jobs, name-correction findings, the word bank and roman
         readings.

Every endpoint that returns a transcript runs it through corrections.py first,
which adds a `display_*` copy carrying each corrected word next to the
spelling it replaced — जीशान (जिशान). The stored text is never touched.
"""
import contextlib
import contextvars
import csv
import io
import json
import os
import re
import tempfile
import threading
import time
from array import array
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, time as dtime

import requests
from flask import (Blueprint, Response, abort, current_app, jsonify,
                   render_template, request, send_file, stream_with_context,
                   url_for)
from rapidfuzz import fuzz

import acronym_index
import corrections
import db
import governor
import ingest
import languages
import matcher
import query_parse
import tsquery
import queue_jobs as qj
import recorder_client as rec
import romanize
import search_resolve
import spelling_check
import suggest
import sysinfo
import translit_letters
import translate
import transliterate
import utils
import wordbank
from recorder_client import RecorderUnavailable

bp = Blueprint("dashboard", __name__)

# Browser-reachable recorder base for media URLs (may differ from the
# server-to-server RECORDER_BASE_URL when users browse from another machine).
RECORDER_PUBLIC_URL = os.environ.get(
    "RECORDER_PUBLIC_URL", rec.BASE_URL).rstrip("/")

SEVERITIES = ("low", "medium", "high")
# english is transcribed by the Parakeet microservice (english_asr_service/),
# not a local .nemo model — see utils.transcribe_english_remote.
LANGUAGES = languages.ALL
SEV_RANK = {"low": 1, "medium": 2, "high": 3}

XLSX_MIME = ("application/vnd.openxmlformats-officedocument."
             "spreadsheetml.sheet")


# =============================================================
# Static assets
# =============================================================
#
# Flask serves static files with `Cache-Control: no-cache` by default, so a
# browser revalidates every one of them on every navigation: nine conditional
# round trips before a page can paint, which is most of what "the pages take
# too long to load" was. They are told to cache for a year instead, and the
# URL carries the file's mtime so an edited stylesheet is a DIFFERENT url and
# lands immediately — no restart, no hard refresh, no stale asset.

STATIC_MAX_AGE = int(os.environ.get("STATIC_MAX_AGE", str(365 * 24 * 3600)))


def _static_mtime(filename):
    """Cache-busting token for a static file: its mtime, or '' if unknown."""
    try:
        return str(int(os.stat(os.path.join(
            current_app.static_folder, filename)).st_mtime))
    except OSError:
        return ""


@bp.app_context_processor
def _versioned_static():
    """Shadow url_for in templates so static URLs carry ?v=<mtime>."""
    def _url_for(endpoint, **values):
        if endpoint == "static" and "filename" in values and "v" not in values:
            v = _static_mtime(values["filename"])
            if v:
                values["v"] = v
        return url_for(endpoint, **values)
    return {"url_for": _url_for}


def init_app(app):
    """Wire the app-level settings this blueprint depends on."""
    app.config["SEND_FILE_MAX_AGE_DEFAULT"] = STATIC_MAX_AGE


# =============================================================
# Pages
# =============================================================

@bp.route("/")
def index():
    """The overview: one screen answering what is being monitored, how much
    has been transcribed, and what is waiting on a human."""
    return render_template("home.html", active_page="home")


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


@bp.route("/wordbank")
def wordbank_page():
    """Its own page, not a panel under the review that filled it: a review job
    is a batch you work through once, the bank is standing configuration that
    outlives it. It rewrites nothing on its own — see wordbank.auto_flags —
    so the page is also where the sweeps are started."""
    return render_template("wordbank.html", active_page="wordbank",
                           auto=wordbank.auto_flags())


@bp.route("/keywords")
def keywords_page():
    """The watch list, on its own page rather than a tab under Settings.

    A keyword is not configuration you set once — it is edited all day, and
    one row of it expands into nineteen languages of spellings, its
    sub-keywords and a corpus scan. That never fitted beside the channel
    table."""
    return render_template("keywords.html", active_page="keywords")


# The page is called Channels — it configures channels and nothing else, and
# has since keywords moved out. /settings stays a live URL because it is what
# every bookmark and every in-app link has always pointed at.
@bp.route("/channels")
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
                   VALUES (%s,%s,%s,%s)
                   ON CONFLICT(slug) DO UPDATE SET
                     name = excluded.name, recorder_id = excluded.recorder_id""",
                (s["record_folder_name"], s["name"], s["id"], db.now_iso()))
        con.commit()
    finally:
        con.close()


# The recorder's source list, and how long it may be reused.
#
# Every page in the dashboard builds a channel filter, so every navigation
# used to cost a round trip to the recorder plus an upsert of all ~165 rows
# and a commit against the file ingest is writing to — for a list that changes
# when somebody adds a channel, which is not often. A few seconds of staleness
# here is invisible; the round trip was not.
CHANNELS_TTL_SEC = float(os.environ.get("CHANNELS_TTL_SEC", "20"))
_sources_cache = {"at": 0.0, "sources": None}
_sources_lock = threading.Lock()


def _recorder_sources():
    """(sources, recorder_ok), cached briefly.

    An ANSWER is cached, including an empty one — a recorder with no sources
    configured is up, and reporting it as down would put a false warning on
    every page. A FAILURE is not cached: a recorder that just came back
    should be noticed on the next page rather than after the TTL.
    """
    with _sources_lock:
        hit = _sources_cache["sources"]
        if hit is not None and time.time() - _sources_cache["at"] < CHANNELS_TTL_SEC:
            return hit, True
    try:
        sources = rec.list_sources()
    except RecorderUnavailable:
        return [], False
    _sync_channel_cache(sources)
    with _sources_lock:
        _sources_cache.update(at=time.time(), sources=sources)
    return sources, True


@bp.route("/api/dash/channels")
def api_channels():
    cfg = {c["slug"]: c for c in db.query("SELECT * FROM channel_config")}
    sources, recorder_ok = _recorder_sources()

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
    cur = db.query("SELECT * FROM channel_config WHERE slug=%s", (slug,), one=True)
    if not cur:
        return jsonify({"error": "unknown channel"}), 404

    language = data.get("language", cur["language"])
    if language not in LANGUAGES:
        return jsonify({"error": f"language must be one of {LANGUAGES}"}), 400
    enabled = 1 if data.get("enabled", cur["enabled"]) else 0

    db.execute("UPDATE channel_config SET language=%s, enabled=%s, updated_at=%s WHERE slug=%s",
               (language, enabled, db.now_iso(), slug))

    wav_ok = None
    if enabled and cur["recorder_id"] is not None:
        try:
            rec.set_wav_export(cur["recorder_id"], True)
            wav_ok = True
        except RecorderUnavailable:
            wav_ok = False  # best-effort; .ts fallback still works
    # This just changed what the recorder would report, so the cached copy is
    # known-stale: the Settings page reloads immediately after saving and must
    # not be shown the value it just replaced.
    with _sources_lock:
        _sources_cache["sources"] = None
    return jsonify({"ok": True, "wav_export_set": wav_ok})


_logo_cache = {}  # slug -> (expires, bytes, ctype)


@bp.route("/api/dash/channels/<slug>/logo")
def api_channel_logo(slug):
    hit = _logo_cache.get(slug)
    if hit and hit[0] > time.time():
        if hit[1] is None:
            abort(404)
        return Response(hit[1], mimetype=hit[2])
    c = db.query("SELECT recorder_id FROM channel_config WHERE slug=%s", (slug,), one=True)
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
        ph = ",".join(["%s"] * len(ids))
        for v in db.query(f"SELECT keyword_id, language, variant, custom FROM keyword_variants "
                          f"WHERE keyword_id IN ({ph}) ORDER BY language, id", ids):
            variants.setdefault(v["keyword_id"], {}).setdefault(v["language"], []).append(
                {"variant": v["variant"], "custom": bool(v["custom"])})
    plans, removed = {}, {}
    if ids:
        for p in db.query(f"SELECT * FROM keyword_plans WHERE keyword_id IN ({ph})", ids):
            plans[p["keyword_id"]] = p
        for r in db.query(f"SELECT keyword_id, spelling FROM keyword_removed_spellings "
                          f"WHERE keyword_id IN ({ph}) ORDER BY spelling", ids):
            removed.setdefault(r["keyword_id"], []).append(r["spelling"])
    busy = matcher.pending_ids()
    out = []
    for r in rows:
        vmap = variants.get(r["id"], {})
        p = plans.get(r["id"])
        # What the keyword ALERTS on: its search's spellings by tab, tightest
        # first, and the ones taken out. Distant is capped for the page — it
        # can run to hundreds for a short name.
        tabs = {"exact": [], "close": [], "distant": []}
        if p:
            for v, info in json.loads(p["spellings"] or "{}").items():
                tabs[matcher.BAND_NAMES[min(2, int(info.get("band", 2)))]].append(
                    {"spelling": v, "why": info.get("why") or "", "score": info.get("score")})
        out.append({**r, "enabled": bool(r["enabled"]),
                    "whole_word": bool(r["whole_word"]), "variants": vmap,
                    "variant_count": sum(len(v) for v in vmap.values()),
                    "plan": {"tabs": tabs, "removed": removed.get(r["id"], []),
                             "swept_at": p["swept_at"] if p else None,
                             "counts": json.loads(p["sweep_counts"]) if p and p["sweep_counts"] else {},
                             "working": r["id"] in busy}})
    return out


@bp.route("/api/dash/keywords")
def api_keywords():
    rows = db.query("SELECT * FROM keywords ORDER BY created_at DESC, id DESC")
    payload = _keyword_payload(rows)
    # Roots only at the top level; children ("sub-keywords") nest under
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
    if db.query("SELECT id FROM keywords WHERE keyword=%s", (keyword,), one=True):
        return jsonify({"error": "already exists as a keyword or sub-keyword"}), 409

    # A sub-keyword (rupaye under rupai) is a full keyword with its own
    # transliterations, but severity/enabled/whole_word come from the parent.
    parent_id = data.get("parent_id")
    parent = None
    if parent_id:
        parent = db.query("SELECT * FROM keywords WHERE id=%s", (parent_id,), one=True)
        if not parent:
            return jsonify({"error": "parent keyword not found"}), 404
        if parent["parent_id"]:
            return jsonify({"error": "variants cannot be nested"}), 400

    variants, translit_source = transliterate.variants_for(keyword)

    # Whole-word matching is the DEFAULT, not an opt-in: a keyword is meant to
    # be found as itself and not as half of a longer word, so an omitted flag
    # means on. A sub-keyword takes its parent's setting either way. Sending
    # whole_word=false explicitly still turns it off for that one keyword.
    whole_word = parent["whole_word"] if parent else (1 if data.get("whole_word", True) else 0)
    if parent:
        severity = parent["severity"]
    enabled = parent["enabled"] if parent else 1
    kid, _ = db.execute(
        "INSERT INTO keywords (keyword, severity, whole_word, enabled, parent_id, created_at) "
        "VALUES (%s,%s,%s,%s,%s,%s)",
        (keyword, severity, whole_word, enabled, parent_id or None, db.now_iso()))
    con = db.get_con()
    try:
        for lang, vlist in variants.items():
            for v in vlist:
                con.execute("INSERT INTO keyword_variants (keyword_id, language, variant) "
                            "VALUES (%s,%s,%s) ON CONFLICT DO NOTHING",
                            (kid, lang, v))
        con.commit()
    finally:
        con.close()

    matcher.invalidate_cache()
    if enabled:
        # Resolved by the keyword's search and swept across the archive in the
        # background (matcher.request_sweep) — seconds through the FTS index.
        matcher.request_sweep(kid)

    row = db.query("SELECT * FROM keywords WHERE id=%s", (kid,), one=True)
    return jsonify({**_keyword_payload([row])[0], "translit_source": translit_source}), 201


@bp.route("/api/dash/keywords/<int:kid>", methods=["PATCH"])
def api_keyword_update(kid):
    data = request.get_json() or {}
    row = db.query("SELECT * FROM keywords WHERE id=%s", (kid,), one=True)
    if not row:
        return jsonify({"error": "not found"}), 404
    if row["parent_id"]:
        return jsonify({"error": "variants inherit settings from their parent"}), 400
    severity = (data.get("severity") or row["severity"]).lower()
    if severity not in SEVERITIES:
        return jsonify({"error": f"severity must be one of {SEVERITIES}"}), 400
    enabled = 1 if data.get("enabled", row["enabled"]) else 0
    whole_word = 1 if data.get("whole_word", row["whole_word"]) else 0
    db.execute("UPDATE keywords SET severity=%s, enabled=%s, whole_word=%s WHERE id=%s OR parent_id=%s",
               (severity, enabled, whole_word, kid, kid))
    if enabled and not row["enabled"]:
        for r in db.query("SELECT id FROM keywords WHERE id=%s OR parent_id=%s", (kid, kid)):
            matcher.request_sweep(r["id"])
    # alerts.severity is a COPY, taken from the keyword when the alert was
    # raised, so that a deleted keyword does not take the severity of its
    # history with it. Nothing used to update those copies: promoting HFCL to
    # high left all 34 alerts it had already raised reading low, and the
    # Alerts page's severity filter went on filing them under low — the
    # setting looked like it had not saved.
    #
    # Severity answers "how much do I care about this word", which is a
    # property of the keyword and not of the minute an alert happened, so the
    # change reaches back. Scoped to this keyword and its variants; alerts
    # whose keyword has since been deleted keep whatever they were raised at.
    resev = 0
    if severity != row["severity"]:
        _, resev = db.execute(
            """UPDATE alerts SET severity=%s WHERE severity <> %s
                 AND keyword_id IN (SELECT id FROM keywords
                                    WHERE id=%s OR parent_id=%s)""",
            (severity, severity, kid, kid))
    matcher.invalidate_cache()
    return jsonify({"ok": True, "alerts_reseverited": resev})


@bp.route("/api/dash/keywords/<int:kid>", methods=["DELETE"])
def api_keyword_delete(kid):
    db.execute("DELETE FROM keywords WHERE id=%s", (kid,))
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
    if not transliterate.is_clean_script(variant, language):
        return jsonify({"error": f"variant must be written in the {language} "
                                 f"script and start with a letter"}), 400
    row = db.query("SELECT * FROM keywords WHERE id=%s", (kid,), one=True)
    if not row:
        return jsonify({"error": "not found"}), 404
    db.execute("INSERT INTO keyword_variants (keyword_id, language, variant, custom) "
               "VALUES (%s,%s,%s,1) ON CONFLICT DO NOTHING",
               (kid, language, variant))
    # Adding a spelling back is also how a removed one returns.
    db.execute("DELETE FROM keyword_removed_spellings WHERE keyword_id=%s AND spelling=%s",
               (kid, variant))
    matcher.invalidate_cache()
    matcher.request_sweep(kid)
    row = db.query("SELECT * FROM keywords WHERE id=%s", (kid,), one=True)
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
    db.execute("DELETE FROM keyword_variants WHERE keyword_id=%s AND language=%s AND variant=%s",
               (kid, language, variant))
    _remove_spelling(kid, variant)
    _, deleted = db.execute("DELETE FROM alerts WHERE keyword_id=%s AND matched_variant=%s",
                            (kid, variant))
    matcher.invalidate_cache()
    matcher.request_sweep(kid)
    return jsonify({"ok": True, "alerts_removed": deleted})


def _remove_spelling(kid, spelling):
    db.execute("INSERT INTO keyword_removed_spellings (keyword_id, spelling, created_at) "
               "VALUES (%s,%s,%s) ON CONFLICT DO NOTHING", (kid, spelling, db.now_iso()))


@bp.route("/api/dash/keywords/<int:kid>/spellings/remove", methods=["POST"])
def api_keyword_spelling_remove(kid):
    """Stop a keyword alerting on one of the spellings its search found — the
    fix for the ones spelling rules cannot tell apart (लक्ष्मण नारायण under
    "lakshmi narayanan", one letter away). Alerts that spelling alone produced
    go at once; the background sweep then re-resolves the keyword without it."""
    spelling = ((request.get_json() or {}).get("spelling") or "").strip()
    if not spelling:
        return jsonify({"error": "spelling required"}), 400
    if not db.query("SELECT id FROM keywords WHERE id=%s", (kid,), one=True):
        return jsonify({"error": "not found"}), 404
    _remove_spelling(kid, spelling)
    _, deleted = db.execute("DELETE FROM alerts WHERE keyword_id=%s AND matched_variant=%s",
                            (kid, spelling))
    matcher.request_sweep(kid)
    return jsonify({"ok": True, "alerts_removed": deleted})


@bp.route("/api/dash/keywords/<int:kid>/spellings/restore", methods=["POST"])
def api_keyword_spelling_restore(kid):
    spelling = ((request.get_json() or {}).get("spelling") or "").strip()
    if not spelling:
        return jsonify({"error": "spelling required"}), 400
    db.execute("DELETE FROM keyword_removed_spellings WHERE keyword_id=%s AND spelling=%s",
               (kid, spelling))
    matcher.request_sweep(kid)
    return jsonify({"ok": True})


@bp.route("/api/dash/keywords/<int:kid>/suggestions")
def api_keyword_suggestions(kid):
    """Corpus spellings fuzzy-close to the group's variants but not yet
    covered by them — the ASR forms the beam never proposes (rupai ->
    रूपए/रुपये). Computed over the whole group (root + sub-keywords);
    accepting one goes through the normal POST /variants (custom=1)."""
    row = db.query("SELECT * FROM keywords WHERE id=%s", (kid,), one=True)
    if not row:
        return jsonify({"error": "not found"}), 404
    root_id = row["parent_id"] or row["id"]
    ids = [root_id] + [r["id"] for r in
                       db.query("SELECT id FROM keywords WHERE parent_id=%s", (root_id,))]
    ph = ",".join(["%s"] * len(ids))
    by_lang = {}
    for v in db.query(f"SELECT language, variant FROM keyword_variants "
                      f"WHERE keyword_id IN ({ph}) ORDER BY id", ids):
        by_lang.setdefault(v["language"], []).append(v["variant"])
    return jsonify({lang: suggest.suggest(vlist, lang)
                    for lang, vlist in by_lang.items()})


# =============================================================
# Alerts
# =============================================================

class QueryProblem(Exception):
    """A search expression a caller must be told about rather than guess at."""


def _like_escape(s):
    """Make a user string safe as a LIKE pattern. Without this a query of
    "100%" matched every alert, because % is a LIKE wildcard."""
    return (s.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_"))


# One leaf of an alerts query: the transcript said it, OR this alert is filed
# under a keyword of that name. COALESCE because pk comes from a LEFT JOIN and
# `NULL LIKE x` is NULL — harmless inside an OR, but under a NOT it turns the
# whole row's verdict to NULL and silently drops every alert with no parent
# keyword.
_ALERT_LEAF_SQL = ("(a.segment_id IN (SELECT id FROM segments "
                   "WHERE tsv @@ to_tsquery('hindi_fts', %s))"
                   " OR k.keyword ILIKE %s ESCAPE '\\'"
                   " OR COALESCE(pk.keyword,'') ILIKE %s ESCAPE '\\')")
_ALERT_LEAF_NAME_ONLY = ("(k.keyword ILIKE %s ESCAPE '\\'"
                         " OR COALESCE(pk.keyword,'') ILIKE %s ESCAPE '\\')")


def _alert_expr_sql(plan):
    """Render a parsed query as SQL for the Alerts page, one leaf at a time.

    The Alerts list answers a different question from Search: an alert is a
    keyword FIRING, so "does the alert's KEYWORD have this name" is as valid a
    reason to show a row as "does the transcript say it" — that is why typing
    `modi` shows everything filed under the modi keyword even where the
    transcript spelled it past the index.

    The name test used to be applied ONCE to the raw query string, which is
    meaningless the moment the query is an expression: nothing is named
    "modi or shah", so the whole half silently contributed zero and
    `modi or shah` returned FEWER alerts than `modi` alone. Pushing it down to
    each leaf restores the invariant — an OR can no longer return less than
    one of its branches — and makes `modi and bjp` mean the useful thing:
    alerts filed under modi whose transcript also mentions bjp.

    Cost: one MATCH subquery per leaf instead of one for the whole tree. The
    IN (SELECT rowid ...) form is kept for every one of them, because it is
    what lets SQLite evaluate each MATCH once as a list subquery and drive
    into sqlite_autoindex_alerts_1 (see the 40x note in _alert_filters).
    """
    def leaf(text):
        fts = _fts_query(plan.resolved.get(text) or [])
        like = f"%{_like_escape(text)}%"
        if fts:
            return _ALERT_LEAF_SQL, [fts, like, like]
        # Nothing transliterated — the keyword name is all that is left, which
        # still beats dropping the leaf and answering a wider question.
        return _ALERT_LEAF_NAME_ONLY, [like, like]

    def walk(n):
        if isinstance(n, query_parse.Leaf):
            return leaf(n.text)
        if isinstance(n, query_parse.Not):
            sql, params = walk(n.child)
            return f"(NOT {sql})", params
        if isinstance(n, (query_parse.And, query_parse.Or)):
            joiner = " AND " if isinstance(n, query_parse.And) else " OR "
            parts, params = [], []
            for kid in n.kids:
                s, p = walk(kid)
                parts.append(s)
                params.extend(p)
            return "(" + joiner.join(parts) + ")", params
        raise QueryProblem("could not read that search expression")

    return walk(plan.node)


def _alert_filters(strict=False):
    """Build WHERE clause + params from request args (shared by list, csv,
    mark-all-read).

    `strict` is for the WRITE path. Reading tolerates a half-typed expression
    because the filter bar submits one on every keystroke; a bulk status update
    must not. If lenient recovery ever drops a NOT branch, the operator would
    see N alerts and mark rather more than N as read — so mark-all-read parses
    strictly and refuses rather than guessing.
    """
    args = request.args
    where, params = [], []

    def _dt(v):  # "2026-06-12T18:00" -> "2026-06-12 18:00:00"
        v = v.replace("T", " ").strip()
        return v if len(v) > 16 else v + ":00"

    if args.get("from"):
        where.append("a.air_time >= %s"); params.append(_dt(args["from"]))
    if args.get("to"):
        where.append("a.air_time <= %s"); params.append(_dt(args["to"]))
    for key, col in (("channels", "a.channel_slug"),
                     ("severities", "a.severity")):
        vals = [v for v in (args.get(key) or "").split(",") if v]
        if vals:
            where.append(f"{col} IN ({','.join(['%s'] * len(vals))})")
            params.extend(vals)
    # Keyword filter selects groups: a root id also covers its sub-keywords.
    kws = [v for v in (args.get("keywords") or "").split(",") if v]
    if kws:
        ph = ",".join(["%s"] * len(kws))
        where.append(f"a.keyword_id IN (SELECT id FROM keywords "
                     f"WHERE id IN ({ph}) OR parent_id IN ({ph}))")
        params.extend(kws + kws)
    if args.get("q"):
        q = args["q"]
        plan = _plan_query(q, lenient=not strict)
        if plan.error:
            raise QueryProblem(plan.error)
        # IN (SELECT rowid ...), never EXISTS. Measured on this archive: the
        # EXISTS form makes SQLite build a CORRELATED SCALAR SUBQUERY and
        # re-run the MATCH once per alert row (0.369 s), while IN evaluates the
        # MATCH once as a LIST SUBQUERY and drives into
        # sqlite_autoindex_alerts_1, whose leading column is segment_id
        # (0.009 s). 40x here, and the gap widens with the alert count.
        #
        # The keyword-name half stays: matching the NAME of a keyword is
        # useful on this page and is not something an FTS index over
        # transcripts provides.
        # Rendered per leaf, not once over the whole string — see
        # _alert_expr_sql for why the single-LIKE form broke boolean queries.
        # A leaf that resolves to nothing still matches on the keyword name
        # rather than silently dropping out and widening the question.
        sql, sql_params = _alert_expr_sql(plan)
        where.append(sql)
        params.extend(sql_params)
    return " AND ".join(where) or "1=1", params


_ALERT_JOIN = """
    FROM alerts a
    JOIN keywords k  ON k.id = a.keyword_id
    LEFT JOIN keywords pk ON pk.id = k.parent_id
    JOIN segments seg ON seg.id = a.segment_id
    JOIN slots sl    ON sl.id = a.slot_id
"""


# How the keyword was found in the text, tightest first — the Search page's
# tabs, since alerts are now matched by the keyword's search (matcher.py):
# exact / close / distant. MIN() over a segment's alerts gives the segment its
# best tab, the way severity takes the max: a chunk holding one exact hit is an
# exact hit, whatever else it holds. 'phonetic' and 'fuzzy' are the old
# matcher's names for the same positions, until a sweep re-tabs those rows.
ALERT_TIERS = ("exact", "close", "distant")
ALERT_TIER_SQL = ("MIN(CASE a.match_type WHEN 'exact' THEN 0 "
                  "WHEN 'close' THEN 1 WHEN 'phonetic' THEN 1 ELSE 2 END)")


def _grouped_segments(where, params, status, order, limit=None, offset=None):
    having = ""
    if status == "new":
        having = "HAVING SUM(CASE WHEN a.status = 'new' THEN 1 ELSE 0 END) > 0"
    elif status == "viewed":
        having = "HAVING SUM(CASE WHEN a.status = 'new' THEN 1 ELSE 0 END) = 0"
    sql = f"""SELECT a.segment_id, MIN(a.air_time) AS air_time,
                     {ALERT_TIER_SQL} AS tier
              {_ALERT_JOIN} WHERE {where}
              GROUP BY a.segment_id {having}
              ORDER BY air_time {order}"""
    if limit is not None:
        sql += " LIMIT %s OFFSET %s"
        params = params + [limit, offset]
    return db.query(sql, params)


@bp.route("/api/dash/alerts")
def api_alerts():
    args = request.args
    page = max(1, args.get("page", 1, type=int))
    page_size = min(100, max(1, args.get("page_size", 10, type=int)))
    order = "ASC" if args.get("sort") == "oldest" else "DESC"
    status = args.get("status", "")

    try:
        where, params = _alert_filters()
    except QueryProblem as e:
        # Reported in the payload, not as a 4xx: the box submits a half-typed
        # expression on every keystroke and a red banner for "NOT " is noise.
        return jsonify({"total": 0, "page": page, "page_size": page_size,
                        "rows": [], "query_error": str(e), "tier_counts": {}})
    seg_rows = _grouped_segments(where, params, status, order)
    # Tab counts are of the WHOLE filtered set, before the tab itself narrows
    # it — the number on a tab you are not standing on is the reason to press
    # it, so it cannot be computed after that tab has been applied.
    tier_counts = {}
    for r in seg_rows:
        t = r["tier"] if r["tier"] is not None else 2
        tier_counts[str(t)] = tier_counts.get(str(t), 0) + 1
    want_tier = (args.get("match_tier") or "").strip()
    if want_tier.isdigit() and want_tier in tier_counts:
        seg_rows = [r for r in seg_rows if str(r["tier"]) == want_tier]
    else:
        want_tier = ""
    total = len(seg_rows)
    page_rows = seg_rows[(page - 1) * page_size: page * page_size]
    seg_ids = [r["segment_id"] for r in page_rows]

    rows = []
    if seg_ids:
        ph = ",".join(["%s"] * len(seg_ids))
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
        # A root's custom chip and one of its sub-keywords can both hit a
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

    ordered = corrections.annotate_rows(
        [by_seg[sid] for sid in seg_ids if sid in by_seg],
        fields=("text", "corrected_text"))
    return jsonify({"total": total, "page": page, "page_size": page_size,
                    "rows": ordered, "tier_counts": tier_counts,
                    "match_tier": want_tier})


@bp.route("/api/dash/alerts/by_keyword")
def api_alerts_by_keyword():
    """One row per watched keyword: how much it caught under the current
    filters, and how it caught it.

    The page opens on this rather than on a flat list of every alert. The flat
    list answers "what came in", which is one long column mixing eight words
    together; an operator watching eight keywords wants "what did HFCL catch"
    and then the chunks. Clicking a row drills into exactly the same alert
    table, filtered to that keyword.

    Grouped by ROOT keyword — a variant's alerts count under the word it is a
    spelling of, which is what the Keywords page shows too.
    """
    try:
        where, params = _alert_filters()
    except QueryProblem as e:
        return jsonify({"rows": [], "query_error": str(e)})
    # Status is a property of the SEGMENT across all its alerts, exactly as
    # _grouped_segments applies it — written as EXISTS here rather than a
    # HAVING because this query groups by keyword, not by segment. Any other
    # spelling of it would make these counts disagree with the list they drill
    # into, which is the one thing this view cannot afford.
    status = request.args.get("status", "")
    if status == "new":
        where += (" AND EXISTS (SELECT 1 FROM alerts a2 WHERE "
                  "a2.segment_id = a.segment_id AND a2.status = 'new')")
    elif status == "viewed":
        where += (" AND NOT EXISTS (SELECT 1 FROM alerts a2 WHERE "
                  "a2.segment_id = a.segment_id AND a2.status = 'new')")

    rows = db.query(f"""
        SELECT COALESCE(pk.id, k.id) AS group_id,
               COALESCE(pk.keyword, k.keyword) AS keyword,
               COALESCE(pk.severity, k.severity) AS severity,
               COALESCE(pk.enabled, k.enabled) AS enabled,
               COUNT(DISTINCT a.segment_id) AS chunks,
               COUNT(DISTINCT a.channel_slug) AS channels,
               COUNT(DISTINCT a.matched_variant) AS variants,
               MAX(a.air_time) AS last_at,
               COUNT(DISTINCT CASE WHEN a.status = 'new' THEN a.segment_id END) AS unread
        {_ALERT_JOIN} WHERE {where}
        GROUP BY 1, 2, 3, 4
        ORDER BY chunks DESC, keyword ASC""", params)
    # The "found by" pills count each chunk once, in its BEST tab (the
    # segment's MIN tier, as the drilled-in tabs and the Excel sheets file it).
    # Counted per alert type, a chunk holding an exact and a close hit was in
    # both pills, so they summed past the chunk count and disagreed with the
    # tabs (Balrampur Chini: 37 close here, 36 in the tab).
    tiers = db.query(f"""
        SELECT group_id, tier, COUNT(*) AS n FROM (
            SELECT COALESCE(pk.id, k.id) AS group_id, a.segment_id, {ALERT_TIER_SQL} AS tier
            {_ALERT_JOIN} WHERE {where}
            GROUP BY 1, 2) t
        GROUP BY 1, 2""", params)
    for r in rows:
        for t in range(3):
            r[f"tier_{t}"] = 0
    by_id = {r["group_id"]: r for r in rows}
    for t in tiers:
        if t["group_id"] in by_id:
            by_id[t["group_id"]][f"tier_{t['tier']}"] = t["n"]
    return jsonify({"rows": rows,
                    "total_chunks": sum(r["chunks"] for r in rows)})


@bp.route("/api/dash/alerts/unread_count")
def api_alerts_unread():
    row = db.query("SELECT COUNT(DISTINCT segment_id) AS c FROM alerts WHERE status='new'",
                   one=True)
    return jsonify({"count": row["c"] if row else 0})


@bp.route("/api/dash/alerts/segment/<int:segment_id>/viewed", methods=["POST"])
def api_alert_viewed(segment_id):
    db.execute("UPDATE alerts SET status='viewed' WHERE segment_id=%s", (segment_id,))
    return jsonify({"ok": True})


@bp.route("/api/dash/alerts/mark_all_read", methods=["POST"])
def api_alerts_mark_all():
    # strict: this writes. A search expression the parser had to guess at must
    # fail loudly here, not silently mark a wider set than the operator was
    # looking at.
    try:
        where, params = _alert_filters(strict=True)
    except QueryProblem as e:
        return jsonify({"error": f"{e} — fix the search box before marking "
                                 f"these read"}), 400
    _, n = db.execute(f"""UPDATE alerts SET status='viewed' WHERE id IN (
                            SELECT a.id {_ALERT_JOIN} WHERE {where})""", params)
    # Returned so the toast can say how many, and an unexpectedly wide write is
    # visible the moment it happens rather than the next time someone counts.
    return jsonify({"ok": True, "updated": n})


@bp.route("/api/dash/alerts/export.csv")
def api_alerts_csv():
    try:
        where, params = _alert_filters()
    except QueryProblem as e:
        return Response(f"query error: {e}\n", mimetype="text/plain",
                        status=400)
    status = request.args.get("status", "")
    order = "ASC" if request.args.get("sort") == "oldest" else "DESC"
    # The export is of what is on screen, tab included: an operator looking at
    # the fuzzy matches and pressing Export means those.
    want_tier = (request.args.get("match_tier") or "").strip()
    seg_ids = [r["segment_id"] for r in
               _grouped_segments(where, params, status, order)
               if not want_tier.isdigit() or str(r["tier"]) == want_tier]
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["Air Time", "Channel", "Severity", "Keywords", "Matched Variants",
                "Transcript", "Corrected Transcript", "Match Source", "Status",
                "Source"])
    if seg_ids:
        ph = ",".join(["%s"] * len(seg_ids))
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
            g["variants"].add(("≈ " if r["match_type"] in ("distant", "fuzzy") else "")
                              + r["matched_variant"])
            g["srcs"].add(r["match_source"])
            if SEV_RANK[r["severity"]] > SEV_RANK[g["sev"]]:
                g["sev"] = r["severity"]
            if r["status"] == "new":
                g["st"] = "new"
        # The export carries the same brackets the page shows — a spreadsheet
        # of transcripts is read by people who cannot check the audio.
        pairs_by_seg = corrections.for_segments(by_seg)
        for sid, g in by_seg.items():
            src = "corrected" if g["srcs"] == {"corrected"} else \
                  "mixed" if "corrected" in g["srcs"] else "original"
            pairs = pairs_by_seg.get(sid) or []
            w.writerow([g["air_time"], g["channel_slug"], g["sev"],
                        "; ".join(sorted(g["keywords"])),
                        "; ".join(sorted(g["variants"])),
                        corrections.annotate(g["text"], pairs),
                        corrections.annotate(g["corrected_text"] or "", pairs),
                        src, g["st"], g["source_ref"]])
    return Response(buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition":
                             f"attachment; filename=alerts_{datetime.now():%Y%m%d_%H%M%S}.csv"})


# The Alerts table as an Excel workbook, the way the Search page exports it
# (user, 2026-09-28): a sheet per tab, each holding EVERY alert chunk of that
# tab under the current filters -- not just the page on screen -- in the
# table's own columns. Each sheet has as many rows as its tab's count, and the
# rows are what the table shows for them: every keyword and spelling on the
# chunk, its highest severity, "New" if any of its alerts is unread.
ALERT_EXPORT_SHEETS = ((0, "Exact match"), (1, "Close spellings"), (2, "Distant spellings"))


@bp.route("/api/dash/alerts/export.xlsx")
def api_alerts_xlsx():
    from openpyxl import Workbook
    from openpyxl.cell import WriteOnlyCell
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter
    try:
        where, params = _alert_filters()
    except QueryProblem as e:
        return jsonify({"error": f"{e} — fix the search box, then export"}), 400
    args = request.args
    order = "ASC" if args.get("sort") == "oldest" else "DESC"
    segs = _grouped_segments(where, params, args.get("status", ""), order)
    seg_ids = [r["segment_id"] for r in segs]

    by_seg = {}
    for i in range(0, len(seg_ids), 1000):
        chunk = seg_ids[i:i + 1000]
        for r in db.query(f"""
                SELECT a.segment_id, a.channel_slug, a.severity, a.status, a.matched_variant,
                       seg.text, seg.corrected_text, sl.language,
                       COALESCE(pk.keyword, k.keyword) AS keyword
                {_ALERT_JOIN} WHERE a.segment_id IN ({','.join(['%s'] * len(chunk))})""", chunk):
            g = by_seg.setdefault(r["segment_id"], {**r, "keywords": set(), "variants": set(),
                                                    "sev": "low", "st": "viewed"})
            g["keywords"].add(r["keyword"])
            g["variants"].add(r["matched_variant"])
            if SEV_RANK[r["severity"]] > SEV_RANK[g["sev"]]:
                g["sev"] = r["severity"]
            if r["status"] == "new":
                g["st"] = "new"
    pairs_by_seg = corrections.for_segments(seg_ids)
    names = {c["slug"]: c["name"] for c in db.query("SELECT slug, name FROM channel_config")}
    clean = lambda s: ILLEGAL_CHARACTERS_RE.sub("", s or "")

    # The table shows a corrected transcript only where there is one, so the
    # workbook has that column only if some chunk has one.
    corrected = any((g["corrected_text"] or "") not in ("", g["text"]) for g in by_seg.values())
    columns = [("Date", 13), ("Time", 12), ("Severity", 10), ("Transcript", 90)]
    if corrected:
        columns.append(("Corrected Transcript", 90))
    columns += [("Matched", 28), ("Keywords", 22), ("Channel", 24), ("Language", 11), ("Status", 9)]

    wb = Workbook(write_only=True)
    top = Alignment(vertical="top")
    wrap = Alignment(vertical="top", wrap_text=True)
    head_font, head_fill = Font(bold=True), PatternFill("solid", fgColor="DDE3EA")
    edge = Side(style="thin")
    head_border = Border(left=edge, right=edge, top=edge, bottom=edge)
    counts = {}
    for code, name in ALERT_EXPORT_SHEETS:
        rows = [r for r in segs if (r["tier"] if r["tier"] is not None else 2) == code
                and r["segment_id"] in by_seg]
        ws = wb.create_sheet(name)
        for i, (_title, width) in enumerate(columns, 1):
            ws.column_dimensions[get_column_letter(i)].width = width
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = f"A1:{get_column_letter(len(columns))}{max(len(rows), 1) + 1}"

        def cell(value, align=top, fmt=None, ws=ws):
            c = WriteOnlyCell(ws, value=value)
            c.alignment = align
            if fmt:
                c.number_format = fmt
            return c
        head = []
        for title, _w in columns:
            c = cell(title)
            c.font, c.fill, c.border = head_font, head_fill, head_border
            head.append(c)
        ws.append(head)
        for r in rows:                           # already in the page's sort order
            g = by_seg[r["segment_id"]]
            said = datetime.strptime(str(r["air_time"])[:19], "%Y-%m-%d %H:%M:%S")
            pairs = pairs_by_seg.get(r["segment_id"]) or []
            line = [cell(said, fmt="d mmm yyyy"), cell(said, fmt="h:mm:ss AM/PM"),
                    cell(g["sev"].capitalize()),
                    cell(clean(corrections.annotate(g["text"], pairs)), wrap)]
            if corrected:
                corr = g["corrected_text"] or ""
                line.append(cell(clean(corrections.annotate(corr, pairs))
                                 if corr != g["text"] else "", wrap))
            line += [cell(clean(", ".join(sorted(g["variants"])))),
                     cell(clean(", ".join(sorted(g["keywords"])))),
                     cell(names.get(g["channel_slug"], g["channel_slug"])),
                     cell((g["language"] or "").capitalize()),
                     cell("New" if g["st"] == "new" else "Viewed")]
            ws.append(line)
        counts[name] = len(rows)
    buf = io.BytesIO()
    wb.save(buf)

    # Named for what it holds: the keyword drilled into, and the dates set.
    kw_ids = [v for v in (args.get("keywords") or "").split(",") if v.isdigit()]
    kw = db.query("SELECT keyword FROM keywords WHERE id = %s", (kw_ids[0],), one=True) \
        if len(kw_ids) == 1 else None
    stem = "alerts" + ("_" + re.sub(r"[^A-Za-z0-9]+", "_", kw["keyword"]).strip("_") if kw else "")
    today = f"{datetime.now():%Y-%m-%d}"
    frm, to = (args.get("from") or "")[:10], (args.get("to") or "")[:10]
    span = f"{frm or 'start'}_to_{to or today}" if frm or to else today
    print(f"[alerts] export {dict(args)}: {counts} ({len(buf.getvalue()) // 1024} KB)", flush=True)
    return Response(buf.getvalue(),
                    mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    headers={"Content-Disposition": f'attachment; filename="{stem}_{span}.xlsx"'})


# =============================================================
# Search
# =============================================================



def _fts_query(variants):
    """OR of WHOLE-WORD spellings, as one tsquery: "'मोदी' | 'modi'".

    Whole word, never a prefix: a term matches a complete token or not at all.
    The prefix form used to match any word STARTING with the term, which is how
    a 3-character variant of "sis" pulled in 1712 segments of सिस्टम.

    The cost is real and was measured: सरकार drops 7700 -> 7225 because सरकारों
    and सरकारी are no longer reached, शेयर 1290 -> 1061. Inflected forms are
    separate searches now. That is the deliberate trade — a search that means
    what it says over one that quietly widens.

    Case and diacritics need nothing here: to_tsquery('hindi_fts', ...) runs
    unaccent and simple over every lexeme, the same pair segments.tsv was built
    with, so "kanodia" finds "Kanodia".
    """
    return tsquery.spellings(variants)


# Asking for a term's transliterations CONCURRENTLY was tried and is worse.
# The forms are independent and the service does answer four at once about 20%
# faster than four in a row (24.6 s -> 19.6 s measured), so it looks like free
# parallelism. It is not: the same GPU runs the translation model and the four
# ASR workers, and in the real path three cold phrase terms went 29.7 s
# sequential -> 58.0 s prefetched, one of them alone taking 41 s. The service
# is a queue in front of one device — moving the wait into it costs more than
# the overlap saves. Measured 2026-09-18; do not rebuild without re-measuring
# end to end rather than against the service alone.


def _case_forms(term):
    """The cases a term has to be transliterated in.

    The service lowercases every token before the beam, so two cases differ
    only when a token would be read as an initialism instead — which is what
    makes NDF reach एनडीएफ and ndf reach nothing. Everything else resolves
    once, in lowercase, and shares one cache entry.
    """
    tokens = term.split()
    if any(translit_letters.is_acronym(t.upper()) for t in tokens):
        # AS TYPED first, and it is the reading that usually wins. Folding a
        # mixed-case term to its two extremes threw away the only case that
        # says which tokens are initialisms and which are words — and for a
        # name that mixes the two, both extremes are wrong:
        #
        #   rk puram   -> आरके पुरम          (RK read as a word)
        #   RK PURAM   -> आरके पीयूआरएएम     (PURAM spelled P-U-R-A-M)
        #   RK Puram   -> आर के पुरम         <- the corpus's spelling
        #
        # Measured 2026-09-19: आर के पुरम is in 192 segments, the most common
        # spelling of the place by far, and NO roman query reached it — the
        # one case form that generates it was the one never resolved.
        #
        # Costs a third beam call only for a mixed-case term carrying an
        # acronym; an all-lower or all-caps term dedupes back to two.
        return list(dict.fromkeys([term, term.lower(), term.upper()]))
    return [term.lower()]


def _roman_variant_map(term, translate_ok=True, split=True, langs=None,
                       initialisms=True):
    """({language: [variant, ...]}, source) for a roman term, merged across
    every CASE the term could have been typed in.

    Case is meaningful to the transliterator and meaningless to the person
    typing. An ALL-CAPS token is read as an initialism and spelled with letter
    names (NDF -> एनडीएफ, GDA -> जीडीए); a lowercase one is read as a word and
    goes through the beam, which returns एनबीएफ — a plausible-looking string
    that appears in no transcript. So searching NDF found segments and ndf
    found nothing, which is not a distinction a search box should be making.

    Both readings are resolved and OR-ed together, so the case a term is typed
    in no longer changes what it matches — the same guarantee the FTS
    tokenizer already gives roman text (kanodia finds Kanodia) and that Indic
    scripts get for free by being caseless.

    Only terms where case can CHANGE the answer pay for a second lookup. The
    service lowercases every token before the beam, so the two readings differ
    only when a token would be read as an initialism — a length-capped,
    all-alphabetic test. Everything else resolves once, in lowercase, and
    "Kanodia", "KANODIA" and "kanodia" share one cache entry instead of
    burning a ~1.2 s beam call each.
    """
    forms = _case_forms(term)
    merged, source = {}, "indicxlit"
    for form in forms:
        with _stage("translit (beam)"):
            vmap, src = transliterate.variants_for(
                form, translate_ok=translate_ok, split=split, langs=langs,
                initialisms=initialisms)
        if src != "indicxlit":
            source = src
        for lang, vs in vmap.items():
            merged.setdefault(lang, []).extend(vs)
    return {lang: list(dict.fromkeys(vs)) for lang, vs in merged.items()}, source


def _present_languages():
    """Languages the archive actually contains, or None when it is empty.

    The transliteration service answers for 19 languages, nine of which write
    Devanagari — so a roman term used to pick up Bodo, Konkani, Maithili,
    Marathi, Nepali and Sanskrit spellings that are indistinguishable from
    Hindi and match Hindi text. Measured: "sis" went 3550 -> 4661 results
    purely from languages with zero transcribed segments. Filtering also keeps
    the FTS query from growing ~5x for no recall.

    A present language IndicXlit cannot transliterate keeps its same-script
    sibling's spellings instead of being dropped — otherwise transcribing Dogri
    would leave roman search dead for it even though Hindi's Devanagari output
    matches it verbatim.
    """
    present = {l for l, n in suggest.lang_segments().items() if n}
    if not present:
        return None
    return present | {languages.XLIT_PROXY[l] for l in present
                      if l in languages.XLIT_PROXY}


# A language has to be worth a beam pass, not merely non-empty: decoding costs
# ~110 ms per token per language whether that language holds three million
# segments or eight hundred.
#
# The threshold is on the SCRIPT, not the language, and that distinction is the
# whole correctness of this. A language's spellings match any language written
# in the same script, so a tiny language sharing a big script earns its pass by
# what it contributes to the BIG one. Measured 2026-09-19, the hard way:
# thresholding per-language dropped Maithili (1,107 segments, 0.02%) and
# `mahaveer jain and chandraprakash` fell from 3 results to 1 — because
# Maithili is the ONLY language whose beam writes the conjunct चन्द्र प्रकाश,
# and both segments it found were HINDI. Hindi and Marathi stop at the
# anusvara चंद्र प्रकाश. Nine languages write Devanagari and their spellings
# are indistinguishable from Hindi, which is why the per-language count is the
# wrong question to ask.
#
# A SHARE, not a row count, so the threshold survives the archive growing. The
# gap it sits in is wide — Tamil script 22,701 segments (0.42%) then Odia 1,535
# (0.028%) — so the value is not delicate. What it drops here is the three
# scripts nothing else is written in: Odia, Bengali and Arabic (Urdu), 3,283
# segments between them, whose spellings can only ever match themselves.
DECODE_MIN_SHARE = float(os.environ.get("SEARCH_DECODE_MIN_SHARE", "0.001"))

# ---- search profiling -------------------------------------------------------
# Black-box timing said what search is NOT slow for (not the database, not
# connections, not the hardware) but could not say which STAGE spends a cold
# query's minutes — the stages are nested and only the total is observable from
# outside. This times them from the inside.
#
# Off unless SEARCH_PROFILE=1, and when off `_stage` is a bare yield: no clock
# is read, so an unprofiled request pays nothing. Thread-local because the
# dashboard serves requests threaded and two searches must not pool their
# timings into each other.
SEARCH_PROFILE = os.environ.get("SEARCH_PROFILE", "") == "1"
_profile = threading.local()


@contextlib.contextmanager
def _stage(name):
    """Accumulate wall time under `name` for the request being profiled."""
    acc = getattr(_profile, "acc", None)
    if acc is None:
        yield
        return
    t0 = time.perf_counter()
    try:
        yield
    finally:
        slot = acc.setdefault(name, [0.0, 0])
        slot[0] += time.perf_counter() - t0
        slot[1] += 1


@contextlib.contextmanager
def _profiled(label):
    """One request's breakdown, printed to the log when it finishes.

    Stages NEST (a leaf's variants contain its transliteration), so the shares
    deliberately do not sum to 100% — each line is "how long was spent inside
    this", and the indented ones are already counted in the line above.
    """
    if not SEARCH_PROFILE:
        yield
        return
    _profile.acc = {}
    t0 = time.perf_counter()
    try:
        yield
    finally:
        acc, _profile.acc = _profile.acc, None
        total = time.perf_counter() - t0
        rows = sorted(acc.items(), key=lambda kv: -kv[1][0])
        print(f"[search-profile] {label!r} total {total:.2f}s", flush=True)
        for name, (secs, calls) in rows:
            print(f"[search-profile]   {name:<26} {secs:7.2f}s "
                  f"{secs / total * 100:5.1f}%  x{calls}", flush=True)


def _decode_languages():
    """Languages a roman term is worth DECODING into — `_present_languages()`
    minus the tail that cannot pay for its own beam pass.

    Deliberately separate from `_present_languages()`, which still decides what
    is KEPT. Narrowing only the decode means a dropped script's spellings are
    never generated rather than generated and discarded, and every other
    consumer of "what does the archive hold" — banding, the translation
    re-admission — keeps the inclusive answer it was written against.

    Falls back to the inclusive set if the threshold would leave nothing, so a
    small or lopsided archive degrades to slow-and-complete, never to empty.
    """
    present = _present_languages()
    counts = suggest.lang_segments()
    total = sum(counts.values())
    if not present or not total:
        return present
    # Every language writing a script pools into that script's weight, so a
    # small language is judged by the company its spellings can keep.
    by_script = {}
    for lang, n in counts.items():
        script = languages.LANGUAGE_SCRIPTS.get(lang) if n else None
        if script:
            by_script[script] = by_script.get(script, 0) + n
    keep = {l for l in present
            if by_script.get(languages.LANGUAGE_SCRIPTS.get(l), 0) / total
            >= DECODE_MIN_SHARE}
    return keep or present


# How many spellings per language stand in for "the term itself" when judging
# a derived initialism. A handful is enough — the nearby test asks whether the
# TERM is said near the candidate, and the term's commonest spellings answer
# that as well as all of them would, for a fraction of the tsquery.
ACRONYM_REF_PER_LANG = 2
ACRONYM_REF_MAX = 12


def _acronym_refs(term, vmap):
    """Spellings that stand for `term` when gating its derived initialisms."""
    refs = [term]
    for vs in (vmap or {}).values():
        refs.extend(list(vs)[:ACRONYM_REF_PER_LANG])
    return list(dict.fromkeys(r for r in refs if r))[:ACRONYM_REF_MAX]


def _acronym_spellings(term, min_score=None, references=()):
    """Corpus words that spell this term's initialisms, in every language.

    Generating an acronym's spelling is a cross-product over letter-name
    alternates and the corpus holds exactly one combination of it; reading a
    word back is exact. So the initialisms a term implies are looked UP in the
    corpus rather than spelled out — see acronym_index. This is what makes an
    acronym search find the language whose broadcast happens to write it
    differently: Hindi एनएचएआई was generated and Odia ଏନ୍ଏଚ୍ଏଆଇ never could be.
    """
    tokens = term.split()
    # AS TYPED. `is_acronym` tests `letters.isupper()` because an initialism is
    # something the operator CAPITALISED; asking it about `t.upper()` answers a
    # question it was not built for, since every 2-6 letter word is an acronym
    # once you uppercase it first. Measured 2026-09-19 on
    # "Rabiola Alam choudhury": "Alam" became ALAM and the search went looking
    # for एएलएम and एएलए.
    typed = [t.upper() for t in tokens if translit_letters.is_acronym(t)]
    # DERIVED from the phrase's initials — a guess, not something the operator
    # wrote, and gated below.
    derived = [h for h in translit_letters.initialisms(tokens) if h not in typed]
    if not typed and not derived:
        return []
    if min_score is None:
        min_score = search_resolve.MIN_SCORE
    langs = _present_languages() or set()

    def _spellings_of(heads):
        got = []
        for lang in langs:
            for head in dict.fromkeys(heads):
                try:
                    exact, near = acronym_index.spellings(head, lang, min_score)
                except Exception:
                    continue        # an index is an addition, never a gate
                got.extend(exact + near)
        return list(dict.fromkeys(got))

    out = _spellings_of(typed)
    if not derived:
        return out
    # A derived initialism has to EARN its place. `initialisms` exists because
    # broadcasts speak the short form — CNBC says एमओयू for "Memorandum of
    # Understanding" — but it cannot tell an organisation, which is abbreviated,
    # from a person's name, which is not. Measured on "Rabiola Alam choudhury":
    # RAC contributed आर ए सी (79 segments) and आरएसी (24) against ONE segment
    # for the person, so the query returned the wrong entity 100 to 1.
    #
    # The test is the one spelling_check already uses for exactly this question:
    # is the term itself said near the candidate, above the base rate for its
    # script? एमओयू passes it beside "memorandum of understanding"; आर ए सी does
    # not, beside Rabiola. No references (a term the corpus does not hold at
    # all) keeps the old behaviour rather than silently narrowing.
    cands = [v for v in _spellings_of(derived) if v not in set(out)]
    refs = [r for r in dict.fromkeys(references) if r]
    if not cands or not refs:
        return out + cands
    try:
        rates = spelling_check.nearby_rates(cands, refs)
        bases = spelling_check.base_rates(
            {spelling_check._script_of(v) for v in cands}, refs)
        for v in cands:
            near = rates.get(v, 0.0)
            base = bases.get(spelling_check._script_of(v), 0.0)
            lift = near / base if base else (99.0 if near else 0.0)
            if near >= spelling_check.MIN_NEAR and lift >= spelling_check.MIN_LIFT:
                out.append(v)
    except Exception as e:
        # Unchecked beats broken, as everywhere else this filter is used.
        print(f"[search] acronym check failed for {term!r}: {e}", flush=True)
        return out + cands
    return list(dict.fromkeys(out))


# How many joined re-spacings of a multi-word roman term to resolve. Each is
# one beam call the first time it is asked for (then cached), so the cap is a
# latency bound, not a recall judgement — three words produce three joins and
# fit under it.
MAX_JOIN_FORMS = 4


def _join_forms(term):
    """['jyotiraditya scindia', ...] — the same words, written closed up.

    Where a name's spaces fall is not something the person searching knows:
    the corpus writes ज्योतिरादित्य as one word and an operator typing "jyotir
    aditya scindia" got nothing back, because every spelling generated for it
    kept the space. Joining after transliteration cannot fix that — the
    service returns ज्योतिर + आदित्य and concatenating them gives
    ज्योतिरआदित्य, which is not how the vowel is written mid-word and appears
    in no transcript. Joining BEFORE it does: asked for "jyotiraditya" as one
    word the beam spells it ज्योतिरादित्य, matra and all.

    ALL-CAPS tokens are left alone — those are initialisms, and an initialism
    glued to the next word is not a word anyone writes.
    """
    tokens = term.split()
    if not (2 <= len(tokens) <= 4):
        return []
    if not all(t.isascii() and t.isalpha() and len(t) >= 2 and not t.isupper()
               for t in tokens):
        return []
    out = []
    for i in range(len(tokens) - 1):
        out.append(" ".join(tokens[:i] + [tokens[i] + tokens[i + 1]]
                            + tokens[i + 2:]))
    if len(tokens) > 2:
        out.append("".join(tokens))
    return [f for f in dict.fromkeys(out) if f != term][:MAX_JOIN_FORMS]


def _term_variants(term):
    """Matchable forms for one search term. Roman terms expand through
    transliteration; native-script terms cannot (IndicXlit is en->indic only —
    a Devanagari input would just garble), so they expand through the corpus
    instead: search_resolve adds the spellings the ASR actually produced that
    are phonetically identical to what was typed. Without that, a pasted
    बाज़ार never reaches the corpus's बाजार — the nukta is a token character
    for FTS and a plain byte difference for LIKE."""
    if term.isascii():
        # Decode only what the archive can match, and only where it holds
        # enough to be worth the beam pass. The filter was already here, a few
        # lines down, running AFTER every language had been decoded and thrown
        # away; handing it to the service instead is the same filter moved
        # upstream of the work. The post-filter below stays exactly as it was —
        # with the service honouring this it is a no-op, and it remains correct
        # if the service is an older build, is down (the rule-based fallback
        # answers in every language), or widens the set through XLIT_PROXY.
        keep = _present_languages()
        vmap, source = _roman_variant_map(term, langs=_decode_languages(),
                                          initialisms=False)
        joins = _join_forms(term)
        for form in joins:
            # A joined form is SYNTHESISED from this very term, so neither
            # splitting nor translating it can add anything: the split just
            # reproduces `term`, and "chiefminister" is not a word any model
            # can translate. Both were being paid on every multi-word search —
            # 32 s of a 49 s cold "chief minister".
            jmap, jsrc = _roman_variant_map(form, translate_ok=False,
                                            split=False,
                                            langs=_decode_languages(),
                                            initialisms=False)
            if jsrc == "rule-based":
                source = jsrc
            for lang, vs in jmap.items():
                vmap.setdefault(lang, []).extend(vs)
        if keep:
            vmap = {l: vs for l, vs in vmap.items() if l in keep} or vmap
            # ...but that filter is about TRANSLITERATIONS, and applying it to
            # translations as well loses real words. The two are different
            # kinds of thing: a transliteration is a phonetic guess, hundreds
            # per term, and the language label is the whole reason it can be
            # dropped — nine languages write Devanagari, so their guesses are
            # indistinguishable from Hindi and matched Hindi text for free
            # (the measured "sis" 3550 -> 4661). A translation is a real word,
            # at most one per language, and its label is a model artifact:
            # IndicTrans2 returned "renewable" as नवीकरणीय under NEPALI and
            # पुनर्नवीकरणीय under Hindi. The archive has no Nepali, so the
            # filter threw नवीकरणीय away — a word sitting in 86 Hindi segments,
            # 81 of which no other spelling of the query could reach.
            #
            # So re-admit the translated forms whatever language they came back
            # under. Bounded at ~22 words against the hundreds of
            # transliterations already searched, and a translation into a
            # script the archive does not hold simply matches nothing.
            for lang, forms in (translate.variants_for(term) or {}).items():
                if lang not in keep and forms:
                    vmap.setdefault(lang, []).extend(forms)
        # ...and the roman spellings the ENGLISH channels use. Transliteration
        # answers "how do the Indic scripts write this", and nothing answered
        # the same question for roman text, so a term reached English chunks
        # only letter for letter — "cochin shipyard" missed the 57 chunks
        # written "coaching shipyard". See search_resolve.roman_variants.
        out = ([term] + joins + [v for vl in vmap.values() for v in vl]
               + _acronym_spellings(term, references=_acronym_refs(term, vmap))
               + search_resolve.roman_variants(term))
        return _with_inflections(list(dict.fromkeys(out))), source
    variants = [term] + search_resolve.resolve_native(term, suggest.script_lang(term))
    return _with_inflections(variants), "verbatim"


# How many inflected corpus forms to admit per variant. Suffixes are few in
# practice (सरकार -> सरकारों/सरकारी/सरकारें); the cap only stops a pathological
# variant from bloating the FTS query.
MAX_INFLECTIONS = 4

# Shortest variant allowed to expand. On a 2-3 character fragment a single
# matra does not inflect the word, it MAKES a different one — measured on
# this corpus, every bad expansion had a 3-character base:
#
#   सीस -> सीसी (45, "CC")   सीज -> सीजी (17, "CG")   सेस -> सेसा
#
# while every useful one had 4 or more:
#
#   शेयर -> शेयरों (+183)   सरकार -> सरकारों (+474)   महिंद्र -> महिंद्रा (+82)
#
# Same cliff the substring study found, for the same reason: a short string
# is a syllable, not a word, and its neighbourhood is unrelated vocabulary.
MIN_INFLECT_LEN = 4


def _with_inflections(variants):
    """Add each variant's inflected corpus forms — same word, suffixed.

    Whole-word matching is right for `sis` (which must not reach सिस्टम) and
    wrong for `mahindr` (which should reach महिंद्रा). The difference is
    whether the extra characters open a new syllable, so the expansion is
    delegated to search_resolve.inflected_forms, which admits only extensions
    made purely of combining marks. Every added form is still matched as a
    COMPLETE word — this widens the vocabulary searched, never the matching
    rule.

    Multi-word variants expand on their LAST token: a suffix lands at the end
    of a phrase ("टेक महिंद्रा"), and expanding interior tokens would multiply
    the phrase count for no recall.
    """
    out = list(variants)
    for v in variants:
        head, _, last = v.rpartition(" ")
        lang = suggest.script_lang(last)
        if not lang or len(last) < MIN_INFLECT_LEN:
            continue
        for w in search_resolve.inflected_forms(last, lang)[:MAX_INFLECTIONS]:
            out.append(f"{head} {w}" if head else w)
    return list(dict.fromkeys(out))


# Spellings per script used as fuzzy anchors. Two was too few whenever the
# top of the beam is a family rather than a ranking: the first spellings of an
# acronym differ only in their LAST letter, so both anchors carried the same
# wrong first one and the fallback fuzzed twice against the same neighbourhood.
# A warm vocabulary scan is ~20 ms, which is cheap next to a tier that only
# runs when nothing else matched at all.
MAX_FUZZY_ANCHORS = 4

# Whether a term that DID match exactly also gets its near spellings searched,
# banded under the exact ones. On by default: this is a monitoring archive, a
# missed mention is the expensive error, and the ASR spells the same name
# several ways across a month. Set SEARCH_FUZZY_ALSO=0 to have an exact hit
# stop the search where it used to.
FUZZY_ALSO = os.environ.get("SEARCH_FUZZY_ALSO", "1") != "0"
# How many transliterations of a roman query get anchored. The beam ranks them
# best-first, so the first few carry the readings worth expanding; each is one
# cached corpus-neighbour lookup (0.5 ms warm). Five, not two: seeds that share
# an anchor word share its lookup, and the misspelling a seed can reach depends
# on how IT spells the shaky word — "cochin shipyard" only reaches the one
# TimesNowNavbharat wrote (कोचिन शिपियाड) from its fifth spelling, कोचिन शिपयाड.
ANCHOR_SEEDS = int(os.environ.get("SEARCH_ANCHOR_SEEDS", "5"))


def _extra_band_exprs(term, spellings, close_ok, why=None, note=""):
    """[(band, expr)] for spellings found by looking PAST the typed word — the
    corpus's near spellings and the misspellings found beside an anchor.

    Never the Exact tab: that one means the word's own spellings, and these are
    other words that resemble it. A spelling that also reads back as the word
    (_variant_bands, the test every spelling gets) is Close, but only when
    close_ok says the part that changed is itself close — see
    search_resolve.anchored_variants_scored for why the whole phrase cannot
    decide it. Everything else is Distant.
    """
    matched, _have = _spelling_hits(spellings)
    if not matched:
        return []
    bands = _variant_bands(term, matched, why)
    groups = {BAND_CLOSE: [], BAND_OTHER: []}
    for v in matched:
        close = bands.get(v, BAND_OTHER) <= BAND_CLOSE and close_ok(v)
        groups[BAND_CLOSE if close else BAND_OTHER].append(v)
        if why is not None:
            why.setdefault(v, {})["band"] = BAND_CLOSE if close else BAND_OTHER
            if note:
                why[v]["why"] = note
    return [(band, expr) for band, vs in groups.items() if vs
            for expr in [_fts_query(vs)] if expr]


def _swapped_long(anchor, spelling):
    """Is every word that differs from `anchor` at least
    search_resolve.ANCHOR_CLOSE_MIN_LEN long on BOTH sides? One edit in a short
    word is another word: स्वी ("swee", 75 chunks) is one edit from SWFI's
    स्वफी, and टीआर from ITR's आईटीआर. A different word count (a split or a
    join) counts as long — it is the same letters with a space moved."""
    a, b = anchor.split(), spelling.split()
    if len(a) != len(b):
        return True
    n = search_resolve.ANCHOR_CLOSE_MIN_LEN
    return all(len(matcher.phon(x)) >= n and len(matcher.phon(y)) >= n
               for x, y in zip(a, b) if x != y)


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
        if not vlang or per_lang.get(vlang, 0) >= MAX_FUZZY_ANCHORS:
            continue
        per_lang[vlang] = per_lang.get(vlang, 0) + 1
        out.append((v, vlang))
    return out


def _corpus_has(words):
    """{word: bool} — does each word appear as a complete token anywhere?

    Asked once per candidate spelling before any is read back, so ranking only
    pays a model call for spellings the corpus actually has (for ITR, 7 of 29).
    That is 156 questions for `ambani` and 1,273 for `jyotir aditya scindia`,
    which is why HOW it is asked dominates the cost of a cold search.

    Asking `segments` directly is the obvious way and the slow one. Measured on
    this corpus: 61 ms for a spelling that exists, and 240 ms for one that does
    not — Postgres has to scan to prove a negative, and most candidates are
    negatives. 156 x 240 ms is the 34 seconds a cold search used to spend here.

    So it is asked of segments_vocab instead, whose unique index answers all of
    them in one query in 0.3 ms — the same thing FTS5's fts5vocab gave for free.
    The matview is a SNAPSHOT though, so the segments written since it was built
    are checked live against ts_stat over that range only. Missing a new
    spelling would not merely rank it low, it would make its segments
    unfindable, and the range stays small because ingest refreshes on a timer.
    """
    words = [w for w in dict.fromkeys(words) if w]
    if not words:
        return {}
    # Asked in the case the INDEX is written in, not the case that was typed.
    # to_tsvector lowercases, so every term in segments_vocab — and every word
    # ts_stat hands back — is lowercase. Asked about "HFCL" as the operator
    # typed it, this used to answer "the corpus does not have that", while
    # to_tsquery, which is case-insensitive, matched 119 segments for the very
    # same word. The spelling that was actually typed got dropped before it
    # was ever tried, and dropping it also took away the evidence its
    # near-spellings are judged against, so every one of those went too: a
    # capitalised term came back Exact-only. Devanagari and the other Indic
    # scripts have no case, so this only ever changes roman words.
    lowered = {w: w.lower() for w in words}
    probe = list(dict.fromkeys(lowered.values()))
    with db.reader():
        rows = db.query("SELECT term FROM segments_vocab WHERE term = ANY(%s)",
                        [probe])
        found = {r["term"] for r in rows}
        missing = [w for w in probe if w not in found]
        if missing:
            # ts_stat takes a query as TEXT, so the watermark is inlined — it
            # is an integer read from our own table, never user input.
            high = db.vocab_watermark()
            rows = db.query(
                "SELECT word FROM ts_stat(%s) WHERE word = ANY(%s)",
                [f"SELECT tsv FROM segments WHERE id > {int(high)}", missing])
            found |= {r["word"] for r in rows}
    return {w: (lo in found) for w, lo in lowered.items()}


def _variant_hits(variant):
    """Does this one spelling appear as a complete word anywhere?

    Single-word callers only; multi-word spellings go through _near_exprs,
    which needs adjacency rather than mere presence.
    """
    toks = [t for t in tsquery._SPLIT_RE.split(variant or "") if t]
    if not toks:
        return False
    have = _corpus_has(toks)
    return all(have.get(t) for t in toks)


# How closely a matched spelling reads as the thing that was typed. One term
# resolves to many spellings and they are NOT equally what was asked for:
# "ITR" reaches आईटीआर — the initialism, which reads back as "ITR" — and also
# इत्र, an unrelated Hindi word (perfume) that the beam proposes for the same
# letters. Ordered by air time alone, yesterday's इत्र sat above last week's
# आईटीआर and the exact matches were three pages down.
#
# The test is a ROUND TRIP: read each matched spelling back into English and
# compare it with the query. That reading is the same one the row already
# shows under "Matched:", so the order is visible on screen — a row tagged
# "आईटीआर ITR" outranks one tagged "इत्र itra" for the reason printed on it.
#
# Nothing here is per-language: it asks the transliterator the question the
# operator would ask, in whichever script the corpus happens to be in. A
# native-script query skips the service entirely and compares phonetic forms,
# which is the same question asked locally.
BAND_EXACT, BAND_CLOSE, BAND_OTHER = 0, 1, 2

# Percent similarity between a spelling's reading and the query below which
# the spelling is a different word rather than a variant of the same one.
# 85 is search_resolve's own fuzzy floor: इत्र/"itra" and इतर/"itar" clear it
# against "itr" (85.7) and rank as close, while ईटीआर/"ETR" and एटीआर/"ATR"
# (66.7) fall to the bottom where beam noise belongs.
CLOSE_MIN_SCORE = float(os.environ.get("SEARCH_CLOSE_MIN_SCORE", "85"))

# How many languages' spellings are read back to decide the order, biggest
# corpus first. 0 means all of them.
#
# It used to be 2, and that was not merely a budget — a language past the cut
# got a flat BAND_CLOSE, which is BELOW every band-0 row. On this archive Hindi
# and English take both slots, so the seven other languages could never reach
# the first band: a search for "police" put their 1,185 segments behind 3,469
# band-0 ones, around page 347, and the operator reported that the search
# "only works for Hindi and English". It was ranking by corpus size and calling
# the result relevance.
#
# It is affordable now because _beam_ranks answers for free whatever the
# forward beam already spelled, so the round trip is left with the handful of
# spellings that came from somewhere else.
RANK_MAX_LANGS = int(os.environ.get("SEARCH_RANK_MAX_LANGS", "0"))

# How deep in the forward beam a spelling still reads as the word that was
# typed. Measured on "police": every language's real spelling is in the top 3
# (पुलिस #3, ਪੁਲਿਸ #1, ಪೊಲೀಸ್ #3, পুলিশ #2, પોલીસ #1) while the nearest wrong
# word — पॉलिसी, "policy", 1,981 segments — is not in the beam at all, so the
# boundary separates them with room to spare.
BEAM_EXACT_RANK = int(os.environ.get("SEARCH_BEAM_EXACT_RANK", "3"))

# Query length at or below which the beam earns NO free pass and every
# spelling must read back as the query to reach the exact tab.
#
# The pass exists for पुलिस — rank 2, 99,701 segments, reads back "pulis"
# (55%) — so it cannot simply be tightened. But a three-letter query
# exhausts the plausible spellings in a position or two and the beam then
# emits ordinary short words of the language: "ola" ranks ओल — 3,511
# segments of the ASR mishearing English "all"/"old" — SECOND, and the tab
# an operator opens first is the one that says "exact".
#
# It costs nothing, and that is the point: measured on ola, jio, oyo, zee,
# tata, bank, modi and uber, every rank-0 Hindi spelling reads back at 100,
# so the round trip admits all of them unaided. The pass was only ever
# carrying the rank-1 and rank-2 entries, which at this length are a
# different word.
SHORT_BEAM_LEN = int(os.environ.get("SEARCH_SHORT_BEAM_LEN", "4"))


def _fold_roman(s):
    """Compare readings on letters alone — case, spaces and punctuation are
    not part of what a word says ("आई टी आर" reads "ITR", so does "आईटीआर")."""
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def _band(top_score, best_score=None):
    """Band from a spelling's BEST reading and its top-ranked one.

    Exact is reserved for the reading the model put FIRST, and that ranking is
    the whole discriminator: "itr" is the beam's second reading of इत्र and its
    first of आईटीआर, so only the second of those is what the operator typed.

    Close then admits a match anywhere in the beam, which is what keeps a
    genuine hit in another language off the bottom of the page — Gujarati
    મોદી reads "modee" first and only later "modi", and it is still Modi.
    """
    if top_score >= 100:
        return BAND_EXACT
    best = top_score if best_score is None else max(top_score, best_score)
    return BAND_CLOSE if best >= CLOSE_MIN_SCORE else BAND_OTHER


def _beam_ranks(term):
    """{(language, spelling): rank} from the FORWARD transliteration of `term`.

    The en->indic beam is the model answering "how is this word written?", and
    its top answers are that word by construction. Reading a spelling BACK asks
    a different question, and for a loanword whose ENGLISH spelling is not
    phonetic it gets a true answer to the wrong one: पुलिस — 19,088 segments,
    the way this corpus writes "police" — reads back "pulis" (54.5%) and its
    best alternative "pulice" scores 83.3%, just under CLOSE_MIN_SCORE. The
    dominant spelling of the searched word therefore ranked below every
    English row.

    Deliberately NOT used for acronyms, and that exclusion is why this is an
    additional signal rather than a replacement. For "itr" the beam's FIRST
    Hindi answer is इत्र (perfume) and the real आईटीआर is not in the beam at
    all — it comes from acronym_index, and only the round trip recognises it.
    Beam rank answers "is this how the word is spelled"; the round trip answers
    "is this the word at all". Each is wrong exactly where the other is right,
    and `is_acronym` is the line between them because an acronym's true
    spelling is looked up rather than generated.

    KEYED BY LANGUAGE, and that is load-bearing. Nine of the transcribable
    languages write Devanagari, so a rank earned in one of them used to vouch
    for the spelling everywhere: "ola" put एल — the letter name L, Maithili's
    FOURTEENTH reading — into the Hindi results, where it matched 23,535
    segments of "डी एल एफ" and "एल के". Maithili holds 1,107 segments and so
    survives _present_languages; the spelling it contributed was then searched
    against Hindi's 2.1 million. A rank only says "this is how THIS language
    writes the word", so it is only allowed to speak for that language.

    Free: variants_for is memoised in-process and in translit_cache, so this is
    a dictionary walk over an answer the search already fetched.
    """
    if not term or not term.isascii():
        return {}
    if any(translit_letters.is_acronym(t) for t in term.split()):
        return {}
    try:
        vmap, _src = _roman_variant_map(term)
    except Exception:
        return {}          # ranking is an addition, never a gate
    ranks = {}
    for lang, spellings in vmap.items():
        for i, v in enumerate(spellings):
            if i < ranks.get((lang, v), 1 << 30):
                ranks[(lang, v)] = i
    return ranks


def _translated_forms(term):
    """Every spelling that is a TRANSLATION of `term`, in any language.

    Banded apart from the transliterations because the round trip cannot judge
    them: इस्तीफा is the right answer for "resign" and reads back "istifa",
    33% — the score of an unrelated word. It has to be exempt from the reading
    test rather than scored leniently, because leniency is exactly what let
    the junk in.

    Today they pass only by accident of list position. translate output is
    appended after the transliterations, so इस्तीफा lands at index 1 of Dogri's
    three-form list and ranks EXACT, while राजीनामा lands at index 38 of
    Marathi's forty-three and ranks CLOSE — the same kind of word, banded
    differently by how many spellings an unrelated language happened to emit.

    SYNONYMS COUNT TOO, and forgetting them was measured: scoring जवान (6,709
    segments), सिपाही, पुलिसकर्मी and पुलिस बल by how they READ demoted every
    one of them out of a search for "police", and सैलाब — 10,948 segments, the
    other Hindi word for flood — out of "flood". They reach the variant list
    through synonyms.expand, which transliterate calls on the translations,
    so transliterate is where the two sources are known apart.
    """
    try:
        return transliterate.semantic_forms(term)
    except Exception:
        return {}, {}      # translation is an addition, never a gate


def _by_corpus_size(variants):
    """Spellings ordered by how much of the archive their language holds.

    Roman spellings lead — that is what was typed. Then the native scripts in
    corpus order, so a Hindi archive reports Hindi first and the languages with
    a few hundred segments come last instead of first-by-alphabet.
    """
    counts = suggest.lang_segments()
    return sorted(dict.fromkeys(variants),
                  key=lambda v: -counts.get(suggest.script_lang(v) or "", 1 << 62))


def _variant_bands(term, variants, why=None):
    """{variant: band} for the spellings `term` matched, best band = 0.

    Pass `why` (a dict) to have the REASON recorded alongside, as
    {variant: {"reads": [...], "score": n, "why": "..."}}. The page shows it on
    the expanded-query chips, because a band is a verdict without an argument:
    an operator who sees ओल under a search for "ola" has no way to tell a bug
    from a spelling that reads "oll", and the answer is one romanize call the
    banding already made. Optional so the six other callers are untouched.
    """
    def _note(v, reads=None, score=None, note=""):
        if why is not None:
            why[v] = {"reads": list(reads or [])[:3],
                      "score": None if score is None else round(score, 1),
                      "why": note}
    if len(variants) < 2:
        # One spelling is its own order. Worth the check: reading a spelling
        # costs a model call, and a term the corpus writes exactly one way —
        # most native-script searches, and roman names like "kanodia" that the
        # transcript spells in roman too — never needs one.
        for v in variants:
            _note(v, note="the only spelling the corpus had")
        return {v: BAND_EXACT for v in variants}
    if suggest.script_lang(term):
        # Native-script query: both sides are already in one script, so the
        # comparison is local and free. phon() folds nukta and vowel length,
        # which is exactly the difference tier 2 exists to bridge — a typed
        # बाज़ार and the corpus's बाजार are the SAME word and both rank exact.
        anchor = matcher.phon(term)
        bands = {}
        for v in variants:
            s = 100.0 if v == term else fuzz.ratio(anchor, matcher.phon(v))
            _note(v, score=s, note="as typed" if v == term
                  else "same script, compared directly")
            bands[v] = _band(s)
        return bands

    anchor, out = _fold_roman(term), {}
    # What the beam spelled at the TOP of its own language is banded by where
    # it spelled it, which costs nothing and is the more reliable answer for
    # ordinary words. Everything else — the beam's tail, fuzzy candidates,
    # inflections, acronym_index spellings — falls through to the round trip.
    #
    # The tail used to be waved through at BAND_CLOSE without being read back
    # at all, and that was the whole defect behind "ola": एल scored 33% and
    # ఎలా 57% against the query, both below CLOSE_MIN_SCORE, and neither was
    # ever measured. A beam rank of 14 is not evidence that a spelling is the
    # word — for a three-letter query the beam exhausts the plausible spellings
    # within a few positions and then just emits short words of the language.
    # So 57,000 segments of Marathi "आला" (came), the letter name एल and Telugu
    # "ఇలా" (like this) ranked at or above the 471 segments that say ओला, and
    # आला led the EXACT tab. Scoring the tail costs nothing extra: these are
    # the same languages the round trip was already reading for.
    ranks = _beam_ranks(term)
    translated = _translated_forms(term)
    # A form that came from MEANING is an exact answer, not a near one. The
    # operator's decision, 2026-09-09: searching "renewable" must put the
    # Kannada ನವೀಕರಿಸಬಹುದಾದ in the FIRST tab, not the second — the word is
    # what they were looking for, and the tab that says "exact" is the one
    # they read. Same for बाढ़ under "flood" (39,196 segments, previously
    # second tab) and इस्तीफा under "resign".
    #
    # Gated on the archive actually holding the language, and that gate is
    # what makes the promotion safe. IndicTrans2 returns a full phrase AND a
    # bare stem for some languages, and the stem is frequently a different
    # word: "renewable" comes back from DOGRI as ['नवीनीकरण योग्य',
    # 'नवीनीकरण'], and the stem alone means renovation — 77 segments of
    # "रजिस्ट्रेशन का नवीनीकरण" and "नवीनीकरण फीस", none of them about energy.
    # There is no Dogri in the archive, so the gate drops it; without the gate
    # this promotion would have carried it to the top of the tab.
    rank_cut = BEAM_EXACT_RANK if len(anchor) > SHORT_BEAM_LEN else 0
    by_lang = {}
    keep = _present_languages()
    translated, synonymous = translated
    for v in variants:
        if v in synonymous and v not in translated:
            # Two hops from the query, and the second one drifts — band these
            # where they already sat rather than promoting them with the
            # translations. Measured: promoting them put ગાંધી (521 segments)
            # in the exact tab for "modi" and आर्द्र ("moist") in it for "ola".
            out[v] = BAND_CLOSE
            _note(v, note="synonym via %s — two hops from what you typed"
                  % ", ".join(sorted(synonymous[v])))
            continue
        if v in translated:
            # ...but only a language the archive HOLDS may put a translation in
            # the exact tab. _term_variants deliberately re-admits translations
            # from absent languages, because the label is a model artifact and
            # the word can still be real (नवीकरणीय came back under Nepali and
            # matched Marathi). Re-admitting them to be SEARCHED is right;
            # letting them lead the exact tab is not.
            here = not keep or (translated[v] & keep)
            langs = ", ".join(sorted(translated[v]))
            if here:
                out[v] = BAND_EXACT
                note = "translation (%s)" % langs
                # A word is often BOTH the translation and the top
                # transliteration — ओला is Hindi for hail and the model's first
                # spelling of "ola" — and saying only the first leaves the chip
                # looking like a meaning-match when it is also a letter-match.
                # Free: the rank is already in hand, no reading is fetched.
                trank = ranks.get((suggest.script_lang(v), v))
                if trank is not None and trank < BEAM_EXACT_RANK:
                    note += ", and the model's #%d spelling" % (trank + 1)
                _note(v, note=note)
                continue
            # A translation from a language the archive lacks is not
            # DISQUALIFIED, only unvouched-for — so it FALLS THROUGH to the
            # ordinary spelling route below rather than being demoted here.
            # जेमिनी is the case: IndicTrans2 gives Hindi the ZODIAC sense
            # (मिथुन) and only Dogri and Sindhi return जेमिनी, so the gate
            # demoted the product's actual Hindi spelling — which is also the
            # model's #1 reading of "gemini" and belongs in the exact tab on
            # that ground alone. Returning early let the gate override a
            # stronger signal; the rank check below is that signal.
        # A transliteration, though, is a claim about SPELLING, and the beam
        # only gets to make it for the language it made it in — and on a short
        # query, not at all (see SHORT_BEAM_LEN).
        rank = ranks.get((suggest.script_lang(v), v), 1 << 30)
        if rank < rank_cut:
            out[v] = BAND_EXACT
            _note(v, note="the model's #%d spelling of this word" % (rank + 1))
            continue
        by_lang.setdefault(suggest.script_lang(v), []).append(v)

    # Rank where the results actually are. Reading a spelling back costs a call
    # to the model, and a roman term reaches spellings in every script the
    # archive contains — "hyderabad" matched 7 spellings across 6 languages, so
    # six round trips decided the order of rows that are ~99% Hindi. Languages
    # are taken in corpus order and the rest keep a neutral middle band: they
    # still sort above genuine misreadings, and they cost nothing.
    counts = suggest.lang_segments()
    ranked = sorted((l for l in by_lang if l is not None),
                    key=lambda l: -counts.get(l, 0))
    if RANK_MAX_LANGS:
        ranked = ranked[:RANK_MAX_LANGS]
    for lang in list(by_lang):
        if lang is not None and lang not in ranked:
            out.update({v: BAND_CLOSE for v in by_lang.pop(lang)})

    for lang, words in by_lang.items():
        if lang is None:
            # A roman variant is the query itself, matched against roman text
            # in the transcript — no reading needed to compare the two.
            for v in words:
                s = fuzz.ratio(anchor, _fold_roman(v))
                out[v] = _band(s)
                _note(v, reads=[v], score=s, note="roman, compared directly")
            continue
        readings, source = romanize.roman_map(words, lang)
        if source == "rule-based":
            # The service is down and the fallback is a mechanical letter-for-
            # letter reading, not a spelling — it cannot tell आईटीआर from इत्र.
            # Rank nothing rather than rank wrongly: the page falls back to
            # newest-first, which is what it did before this existed.
            out.update({v: BAND_EXACT for v in words})
            for v in words:
                _note(v, note="transliteration service down — not ranked")
            continue
        for v in words:
            reads = readings.get(v) or []
            scores = [fuzz.ratio(anchor, _fold_roman(f)) for f in reads]
            out[v] = _band(scores[0], max(scores)) if scores else BAND_OTHER
            _note(v, reads=reads, score=max(scores) if scores else 0.0,
                  note="read back")
    return out


class QueryPlan:
    """One search chip, resolved: an FTS5 expression plus what it asked for.

    `positive` are the leaves that put rows on screen — they drive both the
    highlighting and the ranking. `negative` are the leaves a NOT removed, kept
    separate because a word the query EXCLUDED must never be highlighted on a
    row, offered in the "Matched:" strip, or sent to the reading model.
    """
    __slots__ = ("expr", "positive", "negative", "variants", "excluded",
                 "source", "error", "top", "node", "resolved", "left_out")

    def __init__(self, expr="", positive=None, negative=None, variants=None,
                 excluded=None, source="indicxlit", error=None, top=None,
                 node=None, resolved=None, left_out=None):
        self.expr = expr
        self.positive = positive or []          # [(text, [variant, ...])]
        self.negative = negative or []
        self.variants = variants or []
        self.excluded = excluded or []
        self.source = source
        self.error = error
        self.top = top          # 'leaf' | 'or' | 'and' — drives the ranking
        # The parse tree and its per-leaf spellings, kept so a caller can
        # re-render the query against something other than the transcript —
        # which is what the Alerts page does with the keyword NAME.
        self.node = node
        self.resolved = resolved or {}
        # {spelling: why it went} for the leaves, so a boolean query can say
        # what it rejected the same way a single term does.
        self.left_out = left_out or {}


def _checked_leaf_variants(term, variants):
    """(kept, dropped) — one leaf of a boolean query, judged as the term it is.

    NEAR is deliberately off. A boolean expression is built by OR-ing each
    leaf's spellings and combining the leaves (query_parse.to_fts), and a
    loosened phrase never enters it — so probing for one would be paid for and
    thrown away, and those probes are the expensive kind.

    A leaf whose spellings are ALL junk keeps none of them, exactly as the same
    word typed alone would: SWFI finds nothing on its own and must not start
    finding things because something was AND-ed to it.
    """
    why = {}
    try:
        with _stage("leafcheck: bands"):
            _term_band_exprs_ex(term, variants, allow_near=False, why=why)
        if not why:
            return variants, {}
        with _stage("leafcheck: verify"):
            dropped, _near = spelling_check.verify(
                term, why,
                None if spelling_check.letters_only(term)
                else _beam_ranks(term.lower()))
    except Exception as e:
        # Unchecked beats broken: the leaf keeps every spelling, which is what
        # it did before this existed.
        print(f"[search] spelling check failed for leaf {term!r}: {e}",
              flush=True)
        return variants, {}
    if not dropped:
        return variants, {}
    return [v for v in variants if v not in dropped], dropped


def _plan_query(q, lenient=True):
    """Resolve one chip — plain word or boolean expression — into a QueryPlan.

    Every leaf goes through the SAME _term_variants the single-term path has
    always used, so `Tech Mahindra` inside an expression resolves exactly as it
    does alone. Each leaf's OR list is parenthesised by query_parse.to_fts, so
    a leaf's alternatives can never re-associate against a surrounding AND.

    Injection needs no guard here: _fts_query quotes every spelling and strips
    embedded quotes, so a corpus word that happens to read AND or ( can only
    ever be matched as text.
    """
    try:
        node = query_parse.parse(q, lenient=lenient)
    except query_parse.QueryError as e:
        return QueryPlan(error=str(e))
    if node is None:
        return QueryPlan(error="nothing to search for")

    resolved, source, left_out = {}, "indicxlit", {}
    searchable = {}   # leaf -> only the spellings the corpus holds
    # A leaf IS a term, so it gets the term's junk filter. The single-leaf path
    # runs that filter further down (on `anchor`), but a query with more than
    # one leaf never reached it — `boolean` switched the whole check off, since
    # `anchor` there is the raw chip text ("mahaveer jain and modi"), which is
    # not a term and cannot be checked against anything.
    #
    # The hole was the size of every and/or/not query. Measured: `modi` alone
    # rejects 55 spellings — ಮಾಡಿ (Kannada "do"), मादी, मदी, मूडी, मदि — and
    # `mahaveer jain and modi` admitted every one of them again, which is how a
    # Kannada sentence about doing something came back as a Modi result.
    #
    # Checking each leaf on its own is the same question the single-term path
    # asks, asked once per term instead of once per chip, so a leaf now matches
    # exactly what it matches when typed by itself.
    multi_leaf = len({leaf.text for leaf, _n in query_parse.walk_leaves(node)}) > 1
    for leaf, negated in query_parse.walk_leaves(node):
        if leaf.text in resolved:
            continue
        with _stage("term_variants (leaf)"):
            variants, src = _term_variants(leaf.text)
        if src == "rule-based":
            source = src
        if multi_leaf:
            variants, dropped = _checked_leaf_variants(leaf.text, variants)
            left_out.update(dropped)
        resolved[leaf.text] = variants
        # ...and the same leaf again, narrowed to the spellings the corpus
        # actually contains. See `searchable` below for why this is the only
        # list the FTS expression may be built from.
        with _stage("leaf: corpus-present spellings"):
            searchable[leaf.text] = _spelling_hits(variants)[0]

    def expand(text):
        # The EXPRESSION gets only spellings the corpus has; `resolved` keeps
        # every generated one because the page highlights against it.
        #
        # This is not a cap and loses nothing: a spelling absent from the
        # corpus matches no segment by definition, so dropping it from an OR
        # cannot drop a row. What it avoids is the planner giving up. Measured
        # on this archive, against the tsquery an AND of two names builds:
        #
        #     200 spellings   Bitmap Index Scan      0.3 s   40 rows
        #     600 spellings   Parallel Seq Scan     36.9 s   44 rows
        #    1200 spellings   Parallel Seq Scan     71.4 s   47 rows
        #
        # Past a few hundred alternatives Postgres abandons idx_segments_tsv
        # and sequentially scans all 5.4M segments, re-evaluating the whole
        # tsquery per row — 1.09M rows removed by filter, per worker. That
        # cliff was 81% of a cold boolean search (237 s of 291 s), and the
        # thousand extra spellings buying it were worth seven rows.
        #
        # The single-leaf path never had this problem because
        # `_term_band_exprs` builds its bands from `_spelling_hits` already;
        # only the boolean path emitted the unnarrowed set.
        return _fts_query(searchable.get(text) or [])

    try:
        expr = query_parse.to_fts(node, expand)
    except query_parse.QueryError as e:
        return QueryPlan(error=str(e), source=source)

    pos, neg = [], []
    for leaf, negated in query_parse.walk_leaves(node):
        (neg if negated else pos).append((leaf.text, resolved.get(leaf.text) or []))
    pos_v = list(dict.fromkeys(v for _t, vs in pos for v in vs))
    seen = set(pos_v)
    # A spelling on both sides stays visible: the row is on screen for a
    # positive reason, whatever else the query also said.
    neg_v = [v for v in dict.fromkeys(v for _t, vs in neg for v in vs)
             if v not in seen]
    top = ("or" if isinstance(node, query_parse.Or) else
           "and" if isinstance(node, query_parse.And) else "leaf")
    return QueryPlan(expr=expr, positive=pos, negative=neg,
                     variants=pos_v, excluded=neg_v, source=source, top=top,
                     node=node, resolved=resolved, left_out=left_out)


def _keyword_group_variants(root_ids):
    """{root_id: {keyword, parent: [...], child: [...], children: [...]}}.

    Stored spellings only. `keyword_variants` was filled by
    transliterate.variants_for when the keyword was created, so expanding a
    saved keyword asks the transliteration service NOTHING — which is what
    makes keyword search the fast path (see _keyword_band_exprs).

    The keyword's own text joins its spellings: keyword_variants holds only
    transliterations, and _term_variants prepends the typed term for the same
    reason — without it a roman keyword never matches roman transcript text,
    which is exactly the "Kanodia" case in a code-switched English segment.

    Not filtered on `enabled`: the operator picked this keyword deliberately,
    and a disabled keyword's spellings still answer "what did we used to watch
    for?" honestly.
    """
    ids = [str(i) for i in root_ids if str(i).strip()]
    if not ids:
        return {}
    ph = ",".join(["%s"] * len(ids))
    rows = db.query(
        f"""SELECT k.id, k.parent_id, k.keyword,
                   COALESCE(k.parent_id, k.id) AS root_id,
                   kv.language, kv.variant
            FROM keywords k
            LEFT JOIN keyword_variants kv ON kv.keyword_id = k.id
            WHERE k.id IN ({ph}) OR k.parent_id IN ({ph})""", ids + ids)
    keep = _present_languages()
    groups = {}
    for r in rows:
        g = groups.setdefault(r["root_id"], {
            "keyword": None, "parent": [], "child": [], "children": [],
            "_all": {}})
        is_root = not r["parent_id"]
        if is_root:
            g["keyword"] = r["keyword"]
        elif not any(c["id"] == r["id"] for c in g["children"]):
            g["children"].append({"id": r["id"], "keyword": r["keyword"]})
        # The keyword text itself, then its spellings. Language-filtered like
        # a typed term, with the same fallback: if the filter empties a
        # keyword's list, keep it unfiltered rather than making it unsearchable.
        bucket = "parent" if is_root else "child"
        g["_all"].setdefault((r["id"], bucket), {"text": r["keyword"],
                                                 "kept": [], "all": []})
        slot = g["_all"][(r["id"], bucket)]
        if r["variant"]:
            slot["all"].append(r["variant"])
            if not keep or r["language"] in keep:
                slot["kept"].append(r["variant"])
    for g in groups.values():
        for (_kid, bucket), slot in g["_all"].items():
            g[bucket].extend([slot["text"]] + (slot["kept"] or slot["all"]))
        g["parent"] = list(dict.fromkeys(g["parent"]))
        g["child"] = list(dict.fromkeys(g["child"]))
        g.pop("_all")
    return groups


def _band_pairs_to_sql(pairs):
    """[(band, fts_expr)] -> (cte_sql, params) selecting each segment ONCE at
    its best band.

    Nothing crosses into Python. Previously every matching id was pulled into a
    Python set, merged, re-serialised as a JSON object and handed back to
    SQLite via json_each — measured at 375k segments that is 365 KB of JSON for
    one broad query, and it is strictly linear, so at millions of rows a common
    word means megabytes built per request per page, plus a sort over the whole
    match set to show ten rows.

    MIN(band) is the same "best band wins" rule the Python merge applied, moved
    to where the data already is.
    """
    parts = " UNION ALL ".join(
        "SELECT id, %s AS band FROM segments "
        "WHERE tsv @@ to_tsquery('hindi_fts', %s)"
        for _ in pairs)
    params = []
    for band, expr in pairs:
        params.extend([band, expr])
    return (f"WITH matched(id, band) AS ("
            f"  SELECT id, MIN(band) AS band FROM ({parts}) u GROUP BY id)"), params


def _keyword_band_exprs(groups):
    """[(band, fts_expr)] for saved keywords — parent above sub-keywords."""
    parent_vs, child_vs = [], []
    for g in groups.values():
        parent_vs.extend(g["parent"])
        child_vs.extend(g["child"])
    parent_vs = list(dict.fromkeys(parent_vs))
    # Subtracted up front so band 0 wins deterministically rather than by
    # iteration order: a spelling shared by a parent and one of its
    # sub-keywords is the parent's.
    seen = set(parent_vs)
    child_vs = [v for v in dict.fromkeys(child_vs) if v not in seen]
    out = []
    if parent_vs:
        out.append((BAND_EXACT, _fts_query(parent_vs)))
    if child_vs:
        out.append((BAND_CLOSE, _fts_query(child_vs)))
    return [(b, e) for b, e in out if e]


# Words allowed between the parts of a multi-word spelling, and how many such
# spellings to try. A name is written with things inside it — a middle name, a
# patronymic, an honorific — and the corpus proves it: ज्योतिरादित्य सिंधिया
# is one segment, while ज्योतिरादित्य माधव राव सिंधिया is two more that a
# strict phrase can never reach. Three covers "माधव राव" and "जी"; more starts
# joining sentences that merely mention both words.
NEAR_GAP = 3
MAX_NEAR_EXPRS = 12

# Shortest word a loosened spelling may be built from. Letting the parts of a
# name drift apart is safe because the parts are words; doing the same to a
# spelled-out initialism is not, because its parts are syllables — एन एच ए आई
# as a phrase is NHAI, and the same four tokens merely near each other is most
# of the language. Same cliff, and the same reason, as MIN_INFLECT_LEN.
MIN_NEAR_TOKEN = 3


def _near_query(variant):
    """The same words, not necessarily touching — 'ज्योतिरादित्य' near 'सिंधिया'."""
    toks = [t for t in variant.split() if t]
    if len(toks) < 2:
        return ""
    return tsquery.near(toks, NEAR_GAP)


def _near_exprs(variants, have=None):
    """[fts_expr] loosening the multi-word spellings whose words the corpus has.

    Every word is checked first and the loosened form only after, because a
    spelling whose parts do not appear at all cannot be separated by anything:
    ज्योतिर is in no segment, so none of the hundreds of variants built on it
    is worth a NEAR probe. That test costs one probe per distinct WORD, which
    is a fraction of what probing every multi-word spelling would.
    """
    multi = [v for v in variants
             if len(v.split()) >= 2
             and all(len(t) >= MIN_NEAR_TOKEN for t in v.split())]
    if not multi:
        return []
    present = dict(have or {})
    unknown = {t for v in multi for t in v.split() if t not in present}
    if unknown:
        present.update(_corpus_has(unknown))
    exprs = []
    for v in multi:
        if not all(present.get(t) for t in v.split()):
            continue
        expr = _near_query(v)
        if expr:
            exprs.append(expr)
    return _probe_exprs(exprs, MAX_NEAR_EXPRS)


# How many existence probes run at once. A NEAR probe is the expensive shape
# of FTS question: two words the corpus HAS, asked whether they ever appear
# near each other. When the answer is no, Postgres has to walk every segment
# holding both to prove it — measured at 158 ms each on this archive, against
# ~5 ms for one that hits. A phrase term asks it dozens of times and was
# waiting for each in turn, which is where 8 of "bharat forge"'s 12 seconds
# went. The probes are independent read-only questions, so they are asked
# together instead; the answers are identical, only the waiting is shared.
NEAR_PROBE_PARALLEL = int(os.environ.get("SEARCH_NEAR_PARALLEL", "4"))


def _probe_exprs(exprs, limit):
    """Which of these FTS expressions match anything — first `limit` of them.

    Order is preserved and the cap still means what it did: probing runs in
    waves and stops at the first wave that fills the quota, so a term whose
    early candidates all hit pays for no more than the old code did, and one
    whose candidates mostly miss pays for them a wave at a time instead of
    singly.
    """
    def hit(expr):
        try:
            return bool(db.query("SELECT id FROM segments "
                                 "WHERE tsv @@ to_tsquery('hindi_fts', %s) "
                                 "LIMIT 1", [expr]))
        except Exception:
            return False

    out = []
    width = max(1, NEAR_PROBE_PARALLEL)
    for i in range(0, len(exprs), width):
        wave = exprs[i:i + width]
        if width == 1 or len(wave) == 1:
            results = [hit(e) for e in wave]
        else:
            # A worker thread opens its own connection: db.reader()'s is
            # thread-local, so nothing is shared and no caller's transaction
            # is touched.
            with ThreadPoolExecutor(max_workers=len(wave)) as pool:
                results = list(pool.map(hit, wave))
        for expr, ok in zip(wave, results):
            if ok:
                out.append(expr)
            if len(out) >= limit:
                return out
    return out


# Phrase-probe answers, remembered for the span of ONE resolution.
#
# `_spelling_hits` is called from four places while a single search resolves —
# once per leaf in `_plan_query`, again inside every `_term_band_exprs_ex`, and
# again from `_extra_band_exprs` — over candidate lists that overlap heavily.
# Each call re-probed every multi-word spelling it was handed. Measured on
# `narendra modi`: 165 of its 846 spellings are probe-worthy and 387 probes
# ran, at ~30 ms each while ingest shares the database.
#
# Scoped to the resolution rather than given a TTL, deliberately. Whether the
# corpus holds a spelling genuinely changes as ingest writes, and a cache with
# a clock would have to decide how wrong it is willing to be. Within one
# resolution there is no such question: the code already builds a single FTS
# expression from these answers, so it has always assumed they are stable for
# exactly this span. The memo makes that assumption explicit and cheap instead
# of paying to re-confirm it. It is reset on the way out, so nothing survives
# the request.
_probe_memo = contextvars.ContextVar("search_probe_memo", default=None)


@contextlib.contextmanager
def _probe_scope():
    """Memoise corpus-presence probes for one resolution."""
    token = _probe_memo.set({})
    try:
        yield
    finally:
        _probe_memo.reset(token)


def _spelling_hits(variants):
    """Which of these spellings the corpus actually contains.

    One batched presence lookup for every WORD across every candidate, then a
    phrase probe only for the multi-word spellings whose words all exist —
    presence is necessary but not sufficient for those, and the probe is what
    makes it exact. That is a handful of probes instead of one per candidate.

    Probes are answered from `_probe_scope`'s memo when one is open, so a
    spelling asked about by two call sites costs one round trip, not two.
    """
    toks = {t for v in variants for t in tsquery._SPLIT_RE.split(v) if t}
    with _stage("corpus_has (vocab)"):
        have = _corpus_has(toks)
    memo = _probe_memo.get()
    matched = []
    for v in variants:
        ts = [t for t in tsquery._SPLIT_RE.split(v) if t]
        if not ts or not all(have.get(t) for t in ts):
            continue
        if len(ts) == 1:
            matched.append(v)
            continue
        if memo is not None and v in memo:
            if memo[v]:
                matched.append(v)
            continue
        expr = tsquery.phrase(v)
        with _stage("phrase probes"):
            hit = bool(expr and db.query(
                "SELECT id FROM segments "
                "WHERE tsv @@ to_tsquery('hindi_fts', %s) LIMIT 1", [expr]))
        if memo is not None:
            memo[v] = hit
        if hit:
            matched.append(v)
    return matched, have


def _term_band_exprs(term, variants, allow_near=True):
    """[(band, fts_expr)] for one typed term, from the roman round-trip.

    `allow_near=False` for tier-3 spellings. NEAR is a loosening applied to a
    spelling the corpus is known to use; a fuzzy candidate is already a guess
    at WHICH word was meant, and letting the two compound is how a search for
    "tarvinder singh" reached a segment reading "सिंह है रविंद्र" — one edit
    away from the name, two tokens apart, in the other order. A fuzzy phrase
    has to be adjacent to count.
    """
    return _term_band_exprs_ex(term, variants, allow_near)[0]


def _term_band_exprs_ex(term, variants, allow_near=True, why=None, near_out=None):
    """(pairs, matched) — the same, plus WHICH spellings the corpus contained.

    The caller needs the second half to decide where to look for further
    spellings: the languages a term matched in are the languages its other
    spellings will be in, and fuzzing the rest of the archive's scripts on the
    strength of a Hindi hit is work with no possible result.

    `near_out`, when given, collects the loosened NEAR expressions, so a caller
    that rebuilds the pairs from `why` can put them back.
    """
    with _stage("spelling_hits"):
        matched, have = _spelling_hits(variants)
    with _stage("near_exprs"):
        near = _near_exprs(variants, have) if allow_near else []
    if near_out is not None:
        near_out.extend(near)
    if not matched and not near:
        return [], matched
    with _stage("banding (read back)"):
        bands = _variant_bands(term, matched, why) if matched else {}
    if why is not None:
        for v in matched:
            why.setdefault(v, {})["band"] = bands.get(v, BAND_OTHER)
    out = []
    for band in (BAND_EXACT, BAND_CLOSE, BAND_OTHER):
        group = [v for v in matched if bands.get(v, BAND_OTHER) == band]
        if group:
            expr = _fts_query(group)
            if expr:
                out.append((band, expr))
    # Bottom band whatever the spelling reads as: the words being adjacent is
    # a stronger reason to show a row than their merely being in the same
    # sentence, and a segment reached both ways keeps the better band anyway.
    if near:
        out.append((BAND_OTHER, tsquery.or_(near)))
    return out, matched


def _boolean_band_exprs(plan):
    """[(band, fts_expr)] for a boolean expression.

    Every fragment is intersected with the WHOLE expression, so a leaf's band
    can only ever describe a row the query actually returns — `a NOT b` must
    not admit a row through a's band that b removed. The whole expression is
    also emitted at the bottom band as a safety net, so a matching row that no
    leaf band claimed still appears.
    """
    if not plan.expr:
        return []
    if len(plan.positive) == 1 and not plan.negative:
        return _term_band_exprs(*plan.positive[0])
    # Cheap mode, and it is a latency guarantee rather than a shortcut: reading
    # a spelling back costs a model call, and "which spelling matched, how
    # exactly" only differs between rows under a top-level OR. Under AND every
    # result contains every term by construction.
    if plan.top != "or":
        return [(BAND_EXACT, plan.expr)]
    out = []
    for text, variants in plan.positive:
        for band, expr in _term_band_exprs(text, variants):
            out.append((band, tsquery.and_([expr, plan.expr])))
    out.append((BAND_OTHER, plan.expr))
    return out


# Resolving a term is the expensive half of a search and none of it depends on
# which page is being asked for: the beam calls, one FTS probe per spelling
# (1273 of them for "jyotir aditya scindia"), the vocabulary scans and the
# round-trip readings all produce the same expressions every time. Paging
# through results used to pay for all of it again per page, which is why the
# second page took as long as the first — and why the page had to wait for the
# whole thing before showing anything.
#
# Held in the process rather than in SQLite: the values are a handful of small
# strings, they are worthless after a restart (the caches underneath them are
# durable already), and a search must never wait on a writer.
SEARCH_RESOLVE_TTL_SEC = float(os.environ.get("SEARCH_RESOLVE_TTL_SEC", "300"))
SEARCH_RESOLVE_MAX = 256
# How old a resolution may be and still be SERVED while a fresh one is
# computed behind the caller — see _resolve_cached_ex. Capped by the TTL
# above, which is the point at which the entry is dropped outright; set this
# lower to trade the latency win back for freshness, or to 0 to restore the
# old behaviour of recomputing the moment ingest moves the stamp.
SEARCH_RESOLVE_STALE_SEC = float(
    os.environ.get("SEARCH_RESOLVE_STALE_SEC", str(SEARCH_RESOLVE_TTL_SEC)))
# Keys being recomputed right now, so a stale entry starts ONE refresh however
# many requests arrive while it runs.
_resolve_refreshing = set()
# When each key was last refreshed behind a caller, so a term searched
# repeatedly does not start a recomputation every time.
_resolve_refreshed_at = {}
# Seconds of staleness before serving an entry ALSO recomputes it behind the
# caller. 0 disables that, and 0 is the default — which is worth explaining,
# because "refresh behind the caller" is the obvious design and it was measured
# to be wrong HERE.
#
# This process is not just a web server: it holds the GPU worker pool and
# ingest as well, so a background refresh is a CPU-heavy Python thread
# contending for one GIL with the request that started it. Measured 2026-09-22,
# refreshing on every stale hit: the resolution returned from cache in 0.00 s
# and the REQUEST still took 29.9 s, because its own refresh ran alongside it.
# The refresh was not making that search correct — the answer had already been
# handed back — it was only making it slow.
#
# So staleness is bounded by SEARCH_RESOLVE_TTL_SEC instead: an entry serves
# for up to five minutes and is then dropped, and the next search recomputes it
# in the foreground where the operator can at least see what they are waiting
# for. That is the same rule `_result_cache` has always used. Set this to a
# positive number on a machine where the dashboard does NOT share a process
# with transcription, where the trade comes out the other way.
SEARCH_RESOLVE_REFRESH_SEC = float(
    os.environ.get("SEARCH_RESOLVE_REFRESH_SEC", "0"))
# At most one resolution recomputed in the background at a time, process-wide.
# Per-key dedup is not enough: an operator working through several terms can
# leave three or four refreshes running at once, and they compete with each
# other and with the GPU workers for the same interpreter.
_resolve_refresh_lock = threading.Semaphore(1)

_resolve_cache = {}
_cache_lock = threading.Lock()


def _cache_get(store, key, follow_corpus=True):
    """A stored value, or None if it expired or the corpus moved under it.

    `follow_corpus` is the difference between a cache of what a term MEANS and
    a cache of what a search FOUND. The first must notice new transcripts, or
    a spelling stays unmatchable after the segment proving it arrived. The
    second must not: a materialised result set is a snapshot, and rebuilding
    it under an operator who is scrolling would renumber every row after the
    one they are reading, so batches would repeat and skip. Its staleness is
    bounded by the TTL, and any new search re-materialises.
    """
    now = time.time()
    with _cache_lock:
        got = store.get(key)
        if not got:
            return None
        expires, stamp, payload = got
        if expires < now or (follow_corpus and stamp != suggest.vocab_stamp()):
            store.pop(key, None)
            return None
        return payload


def _cache_put(store, key, payload, cap):
    with _cache_lock:
        if len(store) >= cap:
            now = time.time()
            for k, (expires, _s, _p) in list(store.items()):
                if expires < now:
                    store.pop(k, None)
            while len(store) >= cap:
                store.pop(next(iter(store)))
        store[key] = (time.time() + SEARCH_RESOLVE_TTL_SEC,
                      suggest.vocab_stamp(), payload)


def _resolve_cached_ex(key, follow_corpus=True):
    """(payload, stale) — a stored resolution, WITHOUT discarding a stale one.

    `_cache_get` answers "is this still exactly right?" and throws the entry
    away when it is not. For a resolution that is too strict to be useful:
    the stamp is (COUNT(*), MAX(id)) over segments, ingest moves it every few
    seconds, and the answer it discards took ~49 s to compute. Measured
    2026-09-21 on `narendra modi` — 1.42 s served from cache, 49.08 s when the
    stamp had moved, and it had moved after a 70-second gap every time.

    So a stale entry is RETURNED and refreshed behind the caller instead. The
    three sibling indexes already work this way and for the same reason —
    `search_resolve._phon_data` ("a STALE index is served while a fresh one
    builds behind it"), `search_resolve._roman_index`, and
    `acronym_index.readings` ("ingest moves that stamp continuously"). This
    cache was the only one still paying full price for a corpus that had grown
    by a few hundred segments out of six million.

    What staleness costs is bounded and one-directional: a spelling that
    arrived since the entry was stored is not searched until the refresh lands
    — seconds later, since serving a stale answer starts one. It cannot return
    a WRONG row, because every spelling in the entry was proven to exist when
    it was stored and segments are not rewritten. `pinned` callers
    (`follow_corpus=False`) are unaffected; they never wanted freshness.
    """
    now = time.time()
    with _cache_lock:
        got = _resolve_cache.get(key)
        if not got:
            return None, False
        expires, stamp, payload = got
        if expires < now:
            _resolve_cache.pop(key, None)
            return None, False
        if not follow_corpus:
            return payload, False
        fresh = stamp == suggest.vocab_stamp()
        if fresh:
            return payload, False
        if now > expires - SEARCH_RESOLVE_TTL_SEC + SEARCH_RESOLVE_STALE_SEC:
            # Too old to serve even as a stale answer.
            _resolve_cache.pop(key, None)
            return None, False
        return payload, True


def _resolve_refresh_async(t, min_score, key, exclude):
    """Recompute one resolution in the background, at most once at a time.

    The guard matters more than it looks: without it, every request arriving
    while a stale entry is being refreshed starts its own refresh, and a term
    an operator is retrying is exactly the term several tabs are asking for at
    once — a 49-second computation, run five times in parallel, against the
    same database ingest is writing to.
    """
    now = time.time()
    with _cache_lock:
        if key in _resolve_refreshing:
            return
        last = _resolve_refreshed_at.get(key, 0.0)
        if now - last < SEARCH_RESOLVE_REFRESH_SEC:
            return          # recently refreshed; the stale answer will do
        _resolve_refreshing.add(key)
        _resolve_refreshed_at[key] = now

    def run():
        # Waits its turn rather than running immediately: nothing is waiting on
        # this thread, and the request that started it is.
        if not _resolve_refresh_lock.acquire(timeout=SEARCH_RESOLVE_REFRESH_SEC):
            with _cache_lock:
                _resolve_refreshing.discard(key)
            return
        try:
            with db.reader(), _probe_scope():
                _resolve_term_uncached(t, min_score, key, exclude)
        except Exception:
            pass            # a failed refresh leaves the stale entry in place
        finally:
            _resolve_refresh_lock.release()
            with _cache_lock:
                _resolve_refreshing.discard(key)
                if len(_resolve_refreshed_at) > SEARCH_RESOLVE_MAX * 2:
                    _resolve_refreshed_at.clear()

    threading.Thread(target=run, daemon=True).start()


def _resolve_store(key, payload):
    _cache_put(_resolve_cache, key, payload, SEARCH_RESOLVE_MAX)


# Matched segment ids to hold per search, in air-time order. Everything past
# this point is still COUNTED — the total and the band tallies are exact
# whatever the size — it simply cannot be paged to, which no operator can do
# anyway: 200k rows is two thousand batches of a hundred.
#
# Storage is two compact arrays rather than rows: at the cap that is 1.6 MB of
# ids and 200 KB of bands, against the ~100 MB a list of result dicts would
# cost, and the id is all a batch needs to fetch its rows by primary key.
SEARCH_MAX_MATERIALISED = int(os.environ.get("SEARCH_MAX_ROWS", "200000"))

# Largest batch the search page may ask for in one request. Bounds the JSON
# and the browser's layout work, not the database — see the page_size comment
# in api_search.
SEARCH_MAX_PAGE_SIZE = int(os.environ.get("SEARCH_MAX_PAGE_SIZE", "1000"))
SEARCH_RESULT_CACHE_MAX = 8

_result_cache = {}


# A word under discussion is in EVERY chunk while the discussion lasts, so a
# ten-minute segment about it returns thirty rows that say the same thing at
# twenty-second intervals — the operator scrolls past all of them to reach the
# next actual occurrence, and the browser lays out all of them to show it.
#
# So a channel yields at most one row per this many seconds: a hit closer than
# that to the row above it is FOLDED into it and reported as a count, never
# dropped silently. Anchored on the last row KEPT rather than on a wall-clock
# bucket, which is what makes the guarantee true at every boundary — no two
# rows shown for one channel are ever closer together than this.
#
# Per-channel, because two channels covering the same story are two facts.
# Per-band, because the bands are separate groups on screen and a fold across
# them would attach a distant spelling's hit to an exact one's row.
SEARCH_COLLAPSE_SEC = int(os.environ.get("SEARCH_COLLAPSE_SEC", "120"))


def _materialise(cte, cte_params, extra, params, collapse_sec=0):
    """(ids, bands, folds, band_counts, shown, matched) for a whole search.

    Building the match set is the entire cost of a search and it does not
    depend on which batch is wanted. Measured on this archive, a five-term OR
    matching 278k segments takes 1.9 s — and takes it identically whether the
    query then asks for ten rows or all of them, orders them or does not, or
    joins the tables or does not. The FTS scan and the GROUP BY that dedupes
    it ARE the query; everything downstream is free.

    So it happens once. Before this, a batch cost two of these passes — one to
    count and one to fetch — and every following batch paid both again, which
    is what made a common word feel like it was loading forever. Now the first
    batch pays one pass and every batch after it is a lookup by primary key.

    The cursor is walked rather than fetched: at a million matches, materialis-
    ing rows to throw all but a hundred away is how a search runs a server out
    of memory.

    `collapse_sec` folds a channel's consecutive hits (see SEARCH_COLLAPSE_SEC);
    0 shows every one. `shown` counts rows the table can display, `matched`
    every segment that matched — the two differ only by what was folded, and
    both are exact whatever the size.

    The air time comes back as an INTEGER epoch rather than being parsed here:
    at a million matched rows, strptime in this loop costs more than the query.

    EXTRACT straight off the timestamp, with no to_char() in between — the
    other air-time expressions render text because they are compared against
    TEXT columns or displayed, but this one is only ever sorted on.
    """
    sql = f"""{cte}
        SELECT m.id AS id, m.band AS band, sl.channel_slug AS ch,
               CAST(EXTRACT(EPOCH FROM ((sl.air_time)::timestamp
                    + make_interval(secs => trunc((seg.start_sec)::numeric)::int)))
                    AS BIGINT) AS ts
        FROM matched m
        JOIN segments seg ON seg.id = m.id
        JOIN slots sl ON sl.id = seg.slot_id WHERE TRUE{extra}
        ORDER BY m.band, ts DESC, seg.id DESC"""
    ids, bands = array("q"), array("b")
    folds = array("I")            # how many rows each kept row swallowed
    counts, shown, matched = {}, 0, 0
    last_ts, last_at = {}, {}     # (band, channel) -> ts / index of last kept
    con = db.get_con()
    try:
        for r in con.execute(sql, cte_params + params):
            matched += 1
            band = r["band"]
            if collapse_sec:
                key = (band, r["ch"])
                prev, ts = last_ts.get(key), r["ts"]
                # Times descend, so `prev - ts` is the gap back to the row
                # above. A NULL air time cannot be compared and is always kept.
                if (prev is not None and ts is not None
                        and prev - ts < collapse_sec):
                    at = last_at.get(key)
                    if at is not None and at < len(folds):
                        folds[at] += 1
                    continue
                last_ts[key] = ts
            counts[band] = counts.get(band, 0) + 1
            shown += 1
            if len(ids) < SEARCH_MAX_MATERIALISED:
                ids.append(r["id"])
                bands.append(band)
                folds.append(0)
                if collapse_sec:
                    last_at[(band, r["ch"])] = len(ids) - 1
    finally:
        con.close()
    return (ids, bands, folds, {str(b): c for b, c in counts.items()},
            shown, matched)


def _rows_for(ids, bands, folds, offset, limit):
    """The rows of one batch, in the order the match set put them.

    Fetched by primary key, so the cost is the size of the BATCH and not of
    the result set — the same hundred-row lookup on the first batch and the
    thousandth. SQLite returns them in whatever order it likes, so the slice's
    own order is reapplied here, along with each row's band.
    """
    want = ids[offset:offset + limit]
    if not want:
        return []
    band_of = dict(zip(want, bands[offset:offset + limit]))
    fold_of = dict(zip(want, folds[offset:offset + limit]))
    rows = db.query(f"""
        SELECT seg.id AS segment_id, seg.slot_id, seg.text, seg.corrected_text,
               seg.start_sec, seg.end_sec, sl.channel_slug, sl.language,
               sl.source_ref,
               to_char((sl.air_time)::timestamp + make_interval(secs => trunc((seg.start_sec)::numeric)::int), 'YYYY-MM-DD HH24:MI:SS') AS air_time
        FROM segments seg JOIN slots sl ON sl.id = seg.slot_id
        WHERE seg.id IN ({','.join(['%s'] * len(want))})""", list(want))
    by_id = {r["segment_id"]: r for r in rows}
    out = []
    for sid in want:
        r = by_id.get(sid)
        if r:                     # a segment purged mid-search simply drops
            out.append({**r, "match_band": band_of[sid],
                        "folded": fold_of.get(sid, 0)})
    return out


def _resolve_term(t, min_score, exclude=(), pinned=False):
    """{info, pairs, excluded, source} for one search chip.

    Ingest invalidates by way of the vocabulary stamp: new segments can make a
    spelling matchable that was not, and a cached "no such spelling" would
    outlive the transcript that disproved it.

    `pinned` suspends that for a CONTINUATION of a search already on screen —
    a band tab or the next batch of rows. Those are views of an answer the
    operator is already reading, not new questions, and re-resolving them is
    both slow and wrong: the tab counts were computed from the first answer,
    so a tab rebuilt against a corpus that grew two seconds ago can disagree
    with the number printed on the tab the operator just clicked.

    This is the rule `_result_cache` has always used (`follow_corpus=False`,
    "rebuilding it under an operator who is scrolling would renumber every
    row"); the resolve cache simply never got it. It matters because ingest
    writes constantly: the stamp is (COUNT(*), MAX(id)) over segments, so it
    moves every few seconds and took the resolution with it — measured
    2026-09-19, 459 segments landed during one 51 s search, and the band click
    after it paid the whole resolution again. A NEW query is never pinned, so
    freshness is unchanged for the only request that asks a new question.

    `exclude` is spellings never to use — the ones an operator removed from a
    saved keyword (matcher.resolve_plan). They are dropped before anything is
    probed or banded, so a removed spelling cannot come back through a near
    spelling or the anchored expansion either.
    """
    exclude = frozenset(exclude or ())
    key = (t, min_score, tuple(sorted(exclude)))
    cached, stale = _resolve_cached_ex(key, follow_corpus=not pinned)
    if cached is not None and not stale:
        with _stage("resolve: cache FRESH"):
            pass
        return cached
    if cached is not None:
        # Stale but usable: hand back the answer we have and recompute behind
        # the operator. See _resolve_cached_ex for why this is right rather
        # than merely fast.
        with _stage("resolve: cache STALE (refreshing behind)"):
            _resolve_refresh_async(t, min_score, key, exclude)
        return cached
    with _stage("resolve: cache MISS"):
        pass
    with db.reader(), _probe_scope():
        return _resolve_term_uncached(t, min_score, key, exclude)


def _resolve_term_uncached(t, min_score, key, exclude=frozenset()):
    """The body of _resolve_term, on one shared read connection.

    Resolution asks the FTS index whether each candidate spelling appears at
    all — 156 questions for `ambani`, 1,273 for `jyotir aditya scindia` — and
    they were one connection apiece. Ingest keeps a writer on the same file,
    so that per-question setup cost is exactly what grows when the machine is
    busy, which is when a search feels slowest.
    """
    # Sampled BEFORE resolution, not only after it. `roman_variants` is
    # consulted early, inside `_term_variants`, and gets whatever the roman
    # index holds at that instant — nothing, on the first search after a
    # restart. The `english_index` check at the bottom runs ~40 s later, by
    # which time the background build has finished and reports ready, so a
    # resolution missing every English spelling looked complete and was stored.
    # Harmless while proper nouns were never cached at all; once they were, the
    # thin answer stuck for the life of the entry — measured as `mahaveer jain`
    # returning 49 segments from cache against 51 on a fresh resolve, the two
    # missing ones being the English chunks that say "Mahavir Jain".
    roman_cold = search_resolve.roman_index_empty()
    plan = _plan_query(t)
    if plan.error:
        # A half-typed expression reaches here on every keystroke (the filter
        # bar debounces at 350 ms and submits what is in the box), so this is
        # reported in the body, not as a 4xx. A red "Search failed" for "NOT "
        # would be a lie about what went wrong.
        return {"info": {"term": t, "variants": [], "translit_source":
                         plan.source, "match_tier": "none", "match_score": 0.0,
                         "fuzzy_variants": [], "also_fuzzy": [],
                         "also_score": 0.0, "leaves": [],
                         "error": plan.error},
                "pairs": [], "excluded": [], "source": plan.source,
                "error": plan.error}

    why = {}
    boolean = len(plan.positive) > 1 or plan.negative
    # Tiers 1 and 2 are searched TOGETHER, not in sequence: the corpus holds
    # both spellings of many words, so stopping at the first exact hit for
    # बाज़ार would return its 3 segments and miss बाजार's 2159. Tier 3 is
    # different — a genuine fallback, reached only when the two of them found
    # nothing, so a term that matches real text is never diluted by
    # near-misses.
    # Rank and report against the parsed LEAF, not the raw chip. They differ
    # whenever lenient parsing dropped something — "modi AND" resolves to modi,
    # and ranking its spellings against the string "modi AND" scored every one
    # of them as a poor reading, so the same rows came back in a different and
    # worse order than "modi".
    anchor = plan.positive[0][0] if len(plan.positive) == 1 else t
    lang = suggest.script_lang(anchor)
    variants = [v for v in plan.variants if v not in exclude]
    matched, near_exprs = [], []
    if boolean:
        pairs = _boolean_band_exprs(plan)
    else:
        pairs, matched = _term_band_exprs_ex(anchor, variants, why=why,
                                             near_out=near_exprs)
    tier =("exact" if search_resolve.attested(anchor, lang) else "phonetic") \
        if pairs else "none"
    score, fuzzy = (100.0 if pairs else 0.0), []
    also, also_score = [], 0.0
    if not pairs and not boolean:
        for fanchor, alang in _fuzzy_anchors(anchor, variants):
            cands, cscore = search_resolve.fuzzy_variants(fanchor, alang, min_score)
            # `why` too, so these spellings carry a tab like every other one
            # and spelling_check can judge them.
            hits = (_term_band_exprs_ex(fanchor, cands, allow_near=False, why=why)[0]
                    if cands else [])
            if hits:
                pairs, fuzzy, score, tier = hits, cands, cscore, "fuzzy"
                variants = list(dict.fromkeys(variants + cands))
                break
    elif pairs and not boolean and FUZZY_ALSO:
        # An exact hit is not proof that the corpus spells the word only that
        # way. The ASR writes a name down several ways across a month of
        # broadcast — तरविन्द्र once, तरवंदर twice — and the beam produced the
        # first, so the search stopped there and the other two mentions were
        # unreachable by any spelling the operator could type.
        #
        # So the near spellings are searched TOO: Close when they read like
        # what was typed and the word that changed is not a short one, Distant
        # otherwise, never Exact (_extra_band_exprs). They used to be pinned to
        # Distant whatever they read as, which kept a near-identical misspelling
        # out of the tabs alerts count. Confined to the languages that actually
        # matched — a Hindi hit says nothing about where to look in Tamil — one
        # vocabulary scan per such language (~35 ms, warm).
        #
        # Every matched language, not the first one to find something: for
        # "cochin shipyard" Gujarati came first in the anchor list, found its
        # near spellings, and the loop stopped before it reached Hindi.
        langs = {sl for sl in (suggest.script_lang(v) for v in matched) if sl}
        known, done = set(variants), set()
        for fanchor, alang in _fuzzy_anchors(anchor, variants):
            if alang not in langs or alang in done:
                continue
            cands, cscore = search_resolve.fuzzy_variants(fanchor, alang, min_score)
            cands = [c for c in cands if c not in known and c not in exclude]
            hits = (_extra_band_exprs(
                        anchor, cands, lambda v, fa=fanchor: _swapped_long(fa, v),
                        why=why, note="a near spelling in the transcripts")
                     if cands else [])
            if hits:
                done.add(alang)
                known.update(cands)
                pairs = pairs + hits
                also = list(dict.fromkeys(also + cands))
                also_score = max(also_score, cscore)
                variants = list(dict.fromkeys(variants + cands))

    # Anchored phrase expansion. The tier above still misses the case where the
    # ASR writes one half of a name reliably and mangles the other: "गूगल
    # जेमिनी" is typed, the corpus holds गूगल correctly 1369 times and spells
    # Gemini 24 ways, and the typed phrase reaches 28 segments out of 219.
    # fuzzy_variants cannot rescue those — ranking the whole vocabulary by
    # similarity buries them (जमुनाई and जमुना never surface at all), which is
    # why lowering SEARCH_FUZZY_MIN_SCORE changes nothing here.
    #
    # search_resolve.anchored_variants asks the corpus which words it actually
    # puts beside the anchor instead, so the shaky half competes against ~300
    # neighbours rather than 22k vocabulary entries. Each phrase lands in the
    # tab its reading earns, like the near spellings above; what was typed
    # still sorts first. Measured 28 -> 219 segments, +0.5 ms warm. Off unless
    # SEARCH_ANCHORED=1.
    if not boolean and search_resolve.ANCHORED:
        known = set(variants)
        # A ROMAN query never reaches the corpus directly: script_lang("google
        # gemini") is None, so anchoring the typed string finds no vocabulary
        # and silently does nothing. That is the case operators actually type
        # — "google gemini" returned 98 segments where the Devanagari phrase
        # returned 161 — so seed from the transliterations instead, which are
        # already ranked best-first by the beam.
        seeds = []
        if lang and len(anchor.split()) > 1:
            seeds = [(anchor, lang)]
        else:
            # Seed from the spellings the corpus ACTUALLY contained, never from
            # raw `variants`: that list arrives in SCRIPT_RANGES order, so the
            # first entries for a roman term are Assamese and Bengali and the
            # first Hindi one is far down. Taking its head gave three Bengali
            # phrases, none of which anchor against a Hindi corpus — the
            # expansion silently did nothing and "google gemini" stayed at 98.
            # ...and take them in CORPUS-SIZE order, the same order the page
            # reports "searched as" in. `matched` arrives grouped by script,
            # and the group that leads is arbitrary — measured across eight
            # names, the first two matched spellings were Tamil, Telugu,
            # Punjabi or Gujarati for seven of them, and Hindi reached the cut
            # only for "elon musk". So a Hindi archive was seeding its anchored
            # expansion off languages holding a few hundred segments, and the
            # feature quietly did nothing on almost every query. Ordering by
            # how much of the archive a language actually holds puts the
            # spelling worth expanding first.
            for v in _by_corpus_size(matched):
                if len(v.split()) < 2:
                    continue
                vl = suggest.script_lang(v)
                if vl:
                    seeds.append((v, vl))
                if len(seeds) >= ANCHOR_SEEDS:
                    break
        aclose = {}
        for _seed, _sl in seeds:
            got, _a = search_resolve.anchored_variants_scored(_seed, _sl)
            for phrase, close in got:
                aclose[phrase] = aclose.get(phrase, False) or close
        aphrases = [p for p in aclose if p not in known and p not in exclude]
        # Close only when the swapped word itself is close; see
        # search_resolve.anchored_variants_scored and _extra_band_exprs.
        ahits = _extra_band_exprs(anchor, aphrases, lambda v: aclose.get(v, False),
                                  why=why, note="spelled this way beside the rest of the name") \
            if aphrases else []
        if ahits:
            pairs = pairs + ahits
            variants = list(dict.fromkeys(variants + aphrases))
            if not also:
                also = aphrases

    # Other words out of the Close and Distant tabs. Everything above collects
    # spellings that READ like the term, and for a short word most of those are
    # other words: है ("is", 2.1 million chunks) under NHAI, सभी ("all") under
    # SWFI, पॉलिसी ("policy") under police. spelling_check keeps the ones that
    # are the term — its own spelling in another script, a long name that reads
    # alike, or a spelling the term is said near far more often than chance —
    # and the tabs are rebuilt from those. Exact is never touched. Search and
    # alerts both come through here (matcher.resolve_plan).
    # A boolean query's leaves were already checked one by one in _plan_query,
    # which is where a leaf is still a term; what it rejected is reported the
    # same way a single term's rejects are.
    left_out, near_out, check_failed = dict(plan.left_out), set(), False
    if not boolean and pairs and (why or near_exprs):
        # A loosened phrase ("the same words, not necessarily touching") is only
        # the term when the words it loosens are the term's own Exact spelling.
        # Loosening a guess compounds two guesses — राम बोला ("Ram said") read
        # like "rambola", and "राम" a few words from "बोला" is "जय श्री राम बोलो".
        own = {_near_query(v) for v in variants
               if len(v.split()) >= 2
               and (v == anchor or (why.get(v) or {}).get("band") == BAND_EXACT)}
        near_out = {e for e in near_exprs if e not in own}
        try:
            left_out, near_checked = spelling_check.verify(
                anchor, why,
                None if spelling_check.letters_only(anchor)
                else _beam_ranks(anchor.lower()),
                [e for e in near_exprs if e in own])
            near_out |= near_checked
        except Exception as e:
            # Unchecked is served, not cached: the next search tries again.
            print(f"[search] spelling check failed for {t!r}: {e}", flush=True)
            check_failed = True
    # `not boolean`: a boolean query's expression is built from the leaves by
    # query_parse.to_fts and its leaves were already filtered before that
    # happened, so there is nothing here to rebuild — and rebuilding from
    # `why`, which a boolean query never fills, would throw the expression away
    # and return nothing at all.
    if not boolean and (left_out or near_out):
        kept = {v: w["band"] for v, w in why.items()
                if w.get("band") is not None and v not in left_out}
        rebuilt = []
        for band in (BAND_EXACT, BAND_CLOSE, BAND_OTHER):
            expr = _fts_query([v for v, b in kept.items() if b == band])
            if expr:
                rebuilt.append((band, expr))
        near_keep = [e for e in near_exprs if e not in near_out]
        if near_keep:
            rebuilt.append((BAND_OTHER, tsquery.or_(near_keep)))
        pairs = rebuilt
        for v in left_out:
            why.pop(v, None)
        matched = [v for v in matched if v not in left_out]
        also = [v for v in also if v not in left_out]
        fuzzy = [v for v in fuzzy if v not in left_out]
        variants = [v for v in variants if v not in left_out]
        if not pairs:
            tier = "none"

    out = {"info": {"term": t, "variants": variants,
                    # The spellings the corpus ACTUALLY contains, biggest
                    # language first — what the page reports as "Searched as".
                    # `variants` is everything generated and stays that way
                    # because highlighting needs it, but it arrives in
                    # SCRIPT_RANGES order (alphabetical by language), so its
                    # first 66 entries for "penthouse" are Assamese and Bengali
                    # and the first Hindi one is 67th. An operator reading the
                    # first ten concluded the search only spoke one language,
                    # and the one it appeared to speak holds 0.1% of the
                    # archive. Ordering the REPORT by corpus size says the true
                    # thing instead: nine languages were searched, and here are
                    # the spellings that exist, Hindi first.
                    "matched_variants": _by_corpus_size(matched),
                    # Why each of those landed where it did — see
                    # _variant_bands. Confined to the spellings the corpus
                    # actually held, so this is at most a few dozen entries.
                    "variant_why": why,
                    "translit_source": plan.source, "match_tier": tier,
                    "match_score": round(score, 1), "fuzzy_variants": fuzzy,
                    # Spellings searched UNDER an exact hit, not instead of
                    # one. Reported separately because the sentence the page
                    # writes about them is a different sentence.
                    "also_fuzzy": also, "also_score": round(also_score, 1),
                    # Spellings that read like the term but are other words,
                    # with the reason — see spelling_check. "failed" means the
                    # check could not run and nothing was left out.
                    "left_out": left_out,
                    "left_out_near_phrases": len(near_out),
                    # "building" for the ~30 s after a restart while the roman
                    # word index is filling: the answer holds no English
                    # spellings yet, so it is served but never kept.
                    "english_index": ("building" if search_resolve.roman_pending()
                                      else "ready"),
                    "spelling_check": "failed" if check_failed else "ok",
                    # The positive leaf texts, so the suggestion strip fuzzes
                    # real words instead of the whole expression.
                    "leaves": [txt for txt, _vs in plan.positive]},
           "pairs": pairs, "excluded": list(plan.excluded),
           "source": plan.source, "error": None}
    # A degraded resolution must not outlive the outage that caused it: the
    # rule-based speller produces different spellings, and caching them would
    # keep a search broken for five minutes after the service came back.
    #
    # A PENDING TRANSLATION is the same situation and needs the same rule.
    # translate.py answers a cold term with {} and fetches in the background,
    # so the first search for one resolves without its meaning-variants —
    # storing that would serve the incomplete answer for the whole TTL, and
    # the operator who searches again ten seconds later (because the first
    # result looked wrong) gets exactly the same wrong result. Measured on
    # `rain`: बारिश, 12,983 segments, missing from both searches.
    # `english_index` stays "building" during a refresh because that is what
    # the page reports, but it must NOT gate caching: see
    # search_resolve.roman_index_empty — on a live archive the index is
    # refreshing far more often than not, so gating on it stored almost
    # nothing. `roman_cold` is the real question, and it is narrower.
    incomplete = (any(translate.pending(txt) for txt, _vs in plan.positive)
                  or check_failed or roman_cold)
    if plan.source != "rule-based" and not incomplete:
        _resolve_store(key, out)
    return out


@bp.route("/api/dash/search")
def api_search():
    # The profile wraps the WHOLE request, so its total is the number the
    # operator waits for in the browser rather than a sum of parts that misses
    # whatever sits between them.
    with _profiled(" | ".join(request.args.getlist("q")) or "(saved keywords)"):
        return _api_search()


def _api_search():
    args = request.args
    terms = list(dict.fromkeys(t for t in (s.strip() for s in args.getlist("q")) if t))
    # Saved keywords, same wire format the Alerts page already uses: a root id
    # stands for its whole group.
    root_ids = [v for v in (args.get("keywords") or "").split(",") if v.strip()]
    if not terms and not root_ids:
        return jsonify({"total": 0, "page": 1, "rows": [], "variants": [],
                        "terms": [], "keywords": []})
    page = max(1, args.get("page", 1, type=int))
    # Ceiling of 1000, not 100. A batch is fetched by primary key out of a
    # match set that was already built, so its cost is the size of the batch
    # and nothing else — the thousandth row of a batch costs what the tenth
    # did. The old 100 was low enough to silently clamp the page's own
    # "1000" option down to a tenth of what it asked for.
    page_size = min(SEARCH_MAX_PAGE_SIZE,
                    max(1, args.get("page_size", 100, type=int)))
    # The results table appends rather than pages, so it asks by ROW, not by
    # page number: it can then keep the operator's batch size for the first
    # paint and pull the automatic continuation in far larger bites, without
    # the two having to divide into each other. `page` still works and still
    # means what it did.
    offset = args.get("offset", type=int)
    if offset is None or offset < 0:
        offset = (page - 1) * page_size

    # A CONTINUATION of the search already on screen rather than a new one: a
    # band tab, or the next batch of rows. The page sends `band` only once it
    # has an answer to filter and a non-zero offset only once it has rows, so
    # neither can be the first request of a query. Both pin the resolution —
    # see _resolve_term. The operator gets a fresh resolution by searching
    # again or reloading, which is exactly when they expect one.
    continuation = args.get("band") not in (None, "") or offset > 0

    # Fuzzy floor, as a percentage. Exposed per-request so an operator can
    # tighten a noisy term (min_score=90) without a restart.
    min_score = args.get("min_score", type=float) or search_resolve.MIN_SCORE

    # Fold a channel's consecutive hits into one row (SEARCH_COLLAPSE_SEC).
    # `collapse=0` turns it off and shows every matching segment; the page
    # offers that as a switch, because "why are there fewer rows than matches"
    # must always be answerable by looking at the same screen.
    collapse = args.get("collapse", type=int)
    collapse_sec = SEARCH_COLLAPSE_SEC if collapse is None else max(0, collapse)

    # OR semantics across terms: each chip resolves to its own segment set.
    # Each also carries a per-segment band saying how exactly that segment's
    # spelling reads as the term; a segment reached by two chips keeps the
    # better one, so the strongest reason to show a row decides its place.
    term_info, band_pairs, excluded = [], [], []
    translit_source = "indicxlit"
    query_error = None
    for t in terms:
        with _stage("resolve_term (total)"):
            res = _resolve_term(t, min_score, pinned=continuation)
        term_info.append(res["info"])
        if res["error"]:
            query_error = res["error"]
            continue
        if res["source"] == "rule-based":
            translit_source = res["source"]
        excluded.extend(res["excluded"])
        band_pairs.extend(res["pairs"])
    variants = list(dict.fromkeys(v for ti in term_info for v in ti["variants"]))
    matched_variants = _by_corpus_size(
        [v for ti in term_info for v in ti.get("matched_variants") or []])
    # Merged across the chips, first writer winning: two terms that matched the
    # same spelling banded it the same way, since the band came from that
    # spelling's reading either way.
    variant_why = {}
    for ti in term_info:
        for v, w in (ti.get("variant_why") or {}).items():
            variant_why.setdefault(v, w)
    excluded = [v for v in dict.fromkeys(excluded) if v not in set(variants)]

    # Saved keywords OR in on the same terms as a chip. Everything lands in one
    # list of (band, expression) pairs, and SQL takes MIN(band) per segment —
    # the same best-band-wins rule, applied where the rows already are.
    kw_info, band_labels = [], {}
    if root_ids:
        groups = _keyword_group_variants(root_ids)
        band_pairs.extend(_keyword_band_exprs(groups))
        for rid, g in groups.items():
            kw_info.append({"id": rid, "keyword": g["keyword"],
                            "children": g["children"],
                            "variants": g["parent"],
                            "child_variants": g["child"],
                            "match_tier": "keyword"})
            variants.extend(g["parent"] + g["child"])
        variants = list(dict.fromkeys(variants))
        # search.js hardcodes "Close spellings" for band 1, which is the wrong
        # sentence when band 1 means "matched a sub-keyword". Only the server
        # knows which mechanism produced the band, so it names it — and only
        # when keyword mode is the sole contributor, since a typed chip can
        # put its own near-spellings in the same band.
        named = [g["keyword"] for g in groups.values() if g["children"]]
        if named and not terms:
            band_labels["1"] = ("Variant matches of "
                                + ", ".join(f"“{k}”" for k in named))

    where, params = [], []

    def _dt(v):
        v = v.replace("T", " ").strip()
        return v if len(v) > 16 else v + ":00"

    if args.get("from"):
        where.append("to_char((sl.air_time)::timestamp + make_interval(secs => trunc((seg.start_sec)::numeric)::int), 'YYYY-MM-DD HH24:MI:SS') >= %s")
        params.append(_dt(args["from"]))
    if args.get("to"):
        where.append("to_char((sl.air_time)::timestamp + make_interval(secs => trunc((seg.start_sec)::numeric)::int), 'YYYY-MM-DD HH24:MI:SS') <= %s")
        params.append(_dt(args["to"]))
    chans = [v for v in (args.get("channels") or "").split(",") if v]
    if chans:
        where.append(f"sl.channel_slug IN ({','.join(['%s'] * len(chans))})")
        params.extend(chans)
    sevs = [v for v in (args.get("severities") or "").split(",") if v]
    if sevs:
        where.append(f"""EXISTS (SELECT 1 FROM alerts a WHERE a.segment_id = seg.id
                          AND a.severity IN ({','.join(['%s'] * len(sevs))}))""")
        params.extend(sevs)
    extra = (" AND " + " AND ".join(where)) if where else ""

    total, matched_total, rows, band_counts = 0, 0, [], {}
    if band_pairs:
        # The match set is built once and every batch is served from it. The
        # key has to carry the filters as well as the query: narrowing to a
        # channel is a different set of rows, not a different view of the same
        # one. Exact readings first, newest first within each band — the
        # operator still reads a broadcast log top-down, just no longer one in
        # which an unrelated word outranks the one they typed.
        with _stage("band_pairs -> sql"):
            cte, cte_params = _band_pairs_to_sql(band_pairs)
        # collapse_sec belongs in the key: a different fold is a different set
        # of rows, not a different view of the same one.
        key = (tuple(band_pairs), extra, tuple(params), collapse_sec)
        got = _cache_get(_result_cache, key, follow_corpus=False)
        if got is None:
            with _stage("MATERIALISE match set"):
                got = _materialise(cte, cte_params, extra, params, collapse_sec)
            _cache_put(_result_cache, key, got, SEARCH_RESULT_CACHE_MAX)
        ids, bands, folds, band_counts, total, matched_total = got
        # One band only, when the page asks for one: the results are read a
        # group at a time (exact readings, then close, then distant) and a tab
        # per group is a filter on the match set, not a different search.
        # Done here rather than in SQL because the expensive half — building
        # the set — is already done and cached; this is a walk of two arrays,
        # so every tab is served from the one build.
        want_band = (args.get("band") or "").strip()
        if want_band and want_band.lstrip("-").isdigit():
            b = int(want_band)
            keep = [i for i, bb in enumerate(bands) if bb == b]
            ids = [ids[i] for i in keep]
            folds = [folds[i] for i in keep]
            bands = [b] * len(keep)
            # Both counts are the band's own now, or the summary above the rows
            # would describe a set the table is not showing. matched = rows
            # plus everything folded into them, which is how the whole-set
            # figure is arrived at too.
            total = len(ids)
            matched_total = total + sum(folds)
        with _stage("fetch rows"):
            rows = _rows_for(ids, bands, folds, offset, page_size)

    names = {c["slug"]: c["name"] for c in db.query("SELECT slug, name FROM channel_config")}
    out = corrections.annotate_rows(
        [{**r, "channel_name": names.get(r["channel_slug"], r["channel_slug"]),
          "duration_sec": (r["end_sec"] or 0) - (r["start_sec"] or 0),
          "offset_sec": r["start_sec"]} for r in rows])
    return jsonify({"total": total, "page": page, "page_size": page_size,
                    # `total` is what the table can show; `matched_segments` is
                    # every segment that matched. They differ only by folding,
                    # so the page can say so instead of looking like it lost
                    # rows.
                    "matched_segments": matched_total,
                    "collapse_sec": collapse_sec,
                    "rows": out, "variants": variants, "terms": term_info,
                    "variant_why": variant_why,
                    # What to SAY was searched. `variants` stays the full
                    # generated set because highlighting matches against it.
                    "matched_variants": matched_variants,
                    "keywords": kw_info, "bands": band_counts,
                    "band_labels": band_labels,
                    # Spellings a NOT removed. Kept OUT of `variants` so the
                    # page never highlights, tags or romanizes a word the query
                    # asked to exclude — but reported, so the operator can see
                    # the exclusion did something.
                    "excluded_variants": excluded,
                    "query_error": query_error,
                    "translit_source": translit_source})


# --------------------------- saved searches ---------------------------
# A search is chips plus the filters around them. Stored whole, as the JSON the
# page hands over, so restoring one is "put these controls back" and nothing
# here has to know what a filter means — this endpoint never re-runs a search,
# it only remembers how to ask for it.

@bp.route("/api/dash/searches")
def api_searches_list():
    rows = db.query("SELECT id, name, spec, created_at, used_at FROM saved_searches "
                    "ORDER BY COALESCE(used_at, created_at) DESC, id DESC")
    for r in rows:
        try:
            r["spec"] = json.loads(r["spec"] or "{}")
        except ValueError:
            r["spec"] = {}      # a hand-edited row must not break the list
    return jsonify({"rows": rows})


@bp.route("/api/dash/searches", methods=["POST"])
def api_searches_create():
    """Save the current search under a name. Saving the same name again
    replaces it — an operator refining a saved search means to update it, not
    to accumulate 'modi 2', 'modi 3'."""
    d = request.get_json(silent=True) or {}
    name = (d.get("name") or "").strip()
    spec = d.get("spec")
    if not name:
        return jsonify({"error": "name is required"}), 400
    if not isinstance(spec, dict) or not (spec.get("terms") or spec.get("keywords")):
        return jsonify({"error": "nothing to save — the search is empty"}), 400
    now = db.now_iso()
    db.execute("""INSERT INTO saved_searches (name, spec, created_at, used_at)
                  VALUES (%s,%s,%s,%s)
                  ON CONFLICT (name) DO UPDATE SET spec=excluded.spec,
                                                   used_at=excluded.used_at""",
               (name, json.dumps(spec), now, now))
    row = db.query("SELECT id, name, spec, created_at, used_at FROM saved_searches "
                   "WHERE name=%s", (name,), one=True)
    row["spec"] = spec
    return jsonify(row), 201


@bp.route("/api/dash/searches/<int:sid>", methods=["DELETE"])
def api_searches_delete(sid):
    _, n = db.execute("DELETE FROM saved_searches WHERE id=%s", (sid,))
    return (jsonify({"ok": True}) if n
            else (jsonify({"error": "not found"}), 404))


@bp.route("/api/dash/searches/<int:sid>/used", methods=["POST"])
def api_searches_used(sid):
    """Stamped when one is loaded, so the list orders itself by what the
    operator actually reaches for."""
    db.execute("UPDATE saved_searches SET used_at=%s WHERE id=%s",
               (db.now_iso(), sid))
    return jsonify({"ok": True})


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
    # A chip may be a boolean expression. Fuzz its POSITIVE words against the
    # corpus, not the expression — handing "modi AND NOT sarkar" to the beam
    # asks the model to spell a sentence, and offering near-misses of a word
    # the query excluded would be actively wrong. search.js sends the parsed
    # leaves; this re-parses anyway, because the endpoint is reachable directly.
    leaves = []
    for t in terms:
        node = query_parse.parse(t)
        found = [leaf.text for leaf, neg in query_parse.walk_leaves(node)
                 if not neg] if node else []
        leaves.extend(found or [t])
    terms = list(dict.fromkeys(leaves))
    anchors = {}
    for t in terms:
        if t.isascii():
            # No translation here. This endpoint fires WHILE THE USER TYPES,
            # so translating would queue a 22-language model run for every
            # prefix of every word ("f", "fl", "floo") on the card the ASR
            # pool is already saturating. Suggestions are fuzzy neighbours of
            # what is typed; the meaning-variants belong to the search itself.
            vmap, _ = _roman_variant_map(t, translate_ok=False)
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


# One page of results asks about the words it actually highlighted — ten rows
# of two or three matched words, or twenty-five findings that mostly repeat the
# same pair. The cap is what keeps a hand-built URL from turning into a
# minutes-long model run; the process cache absorbs the repeats.
MAX_ROMANIZE_WORDS = 80


@bp.route("/api/dash/romanize")
def api_romanize():
    """Roman readings of native-script words, for operators who can't read
    the script — the Search page labels each result's matched words with them.

    Deliberately its own endpoint rather than a field on those responses: the
    words worth reading are the ones a row actually MATCHED, which the page
    knows only after it has highlighted them, and romanizing every candidate
    variant of a search would cost a model call per script per unused
    spelling.
    """
    words = [w for w in (s.strip() for s in request.args.getlist("w")) if w]
    if not words:
        return jsonify({"roman": {}, "source": "none"})
    language = (request.args.get("language") or "").strip().lower() or None
    if language not in languages.LANGUAGES:
        language = None      # english, or a stale label — let the script decide
    forms, source = romanize.roman_map(words[:MAX_ROMANIZE_WORDS], language)
    return jsonify({"roman": forms, "source": source})


# =============================================================
# Transcripts
# =============================================================

def _transcript_filters(args):
    """(where, params) for the transcripts list — date range and channels.

    Shared with the CSV export rather than written twice: an export that
    filters even slightly differently from the page above it is worse than no
    export, because nothing on screen says so.

    The columns are unqualified because both callers apply this to the WRAPPED
    subquery, where air_time is a computed alias and has no table to qualify.
    """
    where, params = ["1=1"], []

    def _dt(v):
        v = v.replace("T", " ").strip()
        return v if len(v) > 16 else v + ":00"

    if args.get("from"):
        where.append("air_time >= %s"); params.append(_dt(args["from"]))
    if args.get("to"):
        where.append("air_time <= %s"); params.append(_dt(args["to"]))
    chans = [v for v in (args.get("channels") or "").split(",") if v]
    if chans:
        where.append(f"channel_slug IN ({','.join(['%s'] * len(chans))})")
        params.extend(chans)
    return " AND ".join(where), params


@bp.route("/api/dash/transcripts")
def api_transcripts():
    args = request.args
    page = max(1, args.get("page", 1, type=int))
    page_size = min(100, max(1, args.get("page_size", 25, type=int)))

    w, params = _transcript_filters(args)

    # Real severity/keyword data only — surfaced when the segment actually
    # matched a keyword (no fabricated confidence score; NeMo hypothesis
    # confidence isn't computed or stored anywhere in this pipeline).
    sel = """SELECT seg.id AS segment_id, seg.slot_id, seg.text, seg.corrected_text,
                    seg.start_sec, seg.end_sec,
                    sl.channel_slug, sl.language, sl.source_ref, sl.status AS slot_status,
                    to_char((sl.air_time)::timestamp + make_interval(secs => trunc((seg.start_sec)::numeric)::int), 'YYYY-MM-DD HH24:MI:SS') AS air_time,
                    al.severity AS severity, al.keywords AS matched_keywords,
                    al.variants AS matched_variants
             FROM segments seg
             JOIN slots sl ON sl.id = seg.slot_id
             LEFT JOIN (
                 SELECT a.segment_id,
                        CASE MAX(CASE a.severity WHEN 'high' THEN 3 WHEN 'medium' THEN 2 ELSE 1 END)
                             WHEN 3 THEN 'high' WHEN 2 THEN 'medium' ELSE 'low' END AS severity,
                        string_agg(DISTINCT (COALESCE(pk.keyword, k.keyword))::text, ',') AS keywords,
                        string_agg(DISTINCT (a.matched_variant)::text, ',') AS variants
                 FROM alerts a JOIN keywords k ON k.id = a.keyword_id
                 LEFT JOIN keywords pk ON pk.id = k.parent_id
                 GROUP BY a.segment_id
             ) al ON al.segment_id = seg.id"""
    # Counted WITHOUT the alerts aggregate. That LEFT JOIN is grouped by
    # segment_id, so it decorates each row and can never add or remove one —
    # and every filter above reads a segment or slot column, never an alert
    # one. Building the whole decorated set to count it cost 150 ms of the
    # 950 ms this page took; the same number comes out of the plain join in
    # 18 ms.
    total = db.query(f"""SELECT COUNT(*) AS c FROM (
                           SELECT sl.channel_slug AS channel_slug,
                                  to_char((sl.air_time)::timestamp + make_interval(secs => trunc((seg.start_sec)::numeric)::int), 'YYYY-MM-DD HH24:MI:SS') AS air_time
                           FROM segments seg
                           JOIN slots sl ON sl.id = seg.slot_id) t
                         WHERE {w}""", params, one=True)["c"]
    rows = db.query(f"""SELECT * FROM ({sel}) t WHERE {w}
                        ORDER BY air_time DESC LIMIT %s OFFSET %s""",
                    params + [page_size, (page - 1) * page_size])

    names = {c["slug"]: c["name"] for c in db.query("SELECT slug, name FROM channel_config")}
    out = [{**r, "channel_name": names.get(r["channel_slug"], r["channel_slug"]),
            "duration_sec": (r["end_sec"] or 0) - (r["start_sec"] or 0),
            "offset_sec": r["start_sec"],
            "matched_keywords": r["matched_keywords"].split(",") if r["matched_keywords"] else [],
            "matched_variants": r["matched_variants"].split(",") if r["matched_variants"] else []}
           for r in rows]
    out = corrections.annotate_rows(out, fields=("text", "corrected_text"))
    return jsonify({"total": total, "page": page, "page_size": page_size, "rows": out})


# Streamed in batches, never assembled. The alerts export builds its whole CSV
# in a StringIO first, which is fine for a page of alerts and would not be
# here: this table is 1.24M segments, and an operator who exports with the
# filters cleared would ask the server to hold the entire archive as one
# string. Batched, the memory is one batch and the download starts at once.
TRANSCRIPT_EXPORT_BATCH = 2000

# No duration: every chunk is a fixed 20 or 30 seconds, so the column repeated
# one of two numbers down its whole length — a fact about how the audio was
# cut rather than about the broadcast. Dropped from the page for the same
# reason, and a CSV whose columns disagree with the screen is worse than
# either.
_TRANSCRIPT_CSV_COLS = ("Air Time", "Channel", "Language",
                        "Transcript", "Corrected Transcript", "Keywords",
                        "Severity", "Source")


@bp.route("/api/dash/transcripts/export.csv")
def api_transcripts_csv():
    """The filtered transcript list as CSV — the same rows the page shows."""
    args = request.args
    w, params = _transcript_filters(args)
    names = {c["slug"]: c["name"] for c in db.query(
        "SELECT slug, name FROM channel_config")}

    sel = """SELECT seg.id AS segment_id, seg.text, seg.corrected_text,
                    seg.start_sec, seg.end_sec,
                    sl.channel_slug, sl.language, sl.source_ref,
                    to_char((sl.air_time)::timestamp + make_interval(secs => trunc((seg.start_sec)::numeric)::int), 'YYYY-MM-DD HH24:MI:SS') AS air_time,
                    al.severity AS severity, al.keywords AS matched_keywords
             FROM segments seg
             JOIN slots sl ON sl.id = seg.slot_id
             LEFT JOIN (
                 SELECT a.segment_id,
                        CASE MAX(CASE a.severity WHEN 'high' THEN 3 WHEN 'medium' THEN 2 ELSE 1 END)
                             WHEN 3 THEN 'high' WHEN 2 THEN 'medium' ELSE 'low' END AS severity,
                        string_agg(DISTINCT (COALESCE(pk.keyword, k.keyword))::text, ',') AS keywords
                 FROM alerts a JOIN keywords k ON k.id = a.keyword_id
                 LEFT JOIN keywords pk ON pk.id = k.parent_id
                 GROUP BY a.segment_id
             ) al ON al.segment_id = seg.id"""

    def generate():
        buf = io.StringIO()
        wr = csv.writer(buf)

        def flush():
            v = buf.getvalue()
            buf.seek(0)
            buf.truncate(0)
            return v

        wr.writerow(_TRANSCRIPT_CSV_COLS)
        # A UTF-8 BOM, for the same reason the single-chunk text export carries
        # one: Excel guesses the encoding of a .csv, and guesses wrong on
        # Devanagari, so a whole day of Hindi opens as mojibake without it.
        yield "﻿" + flush()

        offset = 0
        while True:
            batch = db.query(
                f"""SELECT * FROM ({sel}) t WHERE {w}
                    ORDER BY air_time DESC, segment_id DESC
                    LIMIT %s OFFSET %s""",
                params + [TRANSCRIPT_EXPORT_BATCH, offset])
            if not batch:
                break
            # The replaced spelling is REMOVED, not bracketed. segments.text
            # stores the correction as "महिंद्रा (महेंद्र)" so that both
            # spellings stay searchable, and that is right for the index and
            # right on screen — but an exported transcript is a deliverable,
            # and the bracket is this system's bookkeeping showing through it.
            # `markers=keep` asks for the annotated form instead.
            keep = args.get("markers") == "keep"
            rows = corrections.annotate_rows(
                [dict(r) for r in batch], fields=("text", "corrected_text"))
            pick = (lambda r, f: r.get(f"display_{f}") or r.get(f) or "") if keep \
                else (lambda r, f: r.get(f"plain_{f}") or r.get(f) or "")
            for r in rows:
                wr.writerow([
                    r["air_time"],
                    names.get(r["channel_slug"], r["channel_slug"]),
                    r["language"],
                    pick(r, "text"),
                    pick(r, "corrected_text"),
                    "; ".join(sorted((r["matched_keywords"] or "").split(",")))
                    if r["matched_keywords"] else "",
                    r["severity"] or "",
                    r["source_ref"] or "",
                ])
            yield flush()
            if len(batch) < TRANSCRIPT_EXPORT_BATCH:
                break
            offset += len(batch)

    stamp = (args.get("from") or "")[:10]
    to = (args.get("to") or "")[:10]
    span = f"{stamp}_{to}" if stamp and to and stamp != to else (stamp or "all")
    name = re.sub(r"[^A-Za-z0-9._-]", "_", f"transcripts_{span}.csv")
    return Response(stream_with_context(generate()), mimetype="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="{name}"',
                             "Cache-Control": "no-store"})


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


def _file_start_sec(slug: str, date_dash: str, secs: int) -> float:
    """Seconds after the top of the hour at which the recorder's file for that
    hour begins (the recorder's start_offset); 0 if the recorder cannot say."""
    try:
        slots = rec.recording_slots(slug, date_dash)
        idx = next((s["slot_idx"] for s in slots if s["slot_start_sec"] == secs), None)
        if idx is None:
            return 0.0
        return float(rec.recording_playback(slug, date_dash, idx).get("start_offset") or 0)
    except RecorderUnavailable:
        return 0.0


@bp.route("/api/dash/play/<int:segment_id>")
def api_play(segment_id):
    seg = db.query("""SELECT seg.*, sl.channel_slug, sl.date, sl.basename,
                             sl.language, sl.source_ref, sl.air_time AS slot_air
                      FROM segments seg JOIN slots sl ON sl.id = seg.slot_id
                      WHERE seg.id=%s""", (segment_id,), one=True)
    if not seg:
        return jsonify({"error": "unknown segment"}), 404

    date_dash = f"{seg['date'][:4]}-{seg['date'][4:6]}-{seg['date'][6:]}"
    # Only the VIDEO needs the recorder. The transcript, the air time, the
    # channel and the keywords are all in this database, and a 502 threw every
    # one of them away — the panel went blank over a video that was never the
    # reason it was opened. A recorder problem now costs the video and says so;
    # the rest of the panel is served.
    play, secs, reason = {}, 0, None
    try:
        secs = _slot_seconds_of_day(seg["basename"])
        slots = rec.recording_slots(seg["channel_slug"], date_dash)
        slot_idx = next((s["slot_idx"] for s in slots if s["slot_start_sec"] == secs), None)
        if slot_idx is None:
            reason = "This hour is no longer on the recorder"
        else:
            play = rec.recording_playback(seg["channel_slug"], date_dash, slot_idx)
    except RecorderUnavailable as e:
        reason = f"Recorder unreachable — video unavailable ({e})"
    except ValueError as e:
        reason = str(e)

    url = play.get("url")
    if url and url.startswith("/"):
        url = RECORDER_PUBLIC_URL + url

    names = {c["slug"]: c["name"] for c in db.query("SELECT slug, name FROM channel_config")}
    # keyword = the row that actually matched, which may be a sub-keyword;
    # parent_keyword = the term it belongs under, NULL when the match was on a
    # root. Both, because the preview panel names both — collapsing the pair to
    # COALESCE(parent, keyword) threw away which reading of the term the channel
    # said, and that is the half that tells a real hit from a near-miss.
    kws = db.query("""SELECT k.keyword AS keyword,
                             pk.keyword AS parent_keyword,
                             a.severity, a.matched_variant, a.match_type
                      FROM alerts a JOIN keywords k ON k.id = a.keyword_id
                      LEFT JOIN keywords pk ON pk.id = k.parent_id
                      WHERE a.segment_id=%s""", (segment_id,))
    seg_air = db.query(
        "SELECT to_char((%s)::timestamp + make_interval(secs => trunc((%s)::numeric)::int), 'YYYY-MM-DD HH24:MI:SS') AS t",
        (seg["slot_air"], seg["start_sec"]), one=True)["t"]

    return jsonify({
        "video_url": url,
        "video_type": play.get("type"),
        # The recorder's own reason when it answered, ours when it did not.
        "reason": play.get("reason") or reason,
        "snapshot_key": play.get("snapshot_key"),
        "preview_token": play.get("preview_token"),
        "is_live": play.get("is_live", False),
        "seek_sec": seg["start_sec"],
        "seg_start": seg["start_sec"], "seg_end": seg["end_sec"],
        "slot_seconds_of_day": secs,
        # Where the hour's FILE begins, in seconds after the top of the hour. Not
        # always 0: the 05:00 file starts at ~05:53 every day (the recorder is
        # off before that), and a channel that dropped starts late too. Video
        # position t is broadcast time slot + file_start_sec + t -- the time the
        # recorder cuts a clip by.
        "file_start_sec": float(play.get("start_offset") or 0),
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
            "display_text": corrections.annotate_one(segment_id, seg["text"]),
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


# A trim is cut from the recorder's hour files, so it cannot outrun what a
# request can plausibly build and hand back. Ten minutes is well past any
# broadcast moment worth clipping and still an order of magnitude under the
# hour a runaway drag would otherwise ask for.
CLIP_MAX_SEC = 600


@bp.route("/api/dash/export_clip", methods=["POST"])
def api_export_clip():
    """Build an MP4 for a window of the recording.

    The window is the chunk's own start and end by default. Pass start_sec and
    end_sec — ABSOLUTE seconds of the broadcast day, which is what the trim
    controls capture — to cut somewhere else in the same hour.
    """
    data = request.get_json() or {}
    seg = db.query("""SELECT seg.*, sl.channel_slug, sl.date, sl.basename
                      FROM segments seg JOIN slots sl ON sl.id = seg.slot_id
                      WHERE seg.id=%s""", (data.get("segment_id"),), one=True)
    if not seg:
        return jsonify({"error": "unknown segment"}), 404
    secs = _slot_seconds_of_day(seg["basename"])
    date_dash = f"{seg['date'][:4]}-{seg['date'][4:6]}-{seg['date'][6:]}"

    def hms(x):
        # Rounded, not truncated: the recorder takes whole seconds only, and
        # int() moved every cut up to a second earlier than the mark shown.
        x = int(round(x))
        return f"{x // 3600:02d}:{(x % 3600) // 60:02d}:{x % 60:02d}"

    if data.get("start_sec") is None or data.get("end_sec") is None:
        # The chunk itself. start_sec is a position in the hour's file, and the
        # file need not begin on the hour (see file_start_sec in api_play).
        off = _file_start_sec(seg["channel_slug"], date_dash, secs)
        start = secs + off + seg["start_sec"]
        end = secs + off + seg["end_sec"]
    else:
        try:
            start, end = float(data["start_sec"]), float(data["end_sec"])
        except (TypeError, ValueError):
            return jsonify({"error": "start_sec and end_sec must be numbers"}), 400
        if end <= start:
            return jsonify({"error": "the trim ends before it starts"}), 400
        if end - start > CLIP_MAX_SEC:
            return jsonify({"error": f"a clip cannot be longer than "
                                     f"{CLIP_MAX_SEC // 60} minutes"}), 400

    try:
        job = rec.range_build(seg["channel_slug"], date_dash, hms(start), hms(end))
    except RecorderUnavailable as e:
        return jsonify({"error": f"recorder unreachable: {e}"}), 502
    # The name the file lands under: channel, date, and the window itself, so a
    # folder of these sorts by channel and then chronologically and each one
    # says what it is without being opened.
    job["filename"] = "{}_{}_{}-{}.mp4".format(
        seg["channel_slug"], seg["date"],
        hms(start).replace(":", ""), hms(end).replace(":", ""))
    return jsonify(job)


@bp.route("/api/dash/clip_file")
def api_clip_file():
    """Stream a finished clip to the browser as a download.

    Proxied rather than linked: the recorder may be on another host, and a
    cross-origin href makes the browser IGNORE the download attribute — the
    file opens in a tab instead of saving, under whatever name the recorder
    happens to use. Coming from here it is same-origin, so Content-Disposition
    settles both the download and the name.
    """
    jid = request.args.get("job_id", "")
    name = re.sub(r"[^A-Za-z0-9._-]", "_", request.args.get("name") or "") or "clip.mp4"
    try:
        st = rec.range_status(jid)
    except RecorderUnavailable as e:
        return jsonify({"error": f"recorder unreachable: {e}"}), 502
    src = st.get("download_url") or st.get("url") or ""
    if st.get("state") != "done" or not src:
        return jsonify({"error": "clip is not ready"}), 409
    if src.startswith("/"):
        src = rec.BASE_URL + src          # server-to-server, not the public URL
    try:
        up = requests.get(src, stream=True, timeout=30)
        up.raise_for_status()
    except requests.RequestException as e:
        return jsonify({"error": f"clip fetch failed: {e}"}), 502
    headers = {"Content-Disposition": f'attachment; filename="{name}"'}
    if up.headers.get("Content-Length"):
        headers["Content-Length"] = up.headers["Content-Length"]
    return Response(stream_with_context(up.iter_content(64 * 1024)),
                    mimetype=up.headers.get("Content-Type", "video/mp4"),
                    headers=headers)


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
        "SELECT basename, status FROM slots WHERE channel_slug=%s AND date=%s",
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


@bp.route("/api/dash/languages")
def api_languages():
    """What the queue will accept, so the UI never drifts from the models on
    disk. `available` is False when the checkpoint is missing — the language
    is still listed rather than hidden, because a silently absent option is
    harder to diagnose than a disabled one.

    Under ASR_ENGINE=indic no local checkpoint is used: the :5007 service
    covers every language, and the per-language .nemo files were deleted
    2026-10-19. Only ASR_ENGINE=nemo needs them on disk."""
    remote = utils.ASR_ENGINE == "indic"
    out = []
    for name in LANGUAGES:
        path = languages.MODEL_PATHS.get(name)
        out.append({
            "name": name,
            "label": languages.display_name(name),
            "script": languages.LANGUAGE_SCRIPTS.get(name, "Latin"),
            # english has no local checkpoint — it is the Parakeet service
            "engine": ("parakeet" if path is None else
                       "indic-transcribe" if remote else "indicconformer"),
            "available": path is None or remote or os.path.exists(path),
            "roman_search": languages.roman_searchable(name) or path is None,
            # named when the language borrows another's transliteration
            "xlit_via": languages.XLIT_PROXY.get(name),
        })
    return jsonify({"languages": out})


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


@bp.route("/api/dash/jobs/requeue-failed", methods=["POST"])
def api_jobs_requeue_failed():
    """Re-queue recordings that failed to transcribe.

    Body: {channels: [...]}? or {slot_ids: [...]}? — with neither, every
    failed recording goes. No date range and no channel picker: the failures
    are already named in `slots`, which is the whole point of the button on
    the Overview card.
    """
    d = request.get_json(silent=True) or {}
    channels = d.get("channels") or ([d["channel"]] if d.get("channel") else None)
    if isinstance(channels, str):
        channels = [channels]
    job_id, queued, problems = qj.requeue_failed(
        slot_ids=d.get("slot_ids"), channels=channels)
    if not job_id:
        return jsonify({"error": (problems or ["nothing to re-queue"])[0]}), 409
    return jsonify({**qj.job_progress(job_id), "queued": queued}), 202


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


@bp.route("/api/dash/jobs/<job_id>", methods=["DELETE"])
def api_job_delete(job_id):
    """Drop a finished job's record. Its transcripts are untouched."""
    res, err = qj.delete_job(job_id)
    if err:
        # 409 for "cancel it first" — a state the operator can fix
        return jsonify({"error": err}), 404 if err == "not found" else 409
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


# =============================================================
# Overview (the home page)
# =============================================================

OVERVIEW_DAYS = 14
# A channel counts as on air when its newest slot's air time is this recent.
# Slots are hour-long and only become rows once the recorder has closed the
# file, so the window has to clear one whole slot plus its transcription.
ON_AIR_WINDOW_MIN = 150
# Failed hours listed per channel on the card. An outage that took a whole day
# out produces 24 of them and the point is made long before the list is read
# to the end; the re-queue button works from the count, not from this list.
FAILED_SHOWN_PER_CHANNEL = 12


_EXC_LINE = re.compile(r"^[A-Za-z_][\w.]*"
                       r"(Error|Exception|Interrupt|Timeout|Failure)\b")
_FRAME_LINE = re.compile(r'File "(?:.*/)?([^/"]+)", line (\d+), in (\S+)')


def _short_error(msg):
    """One line naming the failure, out of a stored traceback.

    Normally that is the exception line at the end. Rows written before
    ingest._trim_error kept the HEAD of the traceback, so their exception was
    truncated away and the deepest frame is the best that survives — worth
    handling rather than showing those failures as a urllib3 stack line.
    """
    lines = [ln.strip() for ln in str(msg or "").splitlines() if ln.strip()]
    if not lines:
        return ""
    for ln in reversed(lines):
        if _EXC_LINE.match(ln):
            return ln[:160]
    for ln in reversed(lines):
        m = _FRAME_LINE.match(ln)
        if m:
            return f"failed in {m.group(3)}() at {m.group(1)}:{m.group(2)}"
    return lines[-1][:160]


def _recent_days(n):
    """The last n calendar days ending today, oldest first, as
    (slots.date form, air_time/ISO form)."""
    today = datetime.now().date()
    return [(d.strftime("%Y%m%d"), d.isoformat())
            for d in (today - timedelta(days=i) for i in range(n - 1, -1, -1))]


def _news_window(now):
    """The board's "day": 18:00 on the previous date through midnight at the
    END of today — 30 hours, so an evening's coverage and the following day's
    reaction to it are read as one story.

    Consecutive days therefore OVERLAP by six hours (tonight's 18:00-24:00 also
    counts toward tomorrow's board). That is the operator's definition, chosen
    deliberately: an evening broadcast belongs to the day it aired on and to the
    day the story ran. Nothing downstream assumes the windows partition time.
    """
    day = now.date()
    lo = datetime.combine(day - timedelta(days=1), dtime(18, 0))
    hi = datetime.combine(day + timedelta(days=1), dtime(0, 0))
    return lo, hi


def _top_keywords(lo, hi, limit=10):
    """Most-mentioned keywords in [lo, hi), as air time strings.

    Counted in SEGMENTS, not alert rows: a keyword said three times in one
    twenty-second chunk raised three alerts and is one moment on air, and every
    other alert figure on this page counts the same way.

    Rolled up to the PARENT keyword, because that is the unit alerts are filed
    under — hbl, hcl and "hbl hcl" are three ways of hearing HFCL, and a board
    that split them into three rows would rank the term below itself.

    channels = how many different channels said it, which is the whole
    difference between a story and a single long segment: forty mentions on one
    channel is one show, twelve across nine channels is the day's story.
    """
    sql = """SELECT COALESCE(pk.keyword, k.keyword)  AS term,
                    COUNT(DISTINCT a.segment_id)     AS mentions,
                    COUNT(DISTINCT a.channel_slug)   AS channels,
                    MAX(a.air_time)                  AS latest
             FROM alerts a
             JOIN keywords k ON k.id = a.keyword_id
             LEFT JOIN keywords pk ON pk.id = k.parent_id
             WHERE a.air_time >= %s AND a.air_time < %s
             GROUP BY term
             ORDER BY mentions DESC, channels DESC, term"""
    # limit=None returns every term: the comparison window needs a count for
    # whatever is on today's board, which may be nowhere near yesterday's top 10.
    if limit:
        return db.query(sql + " LIMIT %s", (lo, hi, limit))
    return db.query(sql, (lo, hi))


@bp.route("/api/dash/overview")
def api_overview():
    """Everything the home page shows, in one request.

    Deliberately DB-only: the recorder is a remote service on a 10 s timeout,
    and the home page is the first thing a browser asks for, so it must not be
    the page that hangs when the recorder is down. 'On air' is therefore
    derived from transcript coverage rather than the recorder's own state —
    which is the more honest answer anyway, since a channel the recorder calls
    'running' but nothing is transcribing is not being monitored.
    """
    now = datetime.now()
    days = _recent_days(OVERVIEW_DAYS)
    since_ymd, since_iso = days[0][0], days[0][1] + " 00:00:00"
    fmt = "%Y-%m-%d %H:%M:%S"
    last_24h = (now - timedelta(hours=24)).strftime(fmt)
    last_7d = (now - timedelta(days=7)).strftime(fmt)
    on_air_since = (now - timedelta(minutes=ON_AIR_WINDOW_MIN)).strftime(fmt)

    # ---- coverage: the archive, in one row ----
    cov = db.query(
        """SELECT COUNT(*) AS slots,
                  SUM(CASE WHEN status='done' THEN 1 ELSE 0 END)  AS done,
                  SUM(CASE WHEN status='error' THEN 1 ELSE 0 END) AS errors,
                  SUM(CASE WHEN status='done' THEN COALESCE(duration_sec,0)
                           ELSE 0 END) AS secs,
                  SUM(CASE WHEN status='done' AND air_time>=%s
                           THEN COALESCE(duration_sec,0) ELSE 0 END) AS secs_24h,
                  SUM(CASE WHEN status='done' AND air_time>=%s
                           THEN COALESCE(duration_sec,0) ELSE 0 END) AS secs_7d,
                  MIN(air_time) AS first_air, MAX(air_time) AS last_air
           FROM slots""", (last_24h, last_7d), one=True) or {}

    # ---- what a human is waiting on ----
    al = db.query(
        """SELECT COUNT(DISTINCT segment_id) AS total,
                  COUNT(DISTINCT CASE WHEN status='new' THEN segment_id END) AS unread,
                  COUNT(DISTINCT CASE WHEN air_time>=%s THEN segment_id END) AS last_7d,
                  COUNT(DISTINCT CASE WHEN severity='high' AND air_time>=%s
                                      THEN segment_id END) AS high_7d
           FROM alerts""", (last_7d, last_7d), one=True) or {}

    # ---- daily series, zero-filled: a day with no ingest is a gap worth
    #      seeing, and dropping it would silently rescale the axis ----
    by_ymd = {r["date"]: r for r in db.query(
        """SELECT date, COUNT(*) AS slots, SUM(COALESCE(duration_sec,0)) AS secs
           FROM slots WHERE status='done' AND date>=%s GROUP BY date""",
        (since_ymd,))}
    alerts_by_day = {r["d"]: r["c"] for r in db.query(
        """SELECT substr(air_time,1,10) AS d, COUNT(DISTINCT segment_id) AS c
           FROM alerts WHERE air_time>=%s GROUP BY d""", (since_iso,))}
    high_by_day = {r["d"]: r["c"] for r in db.query(
        """SELECT substr(air_time,1,10) AS d, COUNT(DISTINCT segment_id) AS c
           FROM alerts WHERE air_time>=%s AND severity='high' GROUP BY d""",
        (since_iso,))}
    daily = []
    for ymd, iso in days:
        d = by_ymd.get(ymd) or {}
        daily.append({
            "date":   iso,
            "hours":  round((d.get("secs") or 0) / 3600.0, 1),
            "slots":  d.get("slots") or 0,
            "alerts": alerts_by_day.get(iso, 0),
            "high":   high_by_day.get(iso, 0),
        })

    # ---- channels ----
    agg = {r["channel_slug"]: r for r in db.query(
        """SELECT channel_slug, COUNT(*) AS slots,
                  SUM(CASE WHEN status='done' THEN COALESCE(duration_sec,0)
                           ELSE 0 END) AS secs,
                  SUM(CASE WHEN status='done' AND air_time>=%s
                           THEN COALESCE(duration_sec,0) ELSE 0 END) AS secs_24h,
                  SUM(CASE WHEN status='error' THEN 1 ELSE 0 END) AS errors,
                  SUM(CASE WHEN status IN ('pending','processing')
                           THEN 1 ELSE 0 END) AS queued,
                  MAX(air_time) AS last_air
           FROM slots GROUP BY channel_slug""", (last_24h,))}
    alerts_by_chan = {r["channel_slug"]: r["c"] for r in db.query(
        """SELECT channel_slug, COUNT(DISTINCT segment_id) AS c FROM alerts
           WHERE air_time>=%s GROUP BY channel_slug""", (last_7d,))}

    # ---- which HOURS failed, not just how many ----
    # "12 failed" is not actionable; the operator's next question is always
    # which recordings, and then re-queueing exactly those. Both live on the
    # card now, so neither needs a date range reconstructed on the Queue page.
    # Newest first and capped per channel: the list is a sample to recognise
    # the outage by, while the re-queue button works from the true count.
    failed_by_chan = {}
    for r in db.query(
            """SELECT id, channel_slug, air_time, basename, attempts, error_msg
                 FROM slots WHERE status='error' ORDER BY air_time DESC"""):
        seen = failed_by_chan.setdefault(r["channel_slug"], [])
        if len(seen) >= FAILED_SHOWN_PER_CHANNEL:
            continue
        seen.append({
            "id":       r["id"],
            "air_time": r["air_time"],
            "basename": r["basename"],
            "attempts": r["attempts"] or 0,
            "reason":   _short_error(r["error_msg"]),
        })

    channels = []
    for c in db.query("SELECT slug, name, language, enabled FROM channel_config"):
        a = agg.get(c["slug"]) or {}
        # A channel with no slots at all has never been transcribed; listing all
        # 165 recorder sources here would bury the ones that are working.
        if not c["enabled"] and not a.get("slots"):
            continue
        last_air = a.get("last_air")
        channels.append({
            "slug":      c["slug"],
            "name":      c["name"] or c["slug"],
            "language":  c["language"],
            "enabled":   bool(c["enabled"]),
            "on_air":    bool(last_air and last_air >= on_air_since),
            "hours":     round((a.get("secs") or 0) / 3600.0, 1),
            "hours_24h": round((a.get("secs_24h") or 0) / 3600.0, 1),
            "slots":     a.get("slots") or 0,
            "errors":    a.get("errors") or 0,
            "queued":    a.get("queued") or 0,
            "last_air":  last_air,
            "alerts_7d": alerts_by_chan.get(c["slug"], 0),
            "failed":    failed_by_chan.get(c["slug"], []),
        })
    # Broken first. The card is read to find what needs attention, and a
    # channel quietly dropping hours was previously sorted below the healthy
    # ones by airtime — the exact channels worth seeing sat furthest down.
    channels.sort(key=lambda c: (not c["errors"], not c["on_air"],
                                 -c["hours_24h"], -c["hours"],
                                 c["name"].lower()))

    # ---- the two job queues ----
    slot_counts = {r["status"]: r["c"] for r in db.query(
        "SELECT status, COUNT(*) AS c FROM slots GROUP BY status")}

    # ---- top keywords in the current news window ----
    win_lo, win_hi = _news_window(now)
    # Today's window is only as far along as `now`, so yesterday's is read to
    # the SAME point inside its own 30 hours. Comparing a part-finished window
    # against a finished one would report every term as falling, all morning,
    # every morning.
    now_s = now.strftime(fmt)
    top_now = _top_keywords(win_lo.strftime(fmt), now_s)
    prev = {r["term"]: r["mentions"] for r in _top_keywords(
        (win_lo - timedelta(days=1)).strftime(fmt),
        (now - timedelta(days=1)).strftime(fmt), limit=None)}
    top_keywords = [{
        "term":     r["term"],
        "mentions": r["mentions"],
        "channels": r["channels"],
        "latest":   r["latest"],
        # prev is the same term over the same elapsed hours yesterday; rise is
        # the change. A term absent yesterday has prev 0 and reads as new.
        "prev":     prev.get(r["term"], 0),
        "rise":     r["mentions"] - prev.get(r["term"], 0),
    } for r in top_now]

    bank = db.query(
        """SELECT COUNT(*) AS total, SUM(enabled) AS enabled,
                  SUM(auto_applied_count + retro_applied_count) AS applied
           FROM word_bank""", one=True) or {}
    return jsonify({
        "generated_at": db.now_iso(),
        "top_keywords": {
            # The window is part of the answer: a leaderboard without the hours
            # it covers cannot be read, and this one is not a calendar day.
            "from":       win_lo.strftime(fmt),
            "to":         win_hi.strftime(fmt),
            "elapsed_to": now_s,
            "rows":       top_keywords,
        },
        "coverage": {
            "hours":       round((cov.get("secs") or 0) / 3600.0, 1),
            "hours_24h":   round((cov.get("secs_24h") or 0) / 3600.0, 1),
            "hours_7d":    round((cov.get("secs_7d") or 0) / 3600.0, 1),
            "slots":       cov.get("slots") or 0,
            "slots_done":  cov.get("done") or 0,
            "slots_error": cov.get("errors") or 0,
            "segments":    db.query("SELECT COUNT(*) AS c FROM segments",
                                    one=True)["c"],
            "first_air":   cov.get("first_air"),
            "last_air":    cov.get("last_air"),
        },
        "channels": {
            "monitored": sum(1 for c in channels if c["enabled"]),
            "on_air":    sum(1 for c in channels if c["on_air"]),
            "available": db.query("SELECT COUNT(*) AS c FROM channel_config",
                                  one=True)["c"],
            "rows":      channels,
        },
        "alerts": {
            "total":    al.get("total") or 0,
            "unread":   al.get("unread") or 0,
            "last_7d":  al.get("last_7d") or 0,
            "high_7d":  al.get("high_7d") or 0,
            "keywords": db.query(
                "SELECT COUNT(*) AS c FROM keywords WHERE enabled=1",
                one=True)["c"],
        },
        "daily": daily,
        "queue": {
            "jobs":       qj.list_jobs(6),
            "pending":    slot_counts.get("pending", 0),
            "processing": slot_counts.get("processing", 0),
            "error":      slot_counts.get("error", 0),
        },
        "word_bank": {
            "total":   bank.get("total") or 0,
            "enabled": bank.get("enabled") or 0,
            "applied": bank.get("applied") or 0,
        },
        # Only what the notices need. The machine-level picture (GPU, memory,
        # worker slots, realtime factor) belongs to /queue, and probing it here
        # would run nvidia-smi on every poll of a page that never shows it.
        "engine": {
            "recorder":         ingest.recorder_fetch_status(),
            "throttle_reasons": (governor.status() or {}).get("throttle_reasons", []),
        },
    })


# =============================================================
# Word bank
# =============================================================

# --------------------------- word bank ---------------------------

# The two stored counters answer "how many replacements has this pair made
# since it was created", which is not the question an operator asks looking at
# the page — that one is "is this correction actually in my transcripts?".
# name_findings answers it directly: every replacement, whatever made it
# (ingest, a retro sweep), writes one audit row per
# segment, so a DISTINCT count of them is the live state rather than a counter
# that only ever moves forward. It also covers the case that made the page look
# broken: approving a finding rewrites its segment but increments neither
# counter, so a brand-new pair read "0 / 0" while already being applied.
_BANK_FIXED_SQL = """
    SELECT language, wrong_word, correct_word,
           COUNT(DISTINCT segment_id) AS segs, MAX(applied_at) AS last_at
      FROM name_findings
     WHERE status='applied'
     GROUP BY language, wrong_word, correct_word"""


@bp.route("/api/dash/overview/wordbank")
def api_overview_wordbank():
    """What the word bank has actually done, for the Overview card.

    Its own endpoint on its own timer rather than a block inside /overview:
    that payload is rebuilt every 30 seconds and this is a 0.18s aggregate over
    410k audit rows, which is a lot of work for a number that moves when a
    transcript lands. The card asks for it every 30 minutes and says when it
    last did.

    Counted from name_findings, the audit trail, and not from word_bank's own
    running counters: a finding that has been undone is marked 'reverted' and
    drops out of these numbers on its own, where the counters would go on
    claiming work that has since been taken back.
    """
    f = db.query("""SELECT COUNT(*) AS corrections,
                           COUNT(DISTINCT segment_id) AS chunks,
                           COUNT(DISTINCT (wrong_word || ' ' || correct_word)) AS pairs_used,
                           MAX(applied_at) AS last_at
                    FROM name_findings WHERE status='applied'""", one=True) or {}
    since = (datetime.now() - timedelta(hours=24)).strftime("%Y-%m-%d %H:%M:%S")
    recent = db.query("""SELECT COUNT(*) AS c FROM name_findings
                         WHERE status='applied' AND applied_at >= %s""",
                      (since,), one=True) or {}
    bank = db.query("""SELECT COUNT(*) AS total, COALESCE(SUM(enabled), 0) AS enabled
                       FROM word_bank""", one=True) or {}
    return jsonify({
        "generated_at": db.now_iso(),
        "corrections": f.get("corrections") or 0,
        "chunks":      f.get("chunks") or 0,
        "pairs_used":  f.get("pairs_used") or 0,
        "last_at":     f.get("last_at"),
        "last_24h":    recent.get("c") or 0,
        "pairs":       bank.get("total") or 0,
        "pairs_enabled": bank.get("enabled") or 0,
    })


@bp.route("/api/dash/wordbank")
def api_wordbank():
    """One page of the bank, filtered and searched here rather than in the page.

    The page used to fetch every pair and filter in the browser — 2.5 MB at
    3,848 pairs; at a sheet of the Excel limit that is ~640 MB, which neither
    the tab nor this process (also the transcription pipeline) should build.
    Chunk counts come from the audit trail per pair on the page, through
    idx_findings_pair, instead of aggregating every finding in the archive.

    ?page=1&per=100&state=(1|0|held)&q=text
    """
    page = max(1, request.args.get("page", 1, type=int) or 1)
    per = min(500, max(10, request.args.get("per", 100, type=int) or 100))
    state = request.args.get("state") or ""
    q = (request.args.get("q") or "").strip()
    where, args = [], []
    if state == "1":
        where.append("enabled = 1")
    elif state == "0":
        where.append("enabled = 0")
    elif state == "held":
        where.append("enabled = 0 AND review_note IS NOT NULL")
    if q:
        # The same haystack the page searched: both spellings, the English one
        # and the language, as one string — a literal substring, so % and _
        # typed into the box mean themselves.
        like = f"%{_like_escape(q)}%"
        where.append("(wrong_word || ' ' || correct_word || ' ' || "
                     "COALESCE(english_spelling, '') || ' ' || language) ILIKE %s")
        args.append(like)
    cond = ("WHERE " + " AND ".join(where)) if where else ""
    total = db.query(f"SELECT COUNT(*) AS n FROM word_bank {cond}", args,
                     one=True)["n"]
    rows = db.query(f"""
        SELECT w.*, COALESCE(f.segs, 0) AS segments_fixed, f.last_at AS last_fix_at
          FROM (SELECT * FROM word_bank {cond}
                 ORDER BY updated_at DESC, id DESC LIMIT %s OFFSET %s) w
          LEFT JOIN LATERAL (
               SELECT COUNT(DISTINCT segment_id) AS segs, MAX(applied_at) AS last_at
                 FROM name_findings
                WHERE status = 'applied' AND wrong_word = w.wrong_word
                  AND correct_word = w.correct_word AND language = w.language) f ON true
         ORDER BY w.updated_at DESC, w.id DESC""", args + [per, (page - 1) * per])
    running = wordbank.retro_running()
    for r in rows:
        r["retro_running"] = r["id"] in running
    counts = db.query("""SELECT COUNT(*) AS total, COALESCE(SUM(enabled), 0) AS enabled,
                                COALESCE(SUM(CASE WHEN enabled = 0 AND review_note IS NOT NULL
                                                  THEN 1 ELSE 0 END), 0) AS held
                           FROM word_bank""", one=True)
    return jsonify({"rows": rows, "total": total, "page": page, "per": per,
                    "counts": counts, "auto": wordbank.auto_flags()})


@bp.route("/api/dash/wordbank/template")
def api_wordbank_template():
    """The blank three-column sheet, built fresh on every request.

    Not a file in static/: the headers have to stay in step with the aliases
    the importer accepts, and a checked-in binary drifts from them silently.
    """
    try:
        data = wordbank.template_bytes()
    except wordbank.BadUpload as exc:
        return jsonify({"error": str(exc)}), 500
    return Response(data, mimetype=XLSX_MIME, headers={
        "Content-Disposition":
            f'attachment; filename="{wordbank.TEMPLATE_FILENAME}"',
        "Cache-Control": "no-store"})


@bp.route("/api/dash/wordbank/import", methods=["POST"])
def api_wordbank_import():
    """Start checking an uploaded sheet; the page then follows the job.

    A sheet can be as long as Excel allows (1,048,575 rows), which takes
    minutes to check — so this saves the file to disk, starts a job
    (wordbank.start_import) and answers at once. GET the job for progress and,
    when it is ready, the preview; POST …/save to write it; DELETE to drop it.
    """
    limit = wordbank.IMPORT_MAX_BYTES
    if (request.content_length or 0) > limit + 1024 * 1024:
        return jsonify({"error": f"the file is larger than "
                                 f"{limit // (1024 * 1024)} MB"}), 413
    f = request.files.get("file")
    if not f or not f.filename:
        return jsonify({"error": "no file was uploaded"}), 400
    fd, path = tempfile.mkstemp(prefix="wordbank-import-",
                                suffix=os.path.splitext(f.filename)[1][:8])
    os.close(fd)
    try:
        f.save(path)
        status = wordbank.start_import(path, f.filename)
    except wordbank.BadUpload as exc:
        _unlink_quiet(path)
        return jsonify({"error": str(exc)}), 409
    except Exception:
        _unlink_quiet(path)
        current_app.logger.exception("wordbank import failed")
        return jsonify({"error": "the file could not be read"}), 500
    return jsonify(status), 202


def _unlink_quiet(path):
    try:
        os.unlink(path)
    except OSError:
        pass


@bp.route("/api/dash/wordbank/import/<job_id>")
def api_wordbank_import_status(job_id):
    status = wordbank.import_status(job_id)
    if not status:
        return jsonify({"error": "this upload has expired — choose the file again"}), 404
    return jsonify(status)


@bp.route("/api/dash/wordbank/import/<job_id>/save", methods=["POST"])
def api_wordbank_import_save(job_id):
    """Write a checked upload to the bank. The pairs it switches on are then
    applied to past transcripts automatically (the sweep bar follows that)."""
    status, err = wordbank.save_import(job_id)
    if err:
        return jsonify({"error": err}), 409
    return jsonify(status), 202


@bp.route("/api/dash/wordbank/import/<job_id>", methods=["DELETE"])
def api_wordbank_import_discard(job_id):
    return jsonify({"ok": wordbank.discard_import(job_id)})


@bp.route("/api/dash/wordbank/import/<job_id>/review.xlsx")
def api_wordbank_import_review(job_id):
    """Every row of the upload that needs a person, as a spreadsheet — the
    preview can show 300, a big sheet can hold hundreds of thousands."""
    status = wordbank.import_status(job_id)
    if not status:
        return jsonify({"error": "this upload has expired — choose the file again"}), 404
    fd, path = tempfile.mkstemp(prefix="wordbank-review-", suffix=".xlsx")
    os.close(fd)
    try:
        wordbank.write_review_xlsx(job_id, path)
    except Exception:
        _unlink_quiet(path)
        current_app.logger.exception("wordbank review sheet failed")
        return jsonify({"error": "the review sheet could not be built"}), 500
    base = os.path.splitext(status["filename"] or "upload")[0]
    resp = send_file(path, as_attachment=True,
                     download_name=f"{base} - rows to review.xlsx",
                     mimetype="application/vnd.openxmlformats-officedocument."
                              "spreadsheetml.sheet")
    resp.call_on_close(lambda: _unlink_quiet(path))
    return resp


@bp.route("/api/dash/wordbank/<int:wid>/status")
def api_wordbank_status(wid):
    """One pair, for polling a running sweep. Deliberately not the list
    endpoint: this one reads the pair index (a millisecond) instead of
    aggregating every finding in the archive."""
    row = db.query("SELECT * FROM word_bank WHERE id=%s", (wid,), one=True)
    if not row:
        return jsonify({"error": "not found"}), 404
    fixed = db.query(
        """SELECT COUNT(DISTINCT segment_id) AS segs, MAX(applied_at) AS last_at
             FROM name_findings
            WHERE status='applied' AND language=%s AND wrong_word=%s
              AND correct_word=%s""",
        (row["language"], row["wrong_word"], row["correct_word"]), one=True) or {}
    row["segments_fixed"] = fixed.get("segs") or 0
    row["last_fix_at"] = fixed.get("last_at")
    row["retro_running"] = wordbank.retro_running(wid)
    row["undo_running"] = wordbank.undo_running(wid)
    return jsonify(row)


@bp.route("/api/dash/wordbank/<int:wid>", methods=["PATCH"])
def api_wordbank_update(wid):
    d = request.get_json() or {}
    row = db.query("SELECT * FROM word_bank WHERE id=%s", (wid,), one=True)
    if not row:
        return jsonify({"error": "not found"}), 404
    correct = (d.get("correct_word") or row["correct_word"]).strip()
    enabled = 1 if d.get("enabled", row["enabled"]) else 0
    if not correct:
        return jsonify({"error": "correct_word cannot be empty"}), 400
    # Switching on a pair the upload checks held back is the review they asked
    # for, so the reason it was held goes with it.
    db.execute("UPDATE word_bank SET correct_word=%s, enabled=%s, updated_at=%s, "
               "review_note = CASE WHEN %s = 1 THEN NULL ELSE review_note END "
               "WHERE id=%s", (correct, enabled, db.now_iso(), enabled, wid))
    wordbank.invalidate()
    # Switched on = ready, not applied. The archive is swept when the operator
    # presses Apply to past on the row, never as a side effect of the toggle:
    # a pair reads as one line here and can be 400k segments there.
    # WORDBANK_AUTO_ENABLE_SWEEP=1 puts the old behaviour back, and then it is
    # its own thread rather than the bulk run, so an upload's "Undo this
    # sweep" is not replaced by one pair.
    sweeping = bool(enabled and not row["enabled"] and wordbank.AUTO_ENABLE_SWEEP)
    if sweeping:
        threading.Thread(target=wordbank.retro_apply, args=(wid,),
                         daemon=True).start()
    out = db.query("SELECT * FROM word_bank WHERE id=%s", (wid,), one=True)
    out["sweeping"] = sweeping
    return jsonify(out)


@bp.route("/api/dash/wordbank/<int:wid>", methods=["DELETE"])
def api_wordbank_delete(wid):
    """Stops the pair firing on future transcripts. Already-applied
    replacements stay — their audit rows in name_findings carry the original
    text if one needs reverting."""
    db.execute("DELETE FROM word_bank WHERE id=%s", (wid,))
    wordbank.invalidate()
    return jsonify({"ok": True})


@bp.route("/api/dash/wordbank/<int:wid>/retro", methods=["POST"])
def api_wordbank_retro(wid):
    row = db.query("SELECT * FROM word_bank WHERE id=%s", (wid,), one=True)
    if not row:
        return jsonify({"error": "not found"}), 404
    if wordbank.retro_running(wid):
        return jsonify({"error": "already running for this pair"}), 409
    threading.Thread(target=wordbank.retro_apply, args=(wid,),
                     daemon=True).start()
    return jsonify({"ok": True, "started": True}), 202


@bp.route("/api/dash/wordbank/<int:wid>/undo", methods=["POST"])
def api_wordbank_undo(wid):
    """Put back every transcript this pair rewrote, and switch it off.

    Backgrounded like the sweep it reverses. An undo touches only this pair's
    own findings rather than scanning the archive, so it is far cheaper — but
    the pair this feature exists for rewrote 395,860 segments, and no request
    should be holding a worker while those are put back.

    A name that is no longer corrected may stop matching a keyword it hit only
    in its corrected spelling; re-matching every affected slot is a much bigger
    job than the undo, so it is left to the next transcript.
    """
    row = db.query("SELECT id FROM word_bank WHERE id=%s", (wid,), one=True)
    if not row:
        return jsonify({"error": "not found"}), 404
    if wordbank.retro_running(wid):
        return jsonify({"error": "this pair is being swept right now — "
                                 "wait for that to finish"}), 409
    if wordbank.undo_running(wid):
        return jsonify({"error": "already being undone"}), 409
    threading.Thread(target=wordbank.undo_pair, args=(wid,),
                     kwargs={"disable": True}, daemon=True).start()
    return jsonify({"ok": True, "started": True}), 202


@bp.route("/api/dash/wordbank/retro_all", methods=["POST"])
def api_wordbank_retro_all():
    n, err = wordbank.start_bulk_retro()
    if err:
        return jsonify({"error": err}), 409
    return jsonify({"ok": True, "started": True, "pairs": n}), 202


@bp.route("/api/dash/wordbank/retro_all/status")
def api_wordbank_retro_all_status():
    # How many pairs changed something, not the list of them: an upload's
    # sweep can list thousands, and the page polls this every 1.5 s.
    state = wordbank.bulk_state()
    state["swept_count"] = len(state.pop("swept"))
    return jsonify(state)


@bp.route("/api/dash/wordbank/retro_all/cancel", methods=["POST"])
def api_wordbank_retro_all_cancel():
    return jsonify({"ok": wordbank.cancel_bulk_retro()})


@bp.route("/api/dash/wordbank/retro_all/undo", methods=["POST"])
def api_wordbank_retro_all_undo():
    started, err = wordbank.start_bulk_undo()
    if err:
        return jsonify({"error": err}), 409
    return jsonify({"ok": True, "started": True, "pairs": started}), 202
