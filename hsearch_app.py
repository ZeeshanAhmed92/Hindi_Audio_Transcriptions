"""Hybrid cross-script search service (hybrid_search.py) behind the dashboard's
Search page (static/js/search.js calls /api/dash/search).

Runs beside the dashboard on its own port so the dashboard -- which also
drives ASR and ingest -- never needs a restart for search work.

  GET /api/search       ?q=...&band=exact|close|partial|related|distant&page=1&page_size=50
  GET /api/dash/search  the dashboard's own response shape (what the Search page uses)
  GET /api/health       vocabulary, keys, upstream services

A finished search is kept for CACHE_SEC, so paging and switching bands never
re-run it. search_vocab is synced from segments_vocab every SYNC_SEC.

  ./run_all.sh start search    (port HSEARCH_PORT, default 5010; restart search / stop search)
"""
import collections
import datetime
import json
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
import time
import traceback

import psycopg2
import psycopg2.extras
import requests
from flask import Flask, jsonify, request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools"))
import hybrid_search  # noqa: E402
import phoneme  # noqa: E402
import query_parse  # noqa: E402

PORT = int(os.environ.get("HSEARCH_PORT", "5010"))
CACHE_SEC = float(os.environ.get("HSEARCH_CACHE_SEC", "900"))
SYNC_SEC = float(os.environ.get("HSEARCH_SYNC_SEC", "600"))
CASE_STATS_HOUR = int(os.environ.get("HSEARCH_CASE_STATS_HOUR", "4"))   # local; after the 03:15 backup
MAX_CONCURRENT = int(os.environ.get("HSEARCH_MAX_CONCURRENT", "2"))
# With no date picked, search covers the last SEARCH_DAYS days (user, 2026-09-27);
# a picked range is searched as picked. Today is one of the days: on 27 Sep the
# default window starts 14 Sep 00:00. The database keeps everything.
SEARCH_DAYS = int(os.environ.get("HSEARCH_SEARCH_DAYS", "14"))
# The Related tabs (related_service.py on RELATED_URL). The rule is the one measured on 16-18 Oct (11 queries read by
# hand: word search 32% of genuine chunks, word + Related 65% at 89% precision; no reranker):
#   a word's score = z(Arctic) + z(Gemma) over the searched window; a chunk that SAYS the word (Exact/Close) counts 9;
#   AND = the weakest side, OR = the best, NOT drops chunks that say the excluded word or score >= RELATED_NOT on it;
#   shown: >= RELATED_SHOW "Related", RELATED_MIN..RELATED_SHOW "More related"; at least RELATED_MIN_WORDS words;
#   never a chunk any word tab already has. Rollback: HSEARCH_RELATED=0, restart search (word tabs unchanged).
RELATED_ON = os.environ.get("HSEARCH_RELATED", "1") == "1"
RELATED_URL = os.environ.get("HSEARCH_RELATED_URL", "http://127.0.0.1:" + os.environ.get("RELATED_PORT", "5011"))
RELATED_TIMEOUT = float(os.environ.get("HSEARCH_RELATED_TIMEOUT", "60"))
RELATED_SHOW, RELATED_MIN, RELATED_NOT, RELATED_SAID = 9.0, 7.0, 9.0, 9.0
RELATED_MIN_WORDS = 6
# The word tabs never wait for the meaning search (user, 2026-10-21: "Do not let a 5-9 second meaning search delay
# the main results"). The answer goes out when the word search is done; the Related rows join the cached answer when
# the meaning search finishes, and the page asks again while related_pending says so. 0 = wait for it, as before.
RELATED_ASYNC = os.environ.get("HSEARCH_RELATED_ASYNC", "1") == "1"
_rel_pool = ThreadPoolExecutor(4, thread_name_prefix="related")
# Follow-up searches (user, 2026-10-21: "the biggest perceived improvement"), both kept as long as an answer is
# (CACHE_SEC), never when a helper service failed:
#   GROUP_REUSE  the search's ungrouped answer is kept per words + keywords + filters, so Group repeats on / off
#                only groups it again (the collapse window is all that changes);
#   LEAF_REUSE   each word's engine answer is kept per word + filters (the fields the rows are built from), so
#                "protest AND police" after "protest" searches police only. LEAF_CACHE_MAX words at most.
GROUP_REUSE = os.environ.get("HSEARCH_GROUP_REUSE", "0") == "1"
LEAF_REUSE = os.environ.get("HSEARCH_LEAF_REUSE", "0") == "1"
LEAF_CACHE_MAX = int(os.environ.get("HSEARCH_LEAF_CACHE_MAX", "8"))
_base_cache = collections.OrderedDict()       # json [terms, keywords, filters] -> (time, base)
_leaf_cache = collections.OrderedDict()       # json [word, filters] -> (time, slim engine answer, query variants)
_LEAF_FIELDS = ("id", "band", "matched", "score", "channel", "air_time", "start_sec", "highlight", "who")
# Bengali query (21 Oct test, default OFF): a word typed in Latin letters is also translated into Bengali and that
# text scored too; its scores count only on Bengali and Assamese chunks, where the better of the two wins. The
# translation waits at most RELATED_BN_WAIT s; past that the English text is scored alone and the page says so.
RELATED_BN_QUERY = os.environ.get("HSEARCH_RELATED_BN_QUERY", "0") == "1"
RELATED_BN_LANGS = ("bengali", "assamese")
RELATED_BN_WAIT = float(os.environ.get("HSEARCH_RELATED_BN_WAIT", "10"))
_bn_cache = {}
# AND after combining (21 Oct test, default OFF). Each side of an AND is searched under the newest-N limit
# (hybrid_search.CAP) on its own, so a row that says both words but is older than either side's newest N is lost
# ("protest AND police", 14 days: 4,834 rows at 30,000, 34,803 with 30,000 per language). On: the rows holding a
# matched spelling of EVERY side are found in SQL first (the pool, newest AND_POOL_MAX), every side is searched
# again inside that pool, and a NOT side inside the rows the AND kept -- the limit applies after combining.
AND_POOL = os.environ.get("HSEARCH_AND_POOL", "0") == "1"
AND_POOL_MAX = int(os.environ.get("HSEARCH_AND_POOL_MAX", "200000"))


def _search_floor():
    """The earliest said-time search may return, 'YYYY-MM-DD 00:00:00'."""
    day = datetime.date.today() - datetime.timedelta(days=SEARCH_DAYS - 1)
    return day.strftime("%Y-%m-%d 00:00:00")


# A GIN index over only the segments search can return ("WHERE id >= N",
# commented "from YYYYMMDD"), rebuilt nightly by scripts/rebuild_recent_index.py.
# A search carries s.id >= N so Postgres reads that index rather than the
# whole archive's -- only when its window starts on or after the index's day;
# otherwise the full index serves, slower but complete.
RECENT_INDEX = "idx_segments_tsv_recent"
_recent = {"at": 0.0, "id": None, "day": None}


def _recent_min_id():
    """(N, 'YYYYMMDD') of the recent index, or (None, None)."""
    if time.time() - _recent["at"] < 60:
        return _recent["id"], _recent["day"]
    n = d = None
    try:
        con = psycopg2.connect(os.environ["PG_DSN"])
        try:
            cur = con.cursor()
            cur.execute("SELECT pg_get_expr(i.indpred, i.indrelid), obj_description(i.indexrelid, 'pg_class') "
                        "FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid "
                        "WHERE c.relname = %s AND i.indisvalid", (RECENT_INDEX,))
            row = cur.fetchone()
        finally:
            con.close()
        pred = re.search(r"id >= (\d+)", (row or ("", ""))[0] or "")
        day = re.search(r"from (\d{8})", (row or ("", ""))[1] or "")
        if pred and day:
            n, d = int(pred.group(1)), day.group(1)
    except Exception:
        _log("recent index lookup failed: " + traceback.format_exc())
    _recent.update(at=time.time(), id=n, day=d)
    return n, d


def _floor_filters(channels=(), frm="", to=""):
    """The search window. With no date picked it is the last SEARCH_DAYS days; a
    date range the operator picked is searched as picked, however old (user,
    2026-09-28: a custom range older than 14 days found nothing)."""
    if not frm and not to:
        frm = _search_floor()
    f = {"channels": sorted(channels), "from": frm, "to": to}
    n, day = _recent_min_id()
    # Segments said on or after the index's day all have id >= N (they belong
    # to slots of that day or later), so N narrows nothing the window wants.
    if n and frm and frm[:10].replace("-", "") >= day:
        f["min_id"] = n
    return f

app = Flask(__name__)
_cache = collections.OrderedDict()           # query -> (time, result)
_cache_lock = threading.Lock()
_gate = threading.BoundedSemaphore(MAX_CONCURRENT)
_state = {"last_sync": None, "last_sync_words": 0, "sync_error": None}


def _log(msg):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def _cached(q):
    with _cache_lock:
        hit = _cache.get(q)
        if hit and time.time() - hit[0] < CACHE_SEC:
            _cache.move_to_end(q)
            return hit[1]
    return None


def _store(q, result):
    if result.get("warnings"):
        return                                   # a degraded answer is never cached
    with _cache_lock:
        _cache[q] = (time.time(), result)
        while len(_cache) > 200:
            _cache.popitem(last=False)


@app.route("/api/search")
def api_search():
    q = (request.args.get("q") or "").strip()
    if not q:
        return jsonify({"error": "empty query"}), 400
    band = request.args.get("band") or ""
    page = max(1, request.args.get("page", 1, type=int))
    size = min(200, max(1, request.args.get("page_size", 50, type=int)))
    body, status = _payload(q, band, page, size)
    return jsonify(body), status


def _payload(q, band, page, size, first_nonempty=False):
    filters = _floor_filters()
    key = f"{q.lower()}|{filters['from']}"
    result = _cached(key)
    if result is None:
        with _gate:
            result = _cached(key)
            if result is None:
                try:
                    result = hybrid_search.engine().search(q, filters=filters)
                except Exception as e:
                    _log("search failed: " + traceback.format_exc())
                    return {"error": f"search failed: {e}"}, 500
                _store(key, result)
                _log(f"search {q!r}: {result['took_ms']} ms {result['counts']} {result['warnings'] or ''}")
    if first_nonempty and not band:
        band = next((b for b in hybrid_search.BANDS if result["counts"].get(b)), "exact")
    rows = [r for r in result["results"] if not band or r["band"] == band]
    body = {k: v for k, v in result.items() if k != "results"}
    shown = rows[(page - 1) * size: page * size]
    hybrid_search.engine()._fill_texts(shown)       # rows come without text when HSEARCH_LAZY_TEXT is on
    body.update(band=band or None, page=page, page_size=size, band_total=len(rows), results=shown)
    return body, 200


@app.route("/api/health")
def api_health():
    e = hybrid_search.engine()
    out = {"search_vocab_keys": len(e.k1_list), "segments": e.n_segments,
           "archive_languages": e.archive_languages(),
           "added_languages": e.added_languages(),
           "full_forms": e.full_forms.n if hybrid_search.USE_FULL_FORMS else "off",
           "cache_entries": len(_cache), **_state}
    for name, url in (("translit", hybrid_search.TRANSLIT_URL + "/health"),
                      ("translate", hybrid_search.TRANSLATE_URL + "/health")):
        try:
            out[name] = requests.get(url, timeout=3).status_code
        except Exception as ex:
            out[name] = f"down: {str(ex)[:60]}"
    if RELATED_ON:
        try:
            h = requests.get(RELATED_URL + "/health", timeout=3).json()
            out["related"] = {k: h.get(k) for k in ("ok", "phase", "rows", "lag_ids", "waiting_for_english", "last_error")}
            out["related"]["days"] = len(h.get("days") or {})
        except Exception as ex:
            out["related"] = f"down: {str(ex)[:60]}"
    else:
        out["related"] = "off (HSEARCH_RELATED=0)"
    return jsonify(out)


# ---------------------------------------------------------------------------
# The dashboard's OWN Search page (static/js/search.js) calls this: same
# request parameters and the same response shape as dashboard /api/dash/search,
# so the old frontend renders the new engine's results unchanged. Saved
# keywords (parent + enabled sub-keywords) and and/or/not expressions are
# evaluated here too, so every search the page makes runs on the new logic;
# the dashboard's own endpoint only answers if this service is unreachable.
# ---------------------------------------------------------------------------
BAND_CODE = {"exact": 0, "close": 1, "partial": 2, "distant": 3}
# Related (2026-10-20, user: "make hybrid word search + Arctic/Gemma vector search the default search/Related path"):
# chunks about the same thing in other words, from related_service.py, in two tabs after the word tabs. Never a row a
# word tab already has, so a word tab's count never changes because of them.
RELATED_CODE, RELATED_MORE_CODE = 4, 5
BAND_LABELS = {"0": "Exact", "1": "Close", "2": "Partial", "3": "Distant",
               str(RELATED_CODE): "Related", str(RELATED_MORE_CODE): "More related"}
COLLAPSE_SEC = int(os.environ.get("SEARCH_COLLAPSE_SEC", "120"))
DEGRADED_REUSE_SEC = 30
# A Partial name group smaller than this is listed under "Others" (who chips).
WHO_MIN_ROWS = int(os.environ.get("HSEARCH_WHO_MIN_ROWS", "5"))
_dash_cache = collections.OrderedDict()
_names = {"at": 0.0, "map": {}}


@app.after_request
def _cors(resp):
    # The dashboard page lives on :5003 and calls this service on :5010.
    if request.path.startswith("/api/"):
        resp.headers["Access-Control-Allow-Origin"] = "*"
        # The export's file name, readable by the page's fetch().
        resp.headers["Access-Control-Expose-Headers"] = "Content-Disposition"
    return resp


def _dt(v):
    v = (v or "").replace("T", " ").strip()
    return v if not v or len(v) > 16 else v + ":00"


def _said_ts(air, start):
    try:
        return datetime.datetime.fromisoformat(str(air)).timestamp() + float(start or 0)
    except Exception:
        return 0.0


def _channel_names(cur):
    if time.time() - _names["at"] > 600:
        # A plain cursor of its own: the callers pass a RealDictCursor, and
        # dict() over its rows mapped "slug" -> "name" once instead of each
        # channel to its name, so every row showed its slug (NDTV24x7, not
        # NDTV 24x7) from 2026-09-24 until 2026-09-28.
        plain = cur.connection.cursor()
        plain.execute("SELECT slug, name FROM channel_config")
        _names.update(at=time.time(), map={slug: name or slug for slug, name in plain.fetchall()})
    return _names["map"]


class _Collect:
    """What the page shows beside the rows: matched spellings, why each one
    matched, warnings -- gathered across every leaf that was searched."""

    def __init__(self):
        self.warnings, self.why, self.hits = [], {}, collections.Counter()
        self.variants = {}                     # leaf text -> what it was searched as (query_variants)
        self.leaf_rows = {}                    # leaf text -> its word rows (Related: which chunks SAY each side)
        self.lock = threading.Lock()           # the sides of an and/or run at once


def _term_set(eng, text, filters, col, restrict=None):
    """{segment id: record} for one word or phrase, from the new engine (only among `restrict` ids if given)."""
    key = json.dumps([text, filters], sort_keys=True, default=str) if LEAF_REUSE and restrict is None else None
    hit = None
    if key:
        with _cache_lock:
            h = _leaf_cache.get(key)
            if h and time.time() - h[0] < CACHE_SEC:
                _leaf_cache.move_to_end(key)
                hit = h
    if hit:
        res, qv = hit[1], hit[2]
    else:
        with _gate:
            res = eng.search(text, restrict=restrict, filters=filters)
        eng.label_partials(res, text)
        # the query's own transliterations and translations, for the expanded query;
        # not when a service failed (the search's answers are cached, a failure is not)
        qv = []
        if not any("unavailable" in w for w in res.get("warnings") or []):
            try:
                qv = eng.query_variants(text, (res.get("case_info") or {}).get("reading"))
            except Exception as e:
                _log(f"query variants for {text!r} failed: {e!r}")
        if key and not res.get("warnings"):
            slim = {"warnings": [], "results": [{k: r[k] for k in _LEAF_FIELDS if k in r} for r in res["results"]]}
            with _cache_lock:
                _leaf_cache[key] = (time.time(), slim, qv)
                while len(_leaf_cache) > LEAF_CACHE_MAX:
                    _leaf_cache.popitem(last=False)
    with col.lock:
        col.variants[text] = qv
        rows = _term_rows(res, col)
        col.leaf_rows[text] = rows
        return rows


def _term_rows(res, col):
    col.warnings += res.get("warnings") or []
    out = {}
    for r in res["results"]:
        code = BAND_CODE.get(r["band"])
        if code is None:
            continue
        for m in r["matched"]:
            col.hits[m["word"]] += 1
            w = col.why.get(m["word"])
            if not w or m["score"] * 100 > w["score"]:
                col.why[m["word"]] = {"why": m["kind"], "score": round(m["score"] * 100), "reads": []}
                # An abbreviation's letters (आई आर डी ए -> IRDA): the page shows
                # them instead of romanizing each letter name ("aaee aar dee").
                if m.get("letters"):
                    col.why[m["word"]]["letters"] = m["letters"]
        out[r["id"]] = {"id": r["id"], "code": code, "score": r["score"], "channel": r["channel"],
                        "ts": _said_ts(r["air_time"], r["start_sec"]),
                        "words": set(r.get("highlight") or []),
                        "mwords": {m["word"] for m in r["matched"]},
                        "phrases": {" ".join(m["word"] for m in r["matched"])} if len(r["matched"]) > 1 else set(),
                        # what this row matched, in query order: (spelling, letters, own) --
                        # read into English for the Matched line (_english_of); own = 1:
                        # its own reading, never the typed word (_own_reading)
                        "parts": (tuple((m["word"], _display_english(m, _own_reading(m, r["band"])),
                                         int(_own_reading(m, r["band"]))) for m in r["matched"]),)
                                 if r["matched"] else (),
                        "who": r.get("who")}
    return out


# Anything that is not part of a word, as the index reads it (fts_norm blanks the
# punctuation, the parser everything else): a list of marks missed the
# ASR's "Procter ⁇ Gamble", so a P&G row showed its words "found apart".
_HL_SEP = r"(?:[^\wऀ-෿\u200c\u200d]|_)+"
_HL_WORD = r"[\wऀ-෿‌‍]"


def _row_highlight(text, r):
    """What one row highlights: each matched phrase as it is written in THIS
    row ("मुख्यमंत्री योगी", "Chief Minister, Yogi"), plus the matched words
    that are not part of a phrase found here. The page used to mark every
    spelling of the whole search in every row, so a "CM yogi" row lit up each
    मुख्यमंत्री, "minister" and योगी wherever they stood, not the phrase
    (user, 2026-10-05). A row whose words are apart keeps its words."""
    text = text or ""
    found, covered = set(), set()
    inside = lambda w: all(t.lower() in covered for t in w.split())

    def scan(p):
        toks = p.split()
        pat = rf"(?<!{_HL_WORD})" + _HL_SEP.join(re.escape(t) for t in toks) + rf"(?!{_HL_WORD})"
        for m in re.finditer(pat, text, re.I):
            found.add(m.group(0))
            covered.update(t.lower() for t in toks)

    for p in sorted(r["phrases"], key=len, reverse=True):
        scan(p)
    # a matched span of several words (सी एम, chief minister) that is not
    # already inside a phrase found here
    for w in sorted((w for w in r["words"] if " " in w), key=len, reverse=True):
        if not inside(w):
            scan(w)
    if not found:
        return sorted(r["words"], key=len, reverse=True)
    extra = {w for w in r["mwords"] if not inside(w)}
    return sorted(found | extra, key=len, reverse=True)


def _union(sets):
    out = {}
    for st in sets:
        for sid, r in st.items():
            cur = out.get(sid)
            if cur is None:
                out[sid] = dict(r, words=set(r["words"]), phrases=set(r["phrases"]), mwords=set(r["mwords"]),
                                parts=tuple(r.get("parts") or ()))
            else:
                if (r["code"], -r["score"]) < (cur["code"], -cur["score"]):
                    cur.update(code=r["code"], score=r["score"], who=r.get("who"))
                cur["words"] |= r["words"]
                cur["phrases"] |= r["phrases"]
                cur["mwords"] |= r["mwords"]
                cur["parts"] = tuple(dict.fromkeys(cur["parts"] + tuple(r.get("parts") or ())))
    return out


# A NOT removes segments where the excluded term is really said -- an exact or
# close match -- not ones that merely hold part of it or a weak sound-alike.
NOT_REMOVES_UP_TO = 1


def _evaluate_all(nodes, eng, filters, col, restrict=None):
    """Every side of an and / or / not, and every chip, searched at the same
    time rather than one after another: "modi or rahul gandhi" took modi's
    time PLUS rahul gandhi's (13.3 s). Answers come back in node order; _gate
    still caps how many engine searches run at once."""
    nodes = list(nodes)
    if len(nodes) < 2:
        return [_evaluate(n, eng, filters, col, restrict) for n in nodes]
    with ThreadPoolExecutor(len(nodes)) as ex:
        return list(ex.map(lambda n: _evaluate(n, eng, filters, col, restrict), nodes))


def _pool_ids(eng, word_sets, filters):
    """Ids of the rows that hold a matched spelling of every side (AND_POOL), newest first, at most AND_POOL_MAX;
    the same window, channels and index hints as hybrid_search._fetch, but no limit before the sides combine."""
    def form(w):
        toks = [t.lower() if t.isascii() else t for t in hybrid_search._TOKEN.findall(w)]
        return "" if not toks else hybrid_search._lex(toks[0]) if len(toks) == 1 else \
            "(" + " <-> ".join(hybrid_search._lex(t) for t in toks) + ")"
    sides = [hybrid_search._or([form(w) for w in sorted(ws)]) for ws in word_sets]
    if not all(sides):
        return []
    where, args = "s.tsv @@ to_tsquery('hindi_fts', %s)", ["(" + ") & (".join(sides) + ")"]
    if filters.get("min_id"):
        where += f" AND s.id >= {int(filters['min_id'])}"
    conds = []
    said = ("to_char((fl.air_time)::timestamp + make_interval(secs => trunc((h.start_sec)::numeric)::int), "
            "'YYYY-MM-DD HH24:MI:SS')")
    if filters.get("channels"):
        conds.append("fl.channel_slug = ANY(%s)"); args.append(list(filters["channels"]))
    if filters.get("from"):
        conds.append(f"{said} >= %s"); args.append(filters["from"])
    if filters.get("to"):
        conds.append(f"{said} <= %s"); args.append(filters["to"])
    if conds:
        sql = ("WITH hits AS MATERIALIZED (SELECT s.id, s.slot_id, s.start_sec FROM segments s WHERE " + where + ") "
               "SELECT h.id FROM hits h JOIN slots fl ON fl.id = h.slot_id WHERE " + " AND ".join(conds)
               + " ORDER BY h.id DESC LIMIT %s")
    else:
        sql = f"SELECT s.id FROM segments s WHERE {where} ORDER BY s.id DESC LIMIT %s"
    with eng.conn() as con:
        cur = con.cursor()
        cur.execute("SET enable_seqscan = off")
        if filters.get("min_id"):
            cur.execute("SET enable_indexscan = off")
        cur.execute(sql, args + [AND_POOL_MAX])
        ids = [r[0] for r in cur.fetchall()]
        cur.execute("RESET enable_seqscan")
        cur.execute("RESET enable_indexscan")
    return ids


def _and_pool(pos, neg, sets, drops, eng, filters, col):
    """(sets, drops) for an AND with the newest-N limit applied after the sides combine (AND_POOL): the positive
    sides searched again inside the pool of rows holding all of them, the NOT sides inside the rows kept."""
    t0 = time.time()
    common0 = set(sets[0]).intersection(*map(set, sets[1:]))
    pool = []
    if len(pos) > 1:
        words = [set().union(*(r["mwords"] for r in st.values())) if st else set() for st in sets]
        if all(words):
            pool = _pool_ids(eng, words, filters)
            if len(pool) > len(common0):
                side = _Collect()
                sets = _evaluate_all(pos, eng, filters, side, pool)
                with col.lock:
                    col.warnings += side.warnings
                    for t, rows in side.leaf_rows.items():
                        col.leaf_rows.setdefault(t, {}).update(rows)
    keep = set(sets[0]).intersection(*map(set, sets[1:]))
    if neg and keep:
        drops = _evaluate_all(neg, eng, filters, _Collect(), sorted(keep))
    _log(f"and pool: {len(common0):,} rows before, pool {len(pool):,}, {len(keep):,} after"
         f"{', NOT searched inside them' if neg else ''} ({time.time() - t0:.1f}s)")
    return sets, drops


def _evaluate(node, eng, filters, col, restrict=None):
    """Boolean expressions (query_parse: and / or / not, "quotes", brackets,
    case-insensitive) evaluated over the new engine's per-leaf answers. A
    segment's band under AND is its WEAKEST side's band."""
    if node is None:
        return {}
    if isinstance(node, query_parse.Leaf):
        return _term_set(eng, node.text, filters, col, restrict)
    if isinstance(node, query_parse.Or):
        return _union(_evaluate_all(node.kids, eng, filters, col, restrict))
    if isinstance(node, query_parse.And):
        pos = [k for k in node.kids if not isinstance(k, query_parse.Not)]
        neg = [k.child for k in node.kids if isinstance(k, query_parse.Not)]
        if not pos:
            return {}
        got = _evaluate_all(pos + neg, eng, filters, col, restrict)
        sets, drops = got[:len(pos)], got[len(pos):]
        if AND_POOL and restrict is None:
            sets, drops = _and_pool(pos, neg, sets, drops, eng, filters, col)
        common = set(sets[0])
        for st in sets[1:]:
            common &= set(st)
        out = {}
        for sid in common:
            recs = [st[sid] for st in sets]
            out[sid] = dict(recs[0], code=max(r["code"] for r in recs), score=min(r["score"] for r in recs),
                            words=set().union(*(r["words"] for r in recs)),
                            phrases=set().union(*(r["phrases"] for r in recs)),
                            mwords=set().union(*(r["mwords"] for r in recs)),
                            parts=tuple(dict.fromkeys(p for r in recs for p in r.get("parts") or ())))
        for drop in drops:
            for sid, r in drop.items():
                if r["code"] <= NOT_REMOVES_UP_TO:
                    out.pop(sid, None)
        return out
    if isinstance(node, query_parse.Not):
        return {}                      # "not x" alone asks for nothing
    return {}


def _related_leaves(node, neg=False, out=None):
    """{leaf text: lowest score related_service must return for it}: RELATED_MIN for a word asked for, RELATED_NOT
    for one excluded by NOT."""
    out = {} if out is None else out
    if isinstance(node, query_parse.Leaf):
        need = RELATED_NOT if neg else RELATED_MIN
        out[node.text] = min(out.get(node.text, need), need)
    elif isinstance(node, query_parse.Not):
        _related_leaves(node.child, True, out)
    elif node is not None:
        for k in node.kids:
            _related_leaves(k, neg, out)
    return out


def _bn_translations(texts):
    """({text: its Bengali translation} for the texts written in Latin letters, warning or None, seconds)."""
    out, warn, t0 = {}, None, time.time()
    for t in texts:
        if not t.isascii() or not re.search(r"[A-Za-z]", t):
            continue
        if t in _bn_cache:
            out[t] = _bn_cache[t]
            continue
        left = RELATED_BN_WAIT - (time.time() - t0)
        try:
            if left < 0.5:
                raise requests.exceptions.Timeout()
            r = requests.get(hybrid_search.TRANSLATE_URL + "/translate", timeout=left,
                             params={"word": t, "langs": "bengali"})
            r.raise_for_status()
            form = (((r.json() or {}).get("bengali") or [""])[0] or "").strip()
        except Exception as e:
            why = "translator busy" if isinstance(e, requests.exceptions.Timeout) else str(e)[:80]
            warn = f"Bengali query for the Related tabs unavailable ({why}); the next search has it"
            continue
        if form and form != t:
            if len(_bn_cache) >= 5000:
                _bn_cache.clear()
            _bn_cache[t] = out[t] = form
    return out, warn, time.time() - t0


def _related_fetch(trees, filters):
    """related_service's scores for every word of the query, or None if it is down or slow (the word tabs are
    then the whole answer; nothing else changes). Runs while the word search runs."""
    leaves = {}
    for t in trees:
        _related_leaves(t, False, leaves)
    if not leaves:
        return None
    bn, bn_warn, bn_secs = _bn_translations(list(leaves)) if RELATED_BN_QUERY else ({}, None, 0.0)
    asked = dict(leaves)
    for t, f in bn.items():
        asked[f] = min(asked.get(f, leaves[t]), leaves[t])
    try:
        r = requests.post(RELATED_URL + "/score", timeout=RELATED_TIMEOUT,
                          json={"leaves": [[t, s] for t, s in asked.items()], "from": filters.get("from") or "",
                                "to": filters.get("to") or "", "channels": filters.get("channels") or []})
        r.raise_for_status()
        d = r.json()
        if not d.get("ready"):
            return None
        got = {"leaves": {t: {int(i): s for i, s in v} for t, v in d["leaves"].items()},
               "meta": {int(i): v for i, v in d["meta"].items()}, "secs": d.get("secs")}
    except Exception as e:
        _log(f"related search unavailable: {e!r}")
        return None
    if RELATED_BN_QUERY:
        # the Bengali text's hits, kept on Bengali and Assamese chunks only, under the word they translate
        got["bn"] = {t: {i: s for i, s in got["leaves"].get(f, {}).items()
                         if got["meta"].get(i) and got["meta"][i][2] in RELATED_BN_LANGS} for t, f in bn.items()}
        got["bn_warn"] = bn_warn
        _log(f"related bn: {len(bn)}/{len(leaves)} translated in {bn_secs:.2f}s {bn} "
             f"+{sum(len(v) for v in got['bn'].values())} bn/as scores{' ' + bn_warn if bn_warn else ''}")
    return got


def _related_eval(node, got, col):
    """{segment id: Related score} for one parsed query, by the rule in RELATED_* above."""
    if node is None:
        return {}
    if isinstance(node, query_parse.Leaf):
        out = dict(got["leaves"].get(node.text) or {})
        for sid, s in ((got.get("bn") or {}).get(node.text) or {}).items():
            if s > out.get(sid, s - 1):
                out[sid] = s
        for sid, r in (col.leaf_rows.get(node.text) or {}).items():
            if r["code"] <= NOT_REMOVES_UP_TO:             # the chunk says it
                out[sid] = max(out.get(sid, RELATED_SAID), RELATED_SAID)
        return out
    if isinstance(node, query_parse.Or):
        out = {}
        for k in node.kids:
            for sid, s in _related_eval(k, got, col).items():
                out[sid] = max(out.get(sid, s), s)
        return out
    if isinstance(node, query_parse.And):
        pos = [k for k in node.kids if not isinstance(k, query_parse.Not)]
        neg = [k.child for k in node.kids if isinstance(k, query_parse.Not)]
        if not pos:
            return {}
        sides = [_related_eval(k, got, col) for k in pos]
        out = sides[0]
        for st in sides[1:]:
            out = {sid: min(s, st[sid]) for sid, s in out.items() if sid in st}
        for k in neg:
            for sid, s in _related_eval(k, got, col).items():
                if s >= RELATED_NOT:
                    out.pop(sid, None)
        return out
    return {}


def _related_rows(trees, got, col, per):
    """Related rows for the page: score >= RELATED_MIN, >= RELATED_MIN_WORDS words, in no word tab. A row keeps the
    words of any side it says (AND), so the page can mark them."""
    if not got:
        return {}
    best = {}
    for t in trees:
        for sid, s in _related_eval(t, got, col).items():
            best[sid] = max(best.get(sid, s), s)
    out = {}
    for sid, s in best.items():
        m = got["meta"].get(sid)
        if s < RELATED_MIN or sid in per or not m or m[3] < RELATED_MIN_WORDS:
            continue
        said = [rows[sid] for rows in col.leaf_rows.values() if sid in rows]
        out[sid] = {"id": sid, "code": RELATED_CODE if s >= RELATED_SHOW else RELATED_MORE_CODE, "score": float(s),
                    "channel": m[1], "ts": float(m[0]),
                    "words": set().union(*(r["words"] for r in said)) if said else set(),
                    "phrases": set().union(*(r["phrases"] for r in said)) if said else set(),
                    "mwords": set().union(*(r["mwords"] for r in said)) if said else set(),
                    "parts": tuple(dict.fromkeys(p for r in said for p in r.get("parts") or ())), "who": None}
    return out


def _keyword_texts(ids):
    """A saved keyword searches as itself plus its enabled sub-keywords."""
    con = psycopg2.connect(os.environ["PG_DSN"])
    try:
        cur = con.cursor()
        cur.execute("SELECT id, keyword FROM keywords WHERE id = ANY(%s)", (ids,))
        roots = cur.fetchall()
        cur.execute("SELECT parent_id, keyword FROM keywords WHERE parent_id = ANY(%s) AND enabled = 1", (ids,))
        kids = collections.defaultdict(list)
        for pid, kw in cur.fetchall():
            kids[pid].append(kw)
    finally:
        con.close()
    return [{"id": rid, "keyword": kw, "children": kids.get(rid, [])} for rid, kw in roots]


def _dash_build(terms, keywords, filters, collapse_sec):
    """Every chip and saved keyword searched by the new engine (OR across
    them), merged per segment at its best band, folded like the dashboard: a
    channel's hits within collapse_sec of each other in the same band become
    one row carrying +N. With GROUP_REUSE the ungrouped answer of the same
    words and filters, if kept, is grouped again instead of searched again."""
    if not GROUP_REUSE:
        return _dash_group(_dash_base(terms, keywords, filters), collapse_sec)
    key = json.dumps([terms, keywords, filters])
    with _cache_lock:
        hit = _base_cache.get(key)
    if hit and time.time() - hit[0] < (CACHE_SEC if not hit[1]["warnings"] else DEGRADED_REUSE_SEC):
        return _dash_group(hit[1], collapse_sec)
    base = _dash_base(terms, keywords, filters)
    with _cache_lock:
        _base_cache[key] = (time.time(), base)
        while len(_base_cache) > 50:
            _base_cache.popitem(last=False)
    return _dash_group(base, collapse_sec)


def _dash_base(terms, keywords, filters):
    """The search before grouping: every word row, what the page shows beside them, and the meaning search."""
    eng = hybrid_search.engine()
    col = _Collect()
    texts = list(terms) + [t for k in keywords for t in [k["keyword"]] + k["children"]]
    trees = [query_parse.parse(t) for t in dict.fromkeys(texts)]
    # The Related scores are fetched while the word search runs; they need its answer only to apply the rule.
    rel = _rel_pool.submit(_related_fetch, trees, filters) if RELATED_ON else None
    per = _union(_evaluate_all(trees, eng, filters, col))
    variants = set()
    for r in per.values():
        variants |= r["words"] | r["phrases"]
    return {"per": per, "trees": trees, "col": col, "rel": rel, "warnings": list(dict.fromkeys(col.warnings)),
            "variants": sorted(variants, key=len, reverse=True),
            "matched_variants": [w for w, _n in col.hits.most_common(80)], "why": col.why,
            "query_variants": [{"term": t, "variants": col.variants[t]} for t in sorted(
                col.variants, key=lambda t: (" ".join(texts).lower().find(t.lower()), t))]}


def _dash_group(base, collapse_sec):
    """A base answer folded for one collapse window, with the meaning search's rows joining when ready."""
    got = {"kept": _ordered(_folded(base["per"].values(), collapse_sec)), "warnings": list(base["warnings"]),
           "variants": base["variants"], "matched_variants": base["matched_variants"], "why": base["why"],
           "query_variants": base["query_variants"], "_rel": None}
    if base["rel"]:
        got["_rel"] = {"future": base["rel"], "trees": base["trees"], "col": base["col"], "per": base["per"],
                       "collapse": collapse_sec, "lock": threading.Lock()}
        _finish_related(got, wait=not RELATED_ASYNC)
    return got


def _folded(rows, collapse_sec):
    """A channel's hits within collapse_sec of each other in the same band, as one row carrying +N."""
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r["code"], r["channel"])].append(r)
    kept = []
    for lst in groups.values():
        lst.sort(key=lambda r: -r["ts"])
        cluster = []
        for r in lst + [None]:
            if r is not None and cluster and collapse_sec and cluster[-1]["ts"] - r["ts"] < collapse_sec:
                cluster.append(r)
                continue
            if cluster:
                best = max(cluster, key=lambda x: (x["score"], x["ts"]))
                kept.append({**best, "folded": len(cluster) - 1})
            cluster = [r] if r is not None else []
    return kept


def _ordered(kept):
    # Within a band, newest said-time first (user: "always show recent date and
    # recent slots first"). Score only breaks a tie in time.
    kept.sort(key=lambda r: (r["code"], -r["ts"], -r["score"]))
    return kept


def _finish_related(got, wait=False):
    """Fold the meaning search's rows into a built answer once it is done (or wait for it). False while it runs."""
    rel = got.get("_rel")
    if not rel:
        return True
    if not wait and not rel["future"].done():
        return False
    with rel["lock"]:
        if got.get("_rel") is None:                  # another request folded them in meanwhile
            return True
        try:
            got_rel = rel["future"].result()
        except Exception as e:
            _log(f"related search failed: {e!r}")
            got_rel = None
        related = _related_rows(rel["trees"], got_rel, rel["col"], rel["per"])
        if got_rel and got_rel.get("bn_warn"):
            got["warnings"] = list(dict.fromkeys(got["warnings"] + [got_rel["bn_warn"]]))
        got["kept"] = _ordered(got["kept"] + _folded(related.values(), rel["collapse"]))
        got["_rel"] = None
    return True


WHO_OTHERS = "_others"


def _who_key(r):
    return (r.get("who") or {}).get("key") or WHO_OTHERS


def _who_groups(rows):
    """[{key, label, n}] for the Partial tab's chips, biggest first: one per name
    group of WHO_MIN_ROWS or more rows, the rest together as "Others"."""
    n, labels = collections.Counter(), collections.defaultdict(collections.Counter)
    for r in rows:
        k = _who_key(r)
        n[k] += 1
        if r.get("who"):
            labels[k][r["who"]["label"]] += 1
    out, others = [], 0
    for k, c in n.most_common():
        if k == WHO_OTHERS or c < WHO_MIN_ROWS:
            others += c
        else:
            out.append({"key": k, "label": labels[k].most_common(1)[0][0], "n": c})
    if others:
        out.append({"key": WHO_OTHERS, "label": "Others", "n": others})
    return out


# The Related tabs' "Names often here" chips (user, 2026-10-21: "hfcl"'s Related rows were mostly HCL Tech and HDFC
# Bank and nothing on the page said so). A name is an abbreviation on the approved list (search_lists/
# abbreviations.json), written in capitals (HDFC) or spelled out letter by letter in the row's own script
# (एच डी एफ सी, एचडीएफसी). A chip needs NAMES_MIN_ROWS rows; the NAMES_SHOWN biggest are offered.
NAMES_MIN_ROWS, NAMES_SHOWN = 3, 10
_ABBR_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "search_lists", "abbreviations.json")
_abbr = {"mtime": None, "set": frozenset()}
_letter_names = {}
_CAPS = re.compile(r"\b[A-Z][A-Z&]{1,7}\b")


def _abbr_set():
    try:
        mt = os.path.getmtime(_ABBR_FILE)
        if mt != _abbr["mtime"]:
            with open(_ABBR_FILE, encoding="utf-8") as fh:
                ents = json.load(fh).get("entries") or []
            _abbr.update(mtime=mt, set=frozenset(a for a in (str(e.get("abbr") or "").upper() for e in ents)
                                                 if len(a) >= 2 and a.replace("&", "").isalnum()))
    except Exception as e:
        _log(f"abbreviation list unreadable for name chips: {e!r}")
    return _abbr["set"]


def _spelled(token, script):
    """The letters a token spells one letter-name after another (एचडीएफसी -> HDFC), or ''."""
    if script not in _letter_names:
        t = hybrid_search._acronym_table(script) or {}
        _letter_names[script] = sorted(((n, k.upper()) for k, ns in t.items() for n in ns), key=lambda x: -len(x[0]))
    names, ends = _letter_names[script], {0: ""}
    for i in range(len(token)):
        if i in ends:
            for n, k in names:
                if token.startswith(n, i) and i + len(n) not in ends:
                    ends[i + len(n)] = ends[i] + k
    return ends.get(len(token), "")


def _row_names(text, language, skip):
    """Approved abbreviations a row names, other than the searched ones (skip)."""
    abbrs, out = _abbr_set(), set()
    out.update(t for t in _CAPS.findall(text) if t in abbrs)
    script = hybrid_search._LANG_SCRIPT.get(language)
    if script and script != "latin":
        run = ""
        for tok in hybrid_search._TOKEN.findall(text) + [""]:
            s = _spelled(tok, script) if tok else ""
            if s:
                run += s
                continue
            if len(run) >= 2 and run in abbrs:
                out.add(run)
            run = ""
    return out - skip


def _name_groups(got, band, rows, skip):
    """({id: names}, [{key, label, n}]) for one Related tab, worked out once per search and kept with it."""
    cache = got.setdefault("names", {})
    if band not in cache:
        per = {}
        ids = [r["id"] for r in rows]
        if ids:
            con = psycopg2.connect(os.environ["PG_DSN"])
            try:
                cur = con.cursor()
                cur.execute("SELECT seg.id, seg.text, sl.language FROM segments seg JOIN slots sl ON sl.id = seg.slot_id "
                            "WHERE seg.id = ANY(%s)", (ids,))
                for sid, text, lang in cur.fetchall():
                    per[sid] = _row_names(text or "", lang, skip)
            finally:
                con.close()
        n = collections.Counter(k for v in per.values() for k in v)
        cache[band] = (per, [{"key": k, "label": k, "n": c} for k, c in n.most_common(NAMES_SHOWN) if c >= NAMES_MIN_ROWS])
    return cache[band]


def _said_day(r):
    return datetime.datetime.fromtimestamp(r["ts"]).strftime("%Y-%m-%d") if r.get("ts") else ""


@app.route("/api/dash/search")
def dash_search():
    a = request.args
    terms = list(dict.fromkeys(t for t in (x.strip() for x in a.getlist("q")) if t))
    page = max(1, a.get("page", 1, type=int))
    page_size = min(5000, max(1, a.get("page_size", 100, type=int)))
    offset = a.get("offset", type=int)
    offset = (page - 1) * page_size if offset is None else max(0, offset)
    collapse = a.get("collapse", type=int)
    collapse_sec = COLLAPSE_SEC if collapse is None else max(0, collapse)
    empty = {"total": 0, "page": page, "page_size": page_size, "matched_segments": 0,
             "collapse_sec": collapse_sec, "rows": [], "variants": [], "terms": [],
             "variant_why": {}, "matched_variants": [], "query_variants": [], "keywords": [], "bands": {},
             "synonyms_on": hybrid_search.USE_SYNONYMS,
             "band_labels": BAND_LABELS, "excluded_variants": [], "query_error": None,
             "translit_source": "indicxlit", "engine": "hybrid"}
    kw_ids = [int(v) for v in (a.get("keywords") or "").split(",") if v.strip().isdigit()]
    if not terms and not kw_ids:
        return jsonify(empty)
    keywords = _keyword_texts(kw_ids) if kw_ids else []
    # No date picked = the last SEARCH_DAYS days; a picked range as picked.
    filters = _floor_filters([v for v in (a.get("channels") or "").split(",") if v],
                             _dt(a.get("from")), _dt(a.get("to")))
    key = json.dumps([terms, keywords, filters, collapse_sec])
    with _cache_lock:
        hit = _dash_cache.get(key)
    # "Load more" (offset > 0) continues the list on screen, so it reads the
    # set that list came from at any age: rebuilt, it moved under the operator
    # -- counts changed and new rows at the top shifted every offset. A new
    # search gets a fresh build, and a degraded one (a helper service did not
    # answer) is reused only for the tab request that follows it at once, so
    # searching again still retries.
    age = time.time() - hit[0] if hit else None
    got = None
    if hit and (offset > 0 or age < (CACHE_SEC if not hit[1]["warnings"] else DEGRADED_REUSE_SEC)):
        got = hit[1]
    if got is None:
        try:
            got = _dash_build(terms, keywords, filters, collapse_sec)
        except Exception as e:
            _log("dashboard search failed: " + traceback.format_exc())
            return jsonify({"error": f"search failed: {e}"}), 500
        _log(f"dashboard search {terms} keywords={[k['keyword'] for k in keywords]} {filters}: "
             f"{len(got['kept'])} rows {got['warnings'] or ''}")
        with _cache_lock:
            _dash_cache[key] = (time.time(), got)
            while len(_dash_cache) > 200:
                _dash_cache.popitem(last=False)
    related_pending = not _finish_related(got)
    kept = got["kept"]
    counts = collections.Counter(r["code"] for r in kept)
    # The figures above the table are for the WHOLE search, every tab together,
    # so neither a tab click nor "load more" changes them.
    # Word results only: the Related tabs carry their own counts and never change these.
    word = [r for r in kept if r["code"] < RELATED_CODE]
    summary = {"results": len(word), "repeats": sum(r["folded"] for r in word),
               "channels": len({r["channel"] for r in word})}
    # One tab, or several shown as one list ("0,1,2,3": every word result, newest first, whatever its band).
    band = (a.get("band") or "").strip()
    codes = [int(x) for x in band.split(",") if x.strip().lstrip("-").isdigit()]
    if len(codes) == 1:
        rows = [r for r in kept if r["code"] == codes[0]]
    elif codes:
        rows = sorted((r for r in kept if r["code"] in set(codes)), key=lambda r: (-r["ts"], r["code"], -r["score"]))
    else:
        rows = kept
    # A Related tab, narrowed to the rows that name one abbreviation (_name_groups).
    name_groups, name = [], (a.get("name") or "").strip().upper()
    if len(codes) == 1 and codes[0] >= RELATED_CODE and (a.get("names") == "1" or name):
        skip = {re.sub(r"[^A-Za-z0-9&]", "", t).upper() for t in terms}
        names_of, name_groups = _name_groups(got, codes[0], rows, skip)
        if name:
            rows = [r for r in rows if name in names_of.get(r["id"], ())]
    # The Partial tab, split by the name written next to the matched word
    # (hybrid_search.label_partials): the chips, and the one picked, if any.
    who_groups, group = [], (a.get("group") or "").strip()
    if band == str(BAND_CODE["partial"]):
        who_groups = _who_groups(rows)
        if group == WHO_OTHERS:
            listed = {g["key"] for g in who_groups}
            rows = [r for r in rows if _who_key(r) not in listed or _who_key(r) == WHO_OTHERS]
        elif group:
            rows = [r for r in rows if _who_key(r) == group]
    total, matched = len(rows), len(rows) + sum(r["folded"] for r in rows)
    day_counts = collections.Counter(_said_day(r) for r in rows)
    want = rows[offset:offset + page_size]
    out = []
    if want:
        con = psycopg2.connect(os.environ["PG_DSN"])
        try:
            cur = con.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
            cur.execute("""
                SELECT seg.id AS segment_id, seg.slot_id, seg.text, seg.start_sec, seg.end_sec,
                       sl.channel_slug, sl.language, sl.source_ref,
                       to_char((sl.air_time)::timestamp + make_interval(secs => trunc((seg.start_sec)::numeric)::int),
                               'YYYY-MM-DD HH24:MI:SS') AS air_time
                FROM segments seg JOIN slots sl ON sl.id = seg.slot_id WHERE seg.id = ANY(%s)""",
                        ([r["id"] for r in want],))
            by_id = {r["segment_id"]: r for r in cur.fetchall()}
            names = _channel_names(cur)
        finally:
            con.close()
        for r in want:
            d = by_id.get(r["id"])
            if d:
                out.append({**d, "match_band": r["code"], "folded": r["folded"], "hl": _row_highlight(d["text"], r),
                            "mparts": _row_parts(d["text"], r),
                            "channel_name": names.get(d["channel_slug"], d["channel_slug"]),
                            "duration_sec": (d["end_sec"] or 0) - (d["start_sec"] or 0),
                            "offset_sec": d["start_sec"]})
    translit_down = any("transliteration" in w for w in got["warnings"])
    return jsonify({**empty, "total": total, "matched_segments": matched, "rows": out, "keywords": keywords,
                    "variants": got["variants"], "matched_variants": got["matched_variants"],
                    "variant_why": got["why"], "query_variants": got.get("query_variants") or [],
                    "bands": {str(k): n for k, n in sorted(counts.items())},
                    "summary": summary,
                    "who_groups": who_groups, "name_groups": name_groups, "day_counts": dict(day_counts),
                    "related_pending": related_pending,
                    "translit_source": "rule-based" if translit_down else "indicxlit",
                    "warnings": got["warnings"]})


# ---------------------------------------------------------------------------
# Export: the search on screen as an Excel workbook (user, 2026-09-28). One
# sheet per tab, the tab's columns, all of the tab's rows, not only the ones
# loaded. It follows the "Group repeats" switch, so each sheet has exactly as
# many rows as its tab says: on, one row per mention with its +N as "Repeats";
# off, every matching segment on its own row.
# ---------------------------------------------------------------------------
EXPORT_SHEETS = ((0, "Exact"), (1, "Close"), (2, "Partial"), (3, "Distant"), (RELATED_CODE, "Related"),
                 (RELATED_MORE_CODE, "More related"))
# -- "Matched" in English (user, 2026-10-07: एल के आडवाणी read back as "ell key
# advani"; show the MATCHED word in English -- LK Advani -- not a letter-by-letter
# romanization and not the query as typed: मैट संधु is "Matt Sandhu").
EXPORT_ENGLISH_MAX = 600
_ROMAN_CODE = {"hindi": "hi", "marathi": "mr", "gujarati": "gu", "punjabi": "pa", "telugu": "te",
               "kannada": "kn", "tamil": "ta", "bengali": "bn", "odia": "or", "malayalam": "ml",
               "urdu": "ur", "maithili": "mai", "assamese": "as"}
_english_cache = {}
_english_lock = threading.Lock()


def _row_parts(text, r):
    """[[[spelling, letters, own], ...], ...]: what a row matched, one list per
    phrase; an English row's words as written in its text (Advani, L.K.);
    own = 1: read without preferring the typed word (_own_reading)."""
    out = []
    for phrase in r.get("parts") or ():
        cur = []
        for w, letters, *own in phrase:
            if w.isascii():
                m = re.search(rf"(?<![\w]){re.escape(w)}(?![\w])", text or "", re.I)
                cur.append([m.group(0) if m else w, "", 0])
            else:
                cur.append([w, letters, own[0] if own else 0])
        if cur and cur not in out:
            out.append(cur)
    return out


def _letters_reading(word):
    """'एल के' / 'एलके' -> 'LK': a run of 2+ letter names is an initialism."""
    script = phoneme.script_of(word)
    table = hybrid_search._acronym_table(script)
    if not table:
        return None
    rev = {}
    for letter, names in table.items():
        for n in names:
            rev.setdefault(n, letter)
    toks = word.split()
    if len(toks) > 1:
        got = [rev.get(t) for t in toks]
        return "".join(got).upper() if all(got) else None
    rest, got = word, []
    names = sorted(rev, key=len, reverse=True)
    while rest:
        n = next((n for n in names if rest.startswith(n)), None)
        if n is None:
            return None
        got.append(rev[n])
        rest = rest[len(n):]
    return "".join(got).upper() if len(got) >= 2 else None


# kinds of match whose spelling IS the typed word in another script: its English is
# that word (मैड for "mad" is Mad, आडवाणी is Advani, पुलिस is police); spellings
# found by sound (मैट, the anchored ones) get their own reading (Matt)
_SAME_WORD_KINDS = {"exact", "transliteration", "translation", "synonym", "alias", "spoken as a word"}


def _own_reading(m, band):
    """Is this piece of a Close / Distant row read as the transcript writes it?
    Yes unless the piece itself is an exact spelling of the typed word (score
    1.0, a kind of _SAME_WORD_KINDS, no "+inflection"). Printed as the typed
    word, Punjabi ਭਾਰਤ ("Bharat", translation+inflection, 0.82) read
    "Bharatiya Janata party" on a Close BJP row, and the reader took the row
    for an Exact one (user, 2026-10-12); ਜਨਤਾ beside it stays "Janata"."""
    return band != "exact" and not (str(m.get("kind") or "") in _SAME_WORD_KINDS
                                    and (m.get("score") or 0) >= 1.0)


def _display_english(m, own=False):
    """The English to print for one matched piece, when it is known without
    reading the spelling: the letters, a full form's English, or the typed
    word the spelling was made from (not for an own-reading piece,
    _own_reading). "" -> read it (_english_of)."""
    if m.get("letters"):
        return m["letters"]
    ff = _full_form_english(m)
    if ff:
        return ff
    if not own and not m["word"].isascii() and str(m.get("kind") or "").split("+")[0] in _SAME_WORD_KINDS:
        return _cased_word(m.get("slot") or "")
    return ""


def _cased_word(tok):
    """A Latin word in the English channels' case: SEBI, Advani, police."""
    tok = (tok or "").lower()
    if not tok:
        return ""
    _d, n, cr, ur = _stats([tok])[tok]
    if n >= 5 and ur >= hybrid_search.ACRONYM_UPPER_RATIO:
        return tok.upper()
    if n >= 5 and cr >= hybrid_search.NAME_CAP_RATIO:
        return tok[:1].upper() + tok[1:]
    return tok


def _name_case(words):
    """One phrase, one case: a phrase holding a name or an abbreviation is
    written as a name -- "Mad Sandhu", "Chief Minister Yogi", not "mad Sandhu"."""
    if any(any(ch.isupper() for ch in w) for w in words):
        return [w[:1].upper() + w[1:] if w[:1].islower() else w for w in words]
    return words


def _full_form_english(m):
    """A full-form match's English (मुख्यमंत्री for CM -> "Chief Minister")."""
    kind = str(m.get("kind") or "")
    return kind.split(": ", 1)[1] if kind.startswith("full form of ") and ": " in kind else ""


_beam_cache = {}
_latin_stats = {}


def _beams(toks, code):
    """{token: [roman reading, ...]} from the transliteration service, cached."""
    out, todo = {}, []
    for t in dict.fromkeys(toks):
        with _english_lock:
            hit = _beam_cache.get((t, code))
        if hit is None:
            todo.append(t)
        else:
            out[t] = hit
    for i in range(0, len(todo), 60):
        chunk = todo[i:i + 60]
        resp = requests.get(hybrid_search.TRANSLIT_URL + "/romanize",
                            params=[("word", t) for t in chunk] + [("lang", code), ("topk", 6), ("min_score", 0)],
                            timeout=120)
        resp.raise_for_status()
        got = resp.json().get("roman") or {}
        with _english_lock:
            for t in chunk:
                out[t] = _beam_cache[(t, code)] = [c for c in got.get(t) or [] if c]
            if len(_beam_cache) > 100000:
                _beam_cache.clear()
    return out


def _stats(terms):
    """{latin term: (doc, cap_n, cap_ratio, upper_ratio)} -- how the English channels write it."""
    need = [t for t in dict.fromkeys(terms) if t not in _latin_stats]
    if need:
        con = psycopg2.connect(os.environ["PG_DSN"])
        try:
            cur = con.cursor()
            cur.execute("SELECT v.term, coalesce(sv.doc, 0), coalesce(v.cap_n, 0), coalesce(v.cap_ratio, 0), "
                        "coalesce(v.upper_ratio, 0) FROM search_vocab v LEFT JOIN segments_vocab sv "
                        "ON sv.term = v.term WHERE v.script = 'latin' AND v.term = ANY(%s)", (need,))
            got = {t: (d, n, cr, ur) for t, d, n, cr, ur in cur.fetchall()}
        finally:
            con.close()
        with _english_lock:
            for t in need:
                _latin_stats[t] = got.get(t, (0, 0, 0.0, 0.0))
            if len(_latin_stats) > 200000:
                _latin_stats.clear()
    return {t: _latin_stats.get(t, (0, 0, 0.0, 0.0)) for t in terms}


def _english_of(words, language, asked=()):
    """{native word: its English spelling} for the Matched line.
      - a run of letter names -> the letters (एल के -> LK, पीएम -> PM)
      - else the romanizer's candidates: a word the operator typed when it is
        among them (आडवाणी -> advani, मैड -> mad: the same word), otherwise the
        one the English channels write most (मैट -> matt, सेबी -> sebi); in the
        English channels' case (SEBI, Advani, Matt, police)
      - a known spelling + a case ending reads as the spelling (સેબીના -> SEBI,
        గాంధీతో -> Gandhi) when the stem reads as a word the English channels use more
    The MATCHED word, never the query itself: मैट stays Matt for "mad sandhu"."""
    code = _ROMAN_CODE.get((language or "").lower(), "hi")
    asked = {a.lower() for t in asked for a in hybrid_search._TOKEN.findall(t or "")}
    out, todo = {}, []
    for w in dict.fromkeys(words):
        (out.__setitem__(w, w) if w.isascii() else todo.append(w))
    if not todo:
        return out
    letters = {w: _letters_reading(w) for w in todo}
    toks = {t for w in todo if not letters[w] for t in hybrid_search._TOKEN.findall(w)}
    stems = {}
    for t in toks:
        sc = phoneme.script_of(t)
        stems[t] = [t[:-k] for k in range(1, 5) if len(t) - k >= 3
                    and hybrid_search._case_ending(sc, t[-k:], True)]
    beams = _beams(sorted(toks | {x for v in stems.values() for x in v}), code)
    stats = _stats(sorted({c.lower() for b in beams.values() for c in b}))

    def pick(tok):
        """(reading, uses by the English channels, typed?) for one token."""
        beam = [c.lower() for c in beams.get(tok) or []]
        if not beam:
            return tok, 0, False
        typed = [c for c in beam if c in asked]
        c = typed[0] if typed else max(beam, key=lambda x: (stats.get(x, (0,))[0], -beam.index(x)))
        return c, stats.get(c, (0,))[0], bool(typed)

    cased = _cased_word

    def read(tok):
        best = pick(tok)
        for st in stems.get(tok) or []:          # longest stem first
            cand = pick(st)
            if (cand[2] and not best[2]) or (cand[2] == best[2] and cand[1] > best[1] and cand[1] >= 20):
                best = cand
                break
        return cased(best[0]) if best[0] != tok else tok

    for w in todo:
        out[w] = letters[w] or " ".join(read(t) for t in hybrid_search._TOKEN.findall(w))
    return out


def _english_phrases(parts, english, sep=" ", own_english=None):
    """Each matched phrase of a row in English, from _row_parts + _english_of
    (own_english: the readings made without the typed words, for own pieces);
    words found apart (Distant) joined by " … ", never read as the phrase."""
    out = []
    own_english = english if own_english is None else own_english
    for phrase in parts:
        en = sep.join(_name_case([letters or (w if w.isascii() else (own_english if own else english).get(w) or w)
                                  for w, letters, own in phrase]))
        if en and en not in out:
            out.append(en)
    return out


@app.route("/api/dash/english")
def dash_english():
    """{english: {word: English spelling}} for the page's Matched line."""
    words = [w.strip() for w in request.args.getlist("word") if w.strip()][:400]
    lang = request.args.get("lang") or "hindi"
    asked = request.args.getlist("asked")
    if not words:
        return jsonify({"english": {}})
    try:
        return jsonify({"english": _english_of(words, lang, asked)})
    except Exception as e:
        _log("english reading failed: " + traceback.format_exc())
        return jsonify({"english": {}, "error": str(e)[:200]}), 200


EXPORT_COLUMNS = (("Date", 13), ("Time", 12), ("Transcript", 90), ("Matched", 28),
                  ("Channel", 24), ("Language", 11))
_XML_BAD = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")       # not allowed in the sheet's XML


@app.route("/api/dash/export.xlsx")
def dash_export():
    """Same parameters as /api/dash/search, collapse included; band and page are ignored."""
    import tempfile
    import xlsxwriter
    a = request.args
    terms = list(dict.fromkeys(t for t in (x.strip() for x in a.getlist("q")) if t))
    kw_ids = [int(v) for v in (a.get("keywords") or "").split(",") if v.strip().isdigit()]
    if not terms and not kw_ids:
        return jsonify({"error": "nothing to export -- search for something first"}), 400
    keywords = _keyword_texts(kw_ids) if kw_ids else []
    filters = _floor_filters([v for v in (a.get("channels") or "").split(",") if v],
                             _dt(a.get("from")), _dt(a.get("to")))
    collapse = a.get("collapse", type=int)
    collapse_sec = COLLAPSE_SEC if collapse is None else max(0, collapse)
    grouped = collapse_sec > 0
    key = json.dumps([terms, keywords, filters, collapse_sec])
    with _cache_lock:
        hit = _dash_cache.get(key)
    # The set the tabs on screen were counted from, at any age (as "load more"
    # does), so the sheets agree with the tabs; a rebuild could have moved.
    got = hit[1] if hit and not hit[1]["warnings"] else None
    if got is None:
        try:
            got = _dash_build(terms, keywords, filters, collapse_sec)
        except Exception as e:
            _log("export failed: " + traceback.format_exc())
            return jsonify({"error": f"export failed: {e}"}), 500
        if not got["warnings"]:
            with _cache_lock:
                _dash_cache[key] = (time.time(), got)
                while len(_dash_cache) > 200:
                    _dash_cache.popitem(last=False)
    _finish_related(got, wait=True)              # the export has every tab, Related included
    kept = got["kept"]

    details = {}
    con = psycopg2.connect(os.environ["PG_DSN"])
    try:
        cur = con.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        for i in range(0, len(kept), 5000):
            cur.execute("""
                SELECT seg.id, seg.text, sl.channel_slug, sl.language,
                       to_char((sl.air_time)::timestamp + make_interval(secs => trunc((seg.start_sec)::numeric)::int),
                               'YYYY-MM-DD HH24:MI:SS') AS air_time
                FROM segments seg JOIN slots sl ON sl.id = seg.slot_id WHERE seg.id = ANY(%s)""",
                        ([r["id"] for r in kept[i:i + 5000]],))
            details.update((d["id"], d) for d in cur.fetchall())
        names = _channel_names(cur)
    finally:
        con.close()

    # The Matched column in English, as the page shows it (LK Advani for एल के आडवाणी)
    native = collections.defaultdict(set)
    for r in kept:
        d = details.get(r["id"])
        if d:
            for phrase in r.get("parts") or ():
                for w, letters, *own in phrase:
                    if not letters and not w.isascii():
                        native[(d["language"] or "", bool(own and own[0]))].add(w)
    english, own_english = {}, {}
    for (lang, own), words in native.items():
        try:
            got = _english_of(sorted(words)[:EXPORT_ENGLISH_MAX], lang, () if own else terms)
        except Exception:
            got = {}
        (own_english if own else english)[lang] = got
    fd, path = tempfile.mkstemp(suffix=".xlsx")
    os.close(fd)
    try:
        wb = xlsxwriter.Workbook(path, {"constant_memory": True, "strings_to_urls": False,
                                        "strings_to_formulas": False, "strings_to_numbers": False})
        head = wb.add_format({"bold": True, "bg_color": "#DDE3EA", "border": 1})
        f_date = wb.add_format({"num_format": "d mmm yyyy", "valign": "top"})
        f_time = wb.add_format({"num_format": "h:mm:ss AM/PM", "valign": "top"})
        f_text = wb.add_format({"text_wrap": True, "valign": "top"})
        f_cell = wb.add_format({"valign": "top"})
        base_columns = EXPORT_COLUMNS + ((("Repeats", 9),) if grouped else ())
        # The Partial sheet names each row's group, as the tab's Who chips do.
        partial = [r for r in kept if r["code"] == BAND_CODE["partial"]]
        listed = {g["key"]: g["label"] for g in _who_groups(partial) if g["key"] != WHO_OTHERS}
        counts = {}
        for code, name in EXPORT_SHEETS:
            ws = wb.add_worksheet(name)
            who_col = len(base_columns) if code == BAND_CODE["partial"] else None
            columns = base_columns + ((("Name group", 28),) if who_col is not None else ())
            for col, (_title, width) in enumerate(columns):
                ws.set_column(col, col, width)
            ws.write_row(0, 0, [t for t, _w in columns], head)
            ws.freeze_panes(1, 0)
            n = 0
            for r in kept:                       # already newest first within each band
                d = details.get(r["id"]) if r["code"] == code else None
                if not d:
                    continue
                n += 1
                said = datetime.datetime.strptime(d["air_time"], "%Y-%m-%d %H:%M:%S")
                ws.write_datetime(n, 0, said, f_date)
                ws.write_datetime(n, 1, said, f_time)
                ws.write_string(n, 2, _XML_BAD.sub("", d["text"] or ""), f_text)
                en = _english_phrases(_row_parts(d["text"], r), english.get(d["language"] or "", {}),
                                      " \u2026 " if code == BAND_CODE["distant"] else " ",
                                      own_english.get(d["language"] or "", {}))
                ws.write_string(n, 3, ", ".join(en) or ", ".join(sorted(r["words"])), f_cell)
                ws.write_string(n, 4, names.get(d["channel_slug"], d["channel_slug"]), f_cell)
                ws.write_string(n, 5, (d["language"] or "").capitalize(), f_cell)
                if grouped:                      # the row's +N: more chunks of this mention
                    ws.write_number(n, 6, r["folded"], f_cell)
                if who_col is not None:
                    ws.write_string(n, who_col, listed.get(_who_key(r), "Others"), f_cell)
            ws.autofilter(0, 0, max(n, 1), len(columns) - 1)
            counts[name] = n
        wb.close()
        with open(path, "rb") as fh:
            data = fh.read()
    finally:
        os.remove(path)

    day = lambda v: (v or "")[:10] or datetime.date.today().isoformat()
    stem = re.sub(r"[^A-Za-z0-9]+", "_", " ".join(terms)).strip("_")[:60] or "search"
    fname = (f"{stem}_{day(filters['from'])}_to_{day(filters['to'])}"
             f"_{'grouped' if grouped else 'ungrouped'}.xlsx")
    _log(f"export {terms} {filters} collapse={collapse_sec}: {counts} ({len(data) // 1024} KB)")
    return app.response_class(data, mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                              headers={"Content-Disposition": f'attachment; filename="{fname}"'})


def _sync_loop():
    """Key the words ingest added since the last sync (segments_vocab is
    refreshed by ingest every VOCAB_REFRESH_SEC), and once a night recompute the
    English capitalization stats. Those tell a name or an acronym from an
    ordinary word (translation gate, split rule); they were computed once at
    build, so every English word added since had none and read as a name."""
    import build_search_vocab
    while True:
        time.sleep(SYNC_SEC)
        try:
            con = psycopg2.connect(os.environ["PG_DSN"])
            n, secs = build_search_vocab.sync(con, log=_log)
            reload = bool(n)
            today = time.strftime("%Y-%m-%d")
            if time.localtime().tm_hour == CASE_STATS_HOUR and _state.get("case_stats_day") != today:
                t = time.time()
                build_search_vocab.case_stats(con, log=_log)
                _state["case_stats_day"] = today
                reload = True
                _log(f"English case stats recomputed in {time.time() - t:.0f}s")
            con.close()
            _state.update(last_sync=time.strftime("%Y-%m-%d %H:%M:%S"), last_sync_words=n, sync_error=None)
            if reload:
                hybrid_search.engine().reload_keys()
            if hybrid_search.engine().reload_languages():
                # a channel in a new language came on: answers cached without it are short
                with _cache_lock:
                    _cache.clear()
                _dash_cache.clear()
                _log(f"search languages now {hybrid_search.engine().archive_languages()}, "
                     f"in their own pass {hybrid_search.engine().added_languages()}")
            if n:
                _log(f"search_vocab: keyed {n} new words in {secs:.0f}s")
        except Exception as ex:
            _state["sync_error"] = str(ex)[:200]
            _log("vocab sync error: " + traceback.format_exc())


if __name__ == "__main__":
    t = time.time()
    hybrid_search.engine()
    # Spawned workers re-import this file as __mp_main__; everything above the
    # guard only defines things, so starting the pool here is safe.
    hybrid_search.start_score_pool()
    _log(f"engine ready in {time.time() - t:.1f}s "
         f"({hybrid_search.SCORE_WORKERS} scoring workers, cap {hybrid_search.CAP['single']})")
    _log(f"search languages {hybrid_search.engine().archive_languages()}, "
         f"in their own pass {hybrid_search.engine().added_languages()}")
    threading.Thread(target=_sync_loop, daemon=True).start()
    app.run(host="0.0.0.0", port=PORT, threaded=True)
