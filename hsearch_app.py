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
import sys
import threading
import time
import traceback

import psycopg2
import psycopg2.extras
import requests
from flask import Flask, jsonify, request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools"))
import hybrid_search  # noqa: E402
import query_parse  # noqa: E402

PORT = int(os.environ.get("HSEARCH_PORT", "5010"))
CACHE_SEC = float(os.environ.get("HSEARCH_CACHE_SEC", "900"))
SYNC_SEC = float(os.environ.get("HSEARCH_SYNC_SEC", "600"))
CASE_STATS_HOUR = int(os.environ.get("HSEARCH_CASE_STATS_HOUR", "4"))   # local; after the 03:15 backup
MAX_CONCURRENT = int(os.environ.get("HSEARCH_MAX_CONCURRENT", "2"))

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
    result = _cached(q.lower())
    if result is None:
        with _gate:
            result = _cached(q.lower())
            if result is None:
                try:
                    result = hybrid_search.engine().search(q)
                except Exception as e:
                    _log("search failed: " + traceback.format_exc())
                    return {"error": f"search failed: {e}"}, 500
                _store(q.lower(), result)
                _log(f"search {q!r}: {result['took_ms']} ms {result['counts']} {result['warnings'] or ''}")
    if first_nonempty and not band:
        band = next((b for b in hybrid_search.BANDS if result["counts"].get(b)), "exact")
    rows = [r for r in result["results"] if not band or r["band"] == band]
    body = {k: v for k, v in result.items() if k != "results"}
    body.update(band=band or None, page=page, page_size=size, band_total=len(rows),
                results=rows[(page - 1) * size: page * size])
    return body, 200


@app.route("/api/health")
def api_health():
    e = hybrid_search.engine()
    out = {"search_vocab_keys": len(e.k1_list), "segments": e.n_segments,
           "archive_languages": e.archive_languages(),
           "cache_entries": len(_cache), **_state}
    for name, url in (("translit", hybrid_search.TRANSLIT_URL + "/health"),
                      ("translate", hybrid_search.TRANSLATE_URL + "/health")):
        try:
            out[name] = requests.get(url, timeout=3).status_code
        except Exception as ex:
            out[name] = f"down: {str(ex)[:60]}"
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
BAND_LABELS = {"0": "Exact", "1": "Close", "2": "Partial", "3": "Distant"}
COLLAPSE_SEC = int(os.environ.get("SEARCH_COLLAPSE_SEC", "120"))
_dash_cache = collections.OrderedDict()
_names = {"at": 0.0, "map": {}}


@app.after_request
def _cors(resp):
    # The dashboard page lives on :5003 and calls this service on :5010.
    if request.path.startswith("/api/"):
        resp.headers["Access-Control-Allow-Origin"] = "*"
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
        cur.execute("SELECT slug, name FROM channel_config")
        _names.update(at=time.time(), map=dict(cur.fetchall()))
    return _names["map"]


class _Collect:
    """What the page shows beside the rows: matched spellings, why each one
    matched, warnings -- gathered across every leaf that was searched."""

    def __init__(self):
        self.warnings, self.why, self.hits = [], {}, collections.Counter()


def _term_set(eng, text, filters, col):
    """{segment id: record} for one word or phrase, from the new engine."""
    with _gate:
        res = eng.search(text, filters=filters)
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
        out[r["id"]] = {"id": r["id"], "code": code, "score": r["score"], "channel": r["channel"],
                        "ts": _said_ts(r["air_time"], r["start_sec"]),
                        "words": set(r.get("highlight") or []),
                        "phrases": {" ".join(m["word"] for m in r["matched"])} if len(r["matched"]) > 1 else set()}
    return out


def _union(sets):
    out = {}
    for st in sets:
        for sid, r in st.items():
            cur = out.get(sid)
            if cur is None:
                out[sid] = dict(r, words=set(r["words"]), phrases=set(r["phrases"]))
            else:
                if (r["code"], -r["score"]) < (cur["code"], -cur["score"]):
                    cur.update(code=r["code"], score=r["score"])
                cur["words"] |= r["words"]
                cur["phrases"] |= r["phrases"]
    return out


# A NOT removes segments where the excluded term is really said -- an exact or
# close match -- not ones that merely hold part of it or a weak sound-alike.
NOT_REMOVES_UP_TO = 1


def _evaluate(node, eng, filters, col):
    """Boolean expressions (query_parse: and / or / not, "quotes", brackets,
    case-insensitive) evaluated over the new engine's per-leaf answers. A
    segment's band under AND is its WEAKEST side's band."""
    if node is None:
        return {}
    if isinstance(node, query_parse.Leaf):
        return _term_set(eng, node.text, filters, col)
    if isinstance(node, query_parse.Or):
        return _union(_evaluate(k, eng, filters, col) for k in node.kids)
    if isinstance(node, query_parse.And):
        pos = [k for k in node.kids if not isinstance(k, query_parse.Not)]
        neg = [k.child for k in node.kids if isinstance(k, query_parse.Not)]
        if not pos:
            return {}
        sets = [_evaluate(k, eng, filters, col) for k in pos]
        common = set(sets[0])
        for st in sets[1:]:
            common &= set(st)
        out = {}
        for sid in common:
            recs = [st[sid] for st in sets]
            out[sid] = dict(recs[0], code=max(r["code"] for r in recs), score=min(r["score"] for r in recs),
                            words=set().union(*(r["words"] for r in recs)),
                            phrases=set().union(*(r["phrases"] for r in recs)))
        for k in neg:
            drop = _evaluate(k, eng, filters, col)
            for sid, r in drop.items():
                if r["code"] <= NOT_REMOVES_UP_TO:
                    out.pop(sid, None)
        return out
    if isinstance(node, query_parse.Not):
        return {}                      # "not x" alone asks for nothing
    return {}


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
    one row carrying +N."""
    eng = hybrid_search.engine()
    col = _Collect()
    texts = list(terms) + [t for k in keywords for t in [k["keyword"]] + k["children"]]
    per = _union(_evaluate(query_parse.parse(t), eng, filters, col) for t in dict.fromkeys(texts))
    groups = collections.defaultdict(list)
    for r in per.values():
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
    kept.sort(key=lambda r: (r["code"], -r["score"], -r["ts"]))
    variants = set()
    for r in per.values():
        variants |= r["words"] | r["phrases"]
    return {"kept": kept, "warnings": list(dict.fromkeys(col.warnings)),
            "variants": sorted(variants, key=len, reverse=True),
            "matched_variants": [w for w, _n in col.hits.most_common(80)], "why": col.why}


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
             "variant_why": {}, "matched_variants": [], "keywords": [], "bands": {},
             "band_labels": BAND_LABELS, "excluded_variants": [], "query_error": None,
             "translit_source": "indicxlit", "engine": "hybrid"}
    kw_ids = [int(v) for v in (a.get("keywords") or "").split(",") if v.strip().isdigit()]
    if not terms and not kw_ids:
        return jsonify(empty)
    keywords = _keyword_texts(kw_ids) if kw_ids else []
    filters = {"channels": sorted(v for v in (a.get("channels") or "").split(",") if v),
               "from": _dt(a.get("from")), "to": _dt(a.get("to"))}
    key = json.dumps([terms, keywords, filters, collapse_sec])
    with _cache_lock:
        hit = _dash_cache.get(key)
        got = hit[1] if hit and time.time() - hit[0] < CACHE_SEC else None
    if got is None:
        try:
            got = _dash_build(terms, keywords, filters, collapse_sec)
        except Exception as e:
            _log("dashboard search failed: " + traceback.format_exc())
            return jsonify({"error": f"search failed: {e}"}), 500
        _log(f"dashboard search {terms} keywords={[k['keyword'] for k in keywords]} {filters}: "
             f"{len(got['kept'])} rows {got['warnings'] or ''}")
        if not got["warnings"]:
            with _cache_lock:
                _dash_cache[key] = (time.time(), got)
                while len(_dash_cache) > 200:
                    _dash_cache.popitem(last=False)
    kept = got["kept"]
    counts = collections.Counter(r["code"] for r in kept)
    band = (a.get("band") or "").strip()
    rows = [r for r in kept if r["code"] == int(band)] if band.lstrip("-").isdigit() else kept
    total, matched = len(rows), len(rows) + sum(r["folded"] for r in rows)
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
                out.append({**d, "match_band": r["code"], "folded": r["folded"],
                            "channel_name": names.get(d["channel_slug"], d["channel_slug"]),
                            "duration_sec": (d["end_sec"] or 0) - (d["start_sec"] or 0),
                            "offset_sec": d["start_sec"]})
    translit_down = any("transliteration" in w for w in got["warnings"])
    return jsonify({**empty, "total": total, "matched_segments": matched, "rows": out, "keywords": keywords,
                    "variants": got["variants"], "matched_variants": got["matched_variants"],
                    "variant_why": got["why"], "bands": {str(k): n for k, n in sorted(counts.items())},
                    "translit_source": "rule-based" if translit_down else "indicxlit",
                    "warnings": got["warnings"]})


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
            if n:
                _log(f"search_vocab: keyed {n} new words in {secs:.0f}s")
        except Exception as ex:
            _state["sync_error"] = str(ex)[:200]
            _log("vocab sync error: " + traceback.format_exc())


if __name__ == "__main__":
    t = time.time()
    hybrid_search.engine()
    _log(f"engine ready in {time.time() - t:.1f}s")
    threading.Thread(target=_sync_loop, daemon=True).start()
    app.run(host="0.0.0.0", port=PORT, threaded=True)
