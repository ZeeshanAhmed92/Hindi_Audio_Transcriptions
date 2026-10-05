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
    body.update(band=band or None, page=page, page_size=size, band_total=len(rows),
                results=rows[(page - 1) * size: page * size])
    return body, 200


@app.route("/api/health")
def api_health():
    e = hybrid_search.engine()
    out = {"search_vocab_keys": len(e.k1_list), "segments": e.n_segments,
           "archive_languages": e.archive_languages(),
           "full_forms": e.full_forms.n if hybrid_search.USE_FULL_FORMS else "off",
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
        self.lock = threading.Lock()           # the sides of an and/or run at once


def _term_set(eng, text, filters, col):
    """{segment id: record} for one word or phrase, from the new engine."""
    with _gate:
        res = eng.search(text, filters=filters)
    eng.label_partials(res, text)
    with col.lock:
        return _term_rows(res, col)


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
                        "who": r.get("who")}
    return out


_HL_SEP = r"[\s,.;:!?'’\"“”\-–—/()]+"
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
                out[sid] = dict(r, words=set(r["words"]), phrases=set(r["phrases"]), mwords=set(r["mwords"]))
            else:
                if (r["code"], -r["score"]) < (cur["code"], -cur["score"]):
                    cur.update(code=r["code"], score=r["score"], who=r.get("who"))
                cur["words"] |= r["words"]
                cur["phrases"] |= r["phrases"]
                cur["mwords"] |= r["mwords"]
    return out


# A NOT removes segments where the excluded term is really said -- an exact or
# close match -- not ones that merely hold part of it or a weak sound-alike.
NOT_REMOVES_UP_TO = 1


def _evaluate_all(nodes, eng, filters, col):
    """Every side of an and / or / not, and every chip, searched at the same
    time rather than one after another: "modi or rahul gandhi" took modi's
    time PLUS rahul gandhi's (13.3 s). Answers come back in node order; _gate
    still caps how many engine searches run at once."""
    nodes = list(nodes)
    if len(nodes) < 2:
        return [_evaluate(n, eng, filters, col) for n in nodes]
    with ThreadPoolExecutor(len(nodes)) as ex:
        return list(ex.map(lambda n: _evaluate(n, eng, filters, col), nodes))


def _evaluate(node, eng, filters, col):
    """Boolean expressions (query_parse: and / or / not, "quotes", brackets,
    case-insensitive) evaluated over the new engine's per-leaf answers. A
    segment's band under AND is its WEAKEST side's band."""
    if node is None:
        return {}
    if isinstance(node, query_parse.Leaf):
        return _term_set(eng, node.text, filters, col)
    if isinstance(node, query_parse.Or):
        return _union(_evaluate_all(node.kids, eng, filters, col))
    if isinstance(node, query_parse.And):
        pos = [k for k in node.kids if not isinstance(k, query_parse.Not)]
        neg = [k.child for k in node.kids if isinstance(k, query_parse.Not)]
        if not pos:
            return {}
        got = _evaluate_all(pos + neg, eng, filters, col)
        sets, drops = got[:len(pos)], got[len(pos):]
        common = set(sets[0])
        for st in sets[1:]:
            common &= set(st)
        out = {}
        for sid in common:
            recs = [st[sid] for st in sets]
            out[sid] = dict(recs[0], code=max(r["code"] for r in recs), score=min(r["score"] for r in recs),
                            words=set().union(*(r["words"] for r in recs)),
                            phrases=set().union(*(r["phrases"] for r in recs)),
                            mwords=set().union(*(r["mwords"] for r in recs)))
        for drop in drops:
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
    per = _union(_evaluate_all([query_parse.parse(t) for t in dict.fromkeys(texts)], eng, filters, col))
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
    # Within a band, newest said-time first (user: "always show recent date and
    # recent slots first"). Score only breaks a tie in time.
    kept.sort(key=lambda r: (r["code"], -r["ts"], -r["score"]))
    variants = set()
    for r in per.values():
        variants |= r["words"] | r["phrases"]
    return {"kept": kept, "warnings": list(dict.fromkeys(col.warnings)),
            "variants": sorted(variants, key=len, reverse=True),
            "matched_variants": [w for w, _n in col.hits.most_common(80)], "why": col.why}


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
    kept = got["kept"]
    counts = collections.Counter(r["code"] for r in kept)
    # The figures above the table are for the WHOLE search, every tab together,
    # so neither a tab click nor "load more" changes them.
    summary = {"results": len(kept), "repeats": sum(r["folded"] for r in kept),
               "channels": len({r["channel"] for r in kept})}
    band = (a.get("band") or "").strip()
    rows = [r for r in kept if r["code"] == int(band)] if band.lstrip("-").isdigit() else kept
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
                            "channel_name": names.get(d["channel_slug"], d["channel_slug"]),
                            "duration_sec": (d["end_sec"] or 0) - (d["start_sec"] or 0),
                            "offset_sec": d["start_sec"]})
    translit_down = any("transliteration" in w for w in got["warnings"])
    return jsonify({**empty, "total": total, "matched_segments": matched, "rows": out, "keywords": keywords,
                    "variants": got["variants"], "matched_variants": got["matched_variants"],
                    "variant_why": got["why"], "bands": {str(k): n for k, n in sorted(counts.items())},
                    "summary": summary, "who_groups": who_groups,
                    "translit_source": "rule-based" if translit_down else "indicxlit",
                    "warnings": got["warnings"]})


# ---------------------------------------------------------------------------
# Export: the search on screen as an Excel workbook (user, 2026-09-28). One
# sheet per tab, the tab's columns, all of the tab's rows, not only the ones
# loaded. It follows the "Group repeats" switch, so each sheet has exactly as
# many rows as its tab says: on, one row per mention with its +N as "Repeats";
# off, every matching segment on its own row.
# ---------------------------------------------------------------------------
EXPORT_SHEETS = ((0, "Exact"), (1, "Close"), (2, "Partial"), (3, "Distant"))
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
                ws.write_string(n, 3, ", ".join(sorted(r["words"])), f_cell)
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
    threading.Thread(target=_sync_loop, daemon=True).start()
    app.run(host="0.0.0.0", port=PORT, threaded=True)
