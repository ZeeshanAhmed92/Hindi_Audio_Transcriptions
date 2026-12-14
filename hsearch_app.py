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
import hashlib
import json
import math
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
# AI reranker (test, user 2026-10-28: "at port 5019 ... make reranker 4B live there"; "" = off, the default). The
# meaning search's RERANK_TOP closest chunks and its RERANK_TOP_INDIAN closest non-English ones, word rows included,
# are read again with the query by Qwen3-Reranker-4B (rerank_service.py) and shown as one more group, "Best matches"
# (RERANK_CODE), in the reranker's order; every other group is unchanged. Measured 27 Oct on these candidates (bf16,
# every row read blind): right in the top 10 7.6 -> 8.2 (17 Oct) and 5.7 -> 6.8 (11 Oct). The group joins after
# Related, as Related joins after the word tabs; with the service down or slow it is not shown.
RERANK_URL = os.environ.get("HSEARCH_RERANK_URL", "")
RERANK_TOP = int(os.environ.get("HSEARCH_RERANK_TOP", "30"))
RERANK_TOP_INDIAN = int(os.environ.get("HSEARCH_RERANK_TOP_INDIAN", "30"))
RERANK_TIMEOUT = float(os.environ.get("HSEARCH_RERANK_TIMEOUT", "120"))
_rr_pool = ThreadPoolExecutor(2, thread_name_prefix="rerank")
# A page without word tabs (test, user 2026-10-28 on :5019: "remove mentions tab, only show best and related"):
# Related also keeps the chunks that say the searched words (as RELATED_SAID: "Strong"), which no tab there shows.
RELATED_WITH_WORDS = os.environ.get("HSEARCH_RELATED_WITH_WORDS", "0") == "1"
# Best matches by the word bonus (user 2026-10-29: "implement your recommendation"; default OFF). The meaning search's
# WORD_BONUS_POOL closest chunks, each scored z(Arctic) + z(Gemma) + WORD_BONUS_W x the share of the query's words it
# says (Exact / Close, each word searched alone among those chunks; a rarer word weighs more, ln(N / chunks saying
# it)), are shown best first as the "Best matches" group (RERANK_CODE): the WORD_BONUS_TOP best and the
# WORD_BONUS_TOP_INDIAN best non-English, word rows included. No model, no GPU. Measured 29 Oct on the two labelled
# windows (every needed row read blind): right in the top 10 7.6 -> 8.3 (17 Oct) and 5.7 -> 6.6 (11 Oct), both
# significant; words weighed alike lose 0.2 of that. The group joins after Related. HSEARCH_RERANK_URL, if set, wins.
WORD_BONUS = os.environ.get("HSEARCH_WORD_BONUS", "0") == "1" and not RERANK_URL
WORD_BONUS_W = float(os.environ.get("HSEARCH_WORD_BONUS_W", "12"))
WORD_BONUS_POOL = int(os.environ.get("HSEARCH_WORD_BONUS_POOL", "1000"))
WORD_BONUS_TOP = int(os.environ.get("HSEARCH_WORD_BONUS_TOP", "30"))
WORD_BONUS_TOP_INDIAN = int(os.environ.get("HSEARCH_WORD_BONUS_TOP_INDIAN", "30"))
# The meaning score the pool is asked down to, in a request of its own: asking Related's own request lower changed
# its tabs (scores come rounded, and 6.9996 came back as 7.0 and passed RELATED_MIN; 29 Oct, 1-5 rows a search).
WORD_BONUS_FLOOR = 3.0
# Each word is searched alone among the pool, WORD_BONUS_PARALLEL at a time, on a gate of its own (a search's own words
# never wait for them), after the word search: a word the engine has not seen costs 3-20 s (its spellings), one it
# has just searched ~0.4 s. Started beside the word search instead (tried 29 Oct), the same word was worked out twice
# at once and the word tabs came later.
WORD_BONUS_PARALLEL = int(os.environ.get("HSEARCH_WORD_BONUS_PARALLEL", "2"))
_bonus_gate = threading.BoundedSemaphore(WORD_BONUS_PARALLEL)
# The query's words, by the measured rule: split at spaces and punctuation, a trailing 's dropped, these words
# dropped, a number joined to the word after it ("38 lakh").
WORD_BONUS_STOP = frozenset("""a an the in on of to for by his her their its and or with at from also did u you get got is
are was were be been before against without over into about after any this that these those what who whom which do
does में के की का को से पर ने और है हैं""".split())
# Ask mode (user 2026-10-30: "i will only do a query and my architecture should return what the user is asking or
# intending, like modern RAG / intelligent systems"; test page :5019; default OFF). One list, best first, no word tabs:
#   1. an LLM (INTENT_MODEL served by Ollama at INTENT_URL) reads the request: the subject, and the names / titles in it
#      (a name it respelled is put back as typed when typed words are close: the word engine reads misspellings itself);
#   2. at once: the meaning search (related_service) for the subject -- its WORD_BONUS_POOL closest chunks -- and the
#      word engine for each name, whole (Exact / Close, every script and language); a name said in at most
#      INTENT_NAME_MAX chunks also brings in every chunk that says it;
#   3. rank: meaning + WORD_BONUS_W x the share of the terms a chunk says (each name whole, and every typed word
#      alone; a rarer term weighs more) -- the word bonus measured 29 Oct; repeats of the same text on one channel
#      fold into one row. Measured 29-30 Oct with earlier forms: names only (Bolt) took the user's own questions
#      6.3 -> 10 right in the top 10 and unseen title questions 7.6 -> 8.8, but lost on 12 fresh questions (7.2 vs the
#      word bonus's 8.1: a dropped key word, a glued "name") -- hence the typed words as well.
INTENT = os.environ.get("HSEARCH_INTENT", "0") == "1"
INTENT_URL = os.environ.get("HSEARCH_INTENT_URL", "http://127.0.0.1:11436")
INTENT_MODEL = os.environ.get("HSEARCH_INTENT_MODEL", "qwen3.5:9b")     # Apache-2.0; 0.7 s and 6.4 GB on a 3060
INTENT_TIMEOUT = float(os.environ.get("HSEARCH_INTENT_TIMEOUT", "8"))
INTENT_NAME_MAX = int(os.environ.get("HSEARCH_INTENT_NAME_MAX", "3000"))
INTENT_TOP = int(os.environ.get("HSEARCH_INTENT_TOP", "200"))           # rows kept, after folding
INTENT_FOLD = 0.7                    # words in common (Jaccard) for two rows of one channel to be one repeated text
INTENT_STOP = WORD_BONUS_STOP | frozenset("""news latest update updates today situation coverage details report reports
anything something say said says tell show give channels anyone cover covered
kya koi khabar khabren mila mili milega kuch kuchh par pe ke ka ki ko se ne me mein baare dikhao batao bataiye hai hain
tha the thi kab kaise kaisa kaisi kitna kitni kahan kyun kyon gaye gaya gayi hua hui huye raha rahe rahi ho wala wali
wale vala bola boli kaha kahi liye aur bhi toh jo hoga hogi abhi aaj
क्या कोई खबर ख़बर खबरें मिला कुछ वाला वाली वाले कब कैसे कितना कहाँ क्यों गया गए हुआ रहा रही बोला कहा लिए भी तो जो""".split())
# A name the archive says this often (its rarest typed word in more chunks than this, segments_vocab) is checked only
# among the meaning search's pool: searched over the whole window it costs 8-35 s ("india", "bihar") and the chunks it
# would bring in are too many to be evidence.
INTENT_NAME_DOC = int(os.environ.get("HSEARCH_INTENT_NAME_DOC", "20000"))
# The prompt (2026-10-30): its examples' subjects are in no test set. qwen3.5:9b read 28 of 29 test requests right
# (English, Hinglish, Hindi); qwen3.5:4b and qwen2.5:14b made 2-5 errors, qwen3:4b ignored the format.
INTENT_PROMPT = """You turn a request typed into an Indian TV-news transcript search into what to search for.
Users write English, Hindi, or Hinglish (Hindi in Latin letters), usually as a question, often with typos.
Drop question and filler words (what, any, news, latest, show me, tell me, did anyone cover, kya, koi, khabar, mila, kuch, par, pe, ke baare mein, dikhao, batao, hai, ka, ki, ke).
Keep exactly the thing they want coverage of. Fix obvious misspellings of well-known names; never invent facts.
Reply with JSON only: {"subject": "<the thing, short>", "names": ["<proper names or titles a relevant transcript would say>"]}
"names": people, films, shows, songs, programmes, campaigns, companies, organisations, places, operations; [] for a general topic.
Examples:
"koi khabar hai shubman gill ki captaincy pe" -> {"subject": "Shubman Gill captaincy", "names": ["Shubman Gill"]}
"what are channels saying about onion prices" -> {"subject": "onion prices", "names": []}
"kya mila pushpa 3 movie ke trailer par" -> {"subject": "Pushpa 3 trailer", "names": ["Pushpa 3"]}
"any update on isro gaganyan mission" -> {"subject": "ISRO Gaganyaan mission", "names": ["ISRO", "Gaganyaan"]}
"नोटबंदी पर क्या बोले नेता" -> {"subject": "नोटबंदी", "names": []}
Request: "{q}"
"""
_intent_cache = collections.OrderedDict()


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
           "cache_entries": len(_cache), "sentence_mode": SENTENCE_MODE, **_state}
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
    if RERANK_URL:
        try:
            out["rerank"] = requests.get(RERANK_URL + "/health", timeout=3).json()
        except Exception as ex:
            out["rerank"] = f"down: {str(ex)[:60]}"
    out["word_bonus"] = {"w": WORD_BONUS_W, "pool": WORD_BONUS_POOL} if WORD_BONUS else "off (HSEARCH_WORD_BONUS=0)"
    out["intent"] = {"model": INTENT_MODEL, "url": INTENT_URL} if INTENT else "off (HSEARCH_INTENT=0)"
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
# The reranker's group (RERANK_URL): copies of rows of the other groups, so no other count changes.
RERANK_CODE = 6
if RERANK_URL or WORD_BONUS:
    BAND_LABELS[str(RERANK_CODE)] = "Best matches"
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


def _related_leaves(node, neg=False, out=None, floor=RELATED_MIN):
    """{leaf text: lowest score related_service must return for it}: floor (RELATED_MIN) for a word asked for,
    RELATED_NOT for one excluded by NOT."""
    out = {} if out is None else out
    if isinstance(node, query_parse.Leaf):
        need = RELATED_NOT if neg else floor
        out[node.text] = min(out.get(node.text, need), need)
    elif isinstance(node, query_parse.Not):
        _related_leaves(node.child, True, out, floor)
    elif node is not None:
        for k in node.kids:
            _related_leaves(k, neg, out, floor)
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


def _related_fetch(trees, filters, floor=RELATED_MIN):
    """related_service's scores for every word of the query, or None if it is down or slow (the word tabs are
    then the whole answer; nothing else changes). Runs while the word search runs. floor: the lowest score asked
    for a word (the word bonus's pool asks lower, in a request of its own)."""
    leaves = {}
    for t in trees:
        _related_leaves(t, False, leaves, floor)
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


def _related_eval(node, got, col, said=True):
    """{segment id: Related score} for one parsed query, by the rule in RELATED_* above. said=False: the meaning
    scores alone, without RELATED_SAID for a chunk that says the word (the reranker's candidates)."""
    if node is None:
        return {}
    if isinstance(node, query_parse.Leaf):
        out = dict(got["leaves"].get(node.text) or {})
        for sid, s in ((got.get("bn") or {}).get(node.text) or {}).items():
            if s > out.get(sid, s - 1):
                out[sid] = s
        for sid, r in (col.leaf_rows.get(node.text) or {}).items() if said else ():
            if r["code"] <= NOT_REMOVES_UP_TO:             # the chunk says it
                out[sid] = max(out.get(sid, RELATED_SAID), RELATED_SAID)
        return out
    if isinstance(node, query_parse.Or):
        out = {}
        for k in node.kids:
            for sid, s in _related_eval(k, got, col, said).items():
                out[sid] = max(out.get(sid, s), s)
        return out
    if isinstance(node, query_parse.And):
        pos = [k for k in node.kids if not isinstance(k, query_parse.Not)]
        neg = [k.child for k in node.kids if isinstance(k, query_parse.Not)]
        if not pos:
            return {}
        sides = [_related_eval(k, got, col, said) for k in pos]
        out = sides[0]
        for st in sides[1:]:
            out = {sid: min(s, st[sid]) for sid, s in out.items() if sid in st}
        for k in neg:
            for sid, s in _related_eval(k, got, col, said).items():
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
        w = per.get(sid) if RELATED_WITH_WORDS else None
        if s < RELATED_MIN or (sid in per and w is None) or (w is None and (not m or m[3] < RELATED_MIN_WORDS)):
            continue
        said = [rows[sid] for rows in col.leaf_rows.values() if sid in rows]
        out[sid] = {"id": sid, "code": RELATED_CODE if s >= RELATED_SHOW else RELATED_MORE_CODE, "score": float(s),
                    "channel": w["channel"] if w else m[1], "ts": w["ts"] if w else float(m[0]),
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
    return {"per": per, "trees": trees, "texts": list(dict.fromkeys(texts)), "col": col, "rel": rel,
            "filters": filters, "warnings": list(dict.fromkeys(col.warnings)),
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
        got["_rel"] = {"future": base["rel"], "trees": base["trees"], "texts": base["texts"], "col": base["col"],
                       "per": base["per"], "filters": base["filters"], "collapse": collapse_sec, "lock": threading.Lock()}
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
    # recent slots first"). Score only breaks a tie in time. The reranker's group is best first.
    kept.sort(key=lambda r: (r["code"], -r["rr"] if r["code"] == RERANK_CODE else -r["ts"], -r["score"]))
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
        if RERANK_URL and got_rel:
            got["_rr"] = _rerank_submit(rel, got_rel, related)
        elif WORD_BONUS and got_rel:
            got["_rr"] = {"future": _rr_pool.submit(_bonus_rows, rel, related), "rows": None,
                          "lock": threading.Lock()}
        got["_rel"] = None
    return True


def _rerank_submit(rel, got_rel, related):
    """Start the reranker on the meaning search's closest chunks (RERANK_TOP, RERANK_TOP_INDIAN), each a row of a word
    tab or of Related; None when there is none."""
    best = {}
    for t in rel["trees"]:
        for sid, s in _related_eval(t, got_rel, rel["col"], said=False).items():
            best[sid] = max(best.get(sid, s), s)
    rows = {sid: rel["per"].get(sid) or related.get(sid) for sid in best}
    order = sorted((sid for sid, r in rows.items() if r and got_rel["meta"].get(sid)), key=lambda sid: -best[sid])
    pick = list(dict.fromkeys(order[:RERANK_TOP] + [sid for sid in order
                                                    if got_rel["meta"][sid][2] != "english"][:RERANK_TOP_INDIAN]))
    if not pick:
        return None
    query = " OR ".join(t.strip().strip('"').strip() for t in rel["texts"])     # a phrase's quotes are not words
    return {"future": _rr_pool.submit(_rerank_fetch, query, pick),
            "rows": {sid: rows[sid] for sid in pick}, "lock": threading.Lock()}


def _rerank_fetch(query, ids):
    """rerank_service's score per segment id, or None if it is down or slow (the group is then not shown)."""
    try:
        r = requests.post(RERANK_URL + "/rerank", json={"query": query, "ids": ids}, timeout=RERANK_TIMEOUT)
        r.raise_for_status()
        d = r.json()
    except Exception as e:
        _log(f"reranker unavailable: {e!r}")
        return None
    _log(f"rerank {query!r}: {len(d['scores'])} of {len(ids)} chunks in {d.get('secs', 0):.1f}s")
    return {int(i): s for i, s in d["scores"].items()}


def _bonus_terms(text):
    """The words of one leaf the word bonus checks (WORD_BONUS_STOP rule), in query order."""
    toks = [re.sub(r"'s$", "", t) for t in re.split(r"[\s,.;:!?()\"]+", text) if t]
    toks = [t for t in toks if t and t.lower() not in WORD_BONUS_STOP]
    out, i = [], 0
    while i < len(toks):
        if toks[i].isdigit() and i + 1 < len(toks):
            out.append(toks[i] + " " + toks[i + 1])
            i += 2
        else:
            out.append(toks[i])
            i += 1
    return list(dict.fromkeys(out))


def _leaf_sides(node, neg=False, out=None):
    """([leaf texts asked for], [leaf texts excluded by NOT]) of one parsed query."""
    out = ([], []) if out is None else out
    if isinstance(node, query_parse.Leaf):
        out[neg].append(node.text)
    elif isinstance(node, query_parse.Not):
        _leaf_sides(node.child, True, out)
    elif node is not None:
        for k in node.kids:
            _leaf_sides(k, neg, out)
    return out


def _bonus_said(eng, word, pool, filters):
    """({segment id: spellings} for the pool chunks that say one query word (Exact / Close), from the word engine
    searching the word alone among them, seconds); {} for a word the search page would not search (an operator)."""
    t0 = time.time()
    node = query_parse.parse(word)
    if not isinstance(node, query_parse.Leaf):
        return {}, ""
    with _bonus_gate:
        t1 = time.time()
        res = eng.search(node.text, restrict=pool, filters=filters)
    stages = "/".join(f"{k[0]}{v / 1000:.1f}" for k, v in (res.get("timing_ms") or {}).items())
    return ({r["id"]: {m["word"] for m in r["matched"]} for r in res["results"]
             if BAND_CODE.get(r["band"], NOT_REMOVES_UP_TO + 1) <= NOT_REMOVES_UP_TO},
            f"{time.time() - t0:.1f}" + (f" (gate {t1 - t0:.1f}, {stages})" if stages or t1 - t0 > 0.1 else ""))


def _bonus_idf(eng, spellings, n_pool):
    """ln((N + 1) / (n + 1)), n = archive chunks holding any of the spellings a word was found as (segments_vocab; a
    phrase counts as its rarest word), and at least the pool chunks that say it."""
    toks = {s: [t.lower() if t.isascii() else t for t in hybrid_search._TOKEN.findall(s)] for s in spellings}
    docs = eng._vocab_docs(sorted({t for ts in toks.values() for t in ts})) or {}
    n = sum(min((docs.get(t) or 0) for t in ts) if ts else 0 for ts in toks.values())
    return math.log((eng.n_segments + 1) / (max(n, n_pool) + 1))


def _bonus_words(trees, got_rel, filters):
    """The word bonus's slow part: each tree's pool (its WORD_BONUS_POOL closest chunks, from got_rel, the meaning
    scores down to WORD_BONUS_FLOOR) and words, the pool chunks that say each word, each word's idf."""
    t0 = time.time()
    eng, meta = hybrid_search.engine(), got_rel["meta"]
    out = []
    for t in trees:
        pos, neg = _leaf_sides(t)
        m = _related_eval(t, got_rel, None, said=False)           # meaning alone: the word rows are not needed
        pool = [sid for sid in sorted(m, key=lambda sid: -m[sid])[:WORD_BONUS_POOL] if meta.get(sid)]
        out.append((m, pool, neg, list(dict.fromkeys(w for k in pos for w in _bonus_terms(k)))))
    ids = sorted({sid for _m, pool, _n, _w in out for sid in pool})
    words = list(dict.fromkeys(w for _m, _p, _n, ws in out for w in ws))
    said, took = {}, {}
    if ids and words:
        with ThreadPoolExecutor(len(words)) as ex:
            for w, (s, secs) in zip(words, ex.map(lambda w: _bonus_said(eng, w, ids, filters), words)):
                said[w], took[w] = s, secs
    idf = {w: _bonus_idf(eng, set().union(*s.values()), len(s)) for w, s in said.items() if s}
    return {"trees": out, "said": said, "idf": idf, "pool": len(ids), "took": took, "secs": time.time() - t0}


def _bonus_rows(rel, related):
    """Best matches by the word bonus (WORD_BONUS): rows best first, each a copy of its word or Related row -- or a
    new row for a close chunk shown nowhere else -- with rr = its score and said = the query words it says."""
    t0 = time.time()
    got_pool = _related_fetch(rel["trees"], rel["filters"], WORD_BONUS_FLOOR)
    if not got_pool:
        return []
    t1 = time.time()
    pre = _bonus_words(rel["trees"], got_pool, rel["filters"])
    col, meta, said, idf = rel["col"], got_pool["meta"], pre["said"], pre["idf"]
    best, says = {}, {}
    for m, pool, neg, ws in pre["trees"]:
        # a chunk that says an excluded word is no match
        drop = {sid for k in neg for sid, r in (col.leaf_rows.get(k) or {}).items() if r["code"] <= NOT_REMOVES_UP_TO}
        ws = [w for w in ws if w in idf]               # words no pool chunk says are left out
        den = sum(idf[w] for w in ws)
        for sid in pool:
            if sid in drop:
                continue
            hit = [w for w in ws if sid in said[w]]
            s = m[sid] + (WORD_BONUS_W * sum(idf[w] for w in hit) / den if den else 0.0)
            if s > best.get(sid, -1e9):
                best[sid], says[sid] = s, (hit, len(ws))
    order = sorted(best, key=lambda sid: -best[sid])
    pick = list(dict.fromkeys(order[:WORD_BONUS_TOP]
                              + [sid for sid in order if meta[sid][2] != "english"][:WORD_BONUS_TOP_INDIAN]))
    out = []
    for sid in pick:
        hit, of = says[sid]
        sp = set().union(*(said[w][sid] for w in hit)) if hit else set()
        r = rel["per"].get(sid) or related.get(sid)
        if r is None:
            ts, chan, _lang, nw = meta[sid]
            if not hit and nw < RELATED_MIN_WORDS:     # Related's rule for short chunks found by meaning alone
                continue
            r = {"id": sid, "score": float(best[sid]), "channel": chan, "ts": float(ts), "words": set(),
                 "phrases": set(), "mwords": set(), "parts": (), "who": None}
        out.append({**r, "code": RERANK_CODE, "rr": round(float(best[sid]), 3), "folded": 0,
                    "said": hit, "said_of": of, "words": r["words"] | sp, "mwords": r["mwords"] | sp})
    _log(f"word bonus {rel['texts']}: pool {pre['pool']} ({t1 - t0:.1f}s), words said by "
         f"{ {w: len(s) for w, s in said.items()} } in {pre['secs']:.1f}s (s per word {pre['took']}), {len(out)} rows "
         f"in {time.time() - t0:.1f}s")
    return out


def _toks(s):
    return [t.lower() if t.isascii() else t for t in hybrid_search._TOKEN.findall(s or "")]


def _as_typed(names, typed):
    """Each name as the user typed it when a run of the typed words is close to it (the LLM fixed a spelling or now and
    then rewrote a title: "surya ant se aarambh" -> "Surya Ant to Aarambh"), else as the LLM gave it."""
    from rapidfuzz import fuzz
    toks, out = _toks(typed), []
    for n in names:
        nt = _toks(n)
        if not nt:
            continue
        spans = [(fuzz.ratio(" ".join(nt), " ".join(toks[i:i + k])), i, k)
                 for k in range(max(1, len(nt) - 1), len(nt) + 2) for i in range(0, len(toks) - k + 1)]
        best = max(spans, default=(0, 0, 0))
        out.append(" ".join(toks[best[1]:best[1] + best[2]]) if best[0] >= 75 else n)
    return list(dict.fromkeys(out))


def _intent(text):
    """{"subject", "names"} the LLM reads in a typed request (kept per request), or None when it is down or slow."""
    key = " ".join(text.lower().split())
    with _cache_lock:
        hit = _intent_cache.get(key)
    if hit:
        return hit
    body = {"model": INTENT_MODEL, "messages": [{"role": "user", "content": INTENT_PROMPT.replace("{q}", text)}],
            "stream": False, "think": False, "format": "json", "keep_alive": -1,
            "options": {"temperature": 0, "num_predict": 120, "num_ctx": 2048}}
    try:
        r = requests.post(INTENT_URL + "/api/chat", json=body, timeout=INTENT_TIMEOUT)
        r.raise_for_status()
        j = json.loads(r.json()["message"]["content"])
        subject = " ".join(str(j.get("subject") or "").replace('"', " ").split())
        names = [" ".join(str(n).replace('"', " ").split()) for n in j.get("names") or [] if str(n).strip()]
    except Exception as e:
        _log(f"request reader unavailable for {text!r}: {e!r}")
        return None
    out = {"subject": subject or text, "names": _as_typed(names, text), "llm_names": names}
    with _cache_lock:
        _intent_cache[key] = out
        while len(_intent_cache) > 2000:
            _intent_cache.popitem(last=False)
    return out


def _ask_terms(typed, names):
    """The terms a chunk is checked for: each name whole, then every word the user typed alone (fillers dropped) --
    the typed words, not the LLM's subject: it dropped a key word now and then ("what did IMA say about sunny deol
    film" -> "Sunny Deol film"), and a name it glued from two things ("kashi ropeway") is said apart."""
    words = [w for w in _bonus_terms(typed) if w.lower() not in INTENT_STOP]
    seen, out = set(), []
    for t in names + words:
        if t.lower() not in seen:
            seen.add(t.lower())
            out.append(t)
    return out


def _ask_fold(rows):
    """Rows best first, a channel's repeat of a text already listed (INTENT_FOLD of its words) folded into it."""
    ids = [r["id"] for r in rows]
    con = psycopg2.connect(os.environ["PG_DSN"])
    try:
        cur = con.cursor()
        cur.execute("SELECT id, text FROM segments WHERE id = ANY(%s)", (ids,))
        words = {i: set(_toks(t)) for i, t in cur.fetchall()}
    finally:
        con.close()
    kept, by_chan = [], collections.defaultdict(list)
    for r in rows:
        w = words.get(r["id"]) or set()
        for k in by_chan[r["channel"]]:
            kw = words.get(k["id"]) or set()
            if w and kw and len(w & kw) / len(w | kw) >= INTENT_FOLD:
                k["folded"] += 1
                break
        else:
            kept.append(r)
            by_chan[r["channel"]].append(r)
    return kept


def _ask_build(text, filters):
    """Ask mode (INTENT): one list for a typed request, best first, as the RERANK_CODE group."""
    t0 = time.time()
    typed = " ".join(text.replace('"', " ").split())
    it = _intent(typed)
    warnings = []
    if it is None:
        it = {"subject": typed, "names": [], "llm_names": []}
        warnings.append("The request reader is unavailable: searched as typed")
    subject, names = it["subject"], it["names"]
    terms = _ask_terms(typed, names)
    t1 = time.time()
    eng, col = hybrid_search.engine(), _Collect()
    docs = eng._vocab_docs(sorted({t for n in names for t in _toks(n)})) or {}
    broad = {n for n in names if min((docs.get(t) or 0) for t in _toks(n)) > INTENT_NAME_DOC}
    names = [n for n in names if n not in broad]   # searched over the window; the broad ones only among the pool
    words = [w for w in terms if w not in names]
    said = {}
    # The names over the whole window and the meaning search at once; the other words among the meaning search's
    # pool as soon as it is in (beside the names), then among the chunks only a name brought in.
    with ThreadPoolExecutor(1 + len(names) + len(words)) as ex:
        f_rel = ex.submit(_related_fetch, [query_parse.parse('"' + subject + '"')], filters, WORD_BONUS_FLOOR)
        f_names = {n: ex.submit(_term_set, eng, n, filters, col) for n in names}
        got_rel = f_rel.result()
        z = dict(next(iter(got_rel["leaves"].values()), {})) if got_rel else {}
        meta = got_rel["meta"] if got_rel else {}
        pool = sorted(sorted(z, key=lambda i: -z[i])[:WORD_BONUS_POOL])
        f_words = {w: ex.submit(_bonus_said, eng, w, pool, filters) for w in words} if pool else {}
        name_rows = {n: f.result() for n, f in f_names.items()}
        t2 = time.time()
        cand = set(pool)
        for n, rows in name_rows.items():
            said[n] = {sid: r["mwords"] for sid, r in rows.items() if r["code"] <= NOT_REMOVES_UP_TO}
            if len(said[n]) <= INTENT_NAME_MAX:
                cand |= set(said[n])
        extra = sorted(cand - set(pool))
        f_more = {w: ex.submit(_bonus_said, eng, w, extra, filters) for w in words} if extra else {}
        for w in words:
            said[w] = dict(f_words[w].result()[0]) if w in f_words else {}
            if w in f_more:
                said[w].update(f_more[w].result()[0])
    if not got_rel:
        warnings.append("The meaning search is unavailable: only chunks that say the names are listed")
    t3 = time.time()
    idf = {w: _bonus_idf(eng, set().union(*s.values()), len(s)) for w, s in said.items() if s}
    live = [w for w in terms if w in idf]          # terms no chunk says are left out
    den = sum(idf[w] for w in live)
    scored = []
    for sid in cand:
        hit = [w for w in live if sid in said[w]]
        m = meta.get(sid)
        if not hit and (not m or m[3] < RELATED_MIN_WORDS):
            continue                               # Related's rule for short chunks found by meaning alone
        s = z.get(sid, WORD_BONUS_FLOOR) + (WORD_BONUS_W * sum(idf[w] for w in hit) / den if den else 0.0)
        scored.append((s, sid, hit))
    scored.sort(key=lambda x: -x[0])
    rows = []
    for s, sid, hit in scored[:INTENT_TOP * 2]:
        base = next((col.leaf_rows[n][sid] for n in names if sid in (col.leaf_rows.get(n) or {})), None)
        if base is None:
            m = meta.get(sid)
            if not m:
                continue
            base = {"id": sid, "score": float(s), "channel": m[1], "ts": float(m[0]), "words": set(), "phrases": set(),
                    "mwords": set(), "parts": (), "who": None}
        sp = set().union(*(said[w][sid] for w in hit)) if hit else set()
        rows.append({**base, "code": RERANK_CODE, "rr": round(float(s), 3), "folded": 0, "said": hit,
                     "said_of": len(live), "words": set(base["words"]) | sp, "mwords": set(base["mwords"]) | sp})
    rows = _ask_fold(rows)[:INTENT_TOP] if rows else []
    t4 = time.time()
    secs = {"read": round(t1 - t0, 2), "search": round(t2 - t1, 2), "words": round(t3 - t2, 2),
            "rank": round(t4 - t3, 2), "total": round(t4 - t0, 2)}
    _log(f"ask {typed!r}: subject {subject!r} names {names} (llm {it.get('llm_names')}) terms "
         f"{ {w: len(said.get(w) or {}) for w in terms} }, {len(cand)} candidates, {len(rows)} rows, {secs}")
    spell = sorted({w for r in rows for w in r["words"]}, key=len, reverse=True)
    return {"kept": rows, "warnings": list(dict.fromkeys(warnings + col.warnings)), "variants": spell,
            "matched_variants": [w for w, _n in col.hits.most_common(80)], "why": col.why,
            "query_variants": [{"term": n, "variants": col.variants.get(n) or []} for n in names], "_rel": None,
            "intent": {"subject": subject, "names": names + sorted(broad), "terms": live, "secs": secs}}


def _finish_rerank(got, wait=False):
    """Add the reranker's group to a built answer once it is done (or wait for it). False while it runs."""
    rr = got.get("_rr")
    if not rr:
        return True
    if not wait and not rr["future"].done():
        return False
    with rr["lock"]:
        if got.get("_rr") is None:                   # another request added it meanwhile
            return True
        try:
            sc = rr["future"].result()
        except Exception as e:
            _log(f"rerank failed: {e!r}")
            sc = None
        if sc:                                       # the word bonus's rows come finished (rows None)
            got["kept"] = _ordered(got["kept"] + (sc if rr["rows"] is None else
                                                  [{**rr["rows"][sid], "code": RERANK_CODE, "rr": float(s), "folded": 0}
                                                   for sid, s in sc.items() if sid in rr["rows"]]))
        got["_rr"] = None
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



# ---------------------------------------------------------------------------
# Sentence mode (user, 2026-10-22, approved design; test only, HSEARCH_SENTENCE=0 by default). A query of 4+ words
# with no AND / OR / NOT and no quotes (or mode=sentence) is matched by MEANING against the whole sentence:
#   - names in it must be SAID in the chunk or within SENT_NEAR_SEC of it in the same recording -- their Exact / Close
#     spellings only (never shorter letters or broad sound-alikes), so "hfcl" never brings HDFC Bank or HCL Tech:
#       an abbreviation English transcripts write in capitals; a word they capitalise >= 75% of the time (neighbours
#       join and are searched as one phrase, "rahul gandhi"); an institution, read from the approved abbreviation
#       list's full and short forms ("Election Commission", "Reserve Bank": the phrase, plus its abbreviation when the
#       list gives that abbreviation no other meaning);
#     the least-said name is the anchor; when even it is said more than SENT_COMMON times and the sentence has other
#     names, every name must be near ("Jio IPO", "Election Commission ... Bihar");
#     a company's full name when the sentence gives it ("Bajaj Finance", "HDFC Bank": not every Bajaj or HDFC company):
#     a name word English transcripts follow with another capitalised word >= SENT_PREFIX_SHARE of the time takes the
#     next word of the sentence when transcripts write the pair in capitals >= SENT_NAME_CAP of SENT_PAIR_MIN+ times
#     (Bajaj 79%, "Bajaj Finance" 91% of 229; Kolkata 16%: "Kolkata pandal" stays Kolkata);
#   - candidates are scored by Arctic + Gemma cosine to the full sentence (related_service /sentence); with
#     SENT_RERANK, the SENT_RERANK_TOP best -- and each language's best up to SENT_RERANK_PER_LANG -- are read again
#     with the question by a cross-encoder (/rerank, bge-reranker-v2-m3), which tells "how did X die" from X's funeral;
#   - each score becomes the probability that the chunk answers the question (search_lists/sentence_calibration.json,
#     fitted on read rows: right story but not the question asked counts as NOT relevant);
#   - >= SENT_HIGH "Highly relevant", SENT_REL..SENT_HIGH "Relevant" (with SENT_RERANK: reranked rows only), the rest
#     behind "show N more". One list.
SENTENCE_MODE = os.environ.get("HSEARCH_SENTENCE", "0") == "1"
# What a dashboard search with no ?mode= is (user, 2026-10-22: Keyword is the default; sentence search only when the
# page's Sentence / Keyword switch asks for it with ?mode=sentence). "auto" sends a 4+ word query to sentence mode by
# itself.
SENT_DEFAULT_MODE = os.environ.get("HSEARCH_SENTENCE_DEFAULT_MODE", "keyword")
SENTENCE_URL = os.environ.get("HSEARCH_SENTENCE_URL", RELATED_URL)
SENT_RERANK = os.environ.get("HSEARCH_SENTENCE_RERANK", "0") == "1"
SENT_RERANK_TOP = int(os.environ.get("HSEARCH_SENTENCE_RERANK_TOP", "200"))
# A per-language recall safeguard before the reranker (user 2026-10-22): the cosines of an English question favour
# English chunks (v2's top 200: 56% English, 10 Bengali, 0 Odia chunks over 23 sentences), so every language in the name
# gate also sends its best chunks until it has SENT_RERANK_PER_LANG among the candidates, SENT_RERANK_MAX in all. One
# relevance scale decides every language afterwards.
SENT_RERANK_PER_LANG = int(os.environ.get("HSEARCH_SENTENCE_RERANK_PER_LANG", "25"))
SENT_RERANK_MAX = int(os.environ.get("HSEARCH_SENTENCE_RERANK_MAX", "450"))
# A sentence naming nothing: the window's SENT_TOP best by meaning, and each language's SENT_POOL_PER_LANG best
SENT_POOL_PER_LANG = int(os.environ.get("HSEARCH_SENTENCE_POOL_PER_LANG", "300"))
# A name said more than the engine keeps of one search (newest 60,000): searched again up to its oldest row kept, so
# the window's first days are not lost ("rahul gandhi": 64,189 mentions; the detention coverage of 8 Oct fell off)
SENT_RESCUE_ROUNDS = 3
# Another question about the same name, a new page or fold setting: its Exact / Close mentions -- and a sentence's
# reranker scores -- kept CACHE_SEC
SENT_NAME_CACHE = os.environ.get("HSEARCH_SENTENCE_NAME_CACHE", "0") == "1"
SENT_COMMON = int(os.environ.get("HSEARCH_SENTENCE_COMMON", "3000"))
# a lone common name: only chunks that SAY it (2026-10-22: OFF -- Kolkata kept 10 of 16 genuine rows; the death toll
# is often given without the city's name)
SENT_SAID_ONLY = os.environ.get("HSEARCH_SENTENCE_SAID_ONLY", "0") == "1"
# v5 (user 2026-10-22, test; "gate" = v1-v4): "semantic" -- the sentence's MEANING retrieves: the window's SENT_TOP best
# chunks by Arctic + Gemma and each language's SENT_POOL_PER_LANG best are the pool. A name is only a safeguard, and only
# a company or institution (an approved institution, an abbreviation, a "word N" term, a company's full name, or a name
# the NER model tags ORG with >= SENT_ORG_MIN): then the pool is the same best chunks among those that say it -- or are
# within SENT_NEAR_SEC of it -- by its verified spellings (never sound-alikes or shorter letters), every such name near.
# People and places are left to meaning and the reranker.
SENT_RETRIEVAL = os.environ.get("HSEARCH_SENTENCE_RETRIEVAL", "gate")
SENT_NER_URL = os.environ.get("HSEARCH_SENTENCE_NER_URL", SENTENCE_URL)
SENT_ORG_MIN = 0.6
SENT_SOUND_KINDS = ("phonetic", "spelling", "asr_confusion", "archive spelling", "shorter letters")
# v5 fixes (user 2026-10-22, test; OFF until measured):
# a confident multi-word person name -- the NER model's PER at >= SENT_PERSON_MIN over 2+ words typed with capitals -- is
# required like a company (verified spellings, said or within SENT_NEAR_SEC): left to meaning, "Sandipan Garg" brought
# other people's release statements (6 of 11 rows read)
SENT_GUARD_PEOPLE = os.environ.get("HSEARCH_SENTENCE_GUARD_PEOPLE", "0") == "1"
SENT_PERSON_MIN = 0.8
# two or more companies / institutions: only the least-said one must be near ("NPCI ... UPI": both required dropped 5 of
# 6 genuine rows)
SENT_GUARD_ANCHOR = os.environ.get("HSEARCH_SENTENCE_GUARD_ANCHOR", "0") == "1"
# a company's full name read from the transcripts (Bajaj Finance): only the phrase is a mention, not a chunk that says both
# words apart ("Bajaj Housing Finance"), unless its first word is an abbreviation (HDFC Bank: the phrase search spells the
# letters in English only)
SENT_COMPANY_PHRASE = os.environ.get("HSEARCH_SENTENCE_COMPANY_PHRASE", "0") == "1"
# The frozen test (user 2026-10-22), each switch OFF by default ("anchor" is SENT_GUARD_ANCHOR above):
# adjacent -- a company's name of 2+ words is a mention only with its words side by side and in order, by the engine's
#   own word positions: "Bajaj Housing Finance" no longer counts as "Bajaj Finance" (the phrase match lets 2 words sit
#   between, for "राहुल जी गांधी"); the co-occurrence fallback stays only for a name led by an abbreviation
# person -- a confident person name (as SENT_GUARD_PEOPLE) is required by a check inside the meaning pool instead of an
#   archive-wide name search (median +13.5 s, "rahul gandhi" 43 s): every word of the name by a verified spelling, a case
#   ending allowed (সুজিত বসুর, ರಾಹುಲ್ ಗಾಂಧಿಯನ್ನ, "Rahul and Priyanka Gandhi"), in the chunk or within SENT_NEAR_SEC of it
# rescue -- a chunk not in the question's language that the English question leaves below SENT_REL is read again with
#   the question translated into its language (the translate service); it can reach Relevant, never Highly relevant
# balanced (2026-10-22, test) -- the reranker's queue takes every language in turn by its own meaning rank, with no
#   head start for the best overall (live: the best SENT_RERANK_TOP first, then each language topped up to per_lang)
SENT_COMPANY_ADJACENT = os.environ.get("HSEARCH_SENTENCE_COMPANY_ADJACENT", "0") == "1"
SENT_PERSON_CHECK = os.environ.get("HSEARCH_SENTENCE_PERSON_CHECK", "0") == "1"
SENT_XLING_RESCUE = os.environ.get("HSEARCH_SENTENCE_XLING_RESCUE", "0") == "1"
SENT_BALANCED = os.environ.get("HSEARCH_SENTENCE_BALANCED", "0") == "1"
SENT_PERSON_POOL, SENT_PERSON_POOL_PER_LANG = 6000, 600     # the person check reads twice the pool, then keeps its size
SENT_FORM_MIN = 3                                           # a shorter spelling is no evidence of a name
# test copies only: ?rerank_max= / ?rerank_per_lang= / ?features=anchor,adjacent,person,rescue,balanced on a sentence search
# (compared on one copy)
SENT_TEST = os.environ.get("HSEARCH_SENTENCE_TEST", "0") == "1"
SENT_MIN_WORDS, SENT_NEAR_SEC, SENT_TOP = 4, 60.0, 3000
SENT_HIGH, SENT_REL = 0.80, 0.50
SENT_NAME_CAP, SENT_ABBR_UPPER = 0.75, 0.5
SENT_PREFIX_SHARE, SENT_PAIR_MIN = 0.5, 20  # a company's first word: followed by another capitalised word this often
SENT_CODE = {"high": 10, "relevant": 11, "hidden": 12}
_SENT_CALIB_FILE = os.environ.get("HSEARCH_SENTENCE_CALIB") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "search_lists", "sentence_calibration.json")
_SENT_OPS = re.compile(r"\b(?:AND|OR|NOT)\b")
_SENT_WORD = re.compile(r"[A-Za-z][A-Za-z0-9]*")


def _is_sentence(text):
    return len(hybrid_search._TOKEN.findall(text)) >= SENT_MIN_WORDS and not _SENT_OPS.search(text) and '"' not in text


def _sent_features(a=None):
    """{"anchor", "adjacent", "person", "rescue", "balanced": on?}: the environment's switches, or on a test copy the
    request's own ?features= (a comma list; empty = all off)."""
    f = {"anchor": SENT_GUARD_ANCHOR, "adjacent": SENT_COMPANY_ADJACENT, "person": SENT_PERSON_CHECK,
         "rescue": SENT_XLING_RESCUE, "balanced": SENT_BALANCED}
    if SENT_TEST and a is not None and a.get("features") is not None:
        on = {x.strip() for x in str(a.get("features")).split(",")}
        f = {k: k in on for k in f}
    return f


def _sent_calib():
    """{"coef": embedding-only weights, "rerank": weights with the reranker's score} (a missing part: an even mix)."""
    try:
        c = json.load(open(_SENT_CALIB_FILE, encoding="utf-8"))
    except Exception:
        c = {}
    # before any fit: an even mix of the two cosines, centred on 0.55
    c.setdefault("coef", {"b0": -6.6, "arc": 6.0, "gem": 6.0})
    c.setdefault("rerank", {"b0": 0.0, "rr": 1.0})
    return c


def _sent_prob(w, offset=0.0, **f):
    z = w.get("b0", 0.0) + offset + sum(w.get(k, 0.0) * v for k, v in f.items())
    return 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, z))))


_inst = {"mtime": None, "forms": {}}


def _institution_forms():
    """{(lower-case words): [abbreviations]} for every approved full form and short form of 2+ words, and a full form's
    words before "of" ("Election Commission" of "Election Commission of Pakistan"). The abbreviation rides along only
    when the words ARE that full or short form and the list gives the abbreviation no other meaning (SC: Supreme Court,
    Scheduled Caste, Security Council ... none)."""
    try:
        mt = os.path.getmtime(_ABBR_FILE)
        if mt != _inst["mtime"]:
            with open(_ABBR_FILE, encoding="utf-8") as fh:
                ents = json.load(fh).get("entries") or []
            meanings = collections.Counter(str(e.get("abbr") or "").upper() for e in ents)
            forms = {}
            for e in ents:
                a = str(e.get("abbr") or "").upper()
                full = tuple(w.lower() for w in _SENT_WORD.findall(e.get("full") or ""))
                for words in (full, tuple(w.lower() for w in _SENT_WORD.findall(e.get("short") or ""))):
                    if len(words) >= 2:
                        got = forms.setdefault(words, set())
                        if meanings[a] == 1 and a.replace("&", "").isalnum():
                            got.add(a)
                if "of" in full[2:]:
                    forms.setdefault(full[:full.index("of", 2)], set())
            _inst.update(mtime=mt, forms={k: sorted(v) for k, v in forms.items()})
    except Exception as e:
        _log(f"abbreviation list unreadable for sentence institutions: {e!r}")
    return _inst["forms"]


_continues = {}


def _name_continues(w1, w2):
    """(share of w1 followed by a capitalised word, times "w1 w2" is said, share of them in capitals) in the recent
    English transcripts: a company's first word (Bajaj Finance / Housing / Auto; HDFC Bank / Life) against a place said
    alone (in Kolkata). Kept a day."""
    hit = _continues.get((w1, w2))
    if hit and time.time() - hit[0] < 86400:
        return hit[1]
    con = psycopg2.connect(os.environ["PG_DSN"])
    try:
        cur = con.cursor()
        cur.execute("SELECT s.text FROM segments s JOIN slots sl ON sl.id = s.slot_id WHERE s.id >= %s "
                    "AND sl.language = 'english' AND s.tsv @@ to_tsquery('hindi_fts', %s) LIMIT 3000",
                    (_recent_min_id()[0] or 0, w1))
        texts = [r[0] or "" for r in cur.fetchall()]
    finally:
        con.close()
    n = caps = pair = pair_caps = 0
    rx = re.compile(r"\b" + re.escape(w1) + r"\b('s)?(?:\s+([A-Za-z][\w&-]*))?", re.I)
    for s in texts:
        for m in rx.finditer(s):
            n += 1
            nx = m.group(2) or ""
            if m.group(1):
                continue
            caps += nx[:1].isupper() and nx.lower() not in hybrid_search.STOP
            if nx.lower() == w2:
                pair += 1
                pair_caps += m.group(0)[:1].isupper() and nx[:1].isupper()
    got = (caps / n if n else 0.0, pair, pair_caps / pair if pair else 0.0)
    _continues[(w1, w2)] = (time.time(), got)
    return got


_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen " \
        "eighteen nineteen".split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
_SENT_TERM = re.compile(r"\b([A-Za-z]{2,})\s+(\d{1,3})\b")


def _num_words(n):
    """English words for 0..999 (Form 6 -> "form six": transcripts in every script say the number)."""
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
    return _ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + _num_words(n % 100))


def _sentence_entities(text):
    """([{"text", "kind", "search": [texts to search]}], notes): the names a sentence asks about, read from the English
    transcripts' own case statistics (search_vocab) and the approved abbreviation list, and what the reader should know
    about them."""
    toks = _SENT_WORD.findall(text)
    low = [t.lower() for t in toks]
    stats, docs = {}, {}
    if low:
        con = psycopg2.connect(os.environ["PG_DSN"])
        try:
            cur = con.cursor()
            cur.execute("SELECT term, cap_n, cap_ratio, upper_ratio FROM search_vocab WHERE term = ANY(%s)", (low,))
            stats = {r[0]: (r[1] or 0, r[2] or 0.0, r[3] or 0.0) for r in cur.fetchall()}
            abbrs = _abbr_set()
            cur.execute("SELECT term, doc FROM segments_vocab WHERE term = ANY(%s)", (low + [a.lower() for a in abbrs],))
            docs = dict(cur.fetchall())
        finally:
            con.close()
    abbrs = _abbr_set()
    # institutions first: the longest run of words that is an approved full / short form
    forms, inst = _institution_forms(), {}
    i = 0
    while i < len(low):
        for j in range(min(len(low), i + 8), i + 1, -1):
            if tuple(low[i:j]) in forms:
                inst[i] = j
                break
        i = inst.get(i, i + 1)
    kinds, borderline = [], []
    for t, l in zip(toks, low):
        cn, cr, ur = stats.get(l, (0, 0.0, 0.0))
        if len(l) >= 2 and ((cn >= 20 and ur >= SENT_ABBR_UPPER) or (t.isupper() and t in abbrs and cn < 20)):
            kinds.append("abbreviation")
        elif cn >= 50 and cr >= SENT_NAME_CAP:
            kinds.append("name")
        else:
            kinds.append(None)
            if cn >= 50 and 0.5 <= cr < SENT_NAME_CAP:
                borderline.append(f"{l} ({round(100 * cr)}%)")
    ents, joined, i = [], [], 0
    while i < len(toks):
        if i in inst:
            words = low[i:inst[i]]
            ents.append({"text": " ".join(words), "kind": "institution",
                         "search": [" ".join(words)] + [a.lower() for a in forms[tuple(words)]]})
            i = inst[i]
        elif kinds[i] in ("abbreviation", "name"):
            j = i
            while kinds[i] == "name" and j + 1 < len(toks) and kinds[j + 1] == "name" and j + 1 not in inst:
                j += 1
            words = low[i:j + 1]
            while (j + 1 < len(toks) and kinds[j + 1] is None and j + 1 not in inst and low[j + 1].isalpha()
                   and len(low[j + 1]) >= 2 and low[j + 1] not in hybrid_search.STOP):
                share, pair, caps = _name_continues(low[j], low[j + 1])
                if share < SENT_PREFIX_SHARE or pair < SENT_PAIR_MIN or caps < SENT_NAME_CAP:
                    break
                j += 1
                words.append(low[j])
                joined.append(f"{' '.join(words)} ({round(100 * caps)}% of {pair} times)")
            kind = "abbreviation" if kinds[i] == "abbreviation" and len(words) == 1 else "name"
            ents.append({"text": " ".join(words), "kind": kind, "search": [" ".join(words)]})
            if len(words) > len(low[i:i + 1]) and kinds[i + len(words) - 1] is None:
                # joined: also the chunks that say each word -- the phrase search spells an abbreviation's letters
                # in English only ("hdfc bank": 350 rows, all English; "hdfc": 2,387 in ten languages)
                ents[-1]["co"] = list(words)
                ents[-1]["co_abbr"] = kinds[i] == "abbreviation"
            i = j + 1
        else:
            i += 1
    # required terms: a word and a number ("Form 6", "Article 370"), searched as typed and with the number in words
    # ("form 6": 535 rows, all English; "form six": 2,878 in twelve languages)
    for m in _SENT_TERM.finditer(text):
        w, d = m.group(1).lower(), int(m.group(2))
        if w not in hybrid_search.STOP and not any(w in e["text"].split() for e in ents):
            ents.append({"text": f"{w} {d}", "kind": "term", "search": [f"{w} {d}", f"{w} {_num_words(d)}"]})
    notes = []
    if joined:
        notes.append("Read as one name: " + ", ".join(joined) + " (how English transcripts write it); only chunks "
                     "that say the whole name, or are near it, are shown.")
    for e in ents:
        if e["kind"] != "abbreviation":
            continue
        up = e["text"].upper()
        lim = 1 if len(up) <= 3 else 2
        conf = sorted((a for a in abbrs if a != up and abs(len(a) - len(up)) <= lim
                       and hybrid_search.Levenshtein.distance(a, up) <= lim
                       and docs.get(a.lower(), 0) > docs.get(up.lower(), 0)), key=lambda a: -docs.get(a.lower(), 0))[:3]
        if conf:
            e["confusable"] = conf
            notes.append(f"{up} is easily confused with {', '.join(conf)} in transcripts: only chunks that say {up} "
                         f"(or are within {int(SENT_NEAR_SEC)} s of it) are shown.")
    if borderline:
        notes.append("Read as ordinary words, not names: " + ", ".join(borderline) + " (how often English transcripts "
                     "capitalise them).")
    return ents, notes


def _sent_ner(text):
    """[(words of the span, "ORG" | "PER" | "LOC", score, start, end)] from related_service /ner; a span cut inside a word
    takes the whole word ("baja" -> bajaj). None when the service has no NER model."""
    try:
        r = requests.post(SENT_NER_URL + "/ner", json={"text": text}, timeout=RELATED_TIMEOUT)
        if r.status_code == 404:
            return None
        r.raise_for_status()
    except Exception as e:
        _log(f"sentence NER failed: {e!r}")
        return None
    words = [(m.start(), m.end(), m.group(0).lower()) for m in _SENT_WORD.finditer(text)]
    return [({w for a, b, w in words if a < end and b > start}, typ, sc, start, end)
            for start, end, typ, sc in r.json().get("spans") or []]


def _sent_guard(text, ents, people=False):
    """v5: e["type"] (the NER model's ORG / PER / LOC for the entity's words, None when untagged) and e["guard"]: a
    company or institution -- an approved institution, an abbreviation, a "word N" term, a company's full name read
    from the transcripts (Bajaj Finance), or ORG with >= SENT_ORG_MIN. Without the NER model, names are not guarded.
    people (or SENT_GUARD_PEOPLE): confident person names too (e["person"])."""
    people = people or SENT_GUARD_PEOPLE
    spans = _sent_ner(text) if ents or people else []
    for e in ents:
        words, best = set(e["text"].split()), {}
        for ws, typ, sc, _a, _b in spans or ():
            if words & ws:
                best[typ] = max(best.get(typ, 0.0), sc)
        e["type"] = max(best, key=best.get) if best else None
        e["guard"] = (e["kind"] in ("institution", "abbreviation", "term") or bool(e.get("co"))
                      or best.get("ORG", 0.0) >= SENT_ORG_MIN)
    if people and spans:
        # a person: PER pieces side by side are one name ("ra" + "##hul gandhi"); its capitalised words, 2 or more
        words = [(m.start(), m.end(), m.group(0)) for m in _SENT_WORD.finditer(text)]
        merged = []
        for _ws, typ, sc, a, b in sorted(spans, key=lambda x: x[3]):
            if typ != "PER":
                continue
            if merged and not text[merged[-1][1]:a].strip():
                merged[-1] = (merged[-1][0], b, min(merged[-1][2], sc))
            else:
                merged.append((a, b, sc))
        for a, b, sc in merged:
            name = [w.lower() for x, y, w in words if x < b and y > a and w[:1].isupper() and w.lower() not in hybrid_search.STOP]
            if sc < SENT_PERSON_MIN or len(name) < 2:
                continue
            hit = [e for e in ents if set(e["text"].split()) & set(name)]
            for e in hit:                     # "bose" read as a name: search the whole name the sentence gives
                e.update(guard=True, type="PER", person=True)
                if len(name) > len(e["text"].split()):
                    e.update(text=" ".join(name), search=[" ".join(name)], kind="person")
            if not hit:                       # a name the transcripts' case statistics never show ("sandipan garg")
                ents.append({"text": " ".join(name), "kind": "person", "search": [" ".join(name)], "type": "PER",
                             "guard": True, "person": True})
    return spans is not None


def _sent_gate(mentions, only=None):
    """{id: (said, near)} for every chunk within SENT_NEAR_SEC of a mention of EVERY entity in the same recording
    (or, with `only`, for those ids whether or not they pass: (said, near, passes)). The first entity's mentions set
    the windows read from the database: pass the least-said one first."""
    pos = _sent_positions(set().union(*[set(m) for m in mentions]) if mentions else set())
    per = []                                     # per entity: {slot: [mention starts]}
    for m in mentions:
        d = collections.defaultdict(list)
        for sid in m:
            if sid in pos:
                d[pos[sid][0]].append(pos[sid][1])
        per.append(d)
    if only is not None:
        segs = _sent_positions(only)
        rows = [(sid, sl, st) for sid, (sl, st) in segs.items()]
    else:
        slots = set(per[0]) if per else set()
        for d in per[1:]:
            slots &= set(d)
        wsl, wlo, whi = [], [], []               # the first entity's mention windows, merged per recording
        for sl in slots:
            lo = hi = None
            for x in sorted(per[0][sl]):
                if hi is not None and x - SENT_NEAR_SEC <= hi:
                    hi = x + SENT_NEAR_SEC
                    continue
                if hi is not None:
                    wsl.append(sl); wlo.append(lo); whi.append(hi)
                lo, hi = x - SENT_NEAR_SEC, x + SENT_NEAR_SEC
            if hi is not None:
                wsl.append(sl); wlo.append(lo); whi.append(hi)
        rows = []
        if wsl:
            con = psycopg2.connect(os.environ["PG_DSN"])
            try:
                cur = con.cursor()
                cur.execute("""
                    SELECT s.id, s.slot_id, s.start_sec FROM unnest(%s::bigint[], %s::float8[], %s::float8[]) AS w(sl, lo, hi)
                    JOIN segments s ON s.slot_id = w.sl AND s.start_sec BETWEEN w.lo AND w.hi""", (wsl, wlo, whi))
                rows = [(r[0], r[1], float(r[2] or 0)) for r in cur.fetchall()]
            finally:
                con.close()
    out = {}
    for sid, sl, st in rows:
        said_all, ok = True, True
        for m, d in zip(mentions, per):
            if sid in m:
                continue
            said_all = False
            if not any(abs(st - x) <= SENT_NEAR_SEC for x in d.get(sl, ())):
                ok = False
                if only is None:
                    break
        if only is not None:
            out[sid] = (said_all and ok, (not said_all) and ok, ok)
        elif ok:
            out[sid] = (said_all, not said_all)
    return out


def _sent_positions(ids):
    """{id: (slot_id, start_sec)}"""
    if not ids:
        return {}
    con = psycopg2.connect(os.environ["PG_DSN"])
    try:
        cur = con.cursor()
        cur.execute("SELECT id, slot_id, start_sec FROM segments WHERE id = ANY(%s)", (list(ids),))
        return {r[0]: (r[1], float(r[2] or 0)) for r in cur.fetchall()}
    finally:
        con.close()


def _sentence_score(text, ids=None, filters=None, top=SENT_TOP, per_lang=0):
    """{id: (arc, gem, ts, channel, language, words)} from related_service /sentence."""
    body = {"text": text}
    if ids is not None:
        body["ids"] = list(ids)
    else:
        body.update({"from": (filters or {}).get("from") or "", "to": (filters or {}).get("to") or "",
                     "channels": (filters or {}).get("channels") or [], "top": top, "per_language": per_lang})
    r = requests.post(SENTENCE_URL + "/sentence", json=body, timeout=RELATED_TIMEOUT)
    r.raise_for_status()
    return {int(x[0]): tuple(x[1:]) for x in r.json().get("rows") or []}


_sent_rr = collections.OrderedDict()         # SENT_NAME_CACHE: sentence -> (time, {id: reranker logit})


def _sentence_rerank(text, ids):
    """{id: reranker logit} for these chunks, read with the question by related_service /rerank."""
    if not ids:
        return {}
    known = {}
    if SENT_NAME_CACHE:
        with _cache_lock:
            hit = _sent_rr.get(text)
        if hit and time.time() - hit[0] < CACHE_SEC:
            known = {i: hit[1][i] for i in ids if i in hit[1]}
    todo = [i for i in ids if i not in known]
    if not todo:
        return known
    con = psycopg2.connect(os.environ["PG_DSN"])
    try:
        cur = con.cursor()
        cur.execute("SELECT id, text FROM segments WHERE id = ANY(%s)", (todo,))
        texts = dict(cur.fetchall())
    finally:
        con.close()
    todo = [i for i in todo if i in texts]
    r = requests.post(SENTENCE_URL + "/rerank", json={"text": text, "passages": [texts[i] or "" for i in todo]},
                      timeout=RELATED_TIMEOUT)
    r.raise_for_status()
    got = dict(zip(todo, r.json()["scores"]))
    if SENT_NAME_CACHE:
        with _cache_lock:
            prev = _sent_rr.get(text)
            _sent_rr[text] = (time.time(), {**(prev[1] if prev and time.time() - prev[0] < CACHE_SEC else {}), **got})
            _sent_rr.move_to_end(text)
            while len(_sent_rr) > 32:
                _sent_rr.popitem(last=False)
    return {**known, **got}


_sent_names = collections.OrderedDict()      # SENT_NAME_CACHE: (name, filters) -> (time, {id: spellings}, warnings)


def _sent_adjacent(name, matched):
    """The ids of matched ({id: {slot: word}}) whose words of the name stand side by side and in order, by the engine's
    own word positions (a stop word of the name keeps its place: "bank of baroda"). A row matched as a whole phrase, or
    by a word its positions do not hold, passes."""
    toks = hybrid_search._TOKEN.findall(name.lower())
    need = [(k, t) for k, t in enumerate(toks) if not (t in hybrid_search.STOP and len(toks) > 1)]
    if len(need) < 2 or not matched:
        return set(matched)
    con = psycopg2.connect(os.environ["PG_DSN"])
    try:
        cur = con.cursor()
        cur.execute("SELECT id, tsv FROM segments WHERE id = ANY(%s)", (list(matched),))
        tsv = dict(cur.fetchall())
    finally:
        con.close()
    ok = set()
    for sid, words in matched.items():
        pos = hybrid_search.Engine._positions(tsv.get(sid) or "") if all(t in words for _k, t in need) else {}
        if not pos or any(words[t] not in pos for _k, t in need):
            ok.add(sid)
            continue
        ends = set(pos[words[need[0][1]]])
        for (k0, _t0), (k1, t1) in zip(need, need[1:]):
            ends = {q for q in pos[words[t1]] for p in ends if q - p == k1 - k0}
        if ends:
            ok.add(sid)
    return ok


def _sent_mentions(eng, s, filters, restrict=None, adjacent=False):
    """({id: spellings matched} of the chunks that say one name -- Exact / Close only, among `restrict` if given --,
    warnings). v5: only rows whose every matched word is a verified spelling (no sound-alike kind). adjacent: only
    rows with the name's words side by side (_sent_adjacent)."""
    verified = SENT_RETRIEVAL == "semantic"
    key = json.dumps([s, filters, hashlib.sha1(repr(sorted(restrict)).encode()).hexdigest() if restrict else None,
                      verified, adjacent], sort_keys=True, default=str)
    if SENT_NAME_CACHE:
        with _cache_lock:
            hit = _sent_names.get(key)
            if hit:
                _sent_names.move_to_end(key)     # a name in use stays: v4 dropped "election commission" mid-repeat
        if hit and time.time() - hit[0] < CACHE_SEC:
            return hit[1], hit[2]
    col, rows, f, sounds, slot_words = _Collect(), {}, dict(filters), set(), {}
    for _round in range(SENT_RESCUE_ROUNDS + 1):
        with _gate:
            res = eng.search(s, restrict=restrict, filters=f)
        eng.label_partials(res, s)
        got_rows = _term_rows(res, col)
        new = [sid for sid in got_rows if sid not in rows]
        keep = got_rows
        if verified:
            bad = {r["id"] for r in res["results"]
                   if any((m.get("kind") or "").split("+")[0] in SENT_SOUND_KINDS for m in r.get("matched") or ())}
            sounds |= {sid for sid in bad if sid in got_rows and got_rows[sid]["code"] <= 1}
            keep = {sid: r for sid, r in got_rows.items() if sid not in bad}
        if adjacent:
            slot_words.update({r["id"]: {m.get("slot"): m.get("word") for m in r.get("matched") or ()}
                               for r in res["results"] if r["id"] in keep and r["id"] not in rows})
        rows.update({sid: r for sid, r in keep.items() if sid not in rows})
        capped = any(v > hybrid_search.CAP.get(k.replace("added_", ""), 0) >= 60000
                     for k, v in (res.get("matched_by_plan") or {}).items())
        if restrict is not None or not capped or not new:
            break
        oldest = min(got_rows[sid]["ts"] for sid in got_rows)
        f = {**f, "to": datetime.datetime.fromtimestamp(oldest).strftime("%Y-%m-%d %H:%M:%S")}
        col.warnings.append(f"rescue: {s} searched again up to {f['to']}")
    apart = 0
    if adjacent:
        said = {sid: slot_words.get(sid, {}) for sid, r in rows.items() if r["code"] <= 1}
        ok = _sent_adjacent(s, said)
        apart = len(said) - len(ok)
        rows = {sid: r for sid, r in rows.items() if r["code"] > 1 or sid in ok}
    got = ({sid: frozenset(r["mwords"]) for sid, r in rows.items() if r["code"] <= 1},
           list(dict.fromkeys(w for w in col.warnings if not w.startswith("rescue: "))))
    _log(f"sentence name {s!r}: {len(got[0])} mentions" + (f"; {len(sounds)} sound-alike rows left out" if verified else "")
         + (f"; {apart} with the words apart left out" if adjacent else "")
         + "".join(f"; {w}" for w in col.warnings if w.startswith("rescue: ")))
    if SENT_NAME_CACHE and not got[1]:
        with _cache_lock:
            _sent_names[key] = (time.time(), *got)
            while len(_sent_names) > 32:
                _sent_names.popitem(last=False)
    return got


_sent_pforms = collections.OrderedDict()     # person name -> (time, [[spellings of each word]])


def _sent_person_forms(eng, name, filters, probe):
    """[[each word's verified spellings of SENT_FORM_MIN+ letters]] from the word engine's understanding of the name
    (its corpus words and every language's forms, no sound-alike kinds). The search is restricted to one chunk: only
    its understanding is wanted (over 12,000 candidates it also fetched and scored the name: 10-20 s)."""
    with _cache_lock:
        hit = _sent_pforms.get(name)
    if hit and time.time() - hit[0] < CACHE_SEC:
        return hit[1]
    with _gate:
        res = eng.search(name, restrict=[probe], filters=dict(filters))
    ok = lambda x: (x.get("kind") or "").split("+")[0] not in SENT_SOUND_KINDS
    forms = []
    for u in res.get("understanding") or []:
        if u.get("optional"):
            continue
        add = u.get("added") or {}
        fs = {u["token"]} | {x["word"] for x in add.get("words", []) + u.get("words", []) if ok(x)}
        fs |= {x["form"] for x in add.get("forms", []) if ok(x)}
        forms.append(sorted({f.lower() for f in fs if len(f) >= SENT_FORM_MIN}, key=len, reverse=True))
    with _cache_lock:
        _sent_pforms[name] = (time.time(), forms)
        while len(_sent_pforms) > 64:
            _sent_pforms.popitem(last=False)
    return forms


def _sent_person_check(ids, persons, filters, pforms=None):
    """{id: passes} for the candidate ids: a chunk passes when, for every person, it -- or a chunk of its recording
    within SENT_NEAR_SEC -- says each word of the name by a verified spelling (a case ending allowed: the word engine
    drops বসুর, Bose's, as an everyday word). Read in Python: one regex per word over the chunks and their neighbours
    (10,000 candidates: 1.4 s; the same in SQL took 30 s)."""
    eng = hybrid_search.engine()
    t0 = time.time()
    con = psycopg2.connect(os.environ["PG_DSN"])
    try:
        cur = con.cursor()
        cur.execute("""
            SELECT c.id, n.id, n.text FROM unnest(%s::bigint[]) AS c(id) JOIN segments s ON s.id = c.id
            JOIN segments n ON n.slot_id = s.slot_id AND n.start_sec BETWEEN s.start_sec - %s AND s.start_sec + %s""",
                    (list(ids), SENT_NEAR_SEC, SENT_NEAR_SEC))
        pairs = cur.fetchall()
    finally:
        con.close()
    texts = {n: t or "" for _c, n, t in pairs}
    passed, took = set(ids), [round(time.time() - t0, 2)]
    for e in persons:
        t1 = time.time()
        name = e["search"][0]
        forms = pforms[name].result() if pforms and name in pforms else _sent_person_forms(eng, name, filters, 0)
        t2 = time.time()
        rx = [re.compile(r"(?:^|[\s\"'(])(?:" + "|".join(re.escape(f) for f in w) + ")", re.I) for w in forms if w]
        hit = {n for n, t in texts.items() if rx and all(r.search(t) for r in rx)}
        passed &= {c for c, n, _t in pairs if n in hit}
        e["mentions"] = len(hit)
        took += [round(t2 - t1, 2), round(time.time() - t2, 2)]
        e["spellings"] = [f for w in forms for f in w[:4]][:12]
    _log(f"sentence person check {[e['text'] for e in persons]}: {len(ids)} candidates, {len(texts)} chunks read, "
         f"{len(passed)} pass; seconds (read, then spellings / regex per person) {took}")
    return {i: i in passed for i in ids}


_sent_tr = {}                                # (question, language) -> the question in that language


def _sent_translate(text, langs):
    """{language: the question translated} (the translate service: English -> Indian languages); a language the
    service could not answer now is left out and asked again next time."""
    want = [l for l in langs if (text, l) not in _sent_tr]
    if want:
        try:
            r = requests.get(hybrid_search.TRANSLATE_URL + "/translate", params={"word": text, "langs": ",".join(want)},
                             timeout=RELATED_TIMEOUT)
            r.raise_for_status()
            d = r.json() or {}
            for l in want:
                form = ((d.get(l) or [""])[0] or "").strip()
                if form:
                    if len(_sent_tr) > 5000:
                        _sent_tr.clear()
                    _sent_tr[(text, l)] = form if form != text else None
        except Exception as e:
            _log(f"sentence translation failed: {e!r}")
    return {l: _sent_tr[(text, l)] for l in langs if _sent_tr.get((text, l))}


def _sent_rescue(text, top, c, info, tr=None):
    """The cross-language rescue: an English question's reranked chunks in another language that stay below SENT_REL
    are read again with the question in their language; a chunk that reaches SENT_REL becomes Relevant (never Highly
    relevant). A question typed in an Indian script is left alone (the translator reads English). tr: the question's
    translations, asked for while the English question was being reranked."""
    if re.search(r"[^\x00-\x7f]", text):
        return
    low = [r for r in top if r["rr"] is not None and r["lang"] != "english" and r["score"] < SENT_REL]
    tr = {l: q for l, q in (tr if tr is not None else _sent_translate(text, sorted({r["lang"] for r in low}))).items()
          if any(r["lang"] == l for r in low)}
    n = collections.Counter()
    for lang, q in tr.items():
        rs = [r for r in low if r["lang"] == lang]
        got = _sentence_rerank(q, [r["id"] for r in rs])
        for r in rs:
            if r["id"] in got:
                p = _sent_prob(c["rerank"], offset=(c.get("lang_offset") or {}).get(lang, 0.0), rr=got[r["id"]], **r["f"])
                if p >= SENT_REL:
                    r["score"] = min(p, SENT_HIGH - 1e-3)
                    r["rescued"] = round(got[r["id"]], 4)
                    n[lang] += 1
    info["rescue"] = {"read": len(low), "languages": sorted(tr), "rescued": dict(n)}


def _sentence_candidates(text, filters, ents=None, feat=None):
    """The name gate: (info, gate {id: (said, near)} or None when the sentence names nothing, others {id: share of the
    other names near}, steps, [mentions per entity], anchor index). gate == {} when the anchor is not said in this
    period."""
    eng = hybrid_search.engine()
    if ents is None:
        ents, notes = _sentence_entities(text)
    else:
        notes = []
    info = {"entities": ents, "notes": notes, "uncertain": any(e.get("confusable") for e in ents)}
    steps = {}
    feat = feat or _sent_features()
    if SENT_RETRIEVAL == "semantic":
        if not _sent_guard(text, ents, people=feat["person"]):
            info["notes"].append("Name types unavailable: only institutions, abbreviations and terms are required.")
        free = [e for e in ents if not e["guard"]]
        if free:
            info["notes"].append("Matched by meaning, not required: " + ", ".join(
                e["text"].title() + (f" ({ {'PER': 'person', 'LOC': 'place', 'ORG': 'organisation'}[e['type']]})"
                                     if e.get("type") else "") for e in free) + ".")
        ents = [e for e in ents if e["guard"]]
        if feat["person"]:
            # people: checked inside the meaning pool (_sentence_rows), not searched over the archive; the word engine
            # understands each name (6-11 s when new) while the meaning pool is read
            info["persons"] = [e for e in ents if e.get("person")]
            ents = [e for e in ents if not e.get("person")]
            if info["persons"]:
                ex = ThreadPoolExecutor(len(info["persons"]))
                info["_pforms"] = {e["search"][0]: ex.submit(_sent_person_forms, eng, e["search"][0], filters, 0)
                                   for e in info["persons"]}
                ex.shutdown(wait=False)
    if not ents:
        return info, None, {}, steps, [], None
    t1 = time.time()
    adj = {}
    for e in ents:
        e["use_co"] = bool(e.get("co")) and (not (SENT_COMPANY_PHRASE or feat["adjacent"]) or e.get("co_abbr", True))
        if (feat["adjacent"] and not e.get("person") and e["kind"] not in ("institution", "term")
                and len(e["text"].split()) >= 2):
            adj[e["search"][0]] = e["adjacent"] = True
    todo = list(dict.fromkeys([s for e in ents for s in e["search"]] + [e["co"][0] for e in ents if e.get("use_co")]))
    with ThreadPoolExecutor(len(todo)) as ex:
        got = dict(zip(todo, ex.map(lambda s: _sent_mentions(eng, s, filters, adjacent=adj.get(s, False)), todo)))
    mentions = []
    for e in ents:
        m = {}
        for s in e["search"]:
            m.update(got[s][0])
        if e.get("use_co"):
            first, ids = got[e["co"][0]][0], list(got[e["co"][0]][0])
            for w in e["co"][1:]:
                if ids:
                    sub = _sent_mentions(eng, w, filters, restrict=ids)[0]
                    ids = [i for i in ids if i in sub]
            m.update({i: first[i] for i in ids if i not in m})
        mentions.append(m)
        e["mentions"] = len(m)
        e["spellings"] = sorted({w for ws in m.values() for w in ws}, key=len, reverse=True)[:12]
    steps["name search"] = round(time.time() - t1, 2)
    info["warnings"] = list(dict.fromkeys(w for s in todo for w in got[s][1]))
    order = sorted(range(len(ents)), key=lambda k: len(mentions[k]))
    a = order[0]
    info["anchor"] = {"text": ents[a]["text"], "kind": ents[a]["kind"]}
    if not mentions[a]:
        name = ents[a]["text"].upper() if ents[a]["kind"] == "abbreviation" else ents[a]["text"].title()
        info["notes"].insert(0, f"{name} is not said in this period: no results are shown rather than chunks about "
                                "similar names.")
        return info, {}, {}, steps, mentions, a
    t1 = time.time()
    others = {}
    req = order
    if SENT_RETRIEVAL == "semantic" and feat["anchor"]:
        # people all; of the companies / institutions only the least said
        orgs = [k for k in order if not ents[k].get("person")]
        req = sorted([k for k in order if ents[k].get("person")] + orgs[:1], key=lambda k: len(mentions[k]))
        info["required"] = [ents[k]["text"] for k in req]
    if len(req) > 1 and (len(mentions[a]) > SENT_COMMON or SENT_RETRIEVAL == "semantic"):
        # even the least-said name is common (v5: always): every name must be near
        gate = _sent_gate([mentions[k] for k in req])
        info["narrowed"] = True
        if gate:
            others = {sid: 1.0 for sid in gate}
        else:
            info["notes"].append(" and ".join(e["text"].title() for e in ents) + f" are never said within "
                                 f"{int(SENT_NEAR_SEC)} s of each other in this period: chunks near "
                                 f"{ents[a]['text'].title()} are shown.")
    if not others:
        if SENT_SAID_ONLY and len(mentions[a]) > SENT_COMMON:
            gate = {sid: (True, False) for sid in mentions[a]}
            info["said_only"] = True
        else:
            gate = _sent_gate([mentions[a]])
        if len(order) > 1 and gate:
            near = [_sent_gate([mentions[k]], only=list(gate)) for k in order[1:]]
            others = {sid: sum(n.get(sid, (False, False, False))[2] for n in near) / len(near) for sid in gate}
    steps["name window"] = round(time.time() - t1, 2)
    return info, gate, others, steps, mentions, a


def _sentence_rows(text, filters, ents=None, rerank_max=None, rerank_per_lang=None, feat=None):
    """(every chunk the gate lets through -- v5: the pool --, scored, before folding; info; steps; (gate, others,
    mentions, anchor)). Each row's "pick": its place in the reranker's queue (None: not queued)."""
    rerank_max = rerank_max or SENT_RERANK_MAX
    per_lang = rerank_per_lang or SENT_RERANK_PER_LANG
    feat = feat or _sent_features()
    info, gate, others, steps, mentions, a = _sentence_candidates(text, filters, ents, feat)
    if gate == {}:
        return [], info, steps, (gate, others, mentions, a)
    persons = info.get("persons") or []
    lo = _said_ts((filters.get("from") or "1970-01-01 00:00:00"), 0)
    hi = _said_ts(filters["to"], 0) if filters.get("to") else 4e9
    t1 = time.time()
    scored = (_sentence_score(text, ids=list(gate)) if gate is not None
              else _sentence_score(text, filters=filters, top=SENT_PERSON_POOL if persons else SENT_TOP,
                                   per_lang=SENT_PERSON_POOL_PER_LANG if persons else SENT_POOL_PER_LANG))
    steps["meaning score"] = round(time.time() - t1, 2)
    c = _sent_calib()
    rows = []
    for sid, (arc, gem, ts, chan, lang, nw) in scored.items():
        if not lo <= ts <= hi:
            continue
        said, near = gate[sid] if gate is not None else (False, False)
        f = {"arc": arc, "gem": gem, "has_name": 1.0 if gate is not None else 0.0,
             "other_names": others.get(sid, 1.0) if gate is not None else 0.0}
        rows.append({"id": sid, "score": _sent_prob(c["coef"], **f), "channel": chan, "ts": ts, "lang": lang,
                     "said": said, "near": near, "arc": arc, "gem": gem, "f": f, "rr": None})
    def ranks(rows):
        seen = collections.Counter()
        for k, r in enumerate(sorted(rows, key=lambda r: -r["score"])):
            r["rank"], r["lrank"] = k, seen[r["lang"]]
            seen[r["lang"]] += 1
    ranks(rows)
    if persons:
        # the person check reads twice the pool by meaning; the chunks that pass make the pool
        t1 = time.time()
        rows = [r for r in rows if r["rank"] < SENT_PERSON_POOL or r["lrank"] < SENT_PERSON_POOL_PER_LANG]
        info["person_ok"] = _sent_person_check([r["id"] for r in rows], persons, filters, info.pop("_pforms", None))
        rows = [r for r in rows if info["person_ok"][r["id"]]]
        ranks(rows)
        info["person_check"] = [e["text"] for e in persons]
        if not rows:
            info["notes"].insert(0, " and ".join(e["text"].title() for e in persons) + " is not said in this period "
                                 "in the chunks about the question: no results are shown rather than other people's.")
        steps["person check"] = round(time.time() - t1, 2)
    if SENT_RETRIEVAL == "semantic" and (gate is not None or persons):
        # the pool among the chunks that say the company / institution: the same size as a sentence naming nothing
        rows = [r for r in rows if r["rank"] < SENT_TOP or r["lrank"] < SENT_POOL_PER_LANG]
    for r in rows:
        r["pick"] = None
    if SENT_RERANK and rows:
        t1 = time.time()
        ranked = sorted(rows, key=lambda r: r["rank"])
        if feat["balanced"]:
            by = collections.defaultdict(list)
            for r in ranked:
                by[r["lang"]].append(r["id"])
            queue = [ids[k] for k in range(max(map(len, by.values()))) for lang, ids in sorted(by.items()) if k < len(ids)]
        else:
            queue = [r["id"] for r in ranked[:SENT_RERANK_TOP]]
            have, more = collections.Counter(r["lang"] for r in ranked[:SENT_RERANK_TOP]), collections.defaultdict(list)
            for r in ranked[SENT_RERANK_TOP:]:
                if have[r["lang"]] + len(more[r["lang"]]) < per_lang:
                    more[r["lang"]].append(r["id"])
            for k in range(per_lang):          # round by round: a cap cuts every language evenly
                for lang in sorted(more):
                    if k < len(more[lang]):
                        queue.append(more[lang][k])
        pos = {sid: k for k, sid in enumerate(queue)}
        for r in rows:
            r["pick"] = pos.get(r["id"])
        pick = set(queue[:rerank_max])
        top = [r for r in ranked if r["id"] in pick]
        info["reranked"] = {"chunks": len(top), "languages": dict(collections.Counter(r["lang"] for r in top)),
                            "max": rerank_max, "per_language": per_lang, "queued": len(queue)}
        tr_ex = tr_fut = None
        if feat["rescue"] and not re.search(r"[^\x00-\x7f]", text):
            # the question's translations come while the English question is reranked (0.3 s a language, in turn)
            tr_ex = ThreadPoolExecutor(1)
            tr_fut = tr_ex.submit(_sent_translate, text, sorted({r["lang"] for r in top if r["lang"] != "english"}))
        got = _sentence_rerank(text, [r["id"] for r in top])
        for r in top:
            if r["id"] in got:
                r["rr"] = got[r["id"]]
                r["score"] = _sent_prob(c["rerank"], offset=(c.get("lang_offset") or {}).get(r["lang"], 0.0), rr=r["rr"], **r["f"])
        steps["rerank"] = round(time.time() - t1, 2)
        if tr_fut is not None:
            t1 = time.time()
            _sent_rescue(text, top, c, info, tr_fut.result())
            tr_ex.shutdown(wait=False)
            steps["rescue"] = round(time.time() - t1, 2)
    for r in rows:
        p = r.pop("score")
        if SENT_RERANK and r["rr"] is None:
            # shown only once the reranker has read it: the cosines alone cannot tell an answer from its story
            # (2026-10-22, 203 read rows inside the name gate: held-out AUC 0.49)
            p = min(p, SENT_REL - 1e-3)
        r.pop("f")
        r["score"] = p
        r["code"] = SENT_CODE["high"] if p >= SENT_HIGH else SENT_CODE["relevant"] if p >= SENT_REL else SENT_CODE["hidden"]
    return rows, info, steps, (gate, others, mentions, a)


def _sentence_build(text, filters, collapse_sec, rerank_max=None, rerank_per_lang=None, feat=None):
    """The sentence's rows, tiers and notes (cached with the dash answers)."""
    t0 = time.time()
    rows, info, steps, _aux = _sentence_rows(text, filters, rerank_max=rerank_max, rerank_per_lang=rerank_per_lang, feat=feat)
    info.pop("person_ok", None)
    for r in rows:
        r.pop("rank", None)
        r.pop("lrank", None)
        r.pop("pick", None)
    return {"rows": _folded(rows, collapse_sec), "info": info, "secs": round(time.time() - t0, 2), "steps": steps}


def _sent_entity_note(r, info, text):
    a = info.get("anchor")
    if not a:
        return ""
    name = a["text"].upper() if a["kind"] == "abbreviation" else a["text"].title()
    return f"mentions {name}" if r.get("said") else f"{name} within {int(SENT_NEAR_SEC)} s"


def _dash_sentence(text, filters, a, page, page_size, offset, collapse_sec, empty):
    sort = "newest" if a.get("sort") == "newest" else "relevance"
    tier = "hidden" if a.get("tier") == "hidden" else "shown"
    rerank_max = a.get("rerank_max", type=int) if SENT_TEST else None
    rerank_per_lang = a.get("rerank_per_lang", type=int) if SENT_TEST else None
    feat = _sent_features(a)
    key = json.dumps(["sentence", text, filters, collapse_sec, rerank_max, rerank_per_lang, feat], sort_keys=True)
    with _cache_lock:
        hit = _dash_cache.get(key)
    got = hit[1] if hit and (offset > 0 or time.time() - hit[0] < CACHE_SEC) else None
    if got is None:
        try:
            got = _sentence_build(text, filters, collapse_sec, rerank_max, rerank_per_lang, feat)
        except Exception as e:
            _log("sentence search failed: " + traceback.format_exc())
            return jsonify({"error": f"sentence search failed: {e}"}), 500
        _log(f"sentence search {text!r} {filters}: {len(got['rows'])} rows in {got['secs']}s {got.get('steps')}; "
             f"entities {[x['text'] for x in got['info']['entities']]} anchor {got['info'].get('anchor')}")
        with _cache_lock:
            _dash_cache[key] = (time.time(), got)
            while len(_dash_cache) > 200:
                _dash_cache.popitem(last=False)
    allrows, info = got["rows"], got["info"]
    tiers = collections.Counter(r["code"] for r in allrows)
    sel = [r for r in allrows if (r["code"] == SENT_CODE["hidden"]) == (tier == "hidden")]
    if sort == "newest":
        sel.sort(key=lambda r: (r["code"], -r["ts"]))
    else:
        sel.sort(key=lambda r: (-r["score"], -r["ts"]))
    shown = [r for r in allrows if r["code"] != SENT_CODE["hidden"]]
    want = sel[offset:offset + page_size]
    out = []
    spell = sorted({w for e in info.get("entities") or [] for w in e.get("spellings") or []}, key=len, reverse=True)
    if want:
        con = psycopg2.connect(os.environ["PG_DSN"])
        try:
            cur = con.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
            cur.execute("""
                SELECT seg.id AS segment_id, seg.slot_id, seg.text, seg.start_sec, seg.end_sec,
                       sl.channel_slug, sl.language, sl.source_ref,
                       to_char((sl.air_time)::timestamp + make_interval(secs => trunc((seg.start_sec)::numeric)::int),
                               'YYYY-MM-DD HH24:MI:SS') AS air_time
                FROM segments seg JOIN slots sl ON sl.id = seg.slot_id WHERE seg.id = ANY(%s)""", ([r["id"] for r in want],))
            by_id = {r["segment_id"]: r for r in cur.fetchall()}
            names = _channel_names(cur)
        finally:
            con.close()
        for r in want:
            d = by_id.get(r["id"])
            if d:
                hl = [w for w in spell if w and re.search(r"(?<![\wऀ-෿])" + re.escape(w) + r"(?![\wऀ-෿])", d["text"] or "", re.I)]
                out.append({**d, "match_band": r["code"], "folded": r["folded"], "hl": hl, "mparts": [],
                            "relevance": round(r["score"], 3), "rerank": r.get("rr"), "rescued": r.get("rescued"),
                            "entity_note": _sent_entity_note(r, info, text),
                            "channel_name": names.get(d["channel_slug"], d["channel_slug"]),
                            "duration_sec": (d["end_sec"] or 0) - (d["start_sec"] or 0), "offset_sec": d["start_sec"]})
    summary = {"results": len(shown), "repeats": sum(r["folded"] for r in shown), "channels": len({r["channel"] for r in shown})}
    return jsonify({**empty, "mode": "sentence", "total": len(sel), "matched_segments": len(sel) + sum(r["folded"] for r in sel),
                    "rows": out, "variants": spell, "summary": summary, "day_counts": dict(collections.Counter(_said_day(r) for r in sel)),
                    "sentence": {"entities": [{k: v for k, v in e.items()} for e in info.get("entities") or []],
                                 "notes": info.get("notes") or [], "uncertain": info.get("uncertain", False),
                                 "tiers": {"high": tiers.get(SENT_CODE["high"], 0), "relevant": tiers.get(SENT_CODE["relevant"], 0),
                                           "hidden": tiers.get(SENT_CODE["hidden"], 0)},
                                 "sort": sort, "tier": tier, "secs": got.get("secs"), "steps": got.get("steps"),
                                 "anchor": info.get("anchor"),
                                 "thresholds": {"high": SENT_HIGH, "relevant": SENT_REL},
                                 "narrowed": info.get("narrowed", False), "said_only": info.get("said_only", False),
                                 "rerank": {"on": SENT_RERANK, "top": SENT_RERANK_TOP, "per_language": rerank_per_lang or SENT_RERANK_PER_LANG,
                                            "max": rerank_max or SENT_RERANK_MAX, **(info.get("reranked") or {})},
                                 "required": info.get("required"),
                                 "features": feat, "person_check": info.get("person_check"),
                                 "rescue": info.get("rescue"),
                                 "retrieval": SENT_RETRIEVAL},
                    "warnings": info.get("warnings") or []})


@app.route("/api/sentence/features", methods=["POST"])
def sentence_features():
    """Test only (calibration and diagnosis): for chosen chunks, under the gate and candidates the sentence would use:
    [id, arc, gem, passes the name gate, share of the other names near, language, reranker logit (with rerank: read for
    every chunk asked), the sentence names something, says the anchor, within SENT_NEAR_SEC of it, among the reranker's
    candidates, rank by meaning among the gate's chunks or None, the same among its language's chunks or None, place in
    the reranker's queue or None, in the pool]."""
    if not SENTENCE_MODE:
        return jsonify({"error": "sentence mode is off"}), 404
    b = request.get_json(force=True) or {}
    text, ids = b["q"], [int(i) for i in b["ids"]]
    filters = _floor_filters([], _dt(b.get("from")), _dt(b.get("to")))
    ents = None
    if b.get("ents") is not None:                # test: these names instead of the detector's
        ents = [{"text": t, "kind": "name", "search": [t]} for t in b["ents"]]
    feat = _sent_features(b)
    rows, info, steps, (gate, others, mentions, a) = _sentence_rows(text, filters, ents, b.get("rerank_max"),
                                                                    b.get("rerank_per_lang"), feat)
    pok = info.pop("person_ok", None) or {}
    by = {r["id"]: r for r in rows}
    flags = _sent_gate([mentions[a]], only=ids) if mentions else {}
    sc = _sentence_score(text, ids=ids)
    rr = {i: by[i]["rr"] for i in ids if i in by and by[i]["rr"] is not None}
    if b.get("rerank"):
        rr.update(_sentence_rerank(text, [i for i in ids if i in sc and i not in rr]))
    out = [[i, sc[i][0], sc[i][1], gate is None or i in gate, others.get(i, 1.0) if gate else 0.0, sc[i][4], rr.get(i),
            gate is not None, *(flags.get(i, (False, False, False))[:2]), i in by and by[i]["rr"] is not None,
            by[i]["rank"] if i in by else None, by[i]["lrank"] if i in by else None,
            by[i]["pick"] if i in by else None, i in by, pok.get(i),
            by[i].get("rescued") if i in by else None, by[i]["score"] if i in by else None] for i in ids if i in sc]
    return jsonify({"entities": info["entities"], "notes": info["notes"], "anchor": info.get("anchor"),
                    "narrowed": info.get("narrowed", False), "gate": None if gate is None else len(gate),
                    "pool": len(rows), "reranked": info.get("reranked"), "steps": steps, "features": feat,
                    "person_check": info.get("person_check"), "rescue": info.get("rescue"), "rows": out})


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
    mode = (a.get("mode") or SENT_DEFAULT_MODE).strip().lower()
    if SENTENCE_MODE and not kw_ids and len(terms) == 1 and (mode == "sentence" or (mode == "auto" and _is_sentence(terms[0]))):
        return _dash_sentence(terms[0], filters, a, page, page_size, offset, collapse_sec, empty)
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
            got = (_ask_build(terms[0], filters) if INTENT and not kw_ids and len(terms) == 1
                   else _dash_build(terms, keywords, filters, collapse_sec))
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
    rerank_pending = bool(RERANK_URL or WORD_BONUS) and (related_pending or not _finish_rerank(got))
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
                            "offset_sec": d["start_sec"], **({"rr": r["rr"]} if "rr" in r else {}),
                            **({"said": r["said"], "said_of": r["said_of"]} if "said" in r else {})})
    translit_down = any("transliteration" in w for w in got["warnings"])
    return jsonify({**empty, "total": total, "matched_segments": matched, "rows": out, "keywords": keywords,
                    "variants": got["variants"], "matched_variants": got["matched_variants"],
                    "variant_why": got["why"], "query_variants": got.get("query_variants") or [],
                    "bands": {str(k): n for k, n in sorted(counts.items())},
                    "summary": summary,
                    "who_groups": who_groups, "name_groups": name_groups, "day_counts": dict(day_counts),
                    "related_pending": related_pending,
                    **({"rerank_pending": rerank_pending} if RERANK_URL or WORD_BONUS else {}),
                    **({"intent": got["intent"]} if got.get("intent") else {}),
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
    if INTENT:                                     # loads the request reader's model before the first search
        threading.Thread(target=lambda: _log(f"request reader {INTENT_MODEL}: {_intent('warm up')}"), daemon=True).start()
    app.run(host="0.0.0.0", port=PORT, threaded=True)
