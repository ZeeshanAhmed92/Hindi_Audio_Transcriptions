"""v2 story search engine (developer spec "Part C", user 2026-11-24 "do all now"; LLM = Qwen2.5-7B-Instruct-AWQ on vLLM,
user's choice). A TEST engine on its own port (default 5074); the live :5014 engine and the :5019 page are not touched.

  1 planner   the LLM turns the question into: core subject, up to 3 other phrasings, word queries (which words must all be
              said, which may vary), rare names                                               (V2_PLANNER=1)
  2 recall    in parallel, no similarity cut, no early stop: dense search of 2-3 sentence windows (V2_WINDOWS=1), story
              cards (V2_CARDS=1) and the live-style passages for the question and every phrasing; FTS5 / BM25 word search
              of whole stories and of windows (V2_FTS=1); merged per story by reciprocal rank (RRF k=60); each story keeps
              its best-matching window as its snippet
  3 judge     the LLM reads 12 stories per prompt (summary, context, snippet): high -> Direct tab, medium -> Related tab,
              no -> not shown; batches stream to the page as they finish                       (V2_JUDGE=1)
  4 two-hop   after the first 3 judged batches, names / terms common to the 'high' stories but not in the question start
              one more word + dense sweep; new stories join the judge queue                    (V2_TWOHOP=1)
Every switch defaults OFF (house rule for new switches); the test launcher turns them on. Judge queue cap V2_JUDGE_CAP
(default 300 stories, best RRF first) so a search ends; the page is told how many candidates were not judged.
   CUDA_VISIBLE_DEVICES=1 V2_LLM_URL=http://127.0.0.1:8000/v1 python engine_v2.py"""
import collections, concurrent.futures as cf, json, os, re, sqlite3, sys, threading, time
import numpy as np, requests, torch
from flask import Flask, jsonify, request
from sentence_transformers import SentenceTransformer
sys.path.insert(0, "/home/mediaplanet/.cache/five_min_cards/sentq"); import cardsearch as cs
sys.path.insert(0, "/home/mediaplanet/.cache/translate_bakeoff"); import story_query as sq

D = os.environ.get("V2_INDEX_DIR", "/home/mediaplanet/.cache/v2_test/index")
on = lambda k: os.environ.get(k, "0") == "1"
PLANNER, WINDOWS, CARDS, FTS, JUDGE, TWOHOP = (on(k) for k in ("V2_PLANNER", "V2_WINDOWS", "V2_CARDS", "V2_FTS", "V2_JUDGE", "V2_TWOHOP"))
LLM_URL, LLM_MODEL = os.environ.get("V2_LLM_URL", "http://127.0.0.1:8000/v1"), os.environ.get("V2_LLM_MODEL", "Qwen/Qwen2.5-7B-Instruct-AWQ")
JUDGE_CAP, BATCH, INFLIGHT = int(os.environ.get("V2_JUDGE_CAP", "300")), int(os.environ.get("V2_BATCH", "12")), int(os.environ.get("V2_INFLIGHT", "12"))
TOPW, TOPC, TOPP, TOPF, RRF_K = 300, 150, 300, 200, 60
LLM_TIMEOUT = int(os.environ.get("V2_LLM_TIMEOUT", "120"))
DEVICE = os.environ.get("V2_EMBED_DEVICE", "cpu")
COVERAGE = os.environ.get("V2_COVERAGE", "14 Nov 2026 8-10 AM, 1-2 PM, 6-8 PM, 39 channels · v2 test engine")
torch.set_num_threads(int(os.environ.get("V2_THREADS", "8")))
DIRECT, RELATED = 6, 7

ST = json.load(open(f"{D}/meta.json")); PAS = json.load(open(f"{D}/passages.json"))
def _vecs(part):
    p = f"{D}/vecs_{part}.npz"
    if not os.path.exists(p): return None
    z = np.load(p); return {k: z[k] for k in cs.SPEC}
PV = _vecs("passages"); PPS = np.array([p[0] for p in PAS])
SIDX = {s["id"]: i for i, s in enumerate(ST)}
SV = {}                                                    # story vector = mean of its passage vectors (for grouping)
for _k in cs.SPEC:
    _a = np.zeros((len(ST), PV[_k].shape[1]), np.float32); np.add.at(_a, PPS, PV[_k])
    SV[_k] = _a / np.maximum(np.linalg.norm(_a, axis=1, keepdims=True), 1e-12)
GROUP_SIM, GROUP_MIN = 0.72, 60
CRD = json.load(open(f"{D}/cards.json")) if CARDS and os.path.exists(f"{D}/cards.json") else []; CV = _vecs("cards") if CRD else None
WIN = json.load(open(f"{D}/windows.json")) if WINDOWS and os.path.exists(f"{D}/windows.json") else []; WV = _vecs("windows") if WIN else None
CPS = np.array([c[0] for c in CRD]) if CRD else None; WPS = np.array([w[0] for w in WIN]) if WIN else None
enc = {k: SentenceTransformer(repo, device=DEVICE) for k, (repo, _, _) in cs.SPEC.items()}
_tl = threading.local()
def fts_con():
    if not hasattr(_tl, "c"): _tl.c = sqlite3.connect(f"file:{D}/fts.sqlite?mode=ro", uri=True, check_same_thread=False)
    return _tl.c
print(f"v2 engine: {len(ST)} stories, {len(PAS)} passages, {len(CRD)} cards, {len(WIN)} windows; planner {PLANNER} windows {WINDOWS} "
      f"cards {CARDS} fts {FTS} judge {JUDGE} twohop {TWOHOP}; LLM {LLM_MODEL} at {LLM_URL}", flush=True)


def _play_map():
    """story -> the database chunk the player opens (as the live engine)"""
    import bisect, psycopg2
    slots = sorted({s["slot"] for s in ST if s["segs"] and s["segs"][0] >= 10 ** 11})
    con = psycopg2.connect(host=os.path.expanduser("~/pg_hindi_test"), port=5433, dbname="transcriptions")
    try:
        cur = con.cursor(); cur.execute("SELECT slot_id, start_sec, id FROM segments WHERE slot_id = ANY(%s) ORDER BY slot_id, start_sec", (slots,))
        by = collections.defaultdict(list)
        for sl, a, g in cur.fetchall(): by[sl].append((float(a), g))
    finally:
        con.close()
    out = {}
    for i, s in enumerate(ST):
        L = by.get(s["slot"])
        if not L or not s["segs"] or s["segs"][0] < 10 ** 11: continue
        k = bisect.bisect_right([a for a, _ in L], float(s["start_sec"]) + 1.0) - 1; out[i] = L[max(k, 0)][1]
    return out
try: PLAY = _play_map()
except Exception as e: print("play map failed:", e, flush=True); PLAY = {}


def llm(messages, schema, max_tokens, timeout=None):
    timeout = timeout or LLM_TIMEOUT
    body = {"model": LLM_MODEL, "messages": messages, "temperature": 0, "max_tokens": max_tokens,
            "response_format": {"type": "json_schema", "json_schema": {"name": "out", "schema": schema}}}
    r = requests.post(f"{LLM_URL}/chat/completions", json=body, timeout=timeout).json()
    ch = r["choices"][0]; c = ch["message"]["content"]; u = r.get("usage", {})
    try:
        out = json.loads(c)
    except ValueError:
        # cut off (finish_reason "length") or broken: keep every complete item, e.g. the judged stories so far
        out, dec, i = [], json.JSONDecoder(), c.find("[")
        while i >= 0:
            j = c.find("{", i + 1)
            if j < 0: break
            try: o, i = dec.raw_decode(c, j)
            except ValueError: break                        # the cut-off last item
            if isinstance(o, dict): out.append(o)
        print("llm reply not valid JSON (finish", ch.get("finish_reason"), ") salvaged", len(out), "items", flush=True)
        if not out: raise
    return out, u.get("prompt_tokens", 0), u.get("completion_tokens", 0)


PLAN_SCHEMA = {"type": "object", "properties": {
    "core_subject": {"type": "string"},
    "semantic_angles": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
    "fts_queries": {"type": "array", "maxItems": 4, "items": {"type": "object", "properties": {
        "all": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
        "any": {"type": "array", "items": {"type": "string"}, "maxItems": 6}}, "required": ["all", "any"]}},
    "rare_entities": {"type": "array", "items": {"type": "string"}, "maxItems": 4}},
    "required": ["core_subject", "semantic_angles", "fts_queries", "rare_entities"]}
PLAN_PROMPT = ("You plan searches over English translations of Indian TV news stories (speech recognition and translation can "
               "misspell names). The user typed: \"{q}\"\n\nReturn JSON:\n"
               "- core_subject: what the stories must be about, in a few words\n"
               "- semantic_angles: up to 3 other ways a news story about it could be phrased (different words, same subject)\n"
               "- fts_queries: up to 4 word queries for a keyword index. 'all' = words or exact phrases that must all be said; "
               "'any' = words of which at least one must be said (may be empty). Words that only describe the subject (a "
               "relation, a role, 'news', 'latest') are not 'all' words. Include one query that would still find a story "
               "where a person's first name is misspelled (surname plus a topic word).\n"
               "- rare_entities: names or rare words in the question that identify the subject\n"
               "Example for \"chennai metro phase two delay\": core_subject \"delay in Chennai Metro phase 2\", semantic_angles "
               "[\"Chennai Metro second phase construction behind schedule\", \"Chennai Metro rail project deadline missed\"], "
               "fts_queries [{{\"all\": [\"chennai\", \"metro\"], \"any\": [\"delay\", \"delayed\", \"phase\", \"deadline\"]}}, "
               "{{\"all\": [\"metro\"], \"any\": [\"CMRL\"]}}], rare_entities [\"Chennai Metro\", \"CMRL\"].")
JUDGE_SCHEMA = {"type": "object", "properties": {"results": {"type": "array", "items": {"type": "object", "properties": {
    "id": {"type": "integer"}, "match": {"type": "string", "enum": ["high", "medium", "no"]},
    "kind": {"type": "string", "enum": ["direct", "passing", "context", "asr_variant"]},
    "why": {"type": "string"}, "quote": {"type": "string"}}, "required": ["id", "match", "kind", "why", "quote"]}}}, "required": ["results"]}
JUDGE_PROMPT = ("User is searching for ALL news stories about: \"{raw}\" (Intent: {core}).\n\n"
                "Evaluate each numbered story below using its Summary, Context, and Matched Snippet.\nRules:\n"
                "- Mark \"high\" if clearly about the query - EVEN IF keywords differ, EVEN IF it is a brief passing mention (a "
                "match report that names the searched player once still matches a search for that player), or EVEN IF "
                "speech recognition misspelled a first name (right surname, right event).\n"
                "- Mark \"medium\" if indirectly related, context-linked, or partially garbled by translation.\n"
                "- Mark \"no\" if unrelated.\n"
                "kind: direct (the story is about it), passing (a brief mention), context (linked only through the wider "
                "event), asr_variant (a misspelled name). why: at most 10 words. quote: the exact relevant phrase from the "
                "snippet. For \"no\", why and quote may be empty.\n\nStories:\n{stories}\n\nReturn JSON {{\"results\": [...]}} with one "
                "object per story: id, match, kind, why, quote.")


def qvec(texts):
    out = {}
    for k in cs.SPEC:
        v = enc[k].encode(texts, prompt_name=cs.SPEC[k][1], normalize_embeddings=True, convert_to_numpy=True)[:, :512].astype(np.float32)
        out[k] = v / np.linalg.norm(v, axis=1, keepdims=True)
    return out


def dense(Vd, owner, qv, top):
    """-> [(story, best sim, row index)] best first, for every query vector (max over them)"""
    sim = None
    for k in cs.SPEC:
        s = Vd[k] @ qv[k].T
        sim = s if sim is None else sim + s
    sim = (sim / len(cs.SPEC)).max(1)
    idx = np.argpartition(-sim, min(top * 3, len(sim) - 1))[:top * 3]; idx = idx[np.argsort(-sim[idx])]
    seen, out = set(), []
    for i in idx:
        si = int(owner[i])
        if si in seen: continue
        seen.add(si); out.append((si, float(sim[i]), int(i)))
        if len(out) >= top: break
    return out, sim


_CLEAN = re.compile(r"[^A-Za-z0-9' ]+")
def fts_match(q_all, q_any):
    term = lambda t: '"' + _CLEAN.sub(" ", t).replace('"', " ").strip() + '"'
    A = [term(t) for t in q_all if _CLEAN.sub("", t).strip()]; Y = [term(t) for t in q_any if _CLEAN.sub("", t).strip()]
    if not A and not Y: return None
    s = " AND ".join(A)
    if Y: s = (s + " AND " if s else "") + "(" + " OR ".join(Y) + ")"
    return s


def fts(m):
    """-> stories by bm25 on whole stories, and best window per story by bm25 on windows"""
    c = fts_con(); st, wn = [], []
    try:
        st = [int(r[0]) for r in c.execute("SELECT sid FROM fts_story WHERE fts_story MATCH ? ORDER BY bm25(fts_story) LIMIT ?", (m, TOPF))]
        wn = [(int(r[0]), int(r[1])) for r in c.execute("SELECT sid, wid FROM fts_sentence WHERE fts_sentence MATCH ? ORDER BY bm25(fts_sentence) LIMIT ?", (m, TOPF))]
    except sqlite3.OperationalError as e:
        print("fts error", m, e, flush=True)
    return st, wn


def default_fts(q):
    words = [w for w in re.findall(r"[A-Za-z0-9]+", q) if w.lower() not in sq.STOP and len(w) > 1]
    return [{"all": words, "any": []}] if words else []


def tm(s): return s["start"][11:16]


def row(si, band, j, seq, snippet, sources):
    s = ST[si]; m = j.get("match", "unjudged"); kind = j.get("kind", "")
    label = {"high": "Match", "medium": "Related", "unjudged": "Not judged"}.get(m, m)
    tag = f"{label} · {kind.replace('_', ' ')}" if kind else label
    return {"segment_id": PLAY.get(si, s["segs"][0]), "slot_id": s["slot"], "start_sec": s["start_sec"], "end_sec": s["end_sec"],
            "offset_sec": s["start_sec"], "duration_sec": max(1, s["end_sec"] - s["start_sec"]), "air_time": s["start"],
            "end_time": s["end"], "channel_slug": s["channel"], "channel_name": s["channel_name"], "language": s["lang"],
            "text": s["text"], "context": s.get("context"), "summary": s.get("summary"), "about": "", "story_id": s["id"],
            "story_type": s["type"], "tone": s.get("tone"), "category": s.get("category"), "match_band": band, "words": False,
            "rr": 1.0 if m == "high" else 0.5, "sim": 0.0, "p": 1.0 if m == "high" else 0.5, "tag": tag,
            "tag_class": "rr-yes" if m == "high" else "rr-some", "tag_tip": f"Judge: {m} ({kind}) — {j.get('why', '')}",
            "quote": j.get("quote", ""), "why": j.get("why", ""), "kind": kind, "snippet": snippet, "sources": sorted(sources),
            "folded": 0, "hl": [], "mparts": [], "said": [], "said_of": 0, "seq": seq}


class Job:
    def __init__(self, text):
        self.raw, self.text = text, sq.clean(text); self.lock = threading.Lock(); self.rows, self.info = {}, {}
        self.first, self.finished = threading.Event(), threading.Event(); self.seen = time.time()
        threading.Thread(target=self.run, daemon=True).start()

    def answer(self):
        with self.lock: return sorted(self.rows.values(), key=lambda r: (r["seq"], -r["p"])), dict(self.info)

    def recall(self, texts, plan_fts, cand, why):
        """add candidates: story -> {rrf, snippet window (score), sources}"""
        qv = qvec(texts); routes = []
        if WIN: routes.append(("window", dense(WV, WPS, qv, TOPW)[0]))
        if CRD: routes.append(("card", dense(CV, CPS, qv, TOPC)[0]))
        routes.append(("passage", dense(PV, PPS, qv, TOPP)[0]))
        if FTS:
            for fq in plan_fts:
                m = fts_match(fq.get("all", []), fq.get("any", []))
                if not m: continue
                st, wn = fts(m)
                routes.append(("fts_story", [(si, 0.0, -1) for si in st]))
                routes.append(("fts_sentence", [(si, 0.0, w) for si, w in wn]))
        for name, L in routes:
            for r, (si, sc, ix) in enumerate(L):
                if ST[si]["type"] == "ad": continue
                c = cand.setdefault(si, {"rrf": 0.0, "snip": None, "snip_sc": -9, "src": set(), "why": why})
                c["rrf"] += 1.0 / (RRF_K + r + 1); c["src"].add(name)
                if name == "window" and sc > c["snip_sc"]: c["snip"], c["snip_sc"] = WIN[ix][1], sc
                elif name == "fts_sentence" and c["snip"] is None and WIN: c["snip"] = WIN[ix][1]
        return cand

    def snippet(self, si, c):
        if c.get("snip"): return c["snip"]
        ss = re.split(r"(?<=[.!?])\s+", ST[si]["text"]); return " ".join(ss[:2])

    def judge(self, batch, core):
        lines = []
        for n, (si, c) in enumerate(batch, 1):
            s = ST[si]; summ = s.get("summary") or " ".join(s["text"].split()[:60])
            lines.append(f"[{n}] ({s['channel_name']}, {tm(s)}) Summary: {summ} | Context: {s.get('context') or '-'} | Snippet: \"{self.snippet(si, c)}\"")
        p = JUDGE_PROMPT.format(raw=self.raw, core=core, stories="\n".join(lines))
        try:
            out, pt, ct = llm([{"role": "user", "content": p}], JUDGE_SCHEMA, 120 * len(batch) + 100)
        except Exception as e:
            print("judge error", e, flush=True); return [], 0, 0
        res = []
        for o in (out.get("results") if isinstance(out, dict) else out) or []:
            try:
                k = int(o["id"]) - 1
                if 0 <= k < len(batch): res.append((batch[k][0], o))
            except Exception:
                pass
        return res, pt, ct

    def run(self):
        t0 = time.time(); info = {"searched_as": self.text if self.text != self.raw else None, "planner": None}
        try:
            plan = {"core_subject": self.text, "semantic_angles": [], "fts_queries": default_fts(self.text), "rare_entities": []}
            if PLANNER:
                try:
                    p, _, _ = llm([{"role": "user", "content": PLAN_PROMPT.format(q=self.text)}], PLAN_SCHEMA, 400)
                    plan = {**plan, **{k: v for k, v in p.items() if v}}
                except Exception as e:
                    info["planner_error"] = str(e)[:200]
            info["planner"] = plan; t1 = time.time()
            cand = self.recall([self.text] + list(plan.get("semantic_angles") or [])[:3], plan.get("fts_queries") or [], {}, "first")
            order = sorted(cand, key=lambda si: -cand[si]["rrf"]); queue = order[:JUDGE_CAP]; t2 = time.time()
            info.update(candidates=len(cand), queued=len(queue), not_judged=max(0, len(order) - len(queue)),
                        sources=dict(collections.Counter(s for c in cand.values() for s in c["src"])))
            with self.lock: self.info = {**info, "done": False, "judged": 0, "secs": {"planner": round(t1 - t0, 2), "recall": round(t2 - t1, 2)}}
            if not JUDGE:
                with self.lock:
                    for n, si in enumerate(queue[:100]): self.rows[si] = row(si, DIRECT, {}, 0, self.snippet(si, cand[si]), cand[si]["src"])
                return
            core = plan.get("core_subject") or self.text; judged, high, tok = {}, [], [0, 0]; seq = [0]; hop_done = [not TWOHOP]
            batches = [queue[i:i + BATCH] for i in range(0, len(queue), BATCH)]; pending = collections.deque(batches)
            with cf.ThreadPoolExecutor(INFLIGHT) as ex:
                futs = {}
                while pending or futs:
                    while pending and len(futs) < INFLIGHT:
                        b = pending.popleft(); futs[ex.submit(self.judge, [(si, cand[si]) for si in b], core)] = b
                    done, _ = cf.wait(list(futs), return_when=cf.FIRST_COMPLETED)
                    for f in done:
                        futs.pop(f); res, pt, ct = f.result(); tok[0] += pt; tok[1] += ct; seq[0] += 1
                        with self.lock:
                            for si, o in res:
                                judged[si] = o
                                if o.get("match") in ("high", "medium"):
                                    band = DIRECT if o["match"] == "high" else RELATED
                                    self.rows[si] = row(si, band, o, seq[0], self.snippet(si, cand[si]), cand[si]["src"])
                                    if o["match"] == "high": high.append(si)
                            self.info = {**self.info, "judged": len(judged), "llm_tokens": {"in": tok[0], "out": tok[1]},
                                         "secs": {**self.info["secs"], "first_rows": self.info["secs"].get("first_rows") or round(time.time() - t0, 2),
                                                  "judge": round(time.time() - t2, 2)}}
                        if self.rows: self.first.set()
                    if not hop_done[0] and seq[0] >= 3:              # two-hop: terms common to the high stories
                        hop_done[0] = True
                        qw = {w.lower() for w in re.findall(r"[A-Za-z]+", self.text + " " + core)}
                        cnt = collections.Counter()
                        for si in high:
                            for e in {e.strip().lower() for e in (ST[si].get("entities") or "").split(",") if e.strip()}:
                                if not set(re.findall(r"[a-z]+", e)) <= qw: cnt[e] += 1
                        terms = [e for e, n in cnt.most_common(2) if n >= max(3, 0.3 * len(high))]
                        if terms:
                            rare = plan.get("rare_entities") or [core]
                            fq = [{"all": [rare[0]], "any": [t]} for t in terms]
                            before = set(cand); self.recall([f"{core} {t}" for t in terms], fq, cand, "two-hop")
                            new = [si for si in sorted(set(cand) - before, key=lambda s: -cand[s]["rrf"])][:100]
                            for i in range(0, len(new), BATCH): pending.append(new[i:i + BATCH])
                            with self.lock: self.info = {**self.info, "two_hop": {"terms": terms, "new_candidates": len(new)}}
        except Exception as e:
            with self.lock: self.info = {**self.info, "error": str(e)[:300]}
        finally:
            with self.lock: self.info = {**self.info, "done": True, "secs": {**self.info.get("secs", {}), "total": round(time.time() - t0, 2)}}
            self.first.set(); self.finished.set()


def group_rows(rows):
    """spec D3: the same story on other channels / repeats -> one group (story similarity >= GROUP_SIM, starts within
    GROUP_MIN minutes); label = the earliest story's summary (first sentence) or its first words"""
    if not rows: return
    import datetime as _d
    ix = [SIDX[r["story_id"]] for r in rows]; M = sum(SV[k][ix] @ SV[k][ix].T for k in cs.SPEC) / len(cs.SPEC)
    tmin = np.array([_d.datetime.fromisoformat(r["air_time"]).timestamp() / 60 for r in rows]); par = list(range(len(rows)))
    def f(a):
        while par[a] != a: par[a] = par[par[a]]; a = par[a]
        return a
    ii, jj = np.where((M >= GROUP_SIM) & (np.abs(tmin[:, None] - tmin[None, :]) <= GROUP_MIN))
    for a, b in zip(ii, jj):
        if a < b: par[f(a)] = f(b)
    G = collections.defaultdict(list)
    for a in range(len(rows)): G[f(a)].append(a)
    for gid, (root, mem) in enumerate(sorted(G.items(), key=lambda kv: min(kv[1]))):
        first = min(mem, key=lambda a: rows[a]["air_time"]); s = ST[ix[first]]
        lab = (re.split(r"(?<=[.!?])\s+", s.get("summary") or "")[0] or " ".join(s["text"].split()[:14]))[:140]
        for a in mem:
            rows[a].update(group_id=gid, group_label=lab, group_n=len(mem), group_channels=len({rows[b]["channel_slug"] for b in mem}))


_jobs, _jl = collections.OrderedDict(), threading.Lock()
def job_for(text):
    with _jl:
        j = _jobs.get(text)
        if j is None: j = _jobs[text] = Job(text)
        _jobs.move_to_end(text)
        while len(_jobs) > 100: _jobs.popitem(last=False)
    j.seen = time.time(); return j


app = Flask(__name__)
@app.after_request
def cors(r): r.headers["Access-Control-Allow-Origin"] = "*"; return r


@app.route("/api/health")
def health():
    return jsonify({"ok": True, "engine": "v2", "planner": PLANNER, "windows": WINDOWS, "cards": CARDS, "fts": FTS, "judge": JUDGE,
                    "twohop": TWOHOP, "llm": LLM_MODEL, "judge_cap": JUDGE_CAP, "batch": BATCH, "stories": len(ST), "coverage": COVERAGE})


def _dt(v):
    v = (v or "").replace("T", " ").strip(); return v if not v or len(v) > 16 else v + ":00"


@app.route("/api/dash/search")
def dash_search():
    terms = [t.replace('"', "").strip() for t in request.args.getlist("q") if t.replace('"', "").strip()]
    empty = {"total": 0, "matched_segments": 0, "rows": [], "bands": {}, "variants": [], "matched_variants": [], "query_variants": [],
             "variant_why": {}, "related_pending": False, "rerank_pending": False, "intent": None, "warnings": [],
             "summary": {"results": 0, "repeats": 0, "channels": 0}}
    if not terms: return jsonify(empty)
    j = job_for(" ".join(terms)); (j.finished if request.args.get("wait") == "1" else j.first).wait(900)
    rows, info = j.answer(); pending = not j.finished.is_set()
    frm, to = _dt(request.args.get("from")), _dt(request.args.get("to")); chans = {c for c in (request.args.get("channels") or "").split(",") if c}
    m = [r for r in rows if (not frm or r["air_time"] >= frm) and (not to or r["air_time"] <= to) and (not chans or r["channel_slug"] in chans)]
    want = int(request.args.get("band") or DIRECT) if (request.args.get("band") or "6").isdigit() else DIRECT
    group_rows(m)
    shown = [r for r in m if r["match_band"] == want]
    size = max(1, min(500, int(request.args.get("page_size", 50)))); page = max(1, int(request.args.get("page", 1)))
    off = int(request.args.get("offset") or (page - 1) * size)
    lv = collections.Counter(r["match_band"] for r in m)
    return jsonify({**empty, "total": len(shown), "matched_segments": len(shown), "rerank_pending": pending, "rows": shown[off:off + size],
                    "bands": {str(b): n for b, n in lv.items()},
                    "summary": {"results": lv[DIRECT], "repeats": 0, "channels": len({r["channel_slug"] for r in m if r["match_band"] == DIRECT})},
                    "day_counts": dict(collections.Counter(r["air_time"][:10] for r in m)),
                    "cards": {"coverage": COVERAGE, **info, "v2": True, "two_tabs": True, "context_index": True, "matches": len(m),
                              "outside_filter": len(rows) - len(m), "checked": info.get("judged", 0), "candidates": info.get("candidates", 0),
                              "cap": info.get("queued", 0), "stop": "judged" if not pending else "reading",
                              "levels": {"match": lv[DIRECT], "lower": 0, "your_words": 0, "context_match": lv[RELATED], "context_lower": 0}}})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("V2_PORT", "5074")), threaded=True)
