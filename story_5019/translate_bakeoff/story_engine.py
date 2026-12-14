"""Story search engine for the :5019 test page (user 2026-11-14): 31 Oct 2026 20:00-24:00 + 1 Nov 2026 17:00-20:00, all
channels, as STORIES -- Sarvam-Translate English, split by Gemma 4 12B (plain prompt + second pass), each news story
tagged with a tone (positive / negative / neutral) and a category. No LLM at search time (user: "we will not summarize
from LLM"): the question is embedded (Arctic-L-v2 + EmbeddingGemma-300m on CPU, as the card engine), story passages
above STORY_CUT similarity are read by bge-reranker-v2-m3 (GPU; STORY_RERANKER=mxbai: mxbai-rerank-base-v1), best similarity first, and a story is a Match when its
best passage reaches RR_MIN (Lower confidence from RR_LOW). Ads are not in the index (user: "i dont want to include ads in
search but tag ... that its ad or not"). Rows carry the story's first chunk start .. last chunk end, channel, type,
tone, category and the full English story text.
Category routing (user's side note; measured twice in Oct and it lost results, so OFF unless the page asks with
route=1): the question's category = the category whose stories' mean vector is closest; only those stories are read.
Progressive reading as the card engine (first answer after ~STEP_S s, more rows join while the page polls).
/api/story_tags?segs=1,2 -> the story (type, tone, category, times) each database chunk belongs to, for the Alerts page.
   CUDA_VISIBLE_DEVICES=0 python story_engine.py      (port STORY_ENGINE_PORT, default 5014)"""
import collections, json, os, sys, threading, time
import numpy as np, torch
from flask import Flask, jsonify, request
from sentence_transformers import CrossEncoder, SentenceTransformer
sys.path.insert(0, "/home/mediaplanet/.cache/five_min_cards/sentq")
import cardsearch as cs

D = os.environ.get("STORY_INDEX_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "stories", "index"))
CUT = float(os.environ.get("STORY_CUT", "0.30"))
# 2026-11-16 (user: "use mxbai instead of bge for 5019"): STORY_RERANKER=mxbai reads the English stories with the English-only
# mixedbread-ai/mxbai-rerank-base-v1 (Apache-2.0): top-10 right 87.0% vs 82.7% on 30 unseen questions, 2x faster, finds
# stories that never name the topic (TMC/Kolkata for "West Bengal politics"). Its cuts give the same number of Matches /
# Lower rows as bge's 0.10 / 0.04 over those 30 questions. Default stays bge.
RERANKER = os.environ.get("STORY_RERANKER", "bge")
# 2026-11-23 (user: "go ahead switch 5019 to mxbai-large + word fix"): STORY_RERANKER=mxbai_large = mxbai-rerank-large-v1
# (Apache-2.0); its cuts .5986 / .3174 give the same number of Match / Match+Lower stories as base .56 / .33 over 60
# questions (up_check/wordgate_test/calib.py). With the word fix: +14 good / 3 fewer junk on 30 fresh questions read by
# hand, Hindu vote 22 of 27 missed stories back (PLAN2/PLAN3.txt there); reranking ~2.8x slower than base.
RR_MODEL = {"bge": "BAAI/bge-reranker-v2-m3", "mxbai": "mixedbread-ai/mxbai-rerank-base-v1",
            "mxbai_large": "mixedbread-ai/mxbai-rerank-large-v1"}[RERANKER]
_cuts = {"bge": ("0.10", "0.04"), "mxbai": ("0.56", "0.33"), "mxbai_large": ("0.5986", "0.3174")}[RERANKER]
RR_MIN, RR_LOW = float(os.environ.get("STORY_RR_MIN", _cuts[0])), float(os.environ.get("STORY_RR_LOW", _cuts[1]))
CAP, STEP_S, BLOCK, SUB = int(os.environ.get("STORY_CAP", "4000")), 3.0, 256, 32
STOP_EMPTY = int(os.environ.get("STORY_STOP_EMPTY", "256"))      # candidates read in a row with nothing >= RR_LOW -> stop
MATCH, LOW, WORDS = 6, 5, 4
# 2026-11-16 (user: "results either direct related to query or related in context wise ... show them at 5019"): on the
# context-line index a story whose OWN text (line removed) stays below RR_LOW is band CTX "Related by context" (Match or
# Lower level inside); MATCH / LOW then hold only stories that match on their own text ("direct").
CTX = 7
# 2026-11-15 (user: "all stories on UP elections" 22 Matches vs "UP elections" 284 -> "try both changes"):
# STORY_QCLEAN=1 drops a request frame ("all stories on", "news about", "show me ...") before embedding + reranking;
# STORY_WORDNET=1 adds stories with a passage holding every word of the question (band WORDS unless the reranker
# confirms it). Both default OFF; the page can ask per search with qclean=0/1, words=0/1.
QCLEAN, WORDNET = os.environ.get("STORY_QCLEAN", "0") == "1", os.environ.get("STORY_WORDNET", "0") == "1"
WORD_CAP = int(os.environ.get("STORY_WORD_CAP", "1500"))           # word-net passages the reranker scores (best similarity first)
# 2026-11-20 tests, both OFF by default (per request: forms=1, near=N): FORMS = a word also matches its other forms
# (vote / voters / voted, farmers / farm), NEAR = all words inside an N-token span of one passage (0 = anywhere)
WORD_FORMS, WORD_NEAR = os.environ.get("STORY_WORD_FORMS", "0") == "1", int(os.environ.get("STORY_WORD_NEAR", "0"))
# 2026-11-23 word fix, both OFF by default (per request plural=1 / gate=1): PLURAL = a word the stemmer keeps (-us / -is:
# Hindus) also matches its other form when BOTH are in the corpus; GATE = a story found ONLY by the widened rules (forms /
# plural, not the exact words) needs best passage similarity >= STORY_CUT, else the word net does not add it.
WORD_PLURAL, WORD_GATE = os.environ.get("STORY_WORD_PLURAL", "0") == "1", os.environ.get("STORY_WORD_GATE", "0") == "1"
# 2026-11-23 (user: "show first results as soon as they arrive and then keep on loading"): STORY_FIRST_BLOCK=N reads only
# the N best-similarity passages first and answers the page as soon as that block has a row (0 = off: first answer after
# STEP_S s, as before). Later blocks stay BLOCK passages; the page appends what they find.
FIRST_BLOCK = int(os.environ.get("STORY_FIRST_BLOCK", "0"))
# STORY_PUBLISH_EVERY=N: inside every block, rows reach the page after each N passages instead of after the whole block
# (0 = off). Block size, reading order and the STOP_EMPTY rule are unchanged, so the final rows are the same.
PUBLISH_EVERY = int(os.environ.get("STORY_PUBLISH_EVERY", "0"))
COVERAGE = os.environ.get("STORY_COVERAGE", "31 Oct 2026 8 PM-midnight + 1 Nov 2026 5-8 PM, all channels: Sarvam English "
                                            "stories split by Gemma 4 12B")
# 2026-11-28 (user: "instead of separate stories text and time" -> "yes build it on 5019"): STORY_PARTS=1 and a parts.json in
# the index (wtpsplit_test/parts15.py: every story's 30-s chunks as text ranges with their time) -> each row of the page
# carries its parts; the ones that say the question's words (rare words count most), else the ones under the passage the
# reranker scored best, are marked "hit". Default OFF: rows then carry the whole text only, as before.
PARTS_ON = os.environ.get("STORY_PARTS", "0") == "1"
torch.set_num_threads(int(os.environ.get("STORY_THREADS", "8")))

ST = json.load(open(f"{D}/meta.json")); PAS = json.load(open(f"{D}/passages.json"))
_V = np.load(f"{D}/vecs.npz"); VEC = {k: _V[k] for k in cs.SPEC}
PST = np.array([p[0] for p in PAS], dtype=np.int64)                  # passage -> story
# 2026-11-16 context-line index (story_index_ctx.py): passage = [story, context line + text, plain text]; the engine
# reads the first two as always and, as soon as a story reaches Lower, rereads all its passages WITHOUT the line: below
# Lower on its own -> band CTX. The word net (Your words) reads the story's own text only, never the 12B line.
CTX_INDEX = bool(PAS) and len(PAS[0]) > 2
PARTS = json.load(open(f"{D}/parts.json")) if PARTS_ON and os.path.exists(f"{D}/parts.json") else None
SID = {s["id"]: i for i, s in enumerate(ST)}
PSPAN = {}                                                           # passage -> its character range in the story text
if PARTS is not None:
    for _i, _p in enumerate(PAS):
        _t = ST[int(_p[0])]["text"]; _x = _p[2] if len(_p) > 2 else _p[1]; _a = _t.find(_x)
        if _a < 0: _a = _t.find(_x[:60])
        if _a >= 0: PSPAN[_i] = (_a, _a + len(_x))
BY_STORY = collections.defaultdict(list)
for _i, _p in enumerate(PAS): BY_STORY[int(_p[0])].append(_i)
SEG = collections.defaultdict(list)                                  # database chunk -> stories
for i, s in enumerate(ST):
    for g in s["segs"]: SEG[g].append(i)
import story_query as sq
WN = sq.WordNet([[p[0], p[2]] for p in PAS] if CTX_INDEX else PAS)   # words the story itself says


PLAYDB = {}                                                          # slot -> [(start_sec, database chunk)]


def play_seg(slot, start_sec, own):
    """database chunk at or just before start_sec of the slot (own = the clip chunk id when the slot is not split from clips)."""
    import bisect
    if own < 10 ** 11: return own
    L = PLAYDB.get(slot)
    if not L: return own
    k = bisect.bisect_right([a for a, _ in L], float(start_sec) + 1.0) - 1
    return L[max(k, 0)][1]


def _play_map():
    """story -> the DATABASE chunk the player opens (user 2026-11-15: "video is not playing"). Stories split from
    separately transcribed 5-min clips (14 Nov test) carry clip segment ids (slot*10000+piece*100+j) that the live
    dashboard's /api/dash/play does not know; they get the database chunk of the same slot that starts at or just before
    the story's start. Stories made from database chunks keep their own first chunk."""
    import bisect, psycopg2
    slots = sorted({s["slot"] for s in ST if s["segs"] and s["segs"][0] >= 10 ** 11})
    if not slots: return {}
    con = psycopg2.connect(host=os.path.expanduser("~/pg_hindi_test"), port=5433, dbname="transcriptions")
    try:
        cur = con.cursor()
        cur.execute("SELECT slot_id, start_sec, id FROM segments WHERE slot_id = ANY(%s) ORDER BY slot_id, start_sec", (slots,))
        by = collections.defaultdict(list)
        for sl, a, g in cur.fetchall(): by[sl].append((float(a), g))
    finally:
        con.close()
    out = {}; PLAYDB.update(by)
    for i, s in enumerate(ST):
        L = by.get(s["slot"])
        if not L or not s["segs"] or s["segs"][0] < 10 ** 11: continue
        k = bisect.bisect_right([a for a, _ in L], float(s["start_sec"]) + 1.0) - 1
        out[i] = L[max(k, 0)][1]
    return out


try:
    PLAY = _play_map()
except Exception as e:                                               # no database: rows keep their own ids (no player)
    print("play map failed:", e, flush=True); PLAY = {}
print("play map:", len(PLAY), "stories -> database chunks", flush=True)
CATS = sorted({s["category"] for s in ST if s.get("category")})
CENT = {}                                                            # category -> mean passage vector, per model
for k in cs.SPEC:
    c = {}
    for cat in CATS:
        m = VEC[k][np.array([ST[si].get("category") == cat for si in PST])].mean(0)
        c[cat] = m / max(np.linalg.norm(m), 1e-12)
    CENT[k] = c
enc = {k: SentenceTransformer(repo, device="cpu") for k, (repo, _, _) in cs.SPEC.items()}
for k in cs.SPEC: enc[k].encode(["warm up"], prompt_name=cs.SPEC[k][1])
rr = CrossEncoder(RR_MODEL, device="cuda", max_length=256, model_kwargs={"torch_dtype": torch.float16})
rr.predict([("warm up", "warm up")] * 4, show_progress_bar=False)
_gpu = threading.Lock()


def qvec(text):
    return {k: (lambda v: v / np.linalg.norm(v))(enc[k].encode([text], prompt_name=cs.SPEC[k][1], normalize_embeddings=True,
            convert_to_numpy=True)[0, :512].astype(np.float32)) for k in cs.SPEC}


def row(si, band, p, sim, seq, words=False, plain=None):
    s = ST[si]
    pt = f"{int(p * 100) / 100:.2f}"                                # truncated: 0.099 shows 0.09, not a "0.10" below the bar
    lvl = ("Your words" if band == WORDS else "Match" if band == MATCH else "Lower" if band == LOW
           else "Match" if p >= RR_MIN else "Lower")
    tag = f"{lvl} · {pt}" + (" · via context" if band == CTX else "") + (" · words" if words and band != WORDS else "")
    tip = (f"The reranker read your question with this story: {p:.2f} (a match from {RR_MIN}"
           + (f", this group from {RR_LOW}" if band == LOW else "") + f"); similarity {sim:.2f}"
           + ("; every word of your question is in this story" if words else "")
           + (f"; the story alone, without its context line, gives {plain:.2f}: found through the context line"
              if band == CTX and plain is not None else ""))
    return {"segment_id": PLAY.get(si, s["segs"][0]), "slot_id": s["slot"], "start_sec": s["start_sec"], "end_sec": s["end_sec"],
            "offset_sec": s["start_sec"], "duration_sec": max(1, s["end_sec"] - s["start_sec"]), "air_time": s["start"],
            "end_time": s["end"], "channel_slug": s["channel"], "channel_name": s["channel_name"], "language": s["lang"],
            "text": s["text"], "context": s.get("context"), "about": "", "story_id": s["id"], "story_type": s["type"], "tone": s.get("tone"),
            "category": s.get("category"), "match_band": band, "words": bool(words), "rr": round(p, 3), "sim": round(sim, 3), "p": round(p, 3),
            "tag": tag, "tag_class": "rr-yes" if lvl == "Match" else "rr-some", "tag_tip": tip, "folded": 0, "hl": [],
            "mparts": [], "said": [], "said_of": 0, "seq": seq}


class Job:
    def __init__(self, text, route, qclean=False, words=False, forms=False, near=0, plural=False, gate=False, scope="passage"):
        self.raw, self.route, self.lock, self.words = text, route, threading.Lock(), words
        self.forms, self.near = forms, near
        self.plural, self.gate, self.scope = plural, gate, scope
        self.text = sq.clean(text) if qclean else text
        self.first, self.finished = threading.Event(), threading.Event()
        self.rows, self.info, self.seen, self.epoch = {}, {}, time.time(), 0
        self.bp, self.wg = {}, None                     # story -> passage the reranker scored best; question word groups
        threading.Thread(target=self.run, daemon=True, name="story-job").start()

    def answer(self):
        with self.lock:
            rows = sorted(self.rows.values(), key=lambda r: (r["seq"], -r["p"], -(r["sim"] or 0)))
            self.epoch += 1
            return rows, dict(self.info)

    def run(self):
        t0 = time.time()
        try:
            q = qvec(self.text)
            sim = sum(VEC[k] @ q[k] for k in cs.SPEC) / len(cs.SPEC)
            qcat = None
            if self.route:
                cs_ = {c: sum(float(CENT[k][c] @ q[k]) for k in cs.SPEC) for c in CATS}
                qcat = max(cs_, key=cs_.get)
                sim = np.where(np.array([ST[si].get("category") == qcat for si in PST]), sim, -1.0)
            cand = np.where(sim >= CUT)[0]; cand = cand[np.argsort(-sim[cand])]
            total = len(cand); cand = cand[:CAP]; t1 = time.time()
            best, matched, read, pos, since, stop = {}, set(), 0, 0, 0, "all checked"

            wn = {}
            plain, ctx_t = {}, [0.0, 0]                     # story -> best reranker score of its own text (no line)

            def reread(sis):
                """once per story: all its passages WITHOUT the context line (a story with no line is direct)."""
                t = time.time(); todo = []
                for si in sis:
                    if ST[si].get("context"): todo += BY_STORY.get(si, [])
                    else: plain[si] = 9.0
                for b0 in range(0, len(todo), BLOCK):
                    blk = sorted(todo[b0:b0 + BLOCK], key=lambda i: len(PAS[i][2]))
                    with _gpu, torch.inference_mode():
                        ps = rr.predict([(self.text, PAS[i][2]) for i in blk], batch_size=SUB, activation_fn=torch.nn.Sigmoid(),
                                        show_progress_bar=False)
                    for i, x in zip(blk, map(float, ps)):
                        si = int(PST[i]); plain[si] = max(plain.get(si, -1.0), x)
                for si in sis: plain.setdefault(si, -1.0)
                ctx_t[0] += time.time() - t; ctx_t[1] += len(todo)

            def band_of(si, x):
                if CTX_INDEX and plain.get(si, 9.0) < RR_LOW: return CTX
                return MATCH if x >= RR_MIN else LOW

            def progress(done):
                with self.lock:
                    self.info = {"searched_as": self.text if self.text != self.raw else None, **wn, "candidates": total, "checked": read, "cap": min(CAP, total), "stop": stop if done else "reading",
                                 "done": done, "rr_low": RR_LOW, "rr_min": RR_MIN, "reranker": RERANKER, "progressive": True, "route_category": qcat,
                                 "context_index": CTX_INDEX,
                                 "secs": {"embed": round(t1 - t0, 2), "rerank": round(time.time() - t1, 2), "total": round(time.time() - t0, 2)}}
            while pos < len(cand):
                if time.time() - self.seen > 20:
                    stop = "left by the page"; break
                block = []
                lim = FIRST_BLOCK if FIRST_BLOCK and not read else BLOCK          # a small first block -> first rows sooner
                while pos < len(cand) and len(block) < lim:
                    i = int(cand[pos]); pos += 1
                    if PST[i] not in matched: block.append(i)
                if not block: break
                block.sort(key=lambda i: len(PAS[i][1]))
                hit = False
                step = PUBLISH_EVERY or len(block)      # 2026-11-23: rows go to the page every PUBLISH_EVERY passages of a block
                for c0 in range(0, len(block), step):   # (same block, same order, same stop rule -> the same final rows)
                    chunk = block[c0:c0 + step]
                    with _gpu, torch.inference_mode():
                        ps = rr.predict([(self.text, PAS[i][1]) for i in chunk], batch_size=SUB, activation_fn=torch.nn.Sigmoid(),
                                        show_progress_bar=False)
                    read += len(chunk)
                    for i, x in zip(chunk, map(float, ps)):
                        si = int(PST[i])
                        if x >= RR_LOW: hit = True
                        if x > best.get(si, (-1, 0))[0]: best[si] = (x, float(sim[i])); self.bp[si] = i
                        if x >= RR_MIN: matched.add(si)
                    if CTX_INDEX:
                        new = [si for si, (x, _) in best.items() if x >= RR_LOW and si not in plain]
                        if new: reread(new)
                    with self.lock:
                        for si, (x, sm) in best.items():
                            if x < RR_LOW: continue
                            old = self.rows.get(si)
                            if old and (old["p"] >= RR_MIN or x < RR_MIN): continue     # only Lower -> Match moves a row
                            # Lower -> Match keeps its place: its tab (direct / by context) never changes here
                            self.rows[si] = row(si, band_of(si, x), x, sm, old["seq"] if old else self.epoch, plain=plain.get(si))
                    progress(False)
                    if time.time() - t1 >= STEP_S or (FIRST_BLOCK and self.rows): self.first.set()
                since = 0 if hit else since + len(block)
                if STOP_EMPTY and since >= STOP_EMPTY: stop = "no more matches"; break
            if stop == "all checked" and total > CAP: stop = f"best {CAP} by similarity read"
            if self.words and stop != "left by the page":
                t2 = time.time(); hits, groups = WN.passages(self.text, forms=self.forms, near=self.near, plural=self.plural, scope=self.scope)
                gated = 0
                if self.gate:                                # a story found ONLY by the widened rules (forms / plural) needs
                    ex, _ = WN.passages(self.text, near=self.near)          # best passage similarity >= CUT
                    exs = {int(PST[i]) for i in ex}; keep = {}
                    for i in hits:
                        si = int(PST[i])
                        if si not in keep: keep[si] = si in exs or float(sim[BY_STORY[si]].max()) >= CUT
                    gated = sum(not v for v in keep.values()); hits = [i for i in hits if keep[int(PST[i])]]
                hs = sorted({int(PST[i]) for i in hits}); todo = [i for i in hits if int(PST[i]) not in matched]
                todo.sort(key=lambda i: -sim[i]); capped = len(todo) > WORD_CAP; todo = todo[:WORD_CAP]
                wbest, wbp = {}, {}
                for b0 in range(0, len(todo), BLOCK):
                    blk = sorted(todo[b0:b0 + BLOCK], key=lambda i: len(PAS[i][1]))
                    with _gpu, torch.inference_mode():
                        ps = rr.predict([(self.text, PAS[i][1]) for i in blk], batch_size=SUB, activation_fn=torch.nn.Sigmoid(),
                                        show_progress_bar=False)
                    for i, x in zip(blk, map(float, ps)):
                        si = int(PST[i])
                        if x > wbest.get(si, (-1, 0))[0]: wbest[si] = (x, float(sim[i])); wbp[si] = i
                added = 0
                with self.lock:
                    for si in hs:
                        if si in matched:
                            r0 = self.rows.get(si)
                            if r0 and r0["match_band"] == CTX:       # the story itself says every word -> direct, not via context
                                self.rows[si] = row(si, MATCH, r0["p"], r0["sim"], self.epoch, words=True)   # joins Direct at the end
                            elif r0 and not r0.get("words"): r0["words"] = True; r0["tag"] += " · words"
                            continue
                        x, sm = max(wbest.get(si, (-1, 0)), best.get(si, (-1, 0)))
                        if x < 0: continue
                        if si in wbp and wbest[si][0] >= best.get(si, (-1, 0))[0]: self.bp[si] = wbp[si]
                        band = MATCH if x >= RR_MIN else WORDS
                        if band == MATCH: matched.add(si)
                        old = self.rows.get(si)                          # a direct Lower row keeps its place in Direct
                        seq = old["seq"] if old and old["match_band"] != CTX else self.epoch
                        self.rows[si] = row(si, band, x, sm, seq, words=True); added += 1
                wn = {"words": {"groups": groups, "forms": self.forms, "near": self.near, "plural": self.plural, "gate": self.gate, "scope": self.scope, "gated_out": gated, "stories": len(hs), "added": added, "passages_read": len(todo), "capped": capped,
                                "secs": round(time.time() - t2, 2)}}
            if CTX_INDEX:
                with self.lock: n_ctx = sum(r["match_band"] == CTX for r in self.rows.values())
                wn = {**wn, "context": {"only_via_context": n_ctx, "passages_reread": ctx_t[1], "secs": round(ctx_t[0], 2)}}
            progress(True)
        except Exception as e:
            with self.lock: self.info = {**self.info, "done": True, "stop": f"error: {e}"[:200]}
        finally:
            self.first.set(); self.finished.set()


_jobs, _jl = collections.OrderedDict(), threading.Lock()


def job_for(text, route, qclean=False, words=False, forms=False, near=0, plural=False, gate=False, scope="passage"):
    with _jl:
        k = (text, route, qclean, words, forms, near, plural, gate, scope); j = _jobs.get(k)
        if j is None or (j.finished.is_set() and j.info.get("stop") == "left by the page"):
            j = _jobs[k] = Job(text, route, qclean, words, forms, near, plural, gate, scope)
        _jobs.move_to_end(k)
        while len(_jobs) > 200: _jobs.popitem(last=False)
    j.seen = time.time(); return j


app = Flask(__name__)


@app.after_request
def _cors(resp):
    if request.path.startswith("/api/"): resp.headers["Access-Control-Allow-Origin"] = "*"
    return resp


@app.route("/api/health")
def health():
    return jsonify({"ok": True, "context_index": CTX_INDEX, "parts": PARTS is not None, "qclean": QCLEAN, "wordnet": WORDNET, "word_cap": WORD_CAP, "word_forms": WORD_FORMS, "word_plural": WORD_PLURAL, "word_gate": WORD_GATE, "word_near": WORD_NEAR, "first_block": FIRST_BLOCK, "publish_every": PUBLISH_EVERY, "engine": f"stories (Sarvam + Gemma 4 12B) + {RR_MODEL.split('/')[1]}", "reranker": RERANKER, "coverage": COVERAGE,
                    "stories": len(ST), "searchable_passages": len(PAS), "types": collections.Counter(s["type"] for s in ST),
                    "cut": CUT, "rr_min": RR_MIN, "rr_low": RR_LOW, "cap": CAP, "categories": CATS})


import datetime, psycopg2
_ts = lambda v: datetime.datetime.fromisoformat(str(v)[:19])
BYCH = collections.defaultdict(list)                                 # channel -> [(start, end, story)] for the time lookup
for i, s in enumerate(ST): BYCH[s["channel"]].append((_ts(s["start"]), _ts(s["end"]), i))
for v in BYCH.values(): v.sort()
TAGF = ("id", "type", "tone", "start", "end")                        # no category (user 2026-11-15)


def by_time(segs):
    """Database chunks -> the stories of the same channel that cover them in time (user 2026-11-15: tone comes from the
    12B at story-splitting time, the Alerts page only looks it up). Needed when the stories were split from separately
    transcribed 5-min clips (14 Nov test), whose chunks are not the database chunks. Returns every story overlapping the
    chunk as [(seconds of overlap, story)]."""
    con = psycopg2.connect(host=os.path.expanduser("~/pg_hindi_test"), port=5433, dbname="transcriptions")
    try:
        cur = con.cursor()
        cur.execute("SELECT g.id, s.channel_slug, s.air_time, g.start_sec, g.end_sec FROM segments g JOIN slots s ON s.id = g.slot_id "
                    "WHERE g.id = ANY(%s)", (list(segs),))
        rows = cur.fetchall()
    finally:
        con.close()
    out = {}
    for g, ch, air, a, b in rows:
        if ch not in BYCH: continue
        c0 = _ts(air) + datetime.timedelta(seconds=float(a)); c1 = _ts(air) + datetime.timedelta(seconds=float(b))
        n = max((c1 - c0).total_seconds(), 1.0); hit = []
        for s0, s1, i in BYCH[ch]:
            if s0 >= c1: break
            ov = (min(c1, s1) - max(c0, s0)).total_seconds()
            if ov > 0: hit.append((ov, i))
        if hit: out[g] = hit
    return out


def pick(hit, kws):
    """ONE story per alerted chunk (user: tone "between these three"): of the stories overlapping the chunk, the one whose
    English text has all words of an alert keyword, else one of its words of 4+ letters, else the one covering most of
    the chunk (a 25-s chunk can hold the end of one story and the start of the next)."""
    def level(i):
        t = " " + " ".join(ST[i]["text"].lower().split()) + " "
        best = 0
        for k in kws:
            w = [x for x in k.lower().split() if x]
            if w and all(f" {x}" in t for x in w): return 2
            if any(len(x) >= 4 and f" {x}" in t for x in w): best = 1
        return best
    return max(hit, key=lambda oi: (level(oi[1]), oi[0]))[1]


@app.route("/api/story_tags")
def story_tags():
    segs = [int(x) for x in (request.args.get("segs") or "").split(",") if x.strip().isdigit()][:2000]
    kw = {}                                                          # kw=seg:keyword|keyword;seg:...  (the alert's keywords)
    for part in (request.args.get("kw") or "").split(";"):
        a, _, b = part.partition(":")
        if a.strip().isdigit(): kw[int(a)] = [x for x in b.split("|") if x.strip()]
    found = {g: [(1.0, i) for i in SEG[g]] for g in segs if g in SEG}
    rest = [g for g in segs if g not in SEG]
    if rest: found.update(by_time(rest))
    return jsonify({str(g): [{k: ST[pick(h, kw.get(g, []))].get(k) for k in TAGF}] for g, h in found.items() if h})


@app.route("/api/dash/export.xlsx")
def export():
    return jsonify({"error": "Excel export is not part of the story test."}), 404


def _groups(j):
    """the question's word groups (as the word net reads them) with a weight: rare words count most."""
    if j.wg is None:
        import math
        j.wg = [(key, math.log((WN.n + 1) / (len(ps) + 1))) for _, ps, key in WN.groups(j.text, forms=j.forms, keys=True, plural=j.plural)]
    return j.wg


def _said(text, key):
    """-> the words of text that match one question word group (empty = not said)."""
    if key[0] == "stems":
        return [x for x in sq._TOK.findall(text) if sq.stem(x) in key[1]]
    _, fulls, abbrs = key; out = [x for x in sq._caps(text) if x in abbrs]
    for f in fulls:
        rx = sq.re.compile(r"\b" + r"\W+".join(sq.re.escape(x) for x in sq._TOK.findall(f)) + r"\b", sq.re.I)
        out += [m.group(0) for m in rx.finditer(text)]
    return out


def with_parts(r, j):
    """a copy of the row with its parts: [{t, s, e, at, et, seg, hit}], how the hits were chosen, and the words to mark."""
    si = SID.get(r["story_id"]); P = PARTS[si] if PARTS is not None and si is not None else None
    if not P: return r
    s = ST[si]; text = s["text"]; air = _ts(s["start"]) - datetime.timedelta(seconds=float(s["start_sec"]))
    G = _groups(j); score, words = [], []
    for a, b, *_ in P:
        sc, ws = 0.0, []
        for key, w in G:
            got = _said(text[a:b], key)
            if got: sc += w; ws += got
        score.append(sc); words.append(ws)
    top = max(score) if score else 0.0
    if top > 0:
        hit = [x > 0 and x >= 0.5 * top for x in score]; how = "words"
    else:
        sp = PSPAN.get(j.bp.get(si)); how = "passage" if sp else "none"
        hit = [bool(sp) and a < sp[1] and b > sp[0] for a, b, *_ in P]
    hl = sorted({w for h, ws in zip(hit, words) if h for w in ws}, key=len, reverse=True)
    fmt = lambda x: (air + datetime.timedelta(seconds=float(x))).strftime("%Y-%m-%d %H:%M:%S")
    parts = [{"t": text[a:b].strip(), "s": x, "e": y, "at": fmt(x), "et": fmt(y), "seg": play_seg(s["slot"], x, s["segs"][0]), "hit": h}
             for (a, b, x, y), h in zip(P, hit)]
    return {**r, "parts": parts, "parts_how": how, "hl": hl or r.get("hl", [])}


def _dt(v):
    v = (v or "").replace("T", " ").strip(); return v if not v or len(v) > 16 else v + ":00"


@app.route("/api/dash/search")
def dash_search():
    terms = [t.replace('"', "").strip() for t in request.args.getlist("q") if t.replace('"', "").strip()]
    empty = {"total": 0, "matched_segments": 0, "rows": [], "bands": {}, "variants": [], "matched_variants": [],
             "query_variants": [], "variant_why": {}, "related_pending": False, "rerank_pending": False, "intent": None,
             "warnings": [], "summary": {"results": 0, "repeats": 0, "channels": 0}}
    if not terms: return jsonify(empty)
    flag = lambda k, d: d if request.args.get(k) is None else request.args.get(k) == "1"
    near = int(request.args["near"]) if (request.args.get("near") or "").isdigit() else WORD_NEAR
    j = job_for(" ".join(terms), request.args.get("route") == "1", flag("qclean", QCLEAN), flag("words", WORDNET),
                flag("forms", WORD_FORMS), near, flag("plural", WORD_PLURAL), flag("gate", WORD_GATE),
                "story" if request.args.get("scope") == "story" else "passage")
    (j.finished if request.args.get("wait") == "1" else j.first).wait(900)
    matches, info = j.answer(); pending = not j.finished.is_set()
    frm, to = _dt(request.args.get("from")), _dt(request.args.get("to"))
    chans = {c for c in (request.args.get("channels") or "").split(",") if c}
    m = [r for r in matches if (not frm or r["air_time"] >= frm) and (not to or r["air_time"] <= to) and (not chans or r["channel_slug"] in chans)]
    want = int(request.args.get("band") or MATCH) if (request.args.get("band") or str(MATCH)).isdigit() else MATCH
    # 2026-11-16 (user: "instead of showing on 4 tabs show me in 2 tabs"): on the context-line index band 6 = Direct =
    # Match + Lower + Your words (each row keeps its own level), band 7 = Related by context; tabs=4 gives the split back.
    two = CTX_INDEX and request.args.get("tabs", "2") == "2"
    tab = (lambda r: MATCH if r["match_band"] in (MATCH, LOW, WORDS) else r["match_band"]) if two else (lambda r: r["match_band"])
    shown = [r for r in m if tab(r) == want]
    lv = collections.Counter(r["match_band"] for r in m)
    levels = {"match": lv[MATCH], "lower": lv[LOW], "your_words": lv[WORDS],
              "context_match": sum(r["match_band"] == CTX and r["p"] >= RR_MIN for r in m),
              "context_lower": sum(r["match_band"] == CTX and r["p"] < RR_MIN for r in m)}
    page, size = max(1, int(request.args.get("page", 1))), max(1, min(500, int(request.args.get("page_size", 50))))
    off = int(request.args.get("offset") or (page - 1) * size)
    cov = COVERAGE + (f" · only stories in the question's category: {info.get('route_category')}" if info.get("route_category") else "") \
        + (f" · searched as “{info['searched_as']}”" if info.get("searched_as") else "")
    page_rows = shown[off: off + size]
    if PARTS is not None: page_rows = [with_parts(r, j) for r in page_rows]
    return jsonify({**empty, "total": len(shown), "matched_segments": len(shown), "rerank_pending": pending, "rows": page_rows,
                    "bands": {str(b): n for b, n in collections.Counter(tab(r) for r in m).items()},
                    "summary": {"results": sum(r["match_band"] == MATCH for r in m), "repeats": 0,
                                "lower_confidence": sum(r["match_band"] == LOW for r in m),
                                "related_by_context": sum(r["match_band"] == CTX for r in m),
                                "your_words": sum(r["match_band"] == WORDS for r in m),
                                "channels": len({r["channel_slug"] for r in m if r["match_band"] == MATCH})},
                    "day_counts": dict(collections.Counter(r["air_time"][:10] for r in m)),
                    "cards": {"coverage": cov, **info, "matches": len(m), "outside_filter": len(matches) - len(m), "two_tabs": two,
                              "levels": levels}})


import story_alerts                                                   # live story alerts (demo, 2026-11-15)
story_alerts.init(app, globals())

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("STORY_ENGINE_PORT", "5014")), threaded=True)
