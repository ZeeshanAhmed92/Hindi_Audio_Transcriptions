"""Card search engine for the test Search page (:5019 -> this service on :5014), user 2026-11-01: "for this 4 hour data
with cards let me test it on frontend like 5019". The 4 hours of 31 Oct 2026 (20:00-24:00) with Gemma 4 12B cards.

Two steps (user 2026-11-02: "first search the candidates through embedding then rerank using bge reranker"; time is
the issue at 14 days):
1. Embedding, no top-N: the question is embedded (Arctic-L-v2 + EmbeddingGemma-300m on CPU, mean cosine, the vectors of
   item_vecs_4h.npz) and every card entry -- one story each, the card LLM already split the window into stories -- is
   scored. Candidates: similarity >= CUT_SINGLE, or >= CUT_MULTI for an entry that holds several headlines (a roundup's
   similarity is diluted by the other stories; dilution_check.py: .32 recovers what is recoverable, lower adds nothing).
2. bge-reranker-v2-m3 (GPU, fp16) reads the question with each candidate, most similar first, 64 at a time, until
   RR_BUDGET seconds are used or STOP_EMPTY batches in a row confirm nothing. p >= RR_MIN = a match.
A 5-minute window with a confirmed entry is a Match (band 6, by reranker score). Nothing else is shown: what the
reranker did not confirm, or did not reach in time, is left out (user 2026-11-02: no unconfirmed "More on this topic").
3. Second net (user 2026-11-02, word_net.py): the question's rare words and their sound-alikes in any script, looked up
   in the TRANSCRIPTS -- a story the card dropped, a name it misspelled. Windows no card matched are read by the same
   reranker on a snippet around the hit within WORD_BUDGET; confirmed ones join the Matches as "In transcript".
Answers in hsearch's /api/dash/search format, so the page and its player work unchanged; each row points at the
transcript segment where the card's story starts. Read-only: nothing is written.
   CUDA_VISIBLE_DEVICES=0 python card_engine.py      (port CARD_ENGINE_PORT, default 5014)"""
import bisect, collections, datetime, json, os, re, threading, time
import numpy as np, psycopg2, torch
from flask import Flask, jsonify, request
from sentence_transformers import CrossEncoder, SentenceTransformer
import cardsearch as cs
import word_net

D = os.path.dirname(os.path.abspath(__file__)); C = os.path.dirname(D)
CUT_SINGLE, CUT_MULTI = float(os.environ.get("CARD_CUT", "0.35")), float(os.environ.get("CARD_CUT_MULTI", "0.32"))
# User 2026-11-02 ("if empty chairs is not mentioned I shouldn't get irrelevant results"): .10, not the 24 Oct .05 --
# labels3: 73% exact / 99% exact or close, exact found 79% (vs 81%); no window on the 4 never-aired topics.
RR_MIN = float(os.environ.get("CARD_RR_MIN", "0.10"))
# Lower confidence (user 2026-11-04 00:00, after "devotee at godavari river" lost the Godavari aarti / Kumbh stories at
# .04-.08: "lets try with 2 but lower confidence group should be between 0.06 or 0.07 to 0.1 / i think 0.02 to 0.1 will
# bring lot un related"): a window whose best entry or transcript snippet scores RR_LOW <= p < RR_MIN is shown in its
# own group (band LOW) below the Matches, never mixed into them. CARD_RR_LOW=1 turns it off.
RR_LOW = float(os.environ.get("CARD_RR_LOW", "0.07"))
LOW = 5
RR_BUDGET = float(os.environ.get("CARD_RR_BUDGET", "3.0"))
# the second net's own reranker time. User 2026-11-03 16:55: "i am ok with the second net time as long as it brings
# relevant chunks, i dont mind max time for second net as well": every transcript candidate is read (60 s is only a
# safety stop for a runaway question; it was 1.5 s), and no early stop after empty batches (WORD_STOP_EMPTY=0)
WORD_BUDGET = float(os.environ.get("CARD_WORD_BUDGET", "60"))
WORD_STOP_EMPTY = int(os.environ.get("CARD_WORD_STOP_EMPTY", "0"))
STOP_EMPTY, BATCH = int(os.environ.get("CARD_STOP_EMPTY", "2")), 64      # 0 = no early stop (read every candidate)
# Synonyms at the same time cost (user 2026-11-05 "search on synonym bases as well ... dont want to increase query
# time"; "clash" missed "fight" stories at similarity .29-.35, under the .35 cut, though they ranked inside the ~450 the
# 3 s budget reads): CARD_CUT / CARD_CUT_MULTI as a low floor lets the budget, not the cut, decide how far down the
# reranker reads. Two switches make the 3 s read further (default off until measured):
#   CARD_SKIP_MATCHED=1  candidates of a chunk that already has a Match are not read (one match per chunk is shown)
#   CARD_RR_SUB=16       each batch of 64 is sorted by length and read 16 at a time (less padding)
SKIP_MATCHED = os.environ.get("CARD_SKIP_MATCHED", "0") == "1"
RR_SUB = int(os.environ.get("CARD_RR_SUB", "0"))
COVER_MIN = 0.02     # a transcript hit shows the card summary of its story only when the reranker relates it to the question                                        # rerank_cost_eval.py: 2 empty batches lose 0.1%
MATCH = 6
COVERAGE = os.environ.get("CARD_COVERAGE", "31 Oct 2026, 8 PM to midnight")
PFX = os.environ.get("CARD_PREFIX", "_4h")                                    # items<PFX>.json + item_vecs<PFX>.npz
WINDOWS = os.environ.get("CARD_WINDOWS", f"{C}/windows_chunks_4h.json")
MULTI = re.compile(r"\b(while|meanwhile|headlines?|bulletin|top news|also|in other news)\b|; |, and (?:the|a|an) ", re.I)
torch.set_num_threads(int(os.environ.get("CARD_THREADS", "8")))

I = json.load(open(f"{D}/items{PFX}.json")); V = np.load(f"{D}/item_vecs{PFX}.npz")
VEC = {k: V[k] for k in cs.SPEC}
ABOUT = [re.split(r" (?:People|Organisations|Places|Names|Keywords): ", it["doc"], maxsplit=1)[0] for it in I]  # empty parts are left out since v13
CUT = np.array([CUT_MULTI if (MULTI.search(a) or a.count(".") >= 2) else CUT_SINGLE for a in ABOUT], dtype=np.float32)
WINS = json.load(open(WINDOWS))
LINES = {w["id"]: w["lines"] for w in WINS}
WN = word_net.WordNet(WINS)                       # second net: the question's words and sound-alikes in the transcripts
# User 2026-11-03 ("if ads are label properly then in my search i dont want ads transcribed data, i only want news
# data"): the second net skips hits inside ad time (ads<PFX>.json from cardsearch index: where each ad item starts to
# where the next item starts). Card matches never held ads. Off unless CARD_SKIP_ADS=1: only with v14 ad labels.
SKIP_ADS = os.environ.get("CARD_SKIP_ADS", "0") == "1" and os.path.exists(f"{D}/ads{PFX}.json")
ADS = json.load(open(f"{D}/ads{PFX}.json")) if SKIP_ADS else {}


def in_ad(wid, sec):
    return any(a <= sec < b for a, b in ADS.get(wid, ()))
enc = {k: SentenceTransformer(repo, device="cpu") for k, (repo, _, _) in cs.SPEC.items()}
for k in cs.SPEC:
    enc[k].encode(["warm up"], prompt_name=cs.SPEC[k][1])
RR_DEVICE = os.environ.get("CARD_RR_DEVICE", "cuda")
# User 2026-11-03 ("go with recommendations"): 256 tokens, not 160 -- fields_test.py on the 40 labelled chunks (v12
# cards): 160 cut the names and keywords off longer entries; 256 found 33/37 context questions vs 29, 28/37 misspelt vs 26.
RR_MAXLEN = int(os.environ.get("CARD_RR_MAXLEN", "256"))
rr = CrossEncoder("BAAI/bge-reranker-v2-m3", device=RR_DEVICE, max_length=RR_MAXLEN,
                  model_kwargs={"torch_dtype": torch.float16} if RR_DEVICE.startswith("cuda") else {})
rr.predict([("warm up", "warm up")] * 4, show_progress_bar=False)
_gpu = threading.Lock()

con = psycopg2.connect(host=os.path.expanduser("~/pg_hindi_test"), port=5433, dbname="transcriptions")
cur = con.cursor()
slots = sorted({it["slot"] for it in I} | {w["slot"] for w in WINS})
cur.execute("SELECT id, channel_slug, air_time FROM slots WHERE id = ANY(%s)", (slots,))
AIR = {sid: (slug, datetime.datetime.fromisoformat(str(air))) for sid, slug, air in cur.fetchall()}
cur.execute("SELECT slug, name FROM channel_config")
NAMES = {slug: name or slug for slug, name in cur.fetchall()}
# User 2026-11-03 21:15: "i want chunks timing in 5019 same as in 5003, also i want to be shown original chunks (if i am
# shown english summary then it is also better)": every row stands on a DATABASE SEGMENT -- its start is the row's time,
# as the live search shows it, and the row's text is the original transcript of the segments (not the 5-minute chunk's
# re-cut 30 s lines, whose times are estimates); the card's English summary stays above it.
cur.execute("SELECT slot_id, start_sec, end_sec, id, text FROM segments WHERE slot_id = ANY(%s) ORDER BY slot_id, start_sec",
            (slots,))
SEGS = collections.defaultdict(list)
for sid, st, en, seg, tx in cur.fetchall():
    SEGS[sid].append((float(st), float(en), seg, tx or ""))
con.close()
SEG_STARTS = {sid: [x[0] for x in ss] for sid, ss in SEGS.items()}
BYWIN = collections.defaultdict(list)                 # card entries of each chunk: the summary for a transcript hit
for _k, _it in enumerate(I):
    BYWIN[_it["wid"]].append(_k)


def seg_index(slot, sec):
    """The segment a moment falls in: the last one starting at or before it (else the first)."""
    return max(0, bisect.bisect_right(SEG_STARTS.get(slot, []), sec + 1) - 1)


def segment_at(slot, sec):
    ss = SEGS.get(slot)
    return ss[seg_index(slot, sec)][2] if ss else None


def seg_text(slot, k, hi, limit=1500):
    """The original transcript: segment k and the ones after it that start before hi."""
    ss, out = SEGS.get(slot) or [], []
    while k < len(ss) and (ss[k][0] < hi or not out):
        out.append(ss[k][3]); k += 1
    t = " ".join(out)
    return t if len(t) <= limit else t[:limit].rsplit(" ", 1)[0] + " …"


def row(i, band, s, p, tag, tag_class, tip, folded):
    it = I[i]; slug, air = AIR.get(it["slot"], (it["channel"], None))
    ss = SEGS.get(it["slot"]) or []; k = seg_index(it["slot"], it["start"])
    st = ss[k][0] if ss else it["start"]
    return {"segment_id": it.get("seg") or (ss[k][2] if ss else None), "slot_id": it["slot"], "win": it["win"],
            "start_sec": st, "end_sec": it["end"], "offset_sec": st, "duration_sec": max(1, it["end"] - st),
            "air_time": (air + datetime.timedelta(seconds=int(st))).strftime("%Y-%m-%d %H:%M:%S") if air else None,
            "channel_slug": slug, "channel_name": NAMES.get(slug, slug), "language": it["lang"],
            "text": seg_text(it["slot"], k, it["end"]), "about": ABOUT[i], "match_band": band, "rr": round(s, 3), "sim": round(s, 3),
            "p": None if p is None else round(p, 3), "tag": tag, "tag_class": tag_class, "tag_tip": tip,
            "folded": folded, "hl": [], "mparts": [], "said": [], "said_of": 0}


def word_row(c, p):
    """A window no card matched, found by the question's words in its transcript and confirmed by the reranker."""
    w = WINS[c["wi"]]; slug, air = AIR.get(w["slot"], (w["channel"], None))
    said = ", ".join(c["hl"][:4])
    # the segment that says the word: near the chunk line's (estimated) time, the first one holding a matched word
    ss = SEGS.get(w["slot"]) or []; k0 = seg_index(w["slot"], c["sec"])
    hl = [h.lower() for h in c["hl"]]
    k = next((k for k in range(max(0, k0 - 1), min(len(ss), k0 + 3)) if any(h in ss[k][3].lower() for h in hl)), k0)
    st, en = (ss[k][0], ss[k][1]) if ss else (c["sec"], c["sec"] + 30)
    # the card's English summary of the story there, when the card has one (its entry did not pass the reranker): the
    # entries overlapping the shown transcript; search() keeps the one the reranker rates closest to the question
    cover = [j for j in BYWIN.get(w["id"], []) if I[j]["start"] < en + 20 and I[j]["end"] > st]
    about = f"Not on the card: found in the transcript by {', '.join(c['words'])} (said as {said})"
    return {"segment_id": ss[k][2] if ss else segment_at(w["slot"], c["sec"]), "slot_id": w["slot"], "win": w["win"],
            "start_sec": st, "end_sec": en, "offset_sec": st, "duration_sec": max(1, en - st),
            "air_time": (air + datetime.timedelta(seconds=int(st))).strftime("%Y-%m-%d %H:%M:%S") if air else None,
            "channel_slug": slug, "channel_name": NAMES.get(slug, slug), "language": w["lang"],
            "text": seg_text(w["slot"], k, en + 20), "about": about,
            "match_band": MATCH if p >= RR_MIN else LOW, "rr": round(c["score"], 3), "sim": None, "p": round(p, 3),
            "tag": f"In transcript · {p:.2f}" if p >= RR_MIN else f"Lower · in transcript · {p:.2f}", "tag_class": "rr-some",
            "tag_tip": f"No card entry matched; the words {', '.join(c['words'])} (or a spelling that sounds like them) are in "
                       f"this transcript, and the reranker read your question with it: {p:.2f}",
            "folded": 0, "hl": c["hl"], "mparts": [], "said": [], "said_of": 0, "_cover": cover}


_cache, _lock = collections.OrderedDict(), threading.Lock()


def search(text):
    """(matches, info) for one question, cached."""
    with _lock:
        if text in _cache:
            _cache.move_to_end(text)
            return _cache[text]
    t0 = time.time()
    sim = sum(VEC[k] @ (lambda v: v / np.linalg.norm(v))(enc[k].encode([text], prompt_name=cs.SPEC[k][1],
              normalize_embeddings=True, convert_to_numpy=True)[0, :512].astype(np.float32)) for k in cs.SPEC) / len(cs.SPEC)
    cand = np.where(sim >= CUT)[0]
    cand = cand[np.argsort(-sim[cand])]
    t1 = time.time()
    p, empty, stop = {}, 0, "all checked"
    queue, done_win, skipped = list(cand.tolist()), set(), 0
    while queue:
        if time.time() - t1 > RR_BUDGET:
            stop = "time budget"; break
        batch, rest = [], []
        for i in queue:
            if SKIP_MATCHED and (I[i]["slot"], I[i]["win"]) in done_win:
                skipped += 1; continue
            (batch if len(batch) < BATCH else rest).append(i)
        queue = rest
        if not batch:
            break
        if RR_SUB:
            batch.sort(key=lambda i: len(I[i]["doc"]))
        with _gpu, torch.inference_mode():
            ps = rr.predict([(text, I[i]["doc"]) for i in batch], batch_size=RR_SUB or BATCH,
                            activation_fn=torch.nn.Sigmoid(), show_progress_bar=False)
        p.update(zip(batch, map(float, ps)))
        done_win.update((I[i]["slot"], I[i]["win"]) for i, x in zip(batch, ps) if x >= RR_MIN)
        empty = 0 if any(x >= min(RR_LOW, RR_MIN) for x in ps) else empty + 1
        if STOP_EMPTY and empty >= STOP_EMPTY and queue:
            stop = "no more matches"; break
    t2 = time.time()
    win = collections.defaultdict(list)
    for i in cand.tolist():
        win[(I[i]["slot"], I[i]["win"])].append(i)
    matches = []
    for u, ents in win.items():
        ok = [i for i in ents if p.get(i, 0) >= RR_MIN]
        if ok:
            i = max(ok, key=lambda j: p[j])
            matches.append(row(i, MATCH, float(sim[i]), p[i], f"Match · {p[i]:.2f}", "rr-yes",
                               f"The reranker read your question with this card story: {p[i]:.2f} (a match from {RR_MIN}); "
                               f"similarity {sim[i]:.2f}", len(ok) - 1))
        else:
            low = [i for i in ents if RR_LOW <= p.get(i, 0) < RR_MIN]
            if low:
                i = max(low, key=lambda j: p[j])
                matches.append(row(i, LOW, float(sim[i]), p[i], f"Lower · {p[i]:.2f}", "rr-some",
                                   f"Lower confidence: the reranker read your question with this card story: {p[i]:.2f} "
                                   f"(a match from {RR_MIN}, this group from {RR_LOW}); part of the question may be "
                                   f"missing from it; similarity {sim[i]:.2f}", len(low) - 1))
    t3 = time.time()
    found, winfo = second_net(text, {(r["slot_id"], r["win"]) for r in matches})
    matches += found
    matches.sort(key=lambda r: (-r["p"], -(r["sim"] or 0)))
    info = {"candidates": int(len(cand)), "checked": len(p), "stop": stop, "skipped_matched": skipped,
            "lower_confidence": sum(r["match_band"] == LOW for r in matches), "rr_low": RR_LOW, "stop_empty": STOP_EMPTY,
            "words": winfo,
            "secs": {"embed": round(t1 - t0, 2), "rerank": round(t2 - t1, 2), "words": round(time.time() - t3, 2),
                     "total": round(time.time() - t0, 2)}}
    out = (matches, info)
    with _lock:
        _cache[text] = out
        while len(_cache) > 200:
            _cache.popitem(last=False)
    return out


def second_net(text, have):
    """(rows, info): windows not in `have`, found by the question's words / sound-alikes in the transcript, best first,
    read by the same reranker on a snippet around the hit, within WORD_BUDGET"""
    t3 = time.time()
    wc, winfo = WN.candidates(text)
    wc = [c for c in wc if (WINS[c["wi"]]["slot"], WINS[c["wi"]]["win"]) not in have]
    n_wc = len(wc)
    wc = [c for c in wc if not in_ad(WINS[c["wi"]]["id"], c["sec"])]
    wp, wstop, empty = [], "all checked", 0
    for b in range(0, len(wc), BATCH):
        if time.time() - t3 > WORD_BUDGET:
            wstop = "time budget"; break
        batch = wc[b:b + BATCH]
        # word_net v2 gives several snippets per window (different hits): the best one decides, and is the one shown
        flat = [(j, s) for j, c in enumerate(batch) for s in (c.get("snippets") or [c])]
        with _gpu, torch.inference_mode():
            fp = rr.predict([(text, s["snippet"]) for _, s in flat], batch_size=BATCH, activation_fn=torch.nn.Sigmoid(),
                            show_progress_bar=False)
        ps = [-1.0] * len(batch)
        for (j, s), x in zip(flat, map(float, fp)):
            if x > ps[j]:
                ps[j] = x; batch[j].update(sec=s["sec"], snippet=s["snippet"], hl=s["hl"])
        wp += ps
        empty = 0 if any(x >= min(RR_LOW, RR_MIN) for x in ps) else empty + 1
        if WORD_STOP_EMPTY and empty >= WORD_STOP_EMPTY and b + BATCH < len(wc):
            wstop = "no more matches"; break
    found = [word_row(c, x) for c, x in zip(wc, wp) if x >= min(RR_LOW, RR_MIN)]
    pairs = [(r, j) for r in found for j in r["_cover"]]
    if pairs:
        with _gpu, torch.inference_mode():
            ps = rr.predict([(text, I[j]["doc"]) for _, j in pairs], batch_size=BATCH, activation_fn=torch.nn.Sigmoid(),
                            show_progress_bar=False)
        best = {}
        for (r, j), x in zip(pairs, map(float, ps)):
            if x > best.get(id(r), (-1, None))[0]:
                best[id(r)] = (x, j)
        for r in found:                        # an unrelated story's summary would mislead: then the "not on the card" note
            if id(r) in best and best[id(r)][0] >= COVER_MIN:
                r["about"] = ABOUT[best[id(r)][1]]
    for r in found:
        r.pop("_cover", None)
    return found, {"candidates": len(wc), "in_ad_time_skipped": n_wc - len(wc), "checked": len(wp),
                   "confirmed": sum(r["match_band"] == MATCH for r in found),
                   "lower_confidence": sum(r["match_band"] == LOW for r in found), "stop": wstop,
                   "terms": winfo["words"], "secs": round(time.time() - t3, 2)}


# Progressive reading (user 2026-11-06 "go for it": first results after ~3 s, then keep reading and add what is found to
# the page without refreshing it, up to the best CAP candidates by similarity -- the 6 broadest test questions had
# 53% of their relevant chunks in the first 700, 44% at 700-3,000, 1.8% at 3,000-4,000, 1.3% beyond). A search is a
# Job in a background thread: candidates are read best similarity first in blocks of BLOCK, each block sorted by length
# (less padding, ~2x the pairs per second), skipping chunks that already have a Match; the second net runs once after
# the first answer (its rows join at the next update). Every row carries the answer it first appeared after ("seq": the
# job's epoch, bumped each time an answer is served) and answers are ordered by (seq, best score), so
# what is on the page never moves and new rows only join at the end. A job the page stops asking about for ABANDON_S
# stops reading. CARD_PROGRESSIVE=0 = the one-shot search above.
PROGRESSIVE = os.environ.get("CARD_PROGRESSIVE", "0") == "1"
CAP = int(os.environ.get("CARD_CAP", "4000"))
STEP_S = float(os.environ.get("CARD_STEP_S", "3.0"))
BLOCK = int(os.environ.get("CARD_BLOCK", "256"))
ABANDON_S = 20
_jobs, _jobs_lock = collections.OrderedDict(), threading.Lock()


class Job:
    def __init__(self, text):
        self.text, self.lock = text, threading.Lock()
        self.first, self.finished = threading.Event(), threading.Event()
        self.rows, self.info, self.seen = {}, {}, time.time()
        self.epoch = 0      # bumped every time an answer is served: rows found after it get a higher seq and so sort
                            # below everything that answer showed -- nothing already on a page ever moves
        threading.Thread(target=self.run, daemon=True, name="card-job").start()

    def answer(self):
        with self.lock:
            rows = sorted(self.rows.values(), key=lambda r: (r["seq"], -r["p"], -(r["sim"] or 0)))
            self.epoch += 1
            return rows, dict(self.info)

    def _card_rows(self, wins, ents_by_win, p, sim):
        for u in wins:
            ents = ents_by_win[u]
            ok = [i for i in ents if p[i] >= RR_MIN]
            with self.lock:
                old = self.rows.get(u)
            if ok:
                if old and old["match_band"] == MATCH:
                    continue                           # shown already: it stays where it is
                i = max(ok, key=lambda j: p[j])
                r = row(i, MATCH, float(sim[i]), p[i], f"Match · {p[i]:.2f}", "rr-yes",
                        f"The reranker read your question with this card story: {p[i]:.2f} (a match from {RR_MIN}); "
                        f"similarity {sim[i]:.2f}", len(ok) - 1)
            else:
                low = [i for i in ents if RR_LOW <= p[i] < RR_MIN]
                if not low or old:
                    continue
                i = max(low, key=lambda j: p[j])
                r = row(i, LOW, float(sim[i]), p[i], f"Lower · {p[i]:.2f}", "rr-some",
                        f"Lower confidence: the reranker read your question with this card story: {p[i]:.2f} "
                        f"(a match from {RR_MIN}, this group from {RR_LOW}); part of the question may be missing from "
                        f"it; similarity {sim[i]:.2f}", len(low) - 1)
            with self.lock:
                r["seq"] = self.epoch
                self.rows[u] = r                        # a Lower row whose chunk now matches moves to Matches

    def run(self):
        text, t0 = self.text, time.time()
        try:
            sim = sum(VEC[k] @ (lambda v: v / np.linalg.norm(v))(enc[k].encode([text], prompt_name=cs.SPEC[k][1],
                      normalize_embeddings=True, convert_to_numpy=True)[0, :512].astype(np.float32)) for k in cs.SPEC) / len(cs.SPEC)
            cand = np.where(sim >= CUT)[0]
            cand = cand[np.argsort(-sim[cand])]
            total = len(cand); cand = cand[:CAP]
            t1 = time.time()
            p, ents_by_win, matched = {}, collections.defaultdict(list), set()
            pos, read, skipped, since_hit, stop, words, t_words = 0, 0, 0, 0, "all checked", None, 0.0

            def progress(done):
                with self.lock:
                    self.info = {"candidates": total, "checked": read, "cap": min(CAP, total), "skipped_matched": skipped,
                                 "stop": stop if done else "reading", "done": done, "rr_low": RR_LOW, "stop_empty": STOP_EMPTY,
                                 "words": words or {}, "progressive": True,
                                 "secs": {"embed": round(t1 - t0, 2), "rerank": round(time.time() - t1 - t_words, 2),
                                          "words": round(t_words, 2), "total": round(time.time() - t0, 2)}}

            def run_words():
                nonlocal words, t_words
                tw = time.time()
                with self.lock:
                    have = set(self.rows)
                found, words = second_net(text, have)
                with self.lock:
                    for r in found:
                        r["seq"] = self.epoch
                        self.rows.setdefault((r["slot_id"], r["win"]), r)
                t_words = time.time() - tw

            while pos < len(cand):
                if time.time() - self.seen > ABANDON_S:
                    stop = "left by the page"; break
                block = []
                while pos < len(cand) and len(block) < BLOCK:
                    i = int(cand[pos]); pos += 1
                    if SKIP_MATCHED and (I[i]["slot"], I[i]["win"]) in matched:
                        skipped += 1; continue
                    block.append(i)
                if not block:
                    break
                block.sort(key=lambda i: len(I[i]["doc"]))
                with _gpu, torch.inference_mode():
                    ps = rr.predict([(text, I[i]["doc"]) for i in block], batch_size=RR_SUB or 32,
                                    activation_fn=torch.nn.Sigmoid(), show_progress_bar=False)
                read += len(block); hit, wins = False, set()
                for i, x in zip(block, map(float, ps)):
                    u = (I[i]["slot"], I[i]["win"]); p[i] = x; ents_by_win[u].append(i); wins.add(u)
                    hit |= x >= min(RR_LOW, RR_MIN)
                    if x >= RR_MIN:
                        matched.add(u)
                since_hit = 0 if hit else since_hit + len(block)
                self._card_rows(wins, ents_by_win, p, sim)
                progress(False)
                if words is None and time.time() - t1 >= STEP_S:
                    self.first.set()                    # the first answer: the cards read so far
                    run_words()                         # transcript rows join at the next update
                    progress(False)
                if STOP_EMPTY and since_hit >= STOP_EMPTY * BATCH:
                    stop = "no more matches"; break
            if stop == "all checked" and total > CAP:
                stop = f"best {CAP} by similarity read"
            if words is None:
                run_words()
            progress(True)
        except Exception as e:                              # a failed job answers with what it has
            with self.lock:
                self.info = {**self.info, "done": True, "stop": f"error: {e}"[:200]}
        finally:
            self.first.set(); self.finished.set()


def job_for(text):
    with _jobs_lock:
        j = _jobs.get(text)
        if j is None or (j.finished.is_set() and j.info.get("stop") == "left by the page"):
            j = _jobs[text] = Job(text)
        _jobs.move_to_end(text)
        while len(_jobs) > 200:
            _jobs.popitem(last=False)
    j.seen = time.time()
    return j


app = Flask(__name__)


@app.after_request
def _cors(resp):
    if request.path.startswith("/api/"):
        resp.headers["Access-Control-Allow-Origin"] = "*"
    return resp


@app.route("/api/health")
def health():
    return jsonify({"ok": True, "engine": "cards + bge-reranker-v2-m3", "coverage": COVERAGE, "entries": len(I),
                    "cut": CUT_SINGLE, "cut_multi": CUT_MULTI, "rr_min": RR_MIN, "rr_budget_s": RR_BUDGET,
                    "rr_max_tokens": RR_MAXLEN, "skip_ad_time": SKIP_ADS, "ad_windows": len(ADS),
                    "word_budget_s": WORD_BUDGET, "word_stop_empty": WORD_STOP_EMPTY,
                    "rr_low": RR_LOW, "stop_empty": STOP_EMPTY,
                    "skip_matched": SKIP_MATCHED, "rr_sub": RR_SUB,
                    "progressive": PROGRESSIVE, "cap": CAP, "step_s": STEP_S, "block": BLOCK, "word_names_first": word_net.NAMES_FIRST, "word_v2": WN.v2, "word_any_word": WN.any_word})


@app.route("/api/dash/export.xlsx")
def export():
    return jsonify({"error": "Excel export is not part of the card test."}), 404


def _dt(v):
    v = (v or "").replace("T", " ").strip()
    return v if not v or len(v) > 16 else v + ":00"


@app.route("/api/dash/search")
def dash_search():
    terms = [t.replace('"', "").strip() for t in request.args.getlist("q") if t.replace('"', "").strip()]
    empty = {"total": 0, "matched_segments": 0, "rows": [], "bands": {}, "variants": [], "matched_variants": [],
             "query_variants": [], "variant_why": {}, "related_pending": False, "rerank_pending": False, "intent": None,
             "warnings": [], "summary": {"results": 0, "repeats": 0, "channels": 0}}
    if not terms:
        return jsonify(empty)
    pending = False
    if PROGRESSIVE:
        j = job_for(" ".join(terms))
        (j.finished if request.args.get("wait") == "1" else j.first).wait(900)
        matches, info = j.answer()
        pending = not j.finished.is_set()
    else:
        matches, info = search(" ".join(terms))
    frm, to = _dt(request.args.get("from")), _dt(request.args.get("to"))
    chans = {c for c in (request.args.get("channels") or "").split(",") if c}
    m = [r for r in matches if (not frm or (r["air_time"] or "") >= frm) and (not to or (r["air_time"] or "") <= to)
         and (not chans or r["channel_slug"] in chans)]
    want = int(request.args.get("band") or MATCH) if (request.args.get("band") or str(MATCH)).isdigit() else MATCH
    shown = [r for r in m if r["match_band"] == want]
    page, size = max(1, int(request.args.get("page", 1))), max(1, min(500, int(request.args.get("page_size", 50))))
    off = int(request.args.get("offset") or (page - 1) * size)       # the page's "load more" asks by offset
    return jsonify({**empty, "total": len(shown), "matched_segments": len(shown), "rerank_pending": pending,
                    "rows": shown[off: off + size],
                    "bands": {str(b): n for b, n in collections.Counter(r["match_band"] for r in m).items()},
                    "summary": {"results": sum(r["match_band"] == MATCH for r in m), "repeats": 0,
                                "lower_confidence": sum(r["match_band"] == LOW for r in m),
                                "channels": len({r["channel_slug"] for r in m if r["match_band"] == MATCH})},
                    "day_counts": dict(collections.Counter(r["air_time"][:10] for r in m if r["air_time"])),
                    "cards": {"coverage": COVERAGE, **info, "matches": len(m), "outside_filter": len(matches) - len(m)}})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("CARD_ENGINE_PORT", "5014")), threaded=True)
