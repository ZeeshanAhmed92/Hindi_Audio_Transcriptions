"""Card search with NO candidate limit (2026-11-01, written before the new queries ran): the re-ranker
(BAAI/bge-reranker-v2-m3, fp16) scores EVERY story entry of the window against the question; every entry with
probability >= KEEP is returned. For each kept entry the embedding similarity (mean of Arctic + EmbeddingGemma cosines) and
keyword score are stored too, so a faster "similarity threshold, then re-rank" variant can be evaluated afterwards.
   python search_all.py <items prefix> <queries json> <out json> [--device cuda:0] [--part i/n]"""
import json, math, os, re, sys, time, collections
import numpy as np, torch

D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, D); import cardsearch as cs
pfx, qpath, out = sys.argv[1], sys.argv[2], sys.argv[3]
dev = sys.argv[sys.argv.index("--device") + 1] if "--device" in sys.argv else "cuda:0"
part = sys.argv[sys.argv.index("--part") + 1] if "--part" in sys.argv else "0/1"
KEEP = 0.01                                 # stored floor; the evaluation cut (0.05) is applied when scoring
I = json.load(open(f"{D}/items{pfx}.json")); V = np.load(f"{D}/item_vecs{pfx}.npz")
from sentence_transformers import SentenceTransformer, CrossEncoder
FP = {"torch_dtype": torch.float16} if dev.startswith("cuda") else {}
enc = {k: SentenceTransformer(repo, device=dev) for k, (repo, _, _) in cs.SPEC.items()}   # fp32: EmbeddingGemma gives NaN in fp16
rr = CrossEncoder("BAAI/bge-reranker-v2-m3", device=dev, max_length=512, model_kwargs=FP)
docs = [x["doc"] for x in I]
order = sorted(range(len(docs)), key=lambda i: len(docs[i]))          # length-sorted batches run faster
toks = [cs.words(d) for d in docs]; df = collections.Counter(w for t in toks for w in set(t)); N = len(toks)
avg = sum(map(len, toks)) / N


def bm25(q):
    s = np.zeros(N)
    for w in set(cs.words(q)):
        if w in df:
            idf = math.log(1 + (N - df[w] + .5) / (df[w] + .5))
            for i, t in enumerate(toks):
                f = t.count(w)
                if f:
                    s[i] += idf * f * 2.2 / (f + 1.2 * (.25 + .75 * len(t) / avg))
    return s


Q = json.load(open(qpath)); i0, n = map(int, part.split("/")); Q = Q[i0::n]
R = {}
for q in Q:
    t0 = time.time()
    dense = sum(V[k] @ (lambda v: v / np.linalg.norm(v))(enc[k].encode([q["text"]], prompt_name=cs.SPEC[k][1],
                normalize_embeddings=True, convert_to_numpy=True)[0, :512].astype(np.float32)) for k in cs.SPEC) / len(cs.SPEC)
    b = bm25(q["text"])
    prob = np.zeros(N)
    with torch.inference_mode():
        p = rr.predict([(q["text"], docs[i]) for i in order], batch_size=128, activation_fn=torch.nn.Sigmoid(), show_progress_bar=False)
    prob[order] = np.asarray(p, dtype=float)
    keep = np.where(prob >= KEEP)[0]
    hits = sorted(({"item": int(i), "slot": I[i]["slot"], "win": I[i]["win"], "start": I[i]["start"], "end": I[i]["end"],
                    "channel": I[i]["channel"], "lang": I[i]["lang"], "p": round(float(prob[i]), 4),
                    "dense": round(float(dense[i]), 4), "bm25": round(float(b[i]), 3)} for i in keep), key=lambda h: -h["p"])
    R[q["q"]] = {"hits": hits, "n_05": int((prob >= .05).sum()), "n_25": int((prob >= .25).sum()), "entries_scored": N,
                 "dense_counts": {f"{t:.2f}": int((dense >= t).sum()) for t in np.arange(0.20, 0.61, 0.05)},
                 "bm25_matches": int((b > 0).sum()),
                 "secs": round(time.time() - t0, 2)}
    print(q["q"], R[q["q"]]["n_05"], R[q["q"]]["n_25"], R[q["q"]]["secs"], "s", flush=True)
json.dump(R, open(out, "w"), ensure_ascii=False)
