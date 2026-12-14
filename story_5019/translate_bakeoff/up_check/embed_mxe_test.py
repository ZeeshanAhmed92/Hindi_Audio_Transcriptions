"""mxbai-embed-large-v1 as the FIRST filter of the story engine (user 2026-11-16: "also test mxbai embedding model then
check"). No LLM anywhere: the yardstick is what the mxbai-rerank-base-v1 reranker (the :5014 reranker) accepts when it
reads EVERY passage of the 14 Nov index; a first filter is good when, at the same reading budget, the stories it hands to
the reranker include most of those. Also my UP labels (judge_test.py LAB, by reading).
Filters: A = Arctic + EmbeddingGemma (live), B = mxbai-embed-large-v1, C = mean of the three cosines.
Budget per question = what the live engine reads today (passages with A >= 0.30, at most 4,000); also 1k / 2k / 4k.
   CUDA_VISIBLE_DEVICES=1 python embed_mxe_test.py          (resumable; -> mxe_*.npy, full_rr.npy, report)"""
import ast, json, os, sys, time
import numpy as np, torch
from sentence_transformers import CrossEncoder, SentenceTransformer
sys.path.insert(0, "/home/mediaplanet/.cache/five_min_cards/sentq"); import cardsearch as cs
D = "/home/mediaplanet/.cache/translate_bakeoff/clips_nov14/stories/index"
PAS = json.load(open(f"{D}/passages.json", encoding="utf-8")); PST = np.array([p[0] for p in PAS], dtype=np.int64); TX = [p[1] for p in PAS]
V = np.load(f"{D}/vecs.npz"); VA = {k: V[k] for k in cs.SPEC}
src = open("rerank_wide.py").read()
QS = ast.literal_eval(src[src.index("TOPICS = ") + 9: src.index("\nBROAD")]) + ast.literal_eval(src[src.index("BROAD = ") + 8: src.index("\nMODELS")])
QS = QS + ["UP elections"]
MX = "mixedbread-ai/mxbai-embed-large-v1"; QP = "Represent this sentence for searching relevant passages: "
HI, LO = 0.56, 0.33


def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)


# 1. passages with mxbai-embed (GPU)
if not os.path.exists("mxe_pas.npy"):
    m = SentenceTransformer(MX, device="cuda", model_kwargs={"torch_dtype": torch.float16}); t = time.time()
    e = m.encode(TX, batch_size=32, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    np.save("mxe_pas.npy", e.astype(np.float16)); log(f"mxbai-embed passages {e.shape} in {time.time() - t:.0f} s"); del m
EP = np.load("mxe_pas.npy").astype(np.float32)
# 2. question vectors
if not os.path.exists("mxe_q.npz"):
    out = {}
    m = SentenceTransformer(MX, device="cuda"); t = time.time()
    out["mx"] = m.encode([QP + q for q in QS], normalize_embeddings=True, convert_to_numpy=True); log(f"mxbai q {time.time() - t:.2f} s"); del m
    for k, (repo, pn, _) in cs.SPEC.items():
        m = SentenceTransformer(repo, device="cuda")
        v = m.encode(QS, prompt_name=pn, normalize_embeddings=True, convert_to_numpy=True)[:, :512]
        out[k] = v / np.linalg.norm(v, axis=1, keepdims=True); del m
    np.savez("mxe_q.npz", **out); torch.cuda.empty_cache()
QV = np.load("mxe_q.npz")
# 3. the reranker reads EVERY passage for every question (length-sorted batches)
order = np.argsort([len(x) for x in TX])
FR = np.load("full_rr.npy") if os.path.exists("full_rr.npy") else np.full((len(QS), len(TX)), np.nan, dtype=np.float32)
if np.isnan(FR).any():
    rr = CrossEncoder("mixedbread-ai/mxbai-rerank-base-v1", device="cuda", max_length=256, model_kwargs={"torch_dtype": torch.float16})
    for n, q in enumerate(QS):
        if not np.isnan(FR[n]).any(): continue
        t = time.time()
        with torch.inference_mode():
            s = rr.predict([(q, TX[i]) for i in order], batch_size=32, activation_fn=torch.nn.Sigmoid(), show_progress_bar=False)
        FR[n, order] = np.ravel(s); np.save("full_rr.npy", FR)
        log(f"{n + 1}/{len(QS)} {q}: all {len(TX)} passages in {time.time() - t:.0f} s")
    del rr

# 4. report
def story_best(rrow, idx):
    b = {}
    for i in idx:
        si = int(PST[i]); x = float(rrow[i])
        if x > b.get(si, -1): b[si] = x
    return b


simA = lambda n: sum(VA[k] @ QV[k][n] for k in cs.SPEC) / len(cs.SPEC)
simB = lambda n: EP @ QV["mx"][n]
simC = lambda n: (sum(VA[k] @ QV[k][n] for k in cs.SPEC) + EP @ QV["mx"][n]) / (len(cs.SPEC) + 1)
F = {"A Arctic+Gemma (live)": simA, "B mxbai-embed": simB, "C all three": simC}
res = {f: {"live": [0, 0, 0, 0], 1000: [0, 0, 0, 0], 2000: [0, 0, 0, 0], 4000: [0, 0, 0, 0]} for f in F}
per_q = []
for n, q in enumerate(QS):
    ref = story_best(FR[n], range(len(TX)))
    RM = {s for s, x in ref.items() if x >= HI}; RL = {s for s, x in ref.items() if x >= LO}
    sa = simA(n); K = int(min(4000, (sa >= 0.30).sum()))
    line = [f"{q[:36]:36} reranker-accepted (read all): Match {len(RM):3} Match+Lower {len(RL):3} | live budget {K:4}"]
    for f, fn in F.items():
        s = fn(n); rank = np.argsort(-s)
        for bud in ("live", 1000, 2000, 4000):
            k = K if bud == "live" else bud
            got = story_best(FR[n], rank[:k]); gm = {x for x, v in got.items() if v >= HI}; gl = {x for x, v in got.items() if v >= LO}
            r = res[f][bud]; r[0] += len(gm & RM); r[1] += len(RM); r[2] += len(gl & RL); r[3] += len(RL)
            if bud == "live": line.append(f"{f[0]} {len(gm & RM)}/{len(gl & RL)}")
    per_q.append(" | ".join(line))
print("\n=== stories the reranker accepts when it reads everything, kept by each first filter (31 questions) ===")
for bud in ("live", 1000, 2000, 4000):
    print(f"budget {'= what the live engine reads (A >= .30, max 4,000)' if bud == 'live' else f'{bud} passages per question'}")
    for f in F:
        r = res[f][bud]; print(f"   {f:22} Match kept {r[0]}/{r[1]} = {r[0] / r[1]:.3f} | Match+Lower kept {r[2]}/{r[3]} = {r[2] / r[3]:.3f}")
print("\nper question (live budget; kept Match / Match+Lower):"); print("\n".join(per_q))
# UP labels by reading
ns = {}; js = open("judge_test.py").read(); exec(js[js.index('Y = "Y"'): js.index("SYS = ")], ns); LAB, CTX = ns["LAB"], ns["CONTEXT"]
meta = json.load(open(f"{D}/meta.json", encoding="utf-8")); IDX = {s["id"]: i for i, s in enumerate(meta)}; n = QS.index("UP elections")
K = int(min(4000, (simA(n) >= 0.30).sum()))
print(f"\nUP elections, my labels (37 relevant, 16 context-only, 49 traps), live budget {K} passages:")
for f, fn in F.items():
    got = story_best(FR[n], np.argsort(-fn(n))[:K])
    y = sum(got.get(IDX[s], 0) >= LO for s in LAB if LAB[s] == "Y"); c = sum(got.get(IDX[s], 0) >= LO for s in CTX)
    w = sum(got.get(IDX[s], 0) >= LO for s in LAB if LAB[s] == "N")
    print(f"   {f:22} Match+Lower: relevant {y}/37 (context-only {c}/16), wrong {w}/49")
ref = story_best(FR[n], range(len(TX)))
print(f"   {'(reranker reads all)':22} Match+Lower: relevant {sum(ref.get(IDX[s], 0) >= LO for s in LAB if LAB[s] == 'Y')}/37 (context-only "
      f"{sum(ref.get(IDX[s], 0) >= LO for s in CTX)}/16), wrong {sum(ref.get(IDX[s], 0) >= LO for s in LAB if LAB[s] == 'N')}/49")
