"""PLAN2.txt calibration: mxbai-rerank-large-v1 cuts that give the SAME number of Match / Match+Lower stories as the live
base (.56 / .33) over the 60 calibration questions (S2 + S3). Volume only, no labels. GPU (CUDA_VISIBLE_DEVICES), fp16.
   python -I calib.py  -> calib.json"""
import collections, json, sys, time
import numpy as np, torch
from sentence_transformers import CrossEncoder, SentenceTransformer
sys.path.insert(0, "/home/mediaplanet/.cache/five_min_cards/sentq"); import cardsearch as cs
sys.path.insert(0, "/home/mediaplanet/.cache/translate_bakeoff/up_check/wordgate_test"); import story_query as sq
torch.set_num_threads(6)
B = "/home/mediaplanet/.cache/translate_bakeoff"; D = f"{B}/clips_nov14/stories/index_ctx"; U = f"{B}/up_check"
PAS = json.load(open(f"{D}/passages.json")); V = np.load(f"{D}/vecs.npz"); VEC = {k: V[k] for k in cs.SPEC}
PST = np.array([p[0] for p in PAS])
QS = json.load(open(f"{U}/other_ctx_test/questions3.json"))["questions"] + json.load(open("questions4.json"))["questions"]
enc = {k: SentenceTransformer(repo, device="cpu") for k, (repo, _, _) in cs.SPEC.items()}
pools = {}
for q in QS:
    t = sq.clean(q); qv = {k: (lambda v: v / np.linalg.norm(v))(enc[k].encode([t], prompt_name=cs.SPEC[k][1],
          normalize_embeddings=True, convert_to_numpy=True)[0, :512].astype(np.float32)) for k in cs.SPEC}
    sim = sum(VEC[k] @ qv[k] for k in cs.SPEC) / len(cs.SPEC)
    c = np.where(sim >= .30)[0]; c = c[np.argsort(-sim[c])][:4000]; pools[q] = (t, c)
del enc
print("pool passages:", sum(len(c) for _, c in pools.values()), flush=True)
out = {"questions": QS, "models": {}}
for name, repo in (("base", "mixedbread-ai/mxbai-rerank-base-v1"), ("large", "mixedbread-ai/mxbai-rerank-large-v1")):
    rr = CrossEncoder(repo, device="cuda", max_length=256, model_kwargs={"torch_dtype": torch.float16})
    rr.predict([("warm up", "warm up")] * 4, show_progress_bar=False)
    best, n, t0 = {}, 0, time.time()
    for q, (t, c) in pools.items():
        for b0 in range(0, len(c), 256):
            blk = sorted(map(int, c[b0:b0 + 256]), key=lambda i: len(PAS[i][1]))
            with torch.inference_mode():
                ps = rr.predict([(t, PAS[i][1]) for i in blk], batch_size=32, activation_fn=torch.nn.Sigmoid(), show_progress_bar=False)
            for i, x in zip(blk, map(float, ps)):
                k = f"{q}|{int(PST[i])}"; best[k] = max(best.get(k, -1.0), x)
            n += len(blk)
    secs = time.time() - t0
    out["models"][name] = {"best": best, "secs": round(secs, 1), "passages": n, "per_s": round(n / secs, 1)}
    print(name, n, "passages in", round(secs, 1), "s =", round(n / secs, 1), "/s", flush=True)
    del rr; torch.cuda.empty_cache()
b = np.array(list(out["models"]["base"]["best"].values())); keys = list(out["models"]["base"]["best"])
l = np.array([out["models"]["large"]["best"][k] for k in keys])
nm, nl = int((b >= .56).sum()), int((b >= .33).sum()); ls = np.sort(l)[::-1]
cut_m, cut_l = float(ls[nm - 1]), float(ls[nl - 1])
out["cuts"] = {"base_match_stories": nm, "base_match_lower_stories": nl, "large_rr_min": round(cut_m, 4), "large_rr_low": round(cut_l, 4),
               "large_match_at_cut": int((l >= round(cut_m, 4)).sum()), "large_ml_at_cut": int((l >= round(cut_l, 4)).sum()),
               "story_pairs": len(keys), "overlap_match": int(((b >= .56) & (l >= cut_m)).sum()), "overlap_ml": int(((b >= .33) & (l >= cut_l)).sum())}
json.dump(out, open("calib.json", "w")); print(json.dumps(out["cuts"]), flush=True)
