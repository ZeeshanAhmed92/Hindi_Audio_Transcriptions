"""Stage A of the English-reranker check on UNSEEN questions (user 2026-11-16, monolingual reranker on English stories).
30 English questions (20 unseen topics of frame_test + 10 broad ones written before looking at results); candidates as the
live :5014 engine (Arctic + EmbeddingGemma similarity >= 0.30, best 1,500 passages); each model ranks the candidate
stories by best passage. -> wide_rank.json.  CUDA_VISIBLE_DEVICES=1 python rerank_wide.py"""
import json, os, sys, time
import numpy as np, torch
from sentence_transformers import CrossEncoder
sys.path.insert(0, "/home/mediaplanet/.cache/five_min_cards/sentq"); sys.path.insert(0, os.path.expanduser("~/.cache/translate_bakeoff"))
import cardsearch as cs, story_query as sq

D = os.path.expanduser("~/.cache/translate_bakeoff/clips_nov14/stories/index")
PAS = json.load(open(f"{D}/passages.json"))
_V = np.load(f"{D}/vecs.npz"); VEC = {k: _V[k] for k in cs.SPEC}
PST = np.array([p[0] for p in PAS], dtype=np.int64)
TOPICS = ['Delhi air pollution', 'Mahadev betting app case', 'Gwalior oxygen tanker blast', 'gold robbery in Thiruvananthapuram',
          'bus fire on Yamuna Expressway', 'Jaipur truck accident', 'flights suspended in the United States', 'Australia vs England ODI',
          'Rinku Singh wedding', 'Rahul Gandhi phone tapping allegations', 'Iran claims on American drones',
          'Zelensky says US asked Ukraine to cede land', "NHRC letter on Children's Day", 'POCSO case against Congress MLA in Jharkhand',
          "FIR against Bhagwant Mann's OSD", 'India foreign exchange reserves', 'Chhath Puja', 'BLA attacks on Pakistani army',
          'stubble burning in Punjab', 'Lawrence Bishnoi gang shooters arrested']
BROAD = ["Bihar politics", "West Bengal politics", "Maharashtra politics", "Punjab politics", "terrorism in Jammu and Kashmir",
         "India Pakistan relations", "crimes against women", "road accidents", "US foreign policy", "Indian cricket team"]
MODELS = ["BAAI/bge-reranker-v2-m3", "mixedbread-ai/mxbai-rerank-base-v1", "mixedbread-ai/mxbai-rerank-large-v1"]
NPAS = 1500

_QV = np.load("wide_qvec.npz")                                     # from qenc_wide.py (GPU, separate process: RAM)
WN = sq.WordNet(PAS)
Q = {}
for n, q in enumerate(TOPICS + BROAD):
    qv = {k: _QV[f"{k}_{n}"] for k in cs.SPEC}
    sim = sum(VEC[k] @ qv[k] for k in cs.SPEC) / len(cs.SPEC)
    cand = np.where(sim >= 0.30)[0]; cand = cand[np.argsort(-sim[cand])]
    ssim = {}
    for i in cand: ssim.setdefault(int(PST[i]), float(sim[i]))
    hits, _ = WN.passages(q)
    Q[q] = {"cand_passages": len(cand), "read": [int(i) for i in cand[:NPAS]], "ssim": ssim,
            "words_stories": sorted({int(PST[i]) for i in hits})}
    print(f"{q[:40]:40} candidates {len(cand)} passages / {len(ssim)} stories, all-words stories {len(Q[q]['words_stories'])}", flush=True)

out = {q: {"cand_passages": v["cand_passages"], "cand_stories": len(v["ssim"]), "words_stories": v["words_stories"],
           "ssim": v["ssim"], "rank": {}, "secs": {}} for q, v in Q.items()}
for name in MODELS:
    dt = torch.bfloat16 if "large-v1" in name else torch.float16
    m = CrossEncoder(name, device="cuda", max_length=256, model_kwargs={"torch_dtype": dt})
    for q, v in Q.items():
        torch.cuda.synchronize(); t = time.time()
        with torch.inference_mode():
            sc = np.ravel(m.predict([(q, PAS[i][1]) for i in v["read"]], batch_size=32, show_progress_bar=False))
        torch.cuda.synchronize(); out[q]["secs"][name] = round(time.time() - t, 2)
        best = {}
        for i, x in zip(v["read"], map(float, sc)):
            si = int(PST[i]); best[si] = max(best.get(si, -1e9), x)
        out[q]["rank"][name] = sorted(([si, round(x, 4)] for si, x in best.items()), key=lambda r: -r[1])
    print(name, "done", flush=True)
    del m; torch.cuda.empty_cache()
json.dump(out, open("wide_rank.json", "w"))
