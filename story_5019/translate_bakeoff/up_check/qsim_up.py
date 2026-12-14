import json, sys, numpy as np
from sentence_transformers import SentenceTransformer
sys.path.insert(0, "/home/mediaplanet/.cache/five_min_cards/sentq"); import cardsearch as cs
D = "/home/mediaplanet/.cache/translate_bakeoff/clips_nov14/stories/index"
ST = json.load(open(f"{D}/meta.json")); PAS = json.load(open(f"{D}/passages.json")); V = np.load(f"{D}/vecs.npz")
IDX = {s["id"]: i for i, s in enumerate(ST)}; PST = np.array([p[0] for p in PAS])
sim = 0
for k, (repo, pn, _) in cs.SPEC.items():
    m = SentenceTransformer(repo, device="cuda"); v = m.encode(["UP elections"], prompt_name=pn, normalize_embeddings=True)[0, :512]
    sim = sim + V[k] @ (v / np.linalg.norm(v)); del m
sim = sim / len(cs.SPEC)
src = open("judge_test.py").read(); ns = {}; exec(src[src.index('Y = "Y"'): src.index("SYS = ")], ns)
sc = {r["model"]: r["scores"] for f in ["rerank_en_mxbai_rerank_base_v1_mxbai_rerank_large_v2.json"] for r in json.load(open(f))}["mixedbread-ai/mxbai-rerank-base-v1"]
for sid in sorted(ns["CONTEXT"], key=lambda s: -max(sim[PST == IDX[s]])):
    print(f"sim {max(sim[PST == IDX[sid]]):.3f} | mxbai {sc[sid]:.2f} | {ST[IDX[sid]]['text'][:110]}")
print("passages above .30:", int((sim >= .30).sum()), "| .25:", int((sim >= .25).sum()), "| .20:", int((sim >= .20).sum()), "| all:", len(PAS))
