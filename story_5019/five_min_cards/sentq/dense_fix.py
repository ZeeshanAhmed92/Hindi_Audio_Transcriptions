"""Recompute each hit's dense similarity in fp32 (the 11-01 run encoded queries in fp16 -> EmbeddingGemma NaN).
Ranking is untouched: it is the reranker over every entry. Patches card_out2.json in place (backup card_out2.nan.json)."""
import json, os, shutil, sys, numpy as np
from sentence_transformers import SentenceTransformer
import cardsearch as cs
D = os.path.dirname(os.path.abspath(__file__))
V = np.load(f"{D}/item_vecs_4h.npz"); C = json.load(open(f"{D}/card_out2.json")); Q = json.load(open(f"{D}/queries2.json"))
enc = {k: SentenceTransformer(repo, device="cpu") for k, (repo, _, _) in cs.SPEC.items()}
for q in Q:
    dense = sum(V[k] @ (lambda v: v / np.linalg.norm(v))(enc[k].encode([q["text"]], prompt_name=cs.SPEC[k][1],
                normalize_embeddings=True, convert_to_numpy=True)[0, :512].astype(np.float32)) for k in cs.SPEC) / len(cs.SPEC)
    r = C[q["q"]]
    for h in r["hits"]:
        h["dense"] = round(float(dense[h["item"]]), 4)
    r["dense_counts"] = {f"{t:.2f}": int((dense >= t).sum()) for t in np.arange(0.20, 0.61, 0.05)}
    r["dense_rank"] = {str(h["item"]): int((dense > dense[h["item"]]).sum()) + 1 for h in r["hits"]}
    print(q["q"], r["dense_counts"], flush=True)
shutil.copy(f"{D}/card_out2.json", f"{D}/card_out2.nan.json")
json.dump(C, open(f"{D}/card_out2.json", "w"), ensure_ascii=False)
