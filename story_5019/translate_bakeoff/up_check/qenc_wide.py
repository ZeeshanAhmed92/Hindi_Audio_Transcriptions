"""Encode the 30 rerank_wide.py questions with the story engine's Arctic + EmbeddingGemma on the GPU (a short separate
process, so the reranker run does not hold the embedders in RAM) -> wide_qvec.npz.  CUDA_VISIBLE_DEVICES=1 python qenc_wide.py"""
import ast, sys
import numpy as np
from sentence_transformers import SentenceTransformer
sys.path.insert(0, "/home/mediaplanet/.cache/five_min_cards/sentq")
import cardsearch as cs
src = open("rerank_wide.py").read()
T = ast.literal_eval(src[src.index("TOPICS = ") + 9: src.index("\nBROAD")]); B = ast.literal_eval(src[src.index("BROAD = ") + 8: src.index("\nMODELS")])
out = {}
for k, (repo, pn, _) in cs.SPEC.items():
    m = SentenceTransformer(repo, device="cuda")
    for n, q in enumerate(T + B):
        v = m.encode([q], prompt_name=pn, normalize_embeddings=True, convert_to_numpy=True)[0, :512].astype(np.float32)
        out[f"{k}_{n}"] = v / np.linalg.norm(v)
    del m
np.savez("wide_qvec.npz", **out); print(len(T + B), "questions encoded")
