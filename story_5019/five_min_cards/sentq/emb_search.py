"""Card-embedding search, NO reranker, NO top-N (user 2026-11-01 22:0x): similarity of the question to every card entry
(mean cosine of Arctic-L-v2 + EmbeddingGemma-300m, first 512 dims, normalised -- the same vectors as item_vecs_4h.npz).
A 5-min window (slot, win) scores its best entry. Keeps every entry >= FLOOR so any cut above it can be scored.
   python emb_search.py queries2.json emb_out.json   (CPU, fp32)"""
import json, os, sys, time, numpy as np
from sentence_transformers import SentenceTransformer
import cardsearch as cs
D = os.path.dirname(os.path.abspath(__file__)); FLOOR = 0.25
I = json.load(open(f"{D}/items_4h.json")); V = np.load(f"{D}/item_vecs_4h.npz")
enc = {k: SentenceTransformer(repo, device="cpu") for k, (repo, _, _) in cs.SPEC.items()}
for k in cs.SPEC:                                   # warm up (first call loads kernels)
    enc[k].encode(["warm up"], prompt_name=cs.SPEC[k][1])
R = {}
for q in json.load(open(sys.argv[1])):
    t0 = time.time()
    sim = sum(V[k] @ (lambda v: v / np.linalg.norm(v))(enc[k].encode([q["text"]], prompt_name=cs.SPEC[k][1],
              normalize_embeddings=True, convert_to_numpy=True)[0, :512].astype(np.float32)) for k in cs.SPEC) / len(cs.SPEC)
    keep = np.where(sim >= FLOOR)[0]
    secs = time.time() - t0
    R[q["q"]] = {"secs": round(secs, 3), "entries": len(I),
                 "hits": sorted(({"item": int(i), "slot": I[i]["slot"], "win": I[i]["win"], "start": I[i]["start"],
                                  "end": I[i]["end"], "channel": I[i]["channel"], "lang": I[i]["lang"],
                                  "sim": round(float(sim[i]), 4)} for i in keep), key=lambda h: -h["sim"])}
    print(q["q"], len(keep), round(secs, 3), "s", flush=True)
json.dump(R, open(sys.argv[2], "w"), ensure_ascii=False)
