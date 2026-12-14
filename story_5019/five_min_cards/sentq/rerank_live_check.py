"""Time the reranker on the embedding's own candidates (GPU 0, fp16) for the user's two searches and show what it keeps."""
import json, sys, time, numpy as np, torch
from sentence_transformers import SentenceTransformer, CrossEncoder
import cardsearch as cs
I = json.load(open("items_4h.json")); V = np.load("item_vecs_4h.npz")
enc = {k: SentenceTransformer(r, device="cpu") for k, (r, _, _) in cs.SPEC.items()}
rr = CrossEncoder("BAAI/bge-reranker-v2-m3", device="cuda:0", max_length=512, model_kwargs={"torch_dtype": torch.float16})
rr.predict([("warm up", "warm up")] * 8, activation_fn=torch.nn.Sigmoid(), show_progress_bar=False)
print("GPU 0 after load:", torch.cuda.memory_allocated(0) // 2**20, "MiB allocated")
for q in sys.argv[1:]:
    t0 = time.time()
    sim = sum(V[k] @ (lambda v: v / np.linalg.norm(v))(enc[k].encode([q], prompt_name=cs.SPEC[k][1], normalize_embeddings=True,
              convert_to_numpy=True)[0, :512].astype(np.float32)) for k in cs.SPEC) / 2
    t1 = time.time()
    for C in (.35, .30):
        idx = np.where(sim >= C)[0]
        t2 = time.time()
        p = rr.predict([(q, I[i]["doc"]) for i in idx], batch_size=64, activation_fn=torch.nn.Sigmoid(), show_progress_bar=False)
        t3 = time.time()
        best = {}
        for i, pp in zip(idx, p):
            u = (I[i]["slot"], I[i]["win"])
            if pp >= .05 and (u not in best or pp > best[u][0]):
                best[u] = (float(pp), i)
        print(f"== {q!r} cut {C}: embed {t1 - t0:.2f} s, rerank {len(idx)} entries {t3 - t2:.2f} s -> {len(best)} windows kept (of {len({(I[i]['slot'], I[i]['win']) for i in idx})})")
    for pp, i in sorted(best.values(), reverse=True)[:: max(1, len(best) // 12)]:
        print(f"   p {pp:.2f} sim {sim[i]:.2f} | {I[i]['doc'].split(' People: ')[0][:120]}")
    dropped = sorted({I[i]['doc'].split(' People: ')[0][:90] for i, pp in zip(idx, p) if pp < .05 and sim[i] >= .35})
    print("   dropped e.g.:", dropped[:6])
