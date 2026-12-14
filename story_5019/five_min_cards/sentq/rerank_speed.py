"""Pairs per second of bge-reranker-v2-m3 (fp16, GPU 0 beside production; batch 64 only -- 256 ran out of memory)."""
import json, time, numpy as np, torch
from sentence_transformers import CrossEncoder
I = json.load(open("items_4h.json")); docs = [I[i]["doc"] for i in np.random.default_rng(0).choice(len(I), 4000, replace=False)]
q = "anything on india renewable energy"
for ml in (160,):
    rr = CrossEncoder("BAAI/bge-reranker-v2-m3", device="cuda:0", max_length=ml, model_kwargs={"torch_dtype": torch.float16})
    rr.predict([(q, d) for d in docs[:64]], batch_size=64, show_progress_bar=False)
    for name, ds in (("random order", docs), ("sorted by length", sorted(docs, key=len))):
        torch.cuda.synchronize(); t = time.time()
        rr.predict([(q, d) for d in ds], batch_size=64, activation_fn=torch.nn.Sigmoid(), show_progress_bar=False)
        torch.cuda.synchronize(); dt = time.time() - t
        print(f"max_len {ml}, batch 64, {name}: {len(ds) / dt:5.0f} pairs/s ({1000 * dt / len(ds):.2f} ms/pair), peak {torch.cuda.max_memory_allocated() // 2**20} MiB")
