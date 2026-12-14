"""English embedding models for the English cards (user 2026-11-05: "now we have query and card both in english and
arctic+gemma were chosen for multilingual embedding, i want you test another best model for english only and see the
difference, then keep the same reranker").
The first stage only ORDERS the card entries; the reranker reads them best first and, within its time, reaches the first
~448 (today) or ~700 (with the speed switches). So a better first stage = more of the stories the reranker approves
inside that window.
  - every model encodes the same 105,107 entry texts (items_v13c.json), GPU 1 beside indic ASR, fp16;
  - 93 questions: the 30 labelled context questions, their paraphrased and misspelt twins, and the user's three
    (Piyush Goel padyatra, the two Godavari questions);
  - per question the top 1,000 entries of EVERY model (today's Arctic + EmbeddingGemma included) are pooled and read by
    the same bge-reranker-v2-m3 (256 tokens, fp16): a chunk with an entry at p >= .10 is "approved" -- the yardstick,
    fair to every model because each model's own top 1,000 is in the pool;
  - per model: the share of approved chunks it ranks inside its first 448 / 700 / 1,000 entries, per question set,
    and the labelled relevant chunks (37 per set) reachable inside 448 / 700.
   python embed_bench.py encode <models> | score <i> <n> | report      (one GPU per process; vectors in embbench/)"""
import json, os, sys, time
import numpy as np, torch

C = "/home/mediaplanet/.cache/five_min_cards"; S = f"{C}/sentq"; OUTD = f"{C}/embbench"
sys.path.insert(0, S); sys.path.insert(0, C)
import cardsearch as cs  # noqa: E402
import score_tune40 as st  # noqa: E402
import paraphrase30 as pp  # noqa: E402
from sentence_transformers import SentenceTransformer, CrossEncoder  # noqa: E402

os.makedirs(OUTD, exist_ok=True)
Q_BGE = "Represent this sentence for searching relevant passages: "
MODELS = {   # name: (repo, query prompt, document prompt, trust_remote_code)
    "qwen3-0.6b": ("Qwen/Qwen3-Embedding-0.6B",
                   "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:", "", False),
    "mxbai-large": ("mixedbread-ai/mxbai-embed-large-v1", Q_BGE, "", False),
    "bge-large-en": ("BAAI/bge-large-en-v1.5", Q_BGE, "", False),
    "nomic-v1.5": ("nomic-ai/nomic-embed-text-v1.5", "search_query: ", "search_document: ", True),
}
TOPK, PASS, WINDOWS = 1000, 0.10, (448, 700, 1000)
I = json.load(open(f"{S}/items_v13c.json")); DOCS = [x["doc"] for x in I]; WID = np.array([x["wid"] for x in I])
QS = [("original", k, q[0]) for k, q in enumerate(st.CONTEXT)] + [("paraphrase", k, q) for k, q in enumerate(pp.PARA)] + \
     [("misspelt", k, q[1]) for k, q in enumerate(st.CONTEXT)] + \
     [("user", -1, "Piyush Goel joined pad Yatra anything??"), ("user", -1, "is there anything on godawari river"),
      ("user", -1, "is there anything on devotee at godavari river")]
texts = [q for _, _, q in QS]


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


MODE = sys.argv[1] if len(sys.argv) > 1 else "all"
# Both GPUs (user 2026-11-05 23:10 "first complete the benchmark, utilize full gpus", production stopped meanwhile):
#   encode <models>  - encode the entries for these models on this process's GPU (two processes, one per GPU)
#   score <i> <n>    - every model's top 1,000 per question; questions qi % n == i read by the reranker on this GPU
#   report           - merge the parts into the table


def load(name):
    repo, qprompt, dprompt, trc = MODELS[name]
    m = SentenceTransformer(repo, device="cuda", trust_remote_code=trc, model_kwargs={"torch_dtype": torch.float16})
    m.max_seq_length = 256                       # card entries are shorter; 512 x batch 64 ran GPU 1 out of memory (11-05 16:24)
    return m


if MODE == "encode":
    for name in sys.argv[2].split(","):
        f = f"{OUTD}/{name}.npy"
        if os.path.exists(f):
            continue
        m = load(name); t = time.time()
        d = m.encode(DOCS, prompt=MODELS[name][2] or None, batch_size=32, normalize_embeddings=True, convert_to_numpy=True,
                     show_progress_bar=False)
        np.save(f, d.astype(np.float16)); print(f"{name}: {len(DOCS)} entries encoded in {time.time() - t:.0f} s, dim {d.shape[1]}", flush=True)
        del m; torch.cuda.empty_cache()
    sys.exit(0)

if MODE == "score":
    part, nparts = int(sys.argv[2]), int(sys.argv[3])
    sims = {}
    # today's first stage: Arctic + EmbeddingGemma, 512 dims, mean cosine (the stored vectors; queries on CPU as the engine)
    V = np.load(f"{S}/item_vecs_v13c.npz"); cur = 0
    for k, (repo, qp, _) in cs.SPEC.items():
        m = SentenceTransformer(repo, device="cpu")
        cur = cur + unit(m.encode(texts, prompt_name=qp, normalize_embeddings=True, batch_size=32)[:, :512]) @ V[k].T
    sims["today (arctic+gemma)"] = cur / len(cs.SPEC); del V
    for name in MODELS:
        m = load(name)
        q = m.encode(texts, prompt=MODELS[name][1] or None, batch_size=32, normalize_embeddings=True, convert_to_numpy=True)
        sims[name] = q @ np.load(f"{OUTD}/{name}.npy").astype(np.float32).T
        del m; torch.cuda.empty_cache()
    order = {n: np.argsort(-x, axis=1)[:, :TOPK] for n, x in sims.items()}
    if part == 0:
        np.savez(f"{OUTD}/order.npz", **{n.replace(" ", "_"): o for n, o in order.items()})
    rr = CrossEncoder("BAAI/bge-reranker-v2-m3", device="cuda", max_length=256); rr.model.half()
    approved, pool_n, t = {}, {}, time.time()
    for qi, text in enumerate(texts):
        if qi % nparts != part:
            continue
        pool = sorted(set(int(i) for o in order.values() for i in o[qi]))
        p = rr.predict([(text, DOCS[i]) for i in pool], batch_size=64, activation_fn=torch.nn.Sigmoid(), show_progress_bar=False)
        approved[qi] = [i for i, x in zip(pool, p) if x >= PASS]; pool_n[qi] = len(pool)
        print(f"part {part}: question {qi + 1}/{len(texts)}, pool {len(pool)}, {time.time() - t:.0f} s", flush=True)
    json.dump({"approved": approved, "pool": pool_n}, open(f"{OUTD}/approved_{part}.json", "w"))
    sys.exit(0)

# report
O = np.load(f"{OUTD}/order.npz"); order = {n.replace("_", " ") if n.startswith("today") else n: O[n] for n in O.files}
approved, pool_n = {}, {}
for f in sorted(os.listdir(OUTD)):
    if f.startswith("approved_"):
        d = json.load(open(f"{OUTD}/{f}"))
        approved.update({int(k): set(v) for k, v in d["approved"].items()}); pool_n.update(d["pool"])
assert len(approved) == len(texts), f"{len(approved)} of {len(texts)} questions scored"
res = {}
for n, o in order.items():
    r = {}
    for setname in ("original", "paraphrase", "misspelt", "user"):
        idx = [qi for qi, (s_, _, _) in enumerate(QS) if s_ == setname]
        for w in WINDOWS:
            got = tot = 0
            for qi in idx:
                ok = {WID[i] for i in approved[qi]}                      # approved chunks
                win = {WID[i] for i in o[qi, :w] if i in approved[qi]}   # ... reached inside the window
                got += len(win); tot += len(ok)
            r[f"{setname}@{w}"] = f"{got}/{tot} = {got / max(1, tot):.0%}"
        if setname != "user":
            for w in (448, 700):
                lab = rel = 0
                for qi in idx:
                    relc = set(st.CONTEXT[QS[qi][1]][2]); rel += len(relc)
                    lab += len({WID[i] for i in o[qi, :w] if i in approved[qi]} & relc)
                r[f"{setname} labelled@{w}"] = f"{lab}/{rel}"
    res[n] = r
    print(n, json.dumps(r), flush=True)
json.dump({"results": res, "pool_median": int(np.median(list(pool_n.values()))),
           "approved_median": int(np.median([len(a) for a in approved.values()]))},
          open(f"{C}/embed_bench.json", "w"), indent=1)
