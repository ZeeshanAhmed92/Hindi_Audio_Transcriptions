"""Does the card engine's 3 s reranker budget lose relevant chunks? (user 2026-11-03 16:00 "what about reranker time ?")
The 30 context questions of score_tune40 (and their misspelt twins) over the WHOLE 4-hour index (31 Oct 20-24), the old
12B cards (_4h, 25,594 entries) vs v13 (_v13, 59,810), the engine's own steps: Arctic + EmbeddingGemma similarity,
candidates >= CUT (.35, .32 for multi-story entries), checked best similarity first.
For each relevant chunk (labelled among the 40 tuning chunks): the position of its first entry the reranker passes
(p >= .10) in that check order -> found within N checks. The engine checks ~384 entries in its 3 s (64 a batch, fp16,
GPU 0 beside production; 05:40 query); STOP_EMPTY (2 empty batches) is not simulated: it can only stop sooner.
Encoders and reranker on CPU (the GPUs are making cards); only relevant chunks' entries are reranked.
   python rr_budget.py"""
import json, re, sys, time
import numpy as np, torch
sys.path.insert(0, "/home/mediaplanet/.cache/five_min_cards/sentq"); sys.path.insert(0, "/home/mediaplanet/.cache/five_min_cards")
import cardsearch as cs  # noqa: E402
import score_tune40 as st  # noqa: E402
from sentence_transformers import SentenceTransformer, CrossEncoder  # noqa: E402

S = "/home/mediaplanet/.cache/five_min_cards/sentq"
MULTI = re.compile(r"\b(while|meanwhile|headlines?|bulletin|top news|also|in other news)\b|; |, and (?:the|a|an) ", re.I)
STEPS = [384, 768, 1536, 3072, 10 ** 9]
torch.set_num_threads(8)
enc = {k: SentenceTransformer(repo, device="cpu") for k, (repo, _, _) in cs.SPEC.items()}
rr = CrossEncoder("BAAI/bge-reranker-v2-m3", device="cpu", max_length=256)
qs = [(q[0], q[2], "context") for q in st.CONTEXT] + [(q[1], q[2], "misspelt") for q in st.CONTEXT]
qv = {k: enc[k].encode([q for q, _, _ in qs], prompt_name=cs.SPEC[k][1], normalize_embeddings=True)[:, :512] for k in cs.SPEC}
qv = {k: v / np.linalg.norm(v, axis=1, keepdims=True) for k, v in qv.items()}
out = {}
for pfx, WF in (("_4h", 0), ("_v13", 0), ("_v13", 1)):
    I = json.load(open(f"{S}/items{pfx}.json")); V = np.load(f"{S}/item_vecs{pfx}.npz")
    about = [re.split(r" (?:People|Organisations|Places|Names|Keywords): ", x["doc"], maxsplit=1)[0] for x in I]
    cut = np.array([.32 if (MULTI.search(a) or a.count(".") >= 2) else .35 for a in about], dtype=np.float32)
    sims = sum(qv[k] @ V[k].T for k in cs.SPEC) / len(cs.SPEC)
    t = time.time(); ncand, found = [], {m: {s: 0 for s in STEPS} for m in ("context", "misspelt")}
    rel_tot = {"context": 0, "misspelt": 0}; ranks = []
    for qi, (q, rel, mode) in enumerate(qs):
        cand = np.where(sims[qi] >= cut)[0]; cand = cand[np.argsort(-sims[qi][cand])]; ncand.append(len(cand))
        pos = {int(i): r for r, i in enumerate(cand)}
        if WF:  # window-first: every chunk's best entry first, then every chunk's 2nd, ... (similarity order inside)
            k = {}; key = []
            for i in cand:
                w = I[i]["wid"]; k[w] = k.get(w, -1) + 1; key.append((k[w], -sims[qi][i]))
            pos = {int(cand[j]): r for r, j in enumerate(sorted(range(len(cand)), key=lambda j: key[j]))}
        for wid in rel:
            rel_tot[mode] += 1
            ents = [x["n"] for x in I if x["wid"] == wid and x["n"] in pos]
            p = rr.predict([(q, I[i]["doc"]) for i in ents], batch_size=16, activation_fn=torch.nn.Sigmoid(),
                           show_progress_bar=False) if ents else []
            ok = sorted(pos[i] for i, s in zip(ents, p) if s >= .10)
            r = ok[0] if ok else None
            ranks.append((mode, q[:60], wid, r, len(cand)))
            for s in STEPS:
                found[mode][s] += r is not None and r < s
    pfx = pfx + ("_window_first" if WF else "")
    out[pfx] = {"entries": len(I), "candidates_median": int(np.median(ncand)), "candidates_max": int(max(ncand)),
                "queries_over_384": sum(n > 384 for n in ncand), "queries": len(ncand),
                **{m: {("all" if s == 10 ** 9 else f"first {s}"): f"{found[m][s]}/{rel_tot[m]}" for s in STEPS} for m in found},
                "lost_to_budget_384": [x for x in ranks if x[3] is not None and x[3] >= 384],
                "not_found": [x for x in ranks if x[3] is None]}
    print(pfx, json.dumps({k: v for k, v in out[pfx].items() if k not in ("lost_to_budget_384", "not_found")}), round(time.time() - t), "s", flush=True)
    for x in out[pfx]["lost_to_budget_384"]:
        print("   past 384:", x)
    for x in out[pfx]["not_found"]:
        print("   never found:", x)
json.dump(out, open("/home/mediaplanet/.cache/five_min_cards/rr_budget.json", "w"), indent=1)
