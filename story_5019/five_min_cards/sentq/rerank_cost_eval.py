"""How much reranker work can be cut without losing confirmed results (30 benchmark questions, 4 hours).
Reference = every entry with similarity >= .35 reranked (p >= .05 confirmed; p from card_out2.json, all entries scored).
Ways tested (each reports entries reranked and confirmed WINDOWS kept vs the reference):
  cut .40          only entries >= .40 go to the reranker
  dedupe t         near-identical entries (cosine >= t) reranked once, the decision copied to the group
  best per window  only each window's most similar entry is reranked
  stop after k     rerank in similarity order, 64 at a time, stop after k batches in a row with no confirmation"""
import json, collections, numpy as np
E = json.load(open("emb_out.json")); R = json.load(open("card_out2.json")); I = json.load(open("items_4h.json"))
V = np.load("item_vecs_4h.npz"); X = np.hstack([V["arc"], V["gem"]]) / np.sqrt(2)      # cosine = mean of the two
Q = [q["q"] for q in json.load(open("queries2.json")) if not q.get("neg")]
T = .05
W = lambda i: (I[i]["slot"], I[i]["win"])
agg = collections.defaultdict(lambda: [0, 0, 0])       # name -> [entries reranked, confirmed windows kept, wrong extra]
for k in Q:
    p = {h["item"]: h["p"] for h in R[k]["hits"]}
    c = sorted([(h["sim"], h["item"]) for h in E[k]["hits"] if h["sim"] >= .35], reverse=True)
    items = [i for _, i in c]
    ref = {W(i) for i in items if p.get(i, 0) >= T}
    def add(name, n, kept):
        agg[name][0] += n; agg[name][1] += len(kept & ref); agg[name][2] += len(kept - ref)
    add("all >= .35 (reference)", len(items), ref)
    add("cut .40", sum(s >= .40 for s, _ in c), {W(i) for s, i in c if s >= .40 and p.get(i, 0) >= T})
    for t in (.95, .90, .85):
        reps, dec = [], {}
        for i in items:                                  # greedy: join the first representative this close
            r = next((r for r in reps if X[r] @ X[i] >= t), None)
            if r is None:
                reps.append(i); r = i
            dec[i] = p.get(r, 0) >= T
        add(f"dedupe {t}", len(reps), {W(i) for i in items if dec[i]})
    best = {}
    for s, i in c:
        best.setdefault(W(i), i)
    add("best per window", len(best), {u for u, i in best.items() if p.get(i, 0) >= T})
    for kk in (1, 2, 3):
        n, dry, kept = 0, 0, set()
        for b in range(0, len(items), 64):
            batch = items[b:b + 64]; n += len(batch)
            got = {W(i) for i in batch if p.get(i, 0) >= T}
            kept |= got; dry = 0 if got else dry + 1
            if dry >= kk:
                break
        add(f"stop after {kk} empty batch", n, kept)
ref_n, ref_k = agg["all >= .35 (reference)"][0], agg["all >= .35 (reference)"][1]
print(f"{'way':26s} {'entries reranked':>16s} {'work':>5s} {'confirmed kept':>14s} {'lost':>5s} {'wrong added':>11s}")
for name, (n, kept, extra) in agg.items():
    print(f"{name:26s} {n:16d} {n / ref_n:5.0%} {kept:14d} {1 - kept / ref_k:5.1%} {extra:11d}")
