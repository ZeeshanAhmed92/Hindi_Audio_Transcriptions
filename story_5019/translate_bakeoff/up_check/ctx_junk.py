"""Junk rate with vs without context lines (user 2026-11-16: "which is giving better results free from junk"). No LLM:
same engine steps as ctx_eval.py on both indexes; per tab (Match / Lower) the stories shown by BOTH, ONLY old, ONLY new;
random samples of each mixed and shuffled into one blind list (story text only, no score, no context line, no group) for
reading; key kept apart.   CUDA_VISIBLE_DEVICES=1 PYTHONUTF8=1 python ctx_junk.py  -> junk/blind.txt, junk/key.json"""
import json, random, sys
import numpy as np
sys.argv = ["x"]; src = open("ctx_eval.py").read()
exec(src[:src.index("IX = {}")])                      # imports, QS, cuts, query vectors, reranker, search()
IX = {}
for name, d in (("old", f"{S}/index"), ("new", f"{S}/index_ctx")):
    pas = json.load(open(f"{d}/passages.json", encoding="utf-8")); V = np.load(f"{d}/vecs.npz")
    IX[name] = {"pas": pas, "pst": np.array([p[0] for p in pas]), "v": {k: V[k] for k in cs.SPEC}}
meta = json.load(open(f"{S}/index_ctx/meta.json", encoding="utf-8"))
band = lambda b, s: "M" if b.get(s, -1) >= HI else "L" if b.get(s, -1) >= LO else None
G = {f"{t}_{g}": [] for t in "ML" for g in ("both", "old", "new")}
for n, q in enumerate(QS):
    o, _ = search(IX["old"], n); w, _ = search(IX["new"], n)
    for s in set(o) | set(w):
        bo, bn = band(o, s), band(w, s)
        for t in "ML":
            if bo == t and bn == t: G[f"{t}_both"].append((q, s))
            elif bo == t: G[f"{t}_old"].append((q, s))
            elif bn == t: G[f"{t}_new"].append((q, s))
print({k: len(v) for k, v in G.items()}, flush=True)
SZ = {"M_both": 40, "M_old": 50, "M_new": 50, "L_both": 25, "L_old": 30, "L_new": 30}
random.seed(1611); items = []
for k, v in G.items():
    for q, s in random.sample(v, min(SZ[k], len(v))): items.append({"g": k, "q": q, "s": int(s)})
random.shuffle(items)
key = {"sizes": {k: len(v) for k, v in G.items()}, "items": []}
with open("junk/blind.txt", "w", encoding="utf-8") as f:
    for i, it in enumerate(items):
        m = meta[it["s"]]; w = m["text"].split()
        f.write(f"#{i} Q: {it['q']}\n   ({len(w)} words) {' '.join(w[:90])}{' ...' if len(w) > 90 else ''}\n")
        key["items"].append({**it, "i": i, "id": m["id"]})
json.dump(key, open("junk/key.json", "w"))
print(len(items), "items written")
