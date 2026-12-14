"""Why the Your words tab grew with context lines (user 2026-11-16). Word net = story_query.WordNet on passage text; in
index_ctx that text starts with "Context: <12B line>." Per question, old vs new: stories with every word, Your-words tab
(word stories the reranker leaves below Match, as story_engine), and new ones whose words are ONLY in the context line."""
import json, sys
import numpy as np, torch
src = open("ctx_eval.py").read(); exec(src[:src.index("IX = {}")])
sys.path.insert(0, "/home/mediaplanet/.cache/translate_bakeoff"); import story_query as sq
WORD_CAP = 1500
IX = {}
for name, d in (("old", f"{S}/index"), ("new", f"{S}/index_ctx")):
    pas = json.load(open(f"{d}/passages.json", encoding="utf-8")); V = np.load(f"{d}/vecs.npz")
    IX[name] = {"pas": pas, "pst": np.array([p[0] for p in pas]), "v": {k: V[k] for k in cs.SPEC}, "wn": sq.WordNet(pas)}
PLAIN = sq.WordNet([[p[0], p[2]] for p in IX["new"]["pas"]])          # same passages, line removed
meta = json.load(open(f"{S}/index_ctx/meta.json", encoding="utf-8"))
out = {}; T = {"old_hits": 0, "new_hits": 0, "old_tab": 0, "new_tab": 0, "new_tab_ctx_only": 0}
for n, q in enumerate(QS):
    r = {}
    for name in ("old", "new"):
        ix = IX[name]; PAS, PST = ix["pas"], ix["pst"]
        best, _ = search(ix, n); matched = {s for s, x in best.items() if x >= HI}
        hits, _ = ix["wn"].passages(q); hs = {int(PST[i]) for i in hits}
        sim = sum(ix["v"][k] @ QV[k][n] for k in cs.SPEC) / len(cs.SPEC)
        todo = sorted([i for i in hits if int(PST[i]) not in matched], key=lambda i: -sim[i])[:WORD_CAP]; wb = {}
        for b0 in range(0, len(todo), 256):
            blk = todo[b0:b0 + 256]
            with torch.inference_mode():
                ps = np.ravel(rr.predict([(q, PAS[i][1]) for i in blk], batch_size=32, activation_fn=torch.nn.Sigmoid(), show_progress_bar=False))
            for i, x in zip(blk, ps): wb[int(PST[i])] = max(wb.get(int(PST[i]), -1), float(x))
        tab = {s for s in hs - matched if max(wb.get(s, -1), best.get(s, -1)) >= 0 and max(wb.get(s, -1), best.get(s, -1)) < HI}
        r[name] = (hs, tab)
    ph, _ = PLAIN.passages(q); plain_hs = {int(IX["new"]["pst"][i]) for i in ph}
    ctx_only = r["new"][1] - plain_hs
    out[q] = {"old_hits": len(r["old"][0]), "new_hits": len(r["new"][0]), "old_tab": len(r["old"][1]), "new_tab": len(r["new"][1]),
              "new_tab_ctx_only": len(ctx_only), "ctx_only_ids": sorted(ctx_only)}
    for k in T: T[k] += out[q][k]
    x = out[q]; print(f"{q[:38]:38} word stories old {x['old_hits']:4} new {x['new_hits']:4} | Your-words tab old {x['old_tab']:4} new {x['new_tab']:4} (words only in context line {x['new_tab_ctx_only']:4})", flush=True)
print("TOTAL", T); json.dump(out, open("words_tab_check.json", "w"))
import random; random.seed(5)
pool = [(q, s) for q, v in out.items() for s in v["ctx_only_ids"]]
print(f"\n=== Your-words rows whose words are only in the context line: sample of {len(pool)} ===")
for q, s in random.sample(pool, min(15, len(pool))):
    m = meta[s]; print(f"[{q}] CTX: {m.get('context')}\n   STORY: {m['text'][:170]}")
