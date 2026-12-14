"""Read-only preview for the user (2026-11-16: "i actually want results either which are direct related to query or
related in context wise; then will decide to keep old stories or go with context lines"). 31 test questions, the :5014
engine steps (similarity >= .30, best 4,000, 256-block stop, mxbai Match .56 / Lower .33), no LLM, no verdict column.
NEW (stories + context lines), each story in ONE group:
  Direct          - the story's own text, without the context line, passes the reranker (>= Lower cut)
  Related by context - passes only with the context line
  Your words      - every word of the question in the story's OWN text (not the line), reranker below Match
OLD (stories as before): Match / Lower / Your words, and the stories the context lines drop.
-> ctx_preview.json (then make_ctx_preview_xlsx.py)"""
import json, sys
import numpy as np, torch
src = open("ctx_eval.py").read(); exec(src[:src.index("IX = {}")])
sys.path.insert(0, "/home/mediaplanet/.cache/translate_bakeoff"); import story_query as sq
WORD_CAP = 1500
IX = {}
for name, d in (("old", f"{S}/index"), ("new", f"{S}/index_ctx")):
    pas = json.load(open(f"{d}/passages.json", encoding="utf-8")); V = np.load(f"{d}/vecs.npz")
    IX[name] = {"pas": pas, "pst": np.array([p[0] for p in pas]), "v": {k: V[k] for k in cs.SPEC}}
IX["old"]["wn"] = sq.WordNet(IX["old"]["pas"])
IX["new"]["wn"] = sq.WordNet([[p[0], p[2]] for p in IX["new"]["pas"]])      # story's own words only
BYS = {}
for i, p in enumerate(IX["new"]["pas"]): BYS.setdefault(int(p[0]), []).append(i)


def score(pairs):
    if not pairs: return []
    order = sorted(range(len(pairs)), key=lambda k: len(pairs[k][1])); out = [0.0] * len(pairs)
    for b0 in range(0, len(order), 256):
        blk = order[b0:b0 + 256]
        with torch.inference_mode():
            ps = np.ravel(rr.predict([pairs[k] for k in blk], batch_size=32, activation_fn=torch.nn.Sigmoid(), show_progress_bar=False))
        for k, x in zip(blk, ps): out[k] = float(x)
    return out


def words_tab(ix, n, q, best):
    PAS, PST = ix["pas"], ix["pst"]; matched = {s for s, x in best.items() if x >= HI}
    hits, _ = ix["wn"].passages(q); hs = {int(PST[i]) for i in hits}
    sim = sum(ix["v"][k] @ QV[k][n] for k in cs.SPEC) / len(cs.SPEC)
    todo = sorted([i for i in hits if int(PST[i]) not in matched], key=lambda i: -sim[i])[:WORD_CAP]
    wb = {}
    for i, x in zip(todo, score([(q, PAS[i][1]) for i in todo])): wb[int(PST[i])] = max(wb.get(int(PST[i]), -1), x)
    tab, up = {}, {}
    for s in hs - matched:
        x = max(wb.get(s, -1), best.get(s, -1))
        if x < 0: continue
        (up if x >= HI else tab)[s] = x
    return tab, up                                     # up = word stories the reranker lifts to Match


out = {}
for n, q in enumerate(QS):
    bo, _ = search(IX["old"], n); bn, _ = search(IX["new"], n)
    ow, oup = words_tab(IX["old"], n, q, bo); nw, nup = words_tab(IX["new"], n, q, bn)
    old = {}
    for s, x in bo.items():
        if x >= HI: old[s] = ("Match", x)
        elif x >= LO: old[s] = ("Lower", x)
    for s, x in oup.items(): old[s] = ("Match", x)
    for s, x in ow.items(): old[s] = ("Your words", x)
    new = {}
    for s, x in bn.items():
        if x >= HI: new[s] = ["Match", x]
        elif x >= LO: new[s] = ["Lower", x]
    for s, x in nup.items(): new[s] = ["Match", x]
    for s, x in nw.items(): new[s] = ["Your words", x]
    ms = [s for s, v in new.items() if v[0] != "Your words"]
    pairs = [(q, IX["new"]["pas"][i][2]) for s in ms for i in BYS[s]]; owner = [s for s in ms for i in BYS[s]]
    plain = {}
    for s, x in zip(owner, score(pairs)): plain[s] = max(plain.get(s, -1), x)
    rows = []
    for s, (tab, x) in new.items():
        grp = "Your words" if tab == "Your words" else "Direct" if plain[s] >= LO else "Related by context"
        rows.append({"s": int(s), "group": grp, "tab": tab, "with_line": round(x, 3), "without_line": round(plain.get(s, -1), 3) if tab != "Your words" else None,
                     "old": old[s][0] if s in old else "-"})
    dropped = [{"s": int(s), "old": t, "old_score": round(x, 3), "new_score": round(bn.get(s, -1), 3)} for s, (t, x) in old.items() if s not in new]
    out[q] = {"new": rows, "dropped": dropped, "old_counts": {t: sum(v[0] == t for v in old.values()) for t in ("Match", "Lower", "Your words")}}
    c = lambda g, t=None: sum(r["group"] == g and (t is None or r["tab"] == t) for r in rows)
    print(f"{q[:36]:36} OLD M {out[q]['old_counts']['Match']:4} L {out[q]['old_counts']['Lower']:4} W {out[q]['old_counts']['Your words']:3} | NEW direct M {c('Direct','Match'):4} L {c('Direct','Lower'):3}"
          f" | context M {c('Related by context','Match'):4} L {c('Related by context','Lower'):3} | words {c('Your words'):3} | dropped {len(dropped):3}", flush=True)
json.dump(out, open("ctx_preview.json", "w"))
