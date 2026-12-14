"""Gate for the 31B context-line index (window13.sh). Compares <new index> with the live mix index_ctx_31b:
  * same stories in the same order; unchanged slots: meta identical; 31B slots: only tone / category / context added;
  * every passage whose text did not change gets its vector copied EXACTLY from index_ctx_31b (by story, passage no.);
  * >= 95% of the 31B news stories have a tone, else exit 1 (the window then keeps the current index live).
   python verify13.py <new index dir>"""
import json, os, sys, collections
import numpy as np
W = os.path.dirname(os.path.abspath(__file__)); MIX = os.path.expanduser("~/.cache/translate_bakeoff/clips_nov14/stories/index_ctx_31b")
NEW = sys.argv[1]; SEG = {int(f[:-5]) for f in os.listdir(f"{W}/s14/seg") if f.endswith(".json")}


def rows(d):
    meta, pas = json.load(open(f"{d}/meta.json")), json.load(open(f"{d}/passages.json")); r, c = {}, collections.Counter()
    for j, p in enumerate(pas):
        sid = meta[p[0]]["id"]; r[(sid, c[sid])] = (j, p); c[sid] += 1
    return meta, pas, r


ma, pa, ra = rows(MIX); mn, pn, rn = rows(NEW); bad = []
if [m["id"] for m in ma] != [m["id"] for m in mn]: bad.append("story list differs")
for a, b in zip(ma, mn):
    if a["slot"] not in SEG:
        if a != b: bad.append(f"unchanged story differs {a['id']}")
    elif {k: v for k, v in a.items() if k not in ("tone", "category", "context")} != {k: v for k, v in b.items() if k not in ("tone", "category", "context")}:
        bad.append(f"31B story text/time differs {a['id']}")
n31 = [b for b in mn if b["slot"] in SEG and b["type"] == "news" and b["text"].strip()]
tone, cat, ctx = (sum(bool(b[k]) for b in n31) for k in ("tone", "category", "context"))
va = {k: v for k, v in np.load(f"{MIX}/vecs.npz").items()}; vn = {k: v.copy() for k, v in np.load(f"{NEW}/vecs.npz").items()}
same = changed = 0; maxd = 0.0; chg_not31 = 0
for key, (j, p) in rn.items():
    q = ra.get(key)
    if q and q[1][1] == p[1] and q[1][2] == p[2]:
        for k in vn:
            maxd = max(maxd, float(np.abs(vn[k][j] - va[k][q[0]]).max())); vn[k][j] = va[k][q[0]]
        same += 1
    else:
        changed += 1; chg_not31 += mn[p[0]]["slot"] not in SEG
if chg_not31: bad.append(f"{chg_not31} changed passages outside the 31B slots")
print(f"stories {len(mn)} (mix {len(ma)}); passages {len(pn)}: unchanged {same} (copied exactly, max diff {maxd:.2e}), new {changed}")
print(f"31B news {len(n31)}: tone {tone} ({tone / max(1, len(n31)):.1%}), category {cat}, context line {ctx} ({ctx / max(1, len(n31)):.1%})")
print("tones:", dict(collections.Counter(b["tone"] for b in n31)))
if tone < 0.95 * len(n31): bad.append("tone on < 95% of the 31B news stories")
if bad: print("GATE FAIL:", bad[:10]); sys.exit(1)
np.savez(f"{NEW}/vecs.tmp.npz", **vn); os.replace(f"{NEW}/vecs.tmp.npz", f"{NEW}/vecs.npz"); print("GATE OK")
