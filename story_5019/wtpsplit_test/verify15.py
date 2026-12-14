"""Gate for the loop-fix index (2026-11-28). <new index> vs the live index_ctx_31b_ctx:
  * same stories, same order; meta identical except "text" of the patched stories (s15/patched.json), which must equal
    the patched text; * every passage whose text did not change gets its vector copied EXACTLY from the live index (by
  story id, passage no.) -> vecs.npz rewritten; changed passages only in patched stories.
   python verify15.py <new index dir>"""
import json, os, sys, collections
import numpy as np
W = os.path.dirname(os.path.abspath(__file__)); LIVE = os.path.expanduser("~/.cache/translate_bakeoff/clips_nov14/stories/index_ctx_31b_ctx")
NEW = sys.argv[1]; P = json.load(open(f"{W}/s15/patched.json")); bad = []


def rows(d):
    meta, pas = json.load(open(f"{d}/meta.json")), json.load(open(f"{d}/passages.json")); r, c = {}, collections.Counter()
    for j, p in enumerate(pas):
        sid = meta[p[0]]["id"]; r[(sid, c[sid])] = (j, p); c[sid] += 1
    return meta, pas, r


ma, pa, ra = rows(LIVE); mn, pn, rn = rows(NEW)
if [m["id"] for m in ma] != [m["id"] for m in mn]: bad.append("story list differs")
for a, b in zip(ma, mn):
    if a["id"] in P:
        if b["text"] != P[a["id"]]["new"]: bad.append(f"patched text not in index {a['id']}")
        if {k: v for k, v in a.items() if k != "text"} != {k: v for k, v in b.items() if k != "text"}: bad.append(f"meta differs {a['id']}")
    elif a != b: bad.append(f"unpatched story differs {a['id']}")
va = {k: v for k, v in np.load(f"{LIVE}/vecs.npz").items()}; vn = {k: v.copy() for k, v in np.load(f"{NEW}/vecs.npz").items()}
same = changed = outside = 0; maxd = 0.0
for key, (j, p) in rn.items():
    q = ra.get(key)
    if q and q[1][1] == p[1] and q[1][2] == p[2]:
        for k in vn:
            maxd = max(maxd, float(np.abs(vn[k][j] - va[k][q[0]]).max())); vn[k][j] = va[k][q[0]]
        same += 1
    else:
        changed += 1; outside += key[0] not in P
if outside: bad.append(f"{outside} changed passages outside the patched stories")
print(f"stories {len(mn)}; passages {len(pn)} (live {len(pa)}): unchanged {same} (copied exactly, max diff {maxd:.2e}), new {changed}; patched stories {len(P)}")
if bad: print("FAIL:", bad[:10]); sys.exit(1)
np.savez(f"{NEW}/vecs.npz", **vn); print("PASS: vectors of unchanged passages copied exactly")
