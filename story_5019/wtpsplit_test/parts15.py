"""<index dir>/parts.json: for every story (meta order) its parts = [char start, char end, start_sec, end_sec] (the
30-s chunks the story text came from, with their time in the slot), the re-translated chunks' new English included.
   python parts15.py <index dir>"""
import json, os, sys, collections
W = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, W)
from align15 import align, seg_data
D = sys.argv[1]; meta = json.load(open(f"{D}/meta.json"))
R = json.load(open(f"{W}/s15/retrans.json"))
EN, TM = seg_data(en_override={u["seg"]: " ".join(u["new"].split()) for k, u in R.items() if k.startswith("chunk:")})
out, c = [], collections.Counter()
for m in meta:
    P = align(m, EN); t = m["text"]
    ok = "".join(t[a:b] for g, a, b, h in P) == t and all(t[a:b].strip() for g, a, b, h in P)
    tm = [TM[g] for g, a, b, h in P]
    ok = ok and all(m["start_sec"] - 1 <= x <= y <= m["end_sec"] + 1 for x, y in tm) and all(p[0] <= q[0] for p, q in zip(tm, tm[1:]))
    c["ok" if ok else "BAD"] += 1
    for g, a, b, h in P: c[h] += 1
    out.append([[a, b, round(x, 2), round(y, 2)] for (g, a, b, h), (x, y) in zip(P, tm)] if ok else [])
json.dump(out, open(f"{D}/parts.json", "w"))
print(dict(c), "parts per story: mean %.1f" % (sum(len(x) for x in out) / len(out)))
