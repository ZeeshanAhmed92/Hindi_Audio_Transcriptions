"""Score PLAN2.txt from results2_*.json + labels2.txt (my reading, by read2.txt block) + the 20-21 Nov keys."""
import collections, json, re, statistics
from keys2 import keys
K, on27 = keys()
RP = json.load(open("read2_pairs.json")); P, SIDES = RP["pairs"], RP["sides"]
lab = {}
for l in open("labels2.txt"):
    m = re.match(r"^(\d+)\s+([gbj])\b", l)
    if m: lab[int(m.group(1))] = m.group(2)
def label(q, i):
    if (q, i) in K: return K[(q, i)]
    p = P.get(f"{q}|{i}"); return lab.get(p["n"]) if p else None
RES = json.load(open("results2_base.json"))
try:
    for q, d in json.load(open("results2_large.json")).items(): RES[q]["L"] = d["L"]
except FileNotFoundError: pass
def side_counts(s, q, side):
    v = SIDES.get(f"{s}|{q}|{side}")
    if not v: return collections.Counter(), 0
    c = collections.Counter(); unk = 0
    known = [i for i in v["ids"] if (q, i) in K]; listed = v["listed"]
    for i in known: c[K[(q, i)]] += 1
    rc = collections.Counter(label(q, i) for i in listed)
    if None in rc: unk = rc.pop(None)
    f = v["unread_total"] / len(listed) if listed else 0
    for x, n in rc.items(): c[x] += n * f
    return c, unk
T, missing = {}, 0
for s in ("C", "N", "L"):
    for grp in ("S5", "IN"):
        tot = {"enter": collections.Counter(), "leave": collections.Counter()}
        for q, d in RES.items():
            if d["set"] != grp or s not in d: continue
            for side in tot:
                c, u = side_counts(s, q, side); tot[side] += c; missing += u
        T[(s, grp)] = tot
for s in ("C", "N", "L"):
    for grp in ("S5", "IN"):
        e, l = T[(s, grp)]["enter"], T[(s, grp)]["leave"]
        dg, dj = e["g"] - l["g"], e["j"] - l["j"]
        print(f"{s} {grp}: enter Direct good {e['g']:.0f} border {e['b']:.0f} junk {e['j']:.0f} | leave Direct good {l['g']:.0f} "
              f"border {l['b']:.0f} junk {l['j']:.0f} | dGood {dg:+.0f} dJunk {dj:+.0f} dGood-dJunk {dg - dj:+.0f}")
for q in ("Stories on hindu vote", "Stories on under 19 Asia cup"):
    for s in ("C", "N", "L"):
        e, _ = side_counts(s, q, "enter"); l, _ = side_counts(s, q, "leave")
        print(f"  {q[11:]} {s}: dGood {e['g'] - l['g']:+.0f} junk entering {e['j']:.0f} leaving {l['j']:.0f}")
hv = RES["Stories on hindu vote"]
for s in "ACNL":
    if s in hv:
        dr = {r["id"] for r in hv[s]["rows"] if r["tab"] == "direct"}
        print(f"hindu vote {s}: 27 on-topic misses in Direct {sum(i in dr for i in on27)}")
for s in "ACNL":
    xs = [d[s]["secs"] for d in RES.values() if s in d]
    if xs: print(f"{s} median s/search (both tabs) {statistics.median(xs):.1f}, mean {statistics.mean(xs):.1f}, max {max(xs):.1f}")
ctx = collections.Counter()
for q, d in RES.items():
    a = {r["id"] for r in d["A"]["rows"] if r["tab"] == "context"}
    for s in ("C", "N", "L"):
        if s in d:
            x = {r["id"] for r in d[s]["rows"] if r["tab"] == "context"}; dx = {r["id"] for r in d[s]["rows"]}
            ctx[(s, "related-only new")] += len(x - a - {r["id"] for r in d["A"]["rows"]})
            ctx[(s, "gone from both tabs")] += len({r["id"] for r in d["A"]["rows"]} - dx)
print(dict(ctx)); print("unlabelled listed pairs:", missing)
