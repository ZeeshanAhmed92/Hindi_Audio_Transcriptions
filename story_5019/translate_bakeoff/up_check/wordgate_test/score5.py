"""Score PLAN4.txt from results4.json + read5_pairs.json + labels5.txt (my reading) + the 20-21 Nov keys."""
import collections, json, re, statistics
from keys2 import keys
K, _ = keys()
RP = json.load(open("read5_pairs.json")); P, SIDES = RP["pairs"], RP["sides"]
lab = {int(m.group(1)): m.group(2) for l in open("labels5.txt") for m in [re.match(r"^(\d+)\s+([gbj])\b", l)] if m}
RES = json.load(open("results4.json"))
def side(s, q, sd):
    v = SIDES.get(f"{s}|{q}|{sd}"); c = collections.Counter()
    if not v: return c
    for i in v["ids"]:
        if (q, i) in K: c[K[(q, i)]] += 1
    rc = collections.Counter(lab.get(P[f"{q}|{i}"]["n"]) for i in v["listed"])
    f = v["unread_total"] / len(v["listed"]) if v["listed"] else 0
    for x, n in rc.items(): c[x] += n * f
    return c
for s in ("RW", "RF"):
    for grp, sets in (("topic 182", {"S1", "S2", "S3", "S4", "S5", "S6", "IN"}), ("S7 names", {"S7"}), ("AD (seen)", {"AD"})):
        e, l, nq = collections.Counter(), collections.Counter(), 0
        for q, d in RES.items():
            if d["set"] not in sets: continue
            ce, cl = side(s, q, "enter"), side(s, q, "leave"); e += ce; l += cl; nq += bool(ce or cl)
        dg, dj = e["g"] - l["g"], e["j"] - l["j"]
        print(f"{s} {grp:10}: questions changed {nq:2} | enter Direct good {e['g']:.0f} border {e['b']:.0f} junk {e['j']:.0f} | "
              f"leave good {l['g']:.0f} border {l['b']:.0f} junk {l['j']:.0f} | dGood {dg:+.0f} dJunk {dj:+.0f} dGood-dJunk {dg - dj:+.0f}")
for s in ("LC", "RW", "RF"):
    xs = [d[s]["secs"] for d in RES.values()]
    print(f"{s} median s/search {statistics.median(xs):.2f}  mean {statistics.mean(xs):.2f}  max {max(xs):.1f}")
print("gated out by the .30 similarity gate (RW, stories):", sum((d["RW"]["words"] or {}).get("gated_out", 0) - (d["LC"]["words"] or {}).get("gated_out", 0) for d in RES.values()))
print("unlabelled listed:", sum(1 for k, v in SIDES.items() for i in v["listed"] if lab.get(P[f"{k.split('|')[1]}|{i}"]["n"]) is None))
