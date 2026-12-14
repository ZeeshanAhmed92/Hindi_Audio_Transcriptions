"""Score PLAN5 from results4.json (LC) + results5.json (V2) + labels (keys2, labels5, labels6.txt)."""
import collections, json, re, statistics, sys
W = "/home/mediaplanet/.cache/translate_bakeoff/up_check/wordgate_test"; sys.path.insert(0, W)
from keys2 import keys
K, on27 = keys()
P5 = json.load(open(f"{W}/read5_pairs.json"))["pairs"]
L5 = {int(m.group(1)): m.group(2) for l in open(f"{W}/labels5.txt") for m in [re.match(r"^(\d+)\s+([gbj])\b", l)] if m}
RP = json.load(open("read6_pairs.json")); P6, SIDES = RP["pairs"], RP["sides"]
L6 = {int(m.group(1)): m.group(2) for l in open("labels6.txt") for m in [re.match(r"^(\d+)\s+([gbj])\b", l)] if m}
V2 = json.load(open("results5.json")); LC = json.load(open(f"{W}/results4.json"))
def lab(q, i):
    if (q, i) in K: return K[(q, i)]
    p = P5.get(f"{q}|{i}")
    if p and L5.get(p["n"]): return L5[p["n"]]
    p = P6.get(f"{q}|{i}"); return L6.get(p["n"]) if p else None
def side(q, sd):
    v = SIDES.get(f"{q}|{sd}"); c = collections.Counter()
    if not v: return c
    for i in v["ids"]:
        if i not in v["listed"] and lab(q, i): c[lab(q, i)] += 1
    rc = collections.Counter(lab(q, i) for i in v["listed"]); f = v["unread_total"] / len(v["listed"]) if v["listed"] else 0
    for x, n in rc.items(): c[x] += n * f
    return c
res = {}
for grp, sets in (("topic S5+S6+IN", {"S5", "S6", "IN"}), ("names S7", {"S7"}), ("AD", {"AD"})):
    e, l = collections.Counter(), collections.Counter()
    for q, d in V2.items():
        if d.get("set") in sets: e += side(q, "enter"); l += side(q, "leave")
    dg, dj = e["g"] - l["g"], e["j"] - l["j"]; res[grp] = (dg, dj, e, l)
    print(f"{grp:15}: enter good {e['g']:.0f} border {e['b']:.0f} junk {e['j']:.0f} | leave good {l['g']:.0f} border {l['b']:.0f} junk {l['j']:.0f} "
          f"| dGood {dg:+.0f} dJunk {dj:+.0f} dGood-dJunk {dg - dj:+.0f} | unlabelled {e[None] + l[None]:.0f}")
par = lambda i: i.split(".")[0]
dset = lambda q: {par(r["id"]) for r in V2[q].get("rows", []) if r["tab"] == "direct"}
AD7 = "356759519_104 357965997_001 357824021_048 357824320_061 357966065_004 357203336_034 357823856_071".split()
ad = dset("anything on rahul dravid son anvay dravid"); hv = dset("Stories on hindu vote")
miss5 = "357823955_054 357824454_041 357965586_019 357965586_033 357967016_067".split()
print("AD: Anvay stories in Direct", sum(i in ad for i in AD7), "of 7", [i for i in AD7 if i in ad])
print("Hindu vote: LC-missed in Direct", sum(i in hv for i in miss5), "of 5; 27-key on-topic in Direct", sum(i in hv for i in on27), "(LC 22)")
errs = [q for q, d in V2.items() if "error" in d or (d.get("engine") or {}).get("error")]
print("errors:", len(errs), errs[:5])
fr = [((d.get("engine") or {}).get("secs") or {}).get("first_rows") for d in V2.values() if "rows" in d]
tt = [((d.get("engine") or {}).get("secs") or {}).get("total") for d in V2.values() if "rows" in d]
fr = [x for x in fr if x is not None]; tt = [x for x in tt if x is not None]
print(f"seconds: first rows median {statistics.median(fr):.1f} p90 {sorted(fr)[int(.9 * len(fr))]:.1f}; total median {statistics.median(tt):.1f} p90 {sorted(tt)[int(.9 * len(tt))]:.1f} max {max(tt):.1f}")
nj = [(d.get("engine") or {}).get("not_judged") or 0 for d in V2.values() if "rows" in d]
print("questions hitting the judge cap:", sum(x > 0 for x in nj), "| candidates not judged total", sum(nj))
t = res["topic S5+S6+IN"]; nm = res["names S7"]
r1 = t[0] - t[1] > 0 and t[2]["j"] <= t[2]["g"]; r2 = nm[0] - nm[1] > 0
r3 = sum(i in ad for i in AD7) >= 5 and sum(i in hv for i in miss5) >= 3 and sum(i in hv for i in on27) >= 22; r4 = not errs
print("PASS rules:", {"1 topic": r1, "2 names": r2, "3 known misses": r3, "4 no errors": r4}, "->", "PASS" if all((r1, r2, r3, r4)) else "FAIL")
