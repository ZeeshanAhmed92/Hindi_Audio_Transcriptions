"""Score PLAN6: KW vs LC on Direct, labels from common7.known + labels7.txt."""
import collections, json, re, statistics
from common7 import known, ON27, LC, direct
RP = json.load(open("read7_pairs.json")); P7, SIDES = RP["pairs"], RP["sides"]
L7 = {int(m.group(1)): m.group(2) for l in open("labels7.txt") for m in [re.match(r"^(\d+)\s+([gbj])\b", l)] if m}
R = json.load(open("results6.json"))
def lab(q, i):
    k = known(q, i)
    if k: return k
    p = P7.get(f"{q}|{i}"); return L7.get(p["n"]) if p else None
def side(q, sd):
    v = SIDES.get(f"{q}|{sd}"); c = collections.Counter()
    if not v: return c
    for i in v["ids"]:
        if i not in v["listed"]: c[lab(q, i)] += 1
    rc = collections.Counter(lab(q, i) for i in v["listed"]); f = v["unread_total"] / len(v["listed"]) if v["listed"] else 0
    for x, k in rc.items(): c[x] += k * f
    return c
res = {}
for grp, sets in (("topic S5+S6+IN", {"S5", "S6", "IN"}), ("names S7", {"S7"}), ("AD", {"AD"})):
    e, l = collections.Counter(), collections.Counter()
    for q, d in R.items():
        if d.get("set") in sets: e += side(q, "enter"); l += side(q, "leave")
    dg, dj = e["g"] - l["g"], e["j"] - l["j"]; res[grp] = (dg, dj, e, l)
    print(f"{grp:15}: enter good {e['g']:.1f} border {e['b']:.1f} junk {e['j']:.1f} | leave good {l['g']:.1f} border {l['b']:.1f} junk {l['j']:.1f} "
          f"| dGood {dg:+.1f} dJunk {dj:+.1f} dGood-dJunk {dg - dj:+.1f} | unlabelled {e[None] + l[None]:.0f}")
AD7 = "356759519_104 357965997_001 357824021_048 357824320_061 357966065_004 357203336_034 357823856_071".split()
miss5 = "357823955_054 357824454_041 357965586_019 357965586_033 357967016_067".split()
adq, hvq = "anything on rahul dravid son anvay dravid", "Stories on hindu vote"
ad, adl = direct(R[adq]["KW"]["rows"]), direct(LC[adq]["LC"]["rows"]); hv, hvl = direct(R[hvq]["KW"]["rows"]), direct(LC[hvq]["LC"]["rows"])
print("AD Anvay stories in Direct: KW", sum(i in ad for i in AD7), "LC", sum(i in adl for i in AD7), "of 7")
print("Hindu vote: 27-key on-topic in Direct KW", sum(i in hv for i in ON27), "LC", sum(i in hvl for i in ON27), "| LC-missed 5 in KW Direct", sum(i in hv for i in miss5))
errs = [q for q, d in R.items() if d.get("KW", {}).get("error") or "rows" not in d.get("KW", {})]
print("errors:", len(errs), errs[:5])
kws = [d["KW"]["keywords"]["secs"] for d in R.values() if (d.get("KW") or {}).get("keywords")]
tot = [d["KW"]["secs"] for d in R.values() if "secs" in d.get("KW", {})]; lc0 = [d["LC0"]["secs"] for d in R.values() if "LC0" in d]
print(f"seconds: keyword step median {statistics.median(kws):.1f} p90 {sorted(kws)[int(.9 * len(kws))]:.1f} max {max(kws):.1f}; KW search median {statistics.median(tot):.1f} max {max(tot):.1f}; "
      f"LC re-timed (sanity Qs) {lc0}")
ad_ = [d["KW"]["keywords"] for d in R.values() if (d.get("KW") or {}).get("keywords")]
print("keyword step: stories median", statistics.median(a["stories"] for a in ad_), "passages median", statistics.median(a["passages_read"] for a in ad_),
      "| rows added", sum(a["added"] for a in ad_), "of which Direct", sum(a["added_direct"] for a in ad_))
t, nm = res["topic S5+S6+IN"], res["names S7"]
r1 = t[0] - t[1] > 0 and t[2]["j"] <= t[2]["g"]; r2 = nm[0] - nm[1] >= 0
r3 = sum(i in hv for i in ON27) >= 22 and sum(i in ad for i in AD7) >= sum(i in adl for i in AD7); r4 = not errs
print("PASS rules:", {"1 topic": r1, "2 names": r2, "3 known misses": r3, "4 no errors": r4}, "->", "PASS" if all((r1, r2, r3, r4)) else "FAIL")
