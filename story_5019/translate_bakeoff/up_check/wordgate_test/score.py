"""Score PLAN.txt PART 1 from results.json + my labels (labels_part1.txt by read.txt block, KNOWN keys for Hindu vote)."""
import json, re, collections
RES = json.load(open("results.json"))
blocks = re.findall(r"^\[(\d+)\] (\S+) Q='(.*?)' (\S+) .*?(?:\| KNOWN (\w+))?$", open("read.txt").read(), re.M)
lab = {int(l.split()[0]): l.split()[1] for l in open("labels_part1.txt") if l[:1].isdigit()}
L = {}
for n, s, q, sid, known in blocks:
    L[(q, sid)] = {"good": "g", "borderline": "b", "junk": "j"}[known] if known else lab[int(n)]
def m(rows): return {r["id"]: (r["tab"], r["level"]) for r in rows}
T = collections.defaultdict(collections.Counter)
for q, d in RES.items():
    a = m(d["A"]["rows"])
    for s in "BCD":
        c = m(d[s]["rows"])
        for i, v in c.items():
            if i not in a: T[(d["set"], s, "added")][L[(q, i)]] += 1
            elif a[i][0] != v[0]: T[(d["set"], s, f"moved {a[i][0]}->{v[0]}")][L[(q, i)]] += 1
for k in sorted(T): print(k, dict(T[k]))
for s in "BCD":
    for grp in (("S2", "S3"), ("S1",)):
        c = sum((T[(g, s, "added")] for g in grp), collections.Counter())
        print(f"{s} {'+'.join(grp)} added: good {c['g']} border {c['b']} junk {c['j']}")
# Hindu vote: the 27 on-topic misses of 20 Nov
R = "/home/mediaplanet/.cache/translate_bakeoff/up_check/recall_check_nov20"
ids = re.findall(r"^## (\S+)", open(f"{R}/hv_missed.txt").read(), re.M)
ON = {1, 2, 5, 6, 9, 15, 16, 17, 18, 19, 22, 23, 24, 27, 28, 29, 31, 33, 34, 36, 37, 39, 40, 42, 43, 44, 48}
on = [ids[n - 1] for n in sorted(ON)]; bd = [ids[n - 1] for n in range(1, 49) if n not in ON and n not in (8, 32)]
hv = RES["Stories on hindu vote"]
for s in "ABCD":
    got = m(hv[s]["rows"])
    print(f"hindu vote {s}: rows {len(got)}; of the 27 on-topic misses found {sum(i in got for i in on)}"
          f" (direct {sum(got.get(i, ('',))[0] == 'direct' for i in on)}); borderline misses found {sum(i in got for i in bd)}/19")
missing = [i for i in on if i not in m(hv["C"]["rows"])]
mw = json.load(open(f"{R}/miss_words.json")); ms = json.load(open(f"{R}/miss_scores.json"))["hindu vote"]
for i in missing: print("   C still misses", i, mw[i]["word_step_why"], "sim", ms[i]["sim"])
