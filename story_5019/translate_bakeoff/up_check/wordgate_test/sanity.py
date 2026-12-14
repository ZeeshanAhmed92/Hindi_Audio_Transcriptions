"""A must equal the 20 Nov 'off' rows and B the 20 Nov 'forms' rows (same index, same engine code) on S1; C/D never drop an A row."""
import json, statistics
W = "/home/mediaplanet/.cache/translate_bakeoff/up_check/wordforms_test"
old = {**json.load(open(f"{W}/results.json")), **json.load(open(f"{W}/results2.json"))}
R = json.load(open("results.json"))
def m(rows): return {r["id"]: (r["tab"], r["level"]) for r in rows}
for a, b in (("A", "off"), ("B", "forms")):
    diff = [q for q in old if q in R and m(R[q][a]["rows"]) != m(old[q][b]["rows"])]
    print(f"{a} vs 20 Nov {b}: {len(old) - len(diff)}/{len(old)} questions identical", diff[:5])
for s in ("C", "D"):
    lost = [(q, i) for q, d in R.items() for i in m(d["A"]["rows"]) if i not in m(d[s]["rows"])]
    print(f"{s}: rows of A missing in {s}: {len(lost)}", lost[:5])
for s in "ABCD":
    t = [d[s]["secs"] for d in R.values()]
    print(f"{s}: median {statistics.median(t)} s, mean {statistics.mean(t):.2f}, max {max(t)}")
