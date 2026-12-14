"""Post-hoc LC / LN (PLAN2.txt addendum): changed Direct rows vs A, labels from keys + labels2.json; unlabelled rows -> read3.txt."""
import collections, json, statistics, sys
sys.path.insert(0, "."); from keys2 import keys
from read2 import snip, meta                          # noqa (read2 rebuilds read2.txt on import: same pairs, same result)
K, on27 = keys(); LAB = json.load(open("labels2.json"))
RES = json.load(open("results2_base.json"))
for q, d in json.load(open("results2_large.json")).items(): RES[q]["L"] = d["L"]
for q, d in json.load(open("results2_largeCN.json")).items(): RES[q]["LC"], RES[q]["LN"] = d["C"], d["N"]
def direct(rows): return {r["id"] for r in rows if r["tab"] == "direct"}
def lab(q, i): return K.get((q, i)) or (LAB.get(f"{q}|{i}") or [None])[0]
todo, T = [], {}
for s in ("C", "N", "L", "LC", "LN"):
    for grp in ("S5", "IN"):
        e, l = collections.Counter(), collections.Counter()
        for q, d in RES.items():
            if d["set"] != grp: continue
            a, x = direct(d["A"]["rows"]), direct(d[s]["rows"])
            for c, ids in ((e, x - a), (l, a - x)):
                for i in ids:
                    y = lab(q, i)
                    if y is None and (q, i) not in todo: todo.append((q, i))
                    c[y or "?"] += 1
        T[(s, grp)] = (e, l)
        print(f"{s:2} {grp}: enter good {e['g']} border {e['b']} junk {e['j']} ? {e['?']} | leave good {l['g']} border {l['b']} junk {l['j']} ? {l['?']}"
              f" | dGood {e['g'] - l['g']:+} dJunk {e['j'] - l['j']:+}")
hv = RES["Stories on hindu vote"]
for s in ("A", "C", "N", "L", "LC", "LN"):
    dr = direct(hv[s]["rows"]); print(f"hindu vote {s}: 27 misses in Direct {sum(i in dr for i in on27)}; Direct {len(dr)}")
for s in ("A", "C", "N", "L", "LC", "LN"):
    xs = [d[s]["secs"] for d in RES.values()]; print(f"{s} median {statistics.median(xs):.1f} s, max {max(xs):.1f} s")
w = []
for n, (q, i) in enumerate(todo, 1):
    s = meta[i]; w += [f"[{n}] Q={q!r} {i} {s['channel'][:14]} {s['start'][11:16]} {len(s['text'].split())}w | " +
                       " ".join(f"{x}:{next((r['tab'] + '/' + r['level'] for r in RES[q][x]['rows'] if r['id'] == i), '-')}" for x in ("A", "L", "LC", "LN")),
                       "    CTX: " + (s.get("context") or "-"), "    START: " + " ".join(s["text"].split()[:40]), "    WORDS: " + snip(s["text"], q)]
open("read3.txt", "w").write("\n".join(w) + "\n"); json.dump([f"{q}|{i}" for q, i in todo], open("read3_pairs.json", "w"))
print(len(todo), "unlabelled rows -> read3.txt")
