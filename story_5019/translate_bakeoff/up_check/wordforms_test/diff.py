import json, sys
meta = {s["id"]: s for s in json.load(open("/home/mediaplanet/.cache/translate_bakeoff/clips_nov14/stories/index_ctx/meta.json"))}
R = json.load(open(sys.argv[1]))
def m(rows): return {r["id"]: (r["tab"], r["level"]) for r in rows}
for q, d in R.items():
    base = m(d["off"]["rows"])
    for name in ("forms", "near", "both"):
        cur = m(d[name]["rows"])
        ch = [(i, base.get(i), cur.get(i)) for i in sorted(set(base) | set(cur)) if base.get(i) != cur.get(i)]
        if not ch: continue
        print(f"== {q} [{name}] {len(ch)} changed")
        for i, a, b in ch:
            s = meta[i]
            print(f"   {i} {s['channel'][:14]:14} {s['start'][11:16]} {str(a):28} -> {str(b):28} | {s['text'][:230]!s}")
