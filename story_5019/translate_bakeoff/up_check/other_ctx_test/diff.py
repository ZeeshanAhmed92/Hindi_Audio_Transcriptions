"""Every row that differs between :5014 (old) and :5015 (new) -> read.txt, for labelling by reading (no LLM)."""
import json, collections
S = "/home/mediaplanet/.cache/translate_bakeoff/clips_nov14/stories"
meta = {m["id"]: m for m in json.load(open(f"{S}/index_ctx_other/meta.json"))}
R = json.load(open("results.json")); out = []; tot = collections.Counter()
for q, d in R.items():
    o = {r["id"]: r for r in d["old"]["rows"]}; n = {r["id"]: r for r in d["new"]["rows"]}
    add = [i for i in n if i not in o]; lost = [i for i in o if i not in n]
    moved = [i for i in n if i in o and (n[i]["tab"], n[i]["level"]) != (o[i]["tab"], o[i]["level"])]
    tot[d["batch"] + " add"] += len(add); tot[d["batch"] + " lost"] += len(lost); tot[d["batch"] + " moved"] += len(moved)
    if not (add or lost or moved): continue
    out.append(f"\n######## [{d['batch']}] {q}   old {len(o)}  new {len(n)}   +{len(add)} -{len(lost)} ~{len(moved)}")
    for kind, ids, src in (("ADD", add, n), ("LOST", lost, o), ("MOVED", moved, n)):
        for i in ids:
            m = meta[i]; r = src[i]
            extra = f" (was {o[i]['tab']}/{o[i]['level']})" if kind == "MOVED" else ""
            out.append(f"{kind:5} {i} {m['channel']} {m['start'][11:16]} {m['type']:5} {len(m['text'].split()):3}w  {r['tab']}/{r['level']} p={r['p']}{extra}")
            out.append(f"      CTX: {m['context'] or '-'}")
            out.append(f"      {' '.join(m['text'].split()[:70])}")
open("read.txt", "w").write("\n".join(out) + "\n")
print(dict(tot))
