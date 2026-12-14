"""PLAN4 reading sheet: for each question, stories whose Direct-tab presence differs between LC and RW / RF.
python read5.py [--from N]   -> read5.txt (numbered blocks) + read5_pairs.json (pair -> n, sides with sampling)"""
import hashlib, json, re, sys
sys.path.insert(0, "."); import story_query as sq
from keys2 import keys
K, _ = keys()
D = "/home/mediaplanet/.cache/translate_bakeoff/clips_nov14/stories/index_ctx"
ST = json.load(open(f"{D}/meta.json")); SID = {s["id"]: i for i, s in enumerate(ST)}
PAS = json.load(open(f"{D}/passages.json")); BY = {}
for i, p in enumerate(PAS): BY.setdefault(int(p[0]), []).append(i)
RES = json.load(open("results4.json"))
pairs, sides, out, n = {}, {}, [], 0
md5 = lambda s: hashlib.md5(s.encode()).hexdigest()
for q, d in RES.items():
    if not all(s in d for s in ("LC", "RW", "RF")): continue
    lc = {r["id"] for r in d["LC"]["rows"] if r["tab"] == "direct"}
    for s in ("RW", "RF"):
        x = {r["id"] for r in d[s]["rows"] if r["tab"] == "direct"}
        for side, ids in (("enter", x - lc), ("leave", lc - x)):
            ids = sorted(ids); known = [i for i in ids if (q, i) in K]; rest = [i for i in ids if (q, i) not in K]
            listed = sorted(rest, key=lambda i: md5(f"{q}|{i}"))[:10]
            sides[f"{s}|{q}|{side}"] = {"ids": ids, "listed": listed, "unread_total": len(rest)}
            for i in listed:
                if f"{q}|{i}" in pairs: continue
                n += 1; pairs[f"{q}|{i}"] = {"n": n}
                st = ST[SID[i]]; row = next(r for r in d[s]["rows"] if r["id"] == i)
                info = d[s]["words"].get("rare_info") or {}
                req = [re.sub(r" \(.*", "", w) for w in info.get("required", [])]
                txt = " ".join(PAS[k][2] for k in BY[SID[i]])
                m = next((m for w in req for m in [re.search(r"\b" + re.escape(w), txt, re.I)] if m), None)
                a = max(0, (m.start() if m else 0) - 250)
                out.append(f"## {n} [{d['set']}] Q: {q}\n   {i} {st['channel_name']} {st['start'][11:16]} | {row['level']} p {row['p']:.3f} sim {row['sim']:.3f} | via {s} {side} | rare {req}\n"
                           f"   context: {st.get('context', '')}\n   text: ...{txt[a:a + 650]}...\n")
open("read5.txt", "w").write("\n".join(out))
json.dump({"pairs": pairs, "sides": sides}, open("read5_pairs.json", "w"), indent=0)
print("questions", sum(all(s in d for s in ("LC", "RW", "RF")) for d in RES.values()), "blocks", n,
      "| leaving Direct:", sum(len(v["ids"]) for k, v in sides.items() if k.endswith("|leave")))
