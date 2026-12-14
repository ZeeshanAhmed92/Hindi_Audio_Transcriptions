"""PLAN6 reading sheet: per question, stories whose presence in Direct differs between LC and KW; pairs already labelled
are reused, the rest listed (> 10 on one side -> the 10 with the lowest md5).  -> read7.txt + read7_pairs.json"""
import hashlib, json, re, sys
from common7 import known, LC, direct, W
sys.path.insert(0, W); import story_query as sq
OD = "/home/mediaplanet/.cache/translate_bakeoff/clips_nov14/stories/index_ctx"; ST = {x["id"]: x for x in json.load(open(f"{OD}/meta.json"))}
R = json.load(open("results6.json")); md5 = lambda s: hashlib.md5(s.encode()).hexdigest()
def window(txt, q):
    m = None
    for w in sorted({w for w in re.findall(r"[A-Za-z0-9]+", q) if w.lower() not in sq.STOP and len(w) > 2}, key=len, reverse=True):
        m = re.search(r"\b" + re.escape(w), txt, re.I)
        if m: break
    a = max(0, (m.start() if m else 0) - 220); return ("..." if a else "") + txt[a:a + 520] + ("..." if a + 520 < len(txt) else "")
pairs, sides, out, n = {}, {}, [], 0
for q, d in R.items():
    if "rows" not in d.get("KW", {}): continue
    kwr = {r["id"]: r for r in d["KW"]["rows"] if r["tab"] == "direct"}; lc = direct(LC[q]["LC"]["rows"]); kw = set(kwr)
    for side, ids in (("enter", kw - lc), ("leave", lc - kw)):
        ids = sorted(ids); rest = [i for i in ids if not known(q, i)]; listed = sorted(rest, key=lambda i: md5(f"{q}|{i}"))[:10]
        sides[f"{q}|{side}"] = {"ids": ids, "listed": listed, "unread_total": len(rest)}
        for i in listed:
            n += 1; pairs[f"{q}|{i}"] = {"n": n}; s = ST[i]; r = kwr.get(i)
            how = f"enter Direct | {r['level']} p {r['p']:.3f} sim {r['sim'] or 0:.3f}{' | via keywords' if r.get('kw') else ''}" if r else "leave Direct (LC had it)"
            out.append(f"## {n} [{d['set']}] Q: {q}\n   {i} {s['channel_name']} {s['start'][11:16]} | {how}\n   context: {s.get('context') or '-'}\n"
                       f"   text: {window(s.get('text') or '', q)}\n")
open("read7.txt", "w").write("\n".join(out)); json.dump({"pairs": pairs, "sides": sides}, open("read7_pairs.json", "w"), indent=0)
print("questions", sum("rows" in d.get("KW", {}) for d in R.values()), "blocks to read", n,
      "| changed:", sum(len(v["ids"]) for v in sides.values()), "| already labelled:", sum(len(v["ids"]) - v["unread_total"] for v in sides.values()))
