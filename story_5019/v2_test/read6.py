"""PLAN5 reading sheet: per question, stories (parent ids) whose presence in Direct differs between LC (results4.json)
and V2 (results5.json). Pairs already labelled (keys2 keys, labels5 via read5_pairs) are reused, the rest listed.
-> read6.txt + read6_pairs.json"""
import hashlib, json, re, sys
W = "/home/mediaplanet/.cache/translate_bakeoff/up_check/wordgate_test"; sys.path.insert(0, W)
from keys2 import keys
import story_query as sq
OD = "/home/mediaplanet/.cache/translate_bakeoff/clips_nov14/stories/index_ctx"     # the index LC searched (whole original stories)
OLD = {x["id"]: x for x in json.load(open(f"{OD}/meta.json"))}
def window(txt, q, quote=""):
    """~700 chars around the judge's quote, else around the question's longest word that the text says, else the start"""
    m = re.search(re.escape(quote[:60]), txt, re.I) if quote and len(quote) > 12 else None
    if not m:
        for w in sorted({w for w in re.findall(r"[A-Za-z0-9]+", q) if w.lower() not in sq.STOP and len(w) > 2}, key=len, reverse=True):
            m = re.search(r"\b" + re.escape(w), txt, re.I)
            if m: break
    a = max(0, (m.start() if m else 0) - 220); return ("..." if a else "") + txt[a:a + 520] + ("..." if a + 520 < len(txt) else "")
K, _ = keys()
P5 = json.load(open(f"{W}/read5_pairs.json"))["pairs"]
L5 = {int(m.group(1)): m.group(2) for l in open(f"{W}/labels5.txt") for m in [re.match(r"^(\d+)\s+([gbj])\b", l)] if m}
ST = {s["id"]: s for s in json.load(open("index/meta.json"))}
LC = json.load(open(f"{W}/results4.json")); V2 = json.load(open("results5.json"))
par = lambda i: i.split(".")[0]
def known(q, i):
    if (q, i) in K: return K[(q, i)]
    p = P5.get(f"{q}|{i}"); return L5.get(p["n"]) if p else None
md5 = lambda s: hashlib.md5(s.encode()).hexdigest()
pairs, sides, out, n = {}, {}, [], 0
for q, d in V2.items():
    if "rows" not in d or q not in LC: continue
    lc = {r["id"] for r in LC[q]["LC"]["rows"] if r["tab"] == "direct"}
    v2rows = {}
    for r in d["rows"]:
        if r["tab"] == "direct": v2rows.setdefault(par(r["id"]), r)
    v2 = set(v2rows)
    for side, ids in (("enter", v2 - lc), ("leave", lc - v2)):
        ids = sorted(ids); kn = [i for i in ids if known(q, i)]; rest = [i for i in ids if not known(q, i)]
        listed = sorted(rest, key=lambda i: md5(f"{q}|{i}"))[:10]
        sides[f"{q}|{side}"] = {"ids": ids, "listed": listed, "unread_total": len(rest)}
        for i in listed:
            n += 1; pairs[f"{q}|{i}"] = {"n": n}
            r = v2rows.get(i, {})
            if side == "enter":                                   # what V2 shows: the (part) story that entered
                s = ST[r["id"]]; who = r["id"] + (" (part of a split story)" if "." in r["id"] else "")
                out.append(f"## {n} [{d['set']}] Q: {q}\n   {who} {s.get('channel_name')} {str(s.get('start'))[11:16]} | enter Direct"
                           f" | judge {r.get('kind')}: {r.get('why')} | quote: {r.get('quote')}\n   summary: {s.get('summary') or '-'}\n"
                           f"   text: {window(s.get('text') or '', q, r.get('quote') or '')}\n")
            else:                                                 # what LC showed: the whole original story
                s = OLD.get(i, {})
                out.append(f"## {n} [{d['set']}] Q: {q}\n   {i} {s.get('channel_name')} {str(s.get('start'))[11:16]} | leave Direct (LC had it)\n"
                           f"   context: {s.get('context') or '-'}\n   text: {window(s.get('text') or '', q)}\n")
open("read6.txt", "w").write("\n".join(out)); json.dump({"pairs": pairs, "sides": sides}, open("read6_pairs.json", "w"), indent=0)
print("questions", len(V2), "blocks to read", n)
