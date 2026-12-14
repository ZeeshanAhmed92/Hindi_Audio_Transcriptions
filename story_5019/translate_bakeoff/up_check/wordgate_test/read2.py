"""PLAN2.txt reading list: every (question, story) whose DIRECT-tab membership differs from A in C / N / L (S5 + IN).
Pairs in the 20-21 Nov keys are marked KNOWN. L sides with > 10 unread rows: the 10 lowest md5(question|story) are listed,
the rest are counted (score2.py scales).  python read2.py -> read2.txt + read2_pairs.json"""
import hashlib, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import story_query as sq
from keys2 import keys
B = "/home/mediaplanet/.cache/translate_bakeoff"
meta = {m["id"]: m for m in json.load(open(f"{B}/clips_nov14/stories/index_ctx/meta.json"))}
RES = json.load(open("results2_base.json"))
if os.path.exists("results2_large.json"):
    for q, d in json.load(open("results2_large.json")).items():
        if "L" in d: RES.setdefault(q, {"set": d["set"]})["L"] = d["L"]
K, _ = keys()
def direct(rows): return {r["id"] for r in rows if r["tab"] == "direct"}
def tab(rows, i): return next((f"{r['tab']}/{r['level']}" for r in rows if r["id"] == i), "-")
def md5(s): return hashlib.md5(s.encode()).hexdigest()
def snip(text, q):
    ws = [w for w in re.findall(r"[A-Za-z0-9]+", sq.clean(q)) if w.lower() not in sq.STOP]
    pre = [w.lower()[:max(3, min(5, len(w) - 1))] for w in ws]
    toks = text.split(); hits = [k for k, t in enumerate(toks) if any(t.lower().strip(".,'\"?!:;()").startswith(p) for p in pre)]
    out, last = [], -99
    for k in hits:
        if k - last < 25: continue
        out.append("…" + " ".join(toks[max(0, k - 10): k + 11]) + "…"); last = k
        if len(out) == 2: break
    return " || ".join(out)
pairs, sides = {}, {}
for q, d in RES.items():
    a = direct(d["A"]["rows"])
    for s in ("C", "N", "L"):
        if s not in d: continue
        x = direct(d[s]["rows"])
        for side, ids in (("enter", x - a), ("leave", a - x)):
            ids = sorted(ids, key=lambda i: md5(f"{q}|{i}"))
            unread = [i for i in ids if (q, i) not in K]
            listed = set(unread[:10]) if s == "L" else set(unread)
            sides[f"{s}|{q}|{side}"] = {"ids": ids, "listed": sorted(listed), "unread_total": len(unread)}
            for i in ids:
                if (q, i) in K or i in listed: pairs.setdefault((q, i), {"set": d["set"]})
w, P = [], {}
for n, ((q, i), p) in enumerate(sorted(pairs.items(), key=lambda kv: (kv[1]["set"], kv[0][0], kv[0][1])), 1):
    s = meta[i]; k = K.get((q, i)); P[f"{q}|{i}"] = {"n": n, "known": k}
    tabs = " ".join(f"{x}:{tab(RES[q][x]['rows'], i)}" for x in ("A", "C", "N", "L") if x in RES[q])
    w.append(f"[{n}] {p['set']} Q={q!r} {i} {s['channel'][:14]} {s['start'][11:16]} {len(s['text'].split())}w | {tabs}" + (f" | KNOWN {k}" if k else ""))
    if not k:
        w.append("    CTX: " + (s.get("context") or "-"))
        w.append("    START: " + " ".join(s["text"].split()[:40]))
        w.append("    WORDS: " + snip(s["text"], q))
open("read2.txt", "w").write("\n".join(w) + "\n"); json.dump({"pairs": P, "sides": sides}, open("read2_pairs.json", "w"))
print(len(P), "pairs;", sum(1 for v in P.values() if v["known"]), "known;",
      {s: sum(len(v["ids"]) for k, v in sides.items() if k.startswith(s + "|")) for s in "CNL"}, "direct changes")
