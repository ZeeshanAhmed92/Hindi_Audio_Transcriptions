"""Every (question, story) row that differs from setup A in B / C / D -> read.txt (one block per pair, labelled once by me
in labels.json as good / borderline / junk). Hindu vote / U19 pairs already in the 20-21 Nov keys are marked KNOWN."""
import json, re, sys
sys.path.insert(0, "/home/mediaplanet/.cache/translate_bakeoff/up_check/wordgate_test"); import story_query as sq
B = "/home/mediaplanet/.cache/translate_bakeoff"; R = f"{B}/up_check/recall_check_nov20"
meta = {m["id"]: m for m in json.load(open(f"{B}/clips_nov14/stories/index_ctx/meta.json"))}
RES = json.load(open("results.json"))
known = {}
lines = [l for l in open(f"{R}/hv_returned.txt") if l.strip()]
BORDER = {100, 102, 113, 119, 126, 130, 150, 152, 160, 164, 165}
JUNK = {93, 99, 101, 109, 111, 115, 120, 132, 133, 136, 137, 138, 140, 143, 157, 158, 161, 162, 166, 167, 168, 169, 173}
for n, l in enumerate(lines, 1): known[("Stories on hindu vote", l.split()[0])] = "junk" if n in JUNK else "borderline" if n in BORDER else "good"
ON = {1, 2, 5, 6, 9, 15, 16, 17, 18, 19, 22, 23, 24, 27, 28, 29, 31, 33, 34, 36, 37, 39, 40, 42, 43, 44, 48}; OFF = {8, 32}
for n, sid in enumerate(re.findall(r"^## (\S+)", open(f"{R}/hv_missed.txt").read(), re.M), 1):
    known[("Stories on hindu vote", sid)] = "good" if n in ON else "junk" if n in OFF else "borderline"


def m(rows): return {r["id"]: (r["tab"], r["level"]) for r in rows}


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


pairs = {}
for q, d in RES.items():
    base = m(d["A"]["rows"])
    for name in ("B", "C", "D"):
        cur = m(d[name]["rows"])
        for i in sorted(set(base) | set(cur)):
            a0, c0 = base.get(i), cur.get(i)
            if a0 != c0 and (a0 is None or c0 is None or a0[0] != c0[0]):        # added, or the tab changes
                pairs.setdefault((q, i), {"set": d["set"], "A": base.get(i), "ch": {}})["ch"][name] = cur.get(i)
w = []
for n, ((q, i), p) in enumerate(pairs.items(), 1):
    s = meta[i]; k = known.get((q, i))
    ch = " ".join(f"{a}:{'/'.join(v) if v else '-'}" for a, v in p["ch"].items())
    w.append(f"[{n}] {p['set']} Q={q!r} {i} {s['channel'][:14]} {s['start'][11:16]} {len(s['text'].split())}w | A:{'/'.join(p['A']) if p['A'] else '-'} {ch}"
             + (f" | KNOWN {k}" if k else ""))
    if not k:
        w.append("    CTX: " + (s.get("context") or "-"))
        w.append("    START: " + " ".join(s["text"].split()[:35]))
        w.append("    WORDS: " + snip(s["text"], q))
open("read.txt", "w").write("\n".join(w) + "\n")
print(len(pairs), "pairs;", sum(1 for k in pairs if k in known), "known")
