"""PLAN3: changed Direct rows vs A on S6 for L / LC / LN -> read4.txt (my reading -> labels3.txt by block), score with --score."""
import collections, json, statistics, sys
sys.argv += []; SCORE = "--score" in sys.argv
import re
B = "/home/mediaplanet/.cache/translate_bakeoff"
meta = {m["id"]: m for m in json.load(open(f"{B}/clips_nov14/stories/index_ctx/meta.json"))}
sys.path.insert(0, "."); import story_query as sq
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
RES = json.load(open("results3_base.json"))
for q, d in json.load(open("results3_large.json")).items(): RES[q].update({k: v for k, v in d.items() if k != "set"})
def direct(rows): return {r["id"] for r in rows if r["tab"] == "direct"}
pairs = []
for q, d in RES.items():
    a = direct(d["A"]["rows"])
    for s in ("L", "LC", "LN"):
        for i in sorted(direct(d[s]["rows"]) ^ a):
            if (q, i) not in pairs: pairs.append((q, i))
if not SCORE:
    w = []
    for n, (q, i) in enumerate(pairs, 1):
        s = meta[i]
        w += [f"[{n}] Q={q!r} {i} {s['channel'][:14]} {s['start'][11:16]} {len(s['text'].split())}w | " +
              " ".join(f"{x}:{next((r['tab'] + '/' + r['level'] for r in RES[q][x]['rows'] if r['id'] == i), '-')}" for x in ("A", "L", "LC", "LN")),
              "    CTX: " + (s.get("context") or "-"), "    START: " + " ".join(s["text"].split()[:40]), "    WORDS: " + snip(s["text"], q)]
    open("read4.txt", "w").write("\n".join(w) + "\n"); print(len(pairs), "pairs -> read4.txt")
else:
    lab = {}
    for l in open("labels3.txt"):
        m = re.match(r"^(\d+)\s+([gbj])\b", l)
        if m: lab[pairs[int(m.group(1)) - 1]] = m.group(2)
    assert len(lab) == len(pairs), (len(lab), len(pairs))
    for s in ("L", "LC", "LN"):
        e, l = collections.Counter(), collections.Counter()
        for q, d in RES.items():
            a, x = direct(d["A"]["rows"]), direct(d[s]["rows"])
            for i in x - a: e[lab[(q, i)]] += 1
            for i in a - x: l[lab[(q, i)]] += 1
        print(f"{s:2} S6: enter good {e['g']} border {e['b']} junk {e['j']} | leave good {l['g']} border {l['b']} junk {l['j']} | "
              f"dGood {e['g'] - l['g']:+} dJunk {e['j'] - l['j']:+} dGood-dJunk {(e['g'] - l['g']) - (e['j'] - l['j']):+}")
    for s in ("A", "L", "LC", "LN"):
        xs = [d[s]["secs"] for d in RES.values()]; print(f"{s} median {statistics.median(xs):.1f} s, max {max(xs):.1f} s, Direct rows {sum(len(direct(d[s]['rows'])) for d in RES.values())}")
