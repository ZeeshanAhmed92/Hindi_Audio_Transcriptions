"""PLAN12 phase-1 scorer + R1 winner.   python score12.py [--winner]   (prints the table; with --winner the last line is
WINNER=<12b|31b|26b>)"""
import collections, json, os, sys
B = os.path.dirname(os.path.abspath(__file__)); H = json.load(open(f"{B}/hours.json")); LANGS = list(H)
NINE = [l for l in LANGS if l != "English"]
def gold_chunks(l): return collections.Counter(H[l]["word_chunk"][g["word"]] for g in H[l]["gold"])
def chunk_match(gc, pc):
    tp, gl, pl = 0, collections.Counter(), collections.Counter()
    for i in set(gc) | set(pc):
        m = min(gc[i], pc[i]); tp += m; gl[i] = gc[i] - m; pl[i] = pc[i] - m
    for i in sorted(gl):
        for j in (i - 1, i + 1):
            m = min(gl[i], pl[j])
            if m: tp += m; gl[i] -= m; pl[j] -= m
    return tp, sum(pc.values()), sum(gc.values())
def f1(tp, p, g): P, R = tp / max(p, 1), tp / max(g, 1); return 2 * P * R / (P + R) if P + R else 0.0
def pooled(rs): return f1(*[sum(r[k] for r in rs) for k in range(3)])
FILES = {"12b": "seg8/{l}_regional.json", "31b": "seg12/{l}_regional_31b.json", "26b": "seg12/{l}_regional_26b.json"}
S, RAW = {}, {}
for t, pat in FILES.items():
    for l in LANGS:
        f = f"{B}/" + pat.format(l=l)
        if os.path.exists(f):
            r = json.load(open(f)); RAW[(l, t)] = r
            S[(l, t)] = chunk_match(gold_chunks(l), collections.Counter(r["story_start_chunks"]))
print(f"{'hour':9} " + " ".join(f"{t:>14}" for t in FILES) + "   gold")
for l in LANGS:
    print(f"{l:9} " + " ".join(f"{f1(*S[(l, t)]):8.2f} ({S[(l, t)][1]:3})" if (l, t) in S else f"{'-':>14}" for t in FILES) + f"   {len(H[l]['gold']):3}")
P = {t: pooled([S[(l, t)] for l in NINE if (l, t) in S]) for t in FILES}
print(f"{'pooled 9':9} " + " ".join(f"{P[t]:14.3f}" for t in FILES))
for t in FILES:
    rs = [RAW[(l, t)] for l in LANGS if (l, t) in RAW]
    if rs:
        print(f"{t}: hours {len(rs)}/10  split {sum(r['split_s'] for r in rs):6.0f} s verify {sum(r['verify_s'] for r in rs):5.0f} s (summed per hour)  "
              f"prompt tok {sum(r['tokens']['prompt_tokens'] for r in rs)} completion {sum(r['tokens']['completion_tokens'] for r in rs)}  "
              f"errors {sum(r['errors'] for r in rs)}  repairs {dict(sum((collections.Counter(r['repairs']) for r in rs), collections.Counter()))}  "
              f"finish {sorted({f for r in rs for f in r['finish']})}")
win, best = "12b", None
for t in ("31b", "26b"):
    if sum((l, t) in S for l in NINE) < 9: print(f"R1 {t}: missing hours -> cannot pass"); continue
    worse = [l for l in NINE if f1(*S[(l, "12b")]) - f1(*S[(l, t)]) > 0.10]
    ok = P[t] >= P["12b"] + 0.02 and len(worse) <= 2
    print(f"R1 {t}: pooled {P[t]:.3f} vs 12B {P['12b']:.3f} (+{P[t] - P['12b']:.3f}); hours > 0.10 worse {worse} -> {'PASS' if ok else 'no'}")
    if ok and (best is None or P[t] > best): win, best = t, P[t]
if "--winner" in sys.argv: print(f"WINNER={win}")
