"""PLAN11 scorer.  python score11.py [--mock]"""
import collections, json, os, sys
B = os.path.dirname(os.path.abspath(__file__)); H = json.load(open(f"{B}/hours.json")); LANGS = list(H)
NINE = [l for l in LANGS if l != "English"]; SUF = "_mock" if "--mock" in sys.argv else ""
ARMS = ("quote-regional", "quote2-regional", "quote2-english", "num5-regional")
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
def word_match(gw, pw, tol=8):
    used, tp = set(), 0
    for g in sorted(gw):
        c = [(abs(p - g), p) for p in pw if p not in used and abs(p - g) <= tol]
        if c: used.add(min(c)[1]); tp += 1
    return tp, len(pw), len(gw)
def pooled(rs): return f1(*[sum(r[k] for r in rs) for k in range(3)])
S, FP, RAW = {}, {}, {}
for l in LANGS:
    for a in ARMS:
        f = f"{B}/seg11/{l}_{a}{SUF}.json"
        if os.path.exists(f):
            r = json.load(open(f)); RAW[(l, a)] = r
            S[(l, a)] = chunk_match(gold_chunks(l), collections.Counter(r["story_start_chunks"]))
            FP[(l, a)] = chunk_match(gold_chunks(l), collections.Counter(r["first_pass_chunks"]))
    for a in ("english", "regional"):
        f = f"{B}/seg8/{l}_{a}.json"
        if os.path.exists(f): S[(l, "p8-" + a)] = chunk_match(gold_chunks(l), collections.Counter(json.load(open(f))["story_start_chunks"]))
cols = ["p8-english", "p8-regional"] + list(ARMS)
print(f"{'hour':9} " + " ".join(f"{c:>15}" for c in cols) + "   gold | first pass A1 / A2 / B2 / C | A2 +-8w")
for l in LANGS:
    row = " ".join(f"{f1(*S[(l, c)]):9.2f} ({S[(l, c)][1]:3})" if (l, c) in S else f"{'-':>15}" for c in cols)
    fp = " / ".join(f"{f1(*FP[(l, a)]):.2f}" if (l, a) in FP else "-" for a in ARMS)
    wm = f"{f1(*word_match([g['word'] for g in H[l]['gold']], RAW[(l, 'quote2-regional')]['start_words'])):.2f}" if (l, "quote2-regional") in RAW else "-"
    print(f"{l:9} {row}   {len(H[l]['gold']):3} | {fp} | {wm}")
P = {c: pooled([S[(l, c)] for l in NINE if (l, c) in S]) for c in cols}
print(f"{'pooled 9':9} " + " ".join(f"{P[c]:15.3f}" for c in cols) + "   | first pass " +
      " / ".join(f"{pooled([FP[(l, a)] for l in NINE if (l, a) in FP]):.3f}" for a in ARMS))
n_ok = {a: sum((l, a) in S for l in NINE) for a in ARMS}
print("hours present (9):", n_ok)
print("like-for-like (pooled over the hours each arm has):")
for a in ARMS:
    hs = [l for l in NINE if (l, a) in S]
    if hs:
        print(f"  {a:15} {len(hs)} h: {pooled([S[(l, a)] for l in hs]):.3f} | PLAN8 regional {pooled([S[(l, 'p8-regional')] for l in hs]):.3f}"
              f" english {pooled([S[(l, 'p8-english')] for l in hs]):.3f} | first pass {pooled([FP[(l, a)] for l in hs]):.3f}"
              f" | stories {sum(S[(l, a)][1] for l in hs)} vs gold {sum(S[(l, a)][2] for l in hs)}")
best = max(("quote2-regional", "quote2-english"), key=lambda a: P[a] if n_ok[a] == 9 else -1)
hs = [l for l in NINE if (l, best) in S]
worse = [l for l in hs if f1(*S[(l, "p8-regional")]) - f1(*S[(l, best)]) > 0.10]
base = pooled([S[(l, "p8-regional")] for l in hs]); pb = pooled([S[(l, best)] for l in hs])
v = ("BETTER" if pb >= base + 0.02 and len(worse) <= 2 else "SAME" if abs(pb - base) <= 0.02 else
     "WORSE" if pb < base - 0.02 else "NOT BETTER (gain but > 2 hours worse by > 0.10)")
print(f"R1 (v2 = post hoc) best full quote arm = {best} {pb:.3f} vs PLAN8 regional {base:.3f} on {len(hs)} h -> {v}; hours > 0.10 worse: {worse}")
hs2 = [l for l in NINE if (l, "quote2-regional") in S and (l, "num5-regional") in S]
if hs2:
    print(f"R2 quote effect (A2 - C) {pooled([S[(l, 'quote2-regional')] for l in hs2]) - pooled([S[(l, 'num5-regional')] for l in hs2]):+.3f}; "
          f"5-min clip effect (C - PLAN8 regional) {pooled([S[(l, 'num5-regional')] for l in hs2]) - pooled([S[(l, 'p8-regional')] for l in hs2]):+.3f} ({len(hs2)} h)")
for a in ("quote-regional", "quote2-regional", "quote2-english"):
    q = collections.Counter()
    for l in LANGS:
        if (l, a) in RAW: q.update({k: v for k, v in RAW[(l, a)]["quotes"].items() if isinstance(v, int)})
    nf = q["not_found"] / max(q["lines"], 1)
    print(f"R3 {a}: lines {q['lines']} found {q['found']} not found {q['not_found']} ({nf:.1%}){'  > 10% !' if nf > 0.10 else ''}; bad lines {q['bad_line']}; continued {q['cont']}")
for a in ARMS:
    rs = [RAW[(l, a)] for l in LANGS if (l, a) in RAW]
    if rs:
        print(f"{a:15} split {sum(r['split_s'] for r in rs):6.0f} s  verify {sum(r['verify_s'] for r in rs):5.0f} s  prompt tok "
              f"{sum(r['tokens']['prompt_tokens'] for r in rs):7}  completion {sum(r['tokens']['completion_tokens'] for r in rs):6}  "
              f"errors {sum(r['errors'] for r in rs)}  finish {sorted({f for r in rs for f in r['finish']})}")
