"""PLAN7 scorer.  python score.py [regional|both]  -> prints tables + score.json
Primary = eval_seg.py chunk rule (same chunk, leftovers +-1 chunk); exact chunk; regional also +-8 words one-to-one.
Threshold = leave-one-hour-out over 0.01..0.99 (pooled F1 on the other hours), per model x input."""
import collections, json, os, re, sys
B = os.path.dirname(os.path.abspath(__file__)); MODE = sys.argv[1] if len(sys.argv) > 1 else "regional"
H = json.load(open(f"{B}/hours.json")); LANGS = list(H)
GRID = [round(0.01 * k, 2) for k in range(1, 100)]
def gold_chunks(l): return collections.Counter(H[l]["word_chunk"][g["word"]] for g in H[l]["gold"])
def chunk_match(gc, pc, slack=True):
    tp, gl, pl = 0, collections.Counter(), collections.Counter()
    for i in set(gc) | set(pc):
        m = min(gc[i], pc[i]); tp += m; gl[i] = gc[i] - m; pl[i] = pc[i] - m
    if slack:
        for i in sorted(gl):
            for j in (i - 1, i + 1):
                m = min(gl[i], pl[j])
                if m: tp += m; gl[i] -= m; pl[j] -= m
    return tp, sum(pc.values()), sum(gc.values())
def word_match(gw, pw, tol=8):
    used, tp = set(), 0
    for g in sorted(gw):
        best = min((abs(p - g), p) for p in pw if p not in used and abs(p - g) <= tol) if any(abs(p - g) <= tol and p not in used for p in pw) else None
        if best: used.add(best[1]); tp += 1
    return tp, len(pw), len(gw)
def f1(tp, p, g): P, R = tp / max(p, 1), tp / max(g, 1); return (2 * P * R / (P + R) if P + R else 0.0), P, R
def pred_words(pb, t): return [0] + [j + 1 for j, x in enumerate(pb[:-1]) if x > t]
def pred_chunks(pr, l, t): wc = pr[l]["word_chunk"]; return collections.Counter(wc[w] for w in pred_words(pr[l]["pb"], t))
def evaluate(pr, langs, slack=True):
    """per lang per t: (tp, p, g)"""
    return {l: {t: chunk_match(gold_chunks(l), pred_chunks(pr, l, t), slack) for t in GRID} for l in langs}
def loo(tab, langs):
    out = {}
    for h in langs:
        oth = [l for l in langs if l != h]
        bt = max(GRID, key=lambda t: f1(*[sum(tab[l][t][k] for l in oth) for k in range(3)])[0])
        out[h] = (bt, tab[h][bt])
    return out
def pooled(rows): return f1(*[sum(r[k] for r in rows) for k in range(3)])
res = {}
inputs = ["regional"] + (["english"] if MODE == "both" else [])
models = [m for m in ("sat-12l-sm", "sat-3l-sm") if all(os.path.exists(f"{B}/probs_{m}_{i}.json") for i in inputs)]
# baselines
every = {l: chunk_match(gold_chunks(l), collections.Counter(range(len(H[l]["chunks"])))) for l in LANGS}
print("BASELINE every chunk = a story start (chunk +-1):", " ".join(f"{l[:3]} {f1(*every[l])[0]:.2f}" for l in LANGS),
      f"| pooled {pooled(every.values())[0]:.3f} | pooled w/o Hindi {pooled([every[l] for l in LANGS if l != 'Hindi'])[0]:.3f}")
seg = json.load(open(os.path.expanduser("~/.cache/translate_bakeoff/seg_aajtak_g12b_p1v.json")))
idx = {c["seg"]: i for i, c in enumerate(H["Hindi"]["chunks"])}
g12 = chunk_match(gold_chunks("Hindi"), collections.Counter(idx[s["segs"][0]] for s in seg["stories"]))
print(f"BASELINE Gemma 4 12B p1v on Sarvam English, Hindi hour: F1 {f1(*g12)[0]:.3f} (P {f1(*g12)[1]:.2f} R {f1(*g12)[2]:.2f})")
for m in models:
    for inp in inputs:
        pr = json.load(open(f"{B}/probs_{m}_{inp}.json"))
        tab = evaluate(pr, LANGS); lo = loo(tab, LANGS); tabx = evaluate(pr, LANGS, slack=False)
        key = f"{m} {inp}"; res[key] = {}
        print(f"\n== {key}  (held-out t per hour; F1 P R; exact-chunk F1; oracle t/F1; stories pred/gold)")
        for l in LANGS:
            t, r = lo[l]; F, P, R = f1(*r); ot = max(GRID, key=lambda x: f1(*tab[l][x])[0])
            line = (f"  {l:9} t {t:.2f}  F1 {F:.2f} P {P:.2f} R {R:.2f}  exact {f1(*tabx[l][t])[0]:.2f}  oracle {ot:.2f}/{f1(*tab[l][ot])[0]:.2f}"
                    f"  pred {r[1]:4} gold {r[2]:3}  every-chunk {f1(*every[l])[0]:.2f}")
            if inp == "regional":
                wm = word_match([g["word"] for g in H[l]["gold"]], pred_words(pr[l]["pb"], t)); line += f"  +-8w {f1(*wm)[0]:.2f}"
            print(line + ("  (Odia: not a SaT language)" if l == "Odia" else ""))
            res[key][l] = {"t": t, "f1": F, "P": P, "R": R, "tp_p_g": r, "oracle_t": ot, "oracle_f1": f1(*tab[l][ot])[0]}
        nh = [l for l in LANGS if l != "Hindi"]
        ph = pooled([lo[l][1] for l in nh]); pa = pooled([lo[l][1] for l in LANGS])
        pe = pooled([every[l] for l in nh])
        print(f"  pooled held-out: all {pa[0]:.3f} | 9 non-Hindi {ph[0]:.3f} (every-chunk {pe[0]:.3f}) | Hindi {f1(*lo['Hindi'][1])[0]:.3f}")
        r1 = f1(*lo["Hindi"][1])[0] >= 0.80 and ph[0] >= 0.70 and ph[0] >= pe[0] + 0.10
        print(f"  R1 stand-alone splitter: {'PASS' if r1 else 'FAIL'}")
        res[key]["_pooled"] = {"all": pa[0], "non_hindi": ph[0], "hindi": f1(*lo["Hindi"][1])[0], "R1": r1}
        # R3 sentence units at the default threshold 0.25 (regional: word level)
        if inp == "regional":
            cov = []
            for l in LANGS:
                sw = pred_words(pr[l]["pb"], 0.25); ss = set(sw); gw = [g["word"] for g in H[l]["gold"]]
                ex = sum(g in ss for g in gw); n3 = sum(any(abs(g - s) <= 3 for s in sw) for g in gw)
                cov.append((l, len(sw), ex, n3, len(gw)))
            print("  R3 sentences @0.25: " + " | ".join(f"{l[:3]} {n} sent, starts exact {e}/{g} +-3w {n3}/{g}" for l, n, e, n3, g in cov))
            print(f"     pooled: exact {sum(c[2] for c in cov)}/{sum(c[4] for c in cov)} = {sum(c[2] for c in cov) / sum(c[4] for c in cov):.2f}, "
                  f"+-3w {sum(c[3] for c in cov) / sum(c[4] for c in cov):.2f}, sentences/hour {sum(c[1] for c in cov) / len(cov):.0f}")
            res[key]["_R3"] = cov
if MODE == "both":
    print("\nR2 regional vs translation (9 hours with both; held-out primary F1):")
    nh = [l for l in LANGS if l != "English"]
    for m in models:
        a, b = res[f"{m} regional"], res[f"{m} english"]
        pr_ = pooled([a[l]["tp_p_g"] for l in nh])[0]; pe_ = pooled([b[l]["tp_p_g"] for l in nh])[0]
        hi_e = sum(b[l]["f1"] > a[l]["f1"] for l in nh); hi_r = sum(a[l]["f1"] > b[l]["f1"] for l in nh)
        d = pe_ - pr_
        v = ("translation better" if d >= 0.05 and hi_e >= 7 else "regional better" if d <= -0.05 and hi_r >= 7 else "no clear difference")
        print(f"  {m}: pooled regional {pr_:.3f} english {pe_:.3f} (diff {d:+.3f}); English higher on {hi_e}/9, regional higher on {hi_r}/9 -> {v}")
        print("    per hour reg/eng: " + " ".join(f"{l[:3]} {a[l]['f1']:.2f}/{b[l]['f1']:.2f}" for l in nh))
        res[f"R2 {m}"] = {"regional": pr_, "english": pe_, "verdict": v}
    # English: every Sarvam sentence = a story start (chunk-level)
    T = {}
    for l in open(f"{B}/trans.jsonl"): r = json.loads(l); T[(r["lang"], r["seg"])] = r["en"]
    import sents as sp
    rows = []
    for l in LANGS:
        pc = collections.Counter()
        for i, c in enumerate(H[l]["chunks"]): pc[i] += max(1, len(sp.sentences(T[(l, c["seg"])])))
        rows.append(chunk_match(gold_chunks(l), pc))
    print("BASELINE every Sarvam sentence = a story start:", " ".join(f"{l[:3]} {f1(*r)[0]:.2f}" for l, r in zip(LANGS, rows)),
          f"| pooled {pooled(rows)[0]:.3f}")
json.dump(res, open(f"{B}/score_{MODE}.json", "w"), default=str, indent=1)
