"""PLAN8 scorer: Gemma 12B p1v on english vs regional input, per gold hour.  python score8.py"""
import collections, json, os
B = os.path.dirname(os.path.abspath(__file__)); H = json.load(open(f"{B}/hours.json")); LANGS = list(H)
def gold_chunks(l): return collections.Counter(H[l]["word_chunk"][g["word"]] for g in H[l]["gold"])
def chunk_match(gc, pc, slack=True):                  # = score.py / eval_seg.py rule
    tp, gl, pl = 0, collections.Counter(), collections.Counter()
    for i in set(gc) | set(pc):
        m = min(gc[i], pc[i]); tp += m; gl[i] = gc[i] - m; pl[i] = pc[i] - m
    if slack:
        for i in sorted(gl):
            for j in (i - 1, i + 1):
                m = min(gl[i], pl[j])
                if m: tp += m; gl[i] -= m; pl[j] -= m
    return tp, sum(pc.values()), sum(gc.values())
def f1(tp, p, g): P, R = tp / max(p, 1), tp / max(g, 1); return (2 * P * R / (P + R) if P + R else 0.0), P, R
def word_match(gw, pw, tol=8):
    used, tp = set(), 0
    for g in sorted(gw):
        c = [(abs(p - g), p) for p in pw if p not in used and abs(p - g) <= tol]
        if c: used.add(min(c)[1]); tp += 1
    return tp, len(pw), len(gw)
R, rows = {}, {}
for l in LANGS:
    for m in ("english", "regional"):
        f = f"{B}/seg8/{l}_{m}.json"
        if not os.path.exists(f): continue
        r = json.load(open(f)); R[(l, m)] = r
        rows[(l, m)] = chunk_match(gold_chunks(l), collections.Counter(r["story_start_chunks"]))
print(f"{'hour':9} {'input':8} {'F1':>5} {'P':>5} {'R':>5} {'exact':>5} {'+-8w':>5} stories/gold  ad other  split+verify s  prompt tok  errors")
for l in LANGS:
    for m in ("english", "regional"):
        if (l, m) not in R: print(f"{l:9} {m:8} MISSING"); continue
        r = R[(l, m)]; F, P, Rc = f1(*rows[(l, m)]); ex = f1(*chunk_match(gold_chunks(l), collections.Counter(r["story_start_chunks"]), False))[0]
        wm = ""
        if m == "regional":
            pos, k, sw = 0, 0, []
            for i, u in enumerate(r["u"]):
                if i == 0 or u["start"]: sw.append(pos)
                pos += len(u["text"].split())
            wm = f"{f1(*word_match([g['word'] for g in H[l]['gold']], sw))[0]:5.2f}"
        print(f"{l:9} {m:8} {F:5.2f} {P:5.2f} {Rc:5.2f} {ex:5.2f} {wm:>5} {len(r['story_start_chunks']):4}/{len(H[l]['gold']):3}  "
              f"{r['story_types'].count('ad'):3} {r['story_types'].count('other'):4}  {r['split_s']:5.0f}+{r['verify_s']:4.0f}  "
              f"{r['tokens']['prompt_tokens']:7}  {r['errors']}")
nine = [l for l in LANGS if l != "English"]
def pooled(m, ls): return f1(*[sum(rows[(l, m)][k] for l in ls if (l, m) in rows) for k in range(3)])[0]
fe, fr = pooled("english", nine), pooled("regional", nine)
worse = [l for l in nine if (l, "english") in rows and (l, "regional") in rows and f1(*rows[(l, "english")])[0] - f1(*rows[(l, "regional")])[0] > 0.10]
print(f"\nS0 sanity: english Hindi F1 {f1(*rows[('Hindi', 'english')])[0]:.3f} (14 Nov 0.835 +- 0.05) -> "
      f"{'OK' if abs(f1(*rows[('Hindi', 'english')])[0] - 0.835) <= 0.05 else 'setup differs'}" if ("Hindi", "english") in rows else "S0: missing")
print(f"Q1 pooled over 9 hours: english {fe:.3f}  regional {fr:.3f}  (diff {fr - fe:+.3f}); regional > 0.10 below english on {len(worse)}: {worse}")
v = ("regional is enough for splitting" if fr >= fe - 0.03 and len(worse) <= 2 else
     "translation needed" if fe - fr >= 0.05 else "small loss on regional (0.03-0.05)")
print("Q1 verdict:", v)
print(f"pooled incl. English hour: english {pooled('english', LANGS):.3f} regional {pooled('regional', LANGS):.3f}")
tok = {m: sum(R[(l, m)]["tokens"]["prompt_tokens"] for l in LANGS if (l, m) in R) for m in ("english", "regional")}
print("prompt tokens total:", tok)
