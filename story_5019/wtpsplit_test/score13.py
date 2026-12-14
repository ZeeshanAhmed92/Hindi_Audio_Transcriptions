"""PLAN13 scorer: the 10 gold hours (chunk rule of score12.py, unchanged), earlier runs (12B PLAN8, 31B / 26B PLAN12) beside
the new ones (seg13/*_<tag>.json), wall time of each new run (s13_times.json, written by trial28.sh) and its projection to
the 28 Nov 8-11 PM split (prompt chars of nov28 units / prompt chars of the gold hours, as window12.sh).
   python score13.py"""
import collections, json, os, subprocess, sys
B = os.path.dirname(os.path.abspath(__file__)); H = json.load(open(f"{B}/hours.json")); LANGS = list(H)
NINE = [l for l in LANGS if l != "English"]; GOLD_CHARS = 575548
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
FILES = {"12b (11-26)": "seg8/{l}_regional.json", "31b (11-26)": "seg12/{l}_regional_31b.json", "26b (11-26)": "seg12/{l}_regional_26b.json",
         "12b": "seg13/{l}_regional_12b.json", "26b-a4b": "seg13/{l}_regional_26b.json", "qwen3.5-9b": "seg13/{l}_regional_qwen9b.json", "gpt-oss-20b": "seg13/{l}_regional_gptoss20b.json"}
WALL_OLD = {"12b (11-26)": 559, "31b (11-26)": 1073, "26b (11-26)": 562}
T = json.load(open(f"{B}/s13_times.json")) if os.path.exists(f"{B}/s13_times.json") else {}
WALL = {**WALL_OLD, "12b": T.get("12b"), "26b-a4b": T.get("26b"), "qwen3.5-9b": T.get("qwen9b"), "gpt-oss-20b": T.get("gptoss20b")}
S, RAW = {}, {}
for t, pat in FILES.items():
    for l in LANGS:
        f = f"{B}/" + pat.format(l=l)
        if os.path.exists(f):
            r = json.load(open(f)); RAW[(l, t)] = r; S[(l, t)] = chunk_match(gold_chunks(l), collections.Counter(r["story_start_chunks"]))
ch28 = None
try:
    out = subprocess.run([sys.executable, os.path.expanduser("~/.cache/nov28/split28.py"), "1", "1", "20,21,22", "--dry"], capture_output=True, text=True, timeout=600).stdout
    ch28 = int(out.split("prompt chars")[1].split()[0])
except Exception as e:
    print("28 Nov prompt chars not available:", e)
print(f"{'hour':9} " + " ".join(f"{t:>13}" for t in FILES) + "   gold")
for l in LANGS:
    print(f"{l:9} " + " ".join(f"{f1(*S[(l, t)]):7.2f} ({S[(l, t)][1]:3})" if (l, t) in S else f"{'-':>13}" for t in FILES) + f"   {len(H[l]['gold']):3}")
P = {t: pooled([S[(l, t)] for l in NINE if (l, t) in S]) for t in FILES}
print(f"{'pooled 9':9} " + " ".join(f"{P[t]:13.3f}" for t in FILES))
print(f"{'English':9} " + " ".join(f"{f1(*S[('English', t)]):13.2f}" if ('English', t) in S else f"{'-':>13}" for t in FILES))
print(f"\n28 Nov prompt chars {ch28} vs gold hours {GOLD_CHARS} (x{(ch28 or 0) / GOLD_CHARS:.2f})")
for t in FILES:
    rs = [RAW[(l, t)] for l in LANGS if (l, t) in RAW]
    if not rs: continue
    w = WALL.get(t); proj = w * ch28 / GOLD_CHARS if w and ch28 else None
    print(f"{t:12} hours {len(rs)}/10 | wall 10 gold hours {w} s | projected 28 Nov 192 slot-hours {proj / 3600 if proj else float('nan'):.1f} h"
          f" = {proj / 36 if proj else float('nan'):.0f} s per 5-min tick of 64 channels | prompt tok {sum(r['tokens']['prompt_tokens'] for r in rs)}"
          f" completion {sum(r['tokens']['completion_tokens'] for r in rs)} | errors {sum(r['errors'] for r in rs)} | finish {sorted({f for r in rs for f in r['finish']})}"
          f" | repairs {dict(sum((collections.Counter(r['repairs']) for r in rs), collections.Counter()))}")
