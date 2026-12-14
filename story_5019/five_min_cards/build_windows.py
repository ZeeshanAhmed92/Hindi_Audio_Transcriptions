"""5-minute card windows from 5-min ASR output files (one or more asr jsonl) -> windows json (same format as
windows_chunks_2026-10-31_21.json): lines '[mm:ss] text', 'before' = last 2 lines of the same channel's previous piece.
   python build_windows.py <out json> <asr jsonl> [<asr jsonl> ...]"""
import json, sys
R = [json.loads(l) for f in sys.argv[2:] for l in open(f)]
R = [r for r in R if r["ok"]]
lines = {}
for r in R:
    lines[(r["slot"], r["piece"])] = [f"[{int(300*r['piece']+s['start'])//60:02d}:{int(300*r['piece']+s['start'])%60:02d}] "
                                      f"{' '.join(s['text'].split())}" for s in r["segments"] if s["text"].strip()]
W = []
for r in R:
    L = lines[(r["slot"], r["piece"])]
    if L:
        prev = lines.get((r["slot"], r["piece"] - 1), [])
        W.append({"id": f"{r['slot']}_{r['piece']:02d}", "slot": r["slot"], "win": r["piece"], "channel": r["slug"], "lang": r["lang"],
                  "lines": "\n".join(L), "before": " ".join(prev[-2:]) or "(start)"})
json.dump(W, open(sys.argv[1], "w"), ensure_ascii=False); print(sys.argv[1], len(W), "windows")
