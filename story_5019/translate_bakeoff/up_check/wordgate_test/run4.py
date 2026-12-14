"""PLAN4.txt runs on the engine COPY (:5064): LC (live settings), RW (rare=0.001), RF (rare=0.001 fallback).
python run4.py OUT.json"""
import json, sys, time, urllib.parse, urllib.request
OUT = sys.argv[1]; PORT = "5064"
U = "/home/mediaplanet/.cache/translate_bakeoff/up_check/"
SETS = {"S1": U + "wordforms_test/questions.json", "S2": U + "wordforms_test/questions2.json", "S3": U + "other_ctx_test/questions3.json",
        "S4": "questions4.json", "S5": "questions5.json", "S6": "questions6.json", "S7": "questions7.json"}
QS = [(s, q) for s, f in SETS.items() for q in json.load(open(f))["questions"]] + \
     [("IN", "Stories on hindu vote"), ("IN", "Stories on under 19 Asia cup"), ("AD", "anything on rahul dravid son anvay dravid")]
SETUPS = {"LC": {}, "RW": {"rare": "0.001"}, "RF": {"rare": "0.001", "rare_mode": "fallback"}}
def get(q, band, kw):
    p = {"q": q, "band": band, "wait": "1", "page_size": "500", **kw}
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/dash/search?" + urllib.parse.urlencode(p), timeout=900) as r:
        return json.load(r)
out = {}
for sname, q in QS:
    out[q] = {"set": sname}
    for name, kw in SETUPS.items():
        t = time.time(); d6 = get(q, "6", kw); d7 = get(q, "7", kw)
        rows = [{"id": r["story_id"], "tab": "direct" if b == 6 else "context", "level": r["tag"].split(" ·")[0],
                 "p": r["p"], "sim": r["sim"], "words": bool(r.get("words"))} for b, d in ((6, d6), (7, d7)) for r in d["rows"]]
        c = d6["cards"]; w = c.get("words") or {}
        out[q][name] = {"rows": rows, "words": w, "secs": round(time.time() - t, 1), "engine_secs": (c.get("secs") or {}),
                        "checked": c.get("checked"), "candidates": c.get("candidates"), "stop": c.get("stop"),
                        "total6": d6["total"], "total7": d7["total"]}
        print(f"{sname} {q[:34]:34} {name} direct {d6['total']:4} context {d7['total']:3} yourwords "
              f"{sum(r['level']=='Your words' for r in rows):3} gated {w.get('gated_out', '-')} capped {w.get('capped')} "
              f"{out[q][name]['secs']} s", flush=True)
    json.dump(out, open(OUT, "w"), indent=0)
print("DONE", flush=True)
