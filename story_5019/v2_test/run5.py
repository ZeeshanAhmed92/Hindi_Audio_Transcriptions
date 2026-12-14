"""PLAN5 runs: every question on the v2 engine (:5074) -> results5.json (rows of both tabs, judge fields, timings)."""
import json, sys, time, urllib.parse, urllib.request
OUT = sys.argv[1]; PORT = "5074"; W = "/home/mediaplanet/.cache/translate_bakeoff/up_check/wordgate_test/"
QS = [(s, q) for s, f in (("S5", "questions5.json"), ("S6", "questions6.json"), ("S7", "questions7.json")) for q in json.load(open(W + f))["questions"]] + \
     [("IN", "Stories on hindu vote"), ("IN", "Stories on under 19 Asia cup"), ("AD", "anything on rahul dravid son anvay dravid")]
def get(q, band, wait):
    p = {"q": q, "band": band, "wait": "1" if wait else "0", "page_size": "500"}
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/dash/search?" + urllib.parse.urlencode(p), timeout=1800) as r: return json.load(r)
out = {}
try: out = json.load(open(OUT))
except Exception: pass
for s, q in QS:
    if q in out and "error" not in out[q]: continue
    t = time.time()
    try:
        d6 = get(q, "6", True); d7 = get(q, "7", True); c = d6["cards"]
        rows = [{"id": r["story_id"], "tab": "direct" if b == 6 else "context", "kind": r.get("kind"), "why": r.get("why"), "quote": r.get("quote"),
                 "sources": r.get("sources")} for b, d in ((6, d6), (7, d7)) for r in d["rows"]]
        out[q] = {"set": s, "rows": rows, "secs": round(time.time() - t, 1), "engine": {k: c.get(k) for k in ("secs", "candidates", "queued", "judged", "not_judged",
                  "llm_tokens", "two_hop", "planner", "sources", "error", "planner_error")}}
        print(f"{s} {q[:40]:40} direct {d6['total']:4} related {d7['total']:3} cand {c.get('candidates')} judged {c.get('judged')} "
              f"first {c.get('secs', {}).get('first_rows')} s total {c.get('secs', {}).get('total')} s{' ERROR ' + str(c.get('error')) if c.get('error') else ''}", flush=True)
    except Exception as e:
        out[q] = {"set": s, "error": str(e)[:300], "secs": round(time.time() - t, 1)}; print(s, q, "ERROR", e, flush=True)
    json.dump(out, open(OUT, "w"), indent=0)
print("DONE", flush=True)
