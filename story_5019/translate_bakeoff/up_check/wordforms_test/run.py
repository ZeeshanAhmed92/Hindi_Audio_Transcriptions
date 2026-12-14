"""30 frozen questions x 4 word-net setups on the :5014 test engine (two tabs, wait=1); rows saved per setup."""
import json, sys, urllib.parse, urllib.request, time
Q = json.load(open(sys.argv[1] if len(sys.argv) > 1 and sys.argv[1].endswith(".json") else "questions.json"))["questions"]
extra = [a for a in sys.argv[1:] if not a.endswith(".json")]                       # optional in-sample queries, kept apart
SETUPS = {"off": {}, "forms": {"forms": "1"}, "near": {"near": "12"}, "both": {"forms": "1", "near": "12"}}
def get(q, band, kw):
    p = {"q": q, "band": band, "wait": "1", "page_size": "500", **kw}
    with urllib.request.urlopen("http://127.0.0.1:5014/api/dash/search?" + urllib.parse.urlencode(p), timeout=900) as r:
        return json.load(r)
out = {}
for q in (extra or Q):
    out[q] = {}
    for name, kw in SETUPS.items():
        t = time.time(); d6 = get(q, "6", kw); d7 = get(q, "7", kw)
        rows = [{"id": r["story_id"], "tab": "direct" if b == 6 else "context", "level": r["tag"].split(" ·")[0],
                 "p": r["p"], "words": bool(r.get("words"))} for b, d in ((6, d6), (7, d7)) for r in d["rows"]]
        out[q][name] = {"rows": rows, "words": d6["cards"].get("words"), "secs": round(time.time() - t, 1)}
        print(f"{q[:40]:40} {name:5} direct {sum(r['tab']=='direct' for r in rows):4} context {sum(r['tab']=='context' for r in rows):3} "
              f"yourwords {sum(r['level']=='Your words' for r in rows):3}  {out[q][name]['secs']} s", flush=True)
json.dump(out, open("results_insample.json" if extra else ("results2.json" if len(sys.argv) > 1 else "results.json"), "w"), indent=0)
print("DONE", flush=True)
