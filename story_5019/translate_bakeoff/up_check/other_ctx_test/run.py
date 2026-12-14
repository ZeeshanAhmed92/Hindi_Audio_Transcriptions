"""'other'-story context lines test (user 2026-11-21 "do it"): the same frozen questions on :5014 (stories/index_ctx, live,
news lines only) and :5015 (stories/index_ctx_other = + 12B lines for 'other' stories); same engine settings, two tabs,
wait=1, every row saved.   python run.py   -> results.json"""
import json, time, urllib.parse, urllib.request
W = "/home/mediaplanet/.cache/translate_bakeoff/up_check"
BATCH = {"b1": f"{W}/wordforms_test/questions.json", "b2": f"{W}/wordforms_test/questions2.json", "b3": f"{W}/other_ctx_test/questions3.json"}
ENG = {"old": 5014, "new": 5015}


def get(port, q, band):
    p = {"q": q, "band": band, "wait": "1", "page_size": "500"}
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/dash/search?" + urllib.parse.urlencode(p), timeout=900) as r:
        return json.load(r)


out = {}
for b, f in BATCH.items():
    for q in json.load(open(f))["questions"]:
        out[q] = {"batch": b}
        for name, port in ENG.items():
            t = time.time(); d6 = get(port, q, "6"); d7 = get(port, q, "7")
            rows = [{"id": r["story_id"], "tab": "direct" if band == 6 else "context", "level": r["tag"].split(" ·")[0],
                     "p": r["p"]} for band, d in ((6, d6), (7, d7)) for r in d["rows"]]
            out[q][name] = {"rows": rows, "secs": round(time.time() - t, 1)}
        o, n = ({r["id"] for r in out[q][k]["rows"]} for k in ("old", "new"))
        print(f"{b} {q[:42]:42} old {len(o):4} new {len(n):4}  +{len(n - o):3} -{len(o - n):3}  "
              f"{out[q]['old']['secs']}/{out[q]['new']['secs']} s", flush=True)
json.dump(out, open(f"{W}/other_ctx_test/results.json", "w"), indent=0)
print("DONE", flush=True)
