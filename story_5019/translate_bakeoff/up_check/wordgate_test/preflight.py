"""Preflight of the patched live engine (copy on :5064, live env, NO per-request flags):
(1) final rows (wait=1) vs the tested LC rows (results2_largeCN.json 'C') for S5 + IN;
(2) time to the first answer the page gets (no wait) and how many rows it holds, then polls every 1 s until done."""
import json, sys, time, urllib.parse, urllib.request
PORT = sys.argv[1]
def get(q, band, **kw):
    p = {"q": q, "band": band, "page_size": "500", **kw}
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/dash/search?" + urllib.parse.urlencode(p), timeout=900) as r:
        return json.load(r)
T = {} if "--time" in sys.argv else json.load(open("results2_largeCN.json")); same = diff = 0
for q, d in T.items():
    want = {(r["id"], r["tab"]) for r in d["C"]["rows"]}
    got = {(r["story_id"], "direct" if b == "6" else "context") for b in ("6", "7") for r in get(q, b, wait="1")["rows"]}
    if got == want: same += 1
    else: diff += 1; print("DIFF", q, "missing", sorted(want - got)[:5], "extra", sorted(got - want)[:5])
if T: print(f"final rows identical to the tested setup: {same}/{same + diff} questions", flush=True)
for q in ("Stories on hindu vote", "students protest", "Stories on under 19 Asia cup", "startup funding", "traffic jam", "peace talks"):
    q2 = q
    t = time.time(); d = get(q2, "6"); t1 = time.time() - t; n1 = d["total"]; steps = [(round(t1, 1), n1)]
    while d["rerank_pending"]:
        time.sleep(1); d = get(q2, "6", page_size="1"); steps.append((round(time.time() - t, 1), d["total"]))
    print(f"{q[:28]:28} first answer {t1:.1f} s with {n1} rows; done {steps[-1][0]} s with {steps[-1][1]} rows; steps {steps[:12]}", flush=True)
