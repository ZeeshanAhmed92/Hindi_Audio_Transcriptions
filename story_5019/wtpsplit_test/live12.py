"""Switch check for :5019 -> 31B stories (user 2026-11-27 "make 5019 live with 31B stories"): the S8 + keyed questions on the
LIVE engine, both page tabs (context index: band 6 = Direct, band 7 = Related by context) -> s14/live_<name>.json
   python live12.py <port> <name>"""
import json, sys, time, urllib.parse, urllib.request, os
B = os.path.dirname(os.path.abspath(__file__)); PORT, NAME = sys.argv[1], sys.argv[2]
Q = json.load(open(f"{B}/s14/questions8.json")); QS = [("S8", q) for q in Q["questions"]] + [("KEY", q) for q in Q["keyed"]]
if os.environ.get("LIVE12_ONLY"): QS = [x for x in QS if x[1] == os.environ["LIVE12_ONLY"]]
KEEP = ("story_id", "slot_id", "start_sec", "end_sec", "air_time", "end_time", "channel_name", "language", "story_type", "text", "tag", "p", "sim")
out = {}
for s, q in QS:
    t = time.time(); rows = []
    get = lambda p: json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/dash/search?" + urllib.parse.urlencode(p), timeout=900))
    # 2026-11-27 TRAP fix: wait=1 sent no request while the job ran and the engine stops a job nobody asked about for 20 s
    # ("left by the page") -> poll once a second like the page does, then read the finished job's pages
    while not (c := get({"q": q, "band": "6", "page_size": "1"})["cards"]).get("done"): time.sleep(1)
    stop = c.get("stop"); checked = c.get("checked"); cand = c.get("candidates")
    for band in ("6", "7"):
        for page in range(1, 100):                         # every page (page_size max 500)
            p = {"q": q, "band": band, "page_size": "500", "page": str(page)}
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/dash/search?" + urllib.parse.urlencode(p), timeout=900) as r: d = json.load(r)
            rows += [{**{k: x.get(k) for k in KEEP}, "band": band} for x in d["rows"]]
            if len(d["rows"]) < 500: break
    out[q] = {"set": s, "rows": rows, "secs": round(time.time() - t, 1), "stop": stop, "checked": checked, "candidates": cand}
    print(f"{NAME} {s} {q[:30]:30} direct {sum(r['band'] == '6' for r in rows):4} context {sum(r['band'] == '7' for r in rows):4} {out[q]['secs']} s  stop: {stop} ({checked}/{cand})", flush=True)
json.dump(out, open(f"{B}/s14/live_{NAME}.json", "w"), ensure_ascii=False)
print("DONE", flush=True)
