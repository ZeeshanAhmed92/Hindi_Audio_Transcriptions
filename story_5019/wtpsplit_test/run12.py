"""PLAN12 phase 5: S8 + keyed questions on an engine COPY (live code + live env, own port) -> s14/search_<name>.json
   python run12.py <port> <name>      Direct tab = bands 6+5+4 (Match + Lower + Your words), page_size 500, wait=1."""
import json, sys, time, urllib.parse, urllib.request, os
B = os.path.dirname(os.path.abspath(__file__)); PORT, NAME = sys.argv[1], sys.argv[2]
Q = json.load(open(f"{B}/s14/questions8.json")); QS = [("S8", q) for q in Q["questions"]] + [("KEY", q) for q in Q["keyed"]]
KEEP = ("story_id", "slot_id", "start_sec", "end_sec", "air_time", "end_time", "channel_slug", "channel_name", "language", "story_type",
        "text", "tag", "p", "sim", "words")
out = {}
for s, q in QS:
    t = time.time(); rows = []
    # non-context index: the page's Direct tab = Match (6) + Lower (5) + Your words (4); band 6 alone is Match only
    for band in ("6", "5", "4"):
        p = {"q": q, "band": band, "wait": "1", "page_size": "500"}
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/dash/search?" + urllib.parse.urlencode(p), timeout=900) as r: d = json.load(r)
        rows += [{**{k: x.get(k) for k in KEEP}, "band": band} for x in d["rows"]]
    d["total"] = len(rows)
    out[q] = {"set": s, "rows": rows, "total": d["total"], "secs": round(time.time() - t, 1), "cards": {k: d["cards"].get(k) for k in ("checked", "candidates", "stop", "words")}}
    print(f"{NAME} {s} {q[:30]:30} rows {len(rows):4} total {d['total']:4} {out[q]['secs']} s", flush=True)
json.dump(out, open(f"{B}/s14/search_{NAME}.json", "w"), ensure_ascii=False)
print("DONE", flush=True)
