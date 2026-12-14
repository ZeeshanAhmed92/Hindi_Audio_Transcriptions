"""Today's live search for each frozen query, restricted to the 31 Oct 21:00 hour, as the Search page gets it: ask, then
ask again while related_pending / rerank_pending say so (the page's own polling), then read every row.
   python live_run.py queries.json live_out.json"""
import json, sys, time, urllib.parse, urllib.request

BASE = "http://127.0.0.1:5010/api/dash/search"
F, T = (sys.argv[3], sys.argv[4]) if len(sys.argv) > 4 else ("2026-10-31T21:00", "2026-10-31T22:00")


def get(q, page=1):
    u = BASE + "?" + urllib.parse.urlencode({"q": q, "from": F, "to": T, "page": page, "page_size": 500})
    return json.load(urllib.request.urlopen(u, timeout=600))


R = {}
for q in json.load(open(sys.argv[1])):
    t0 = time.time(); d = get(q["text"]); first = time.time() - t0
    while (d.get("related_pending") or d.get("rerank_pending")) and time.time() - t0 < 180:
        time.sleep(2); d = get(q["text"])
    rows = list(d["rows"]); page = 1
    while len(rows) < d["total"] and page < 20:
        page += 1; rows += get(q["text"], page)["rows"]
    R[q["q"]] = {"first_s": round(first, 1), "done_s": round(time.time() - t0, 1), "total": d["total"],
                 "pending_left": bool(d.get("related_pending") or d.get("rerank_pending")), "warnings": d.get("warnings"),
                 "rows": [{k: r.get(k) for k in ("slot_id", "start_sec", "end_sec", "channel_slug", "language", "match_band",
                                                 "text", "segment_id")} for r in rows]}
    print(q["q"], R[q["q"]]["total"], R[q["q"]]["first_s"], R[q["q"]]["done_s"], d.get("warnings") or "", flush=True)
json.dump(R, open(sys.argv[2], "w"), ensure_ascii=False)
