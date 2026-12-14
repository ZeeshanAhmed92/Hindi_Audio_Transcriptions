"""<index dir>/parts.json for the story engine (STORY_PARTS=1): for every story in meta order [[char start, char end,
start_sec, end_sec], ...] = its parts (english28.py: one per ASR segment, with their own times). The story text was written
as " ".join(part texts), so the ranges are exact; a story whose parts do not join back to its text gets [] (whole text).
   python parts28.py <index dir>"""
import json, os, sys, time
D = os.path.dirname(os.path.abspath(__file__)); IX = sys.argv[1]; t0 = time.time()
meta = json.load(open(f"{IX}/meta.json")); P = {}
for f in os.listdir(f"{D}/stories/split"):
    if f.endswith(".json"):
        for s in json.load(open(f"{D}/stories/split/{f}"))["stories"]: P[s["id"]] = s["parts"]
out, bad = [], 0
for m in meta:
    R, a = [], 0
    for seg, s, e, t in P.get(m["id"], []):
        R.append([a, a + len(t), s, e]); a += len(t) + 1
    ok = R and " ".join(m["text"][x:y] for x, y, _, _ in R) == m["text"] and R[-1][1] == len(m["text"])
    bad += not ok and bool(m["text"].strip()); out.append(R if ok else [])
json.dump(out, open(f"{IX}/parts.json", "w"))
rec = {"stage": "parts", "wall_s": round(time.time() - t0, 1), "stories": len(meta), "with_parts": sum(bool(x) for x in out), "not_joined": bad,
       "parts": sum(len(x) for x in out)}
with open(f"{D}/timing.jsonl", "a") as f: f.write(json.dumps(rec) + "\n")
print(json.dumps(rec))
