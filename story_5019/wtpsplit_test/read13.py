"""Read-by-me sample of the 31B context lines (no LLM judge): N random 31B news stories (seed 13) with the story start,
the 31B tone / category / line, and the 12B line + tone of the old 12B story that overlaps it most (same slot).
   python read13.py [N]   -> s14/read13.txt"""
import json, os, random, sys
W = os.path.dirname(os.path.abspath(__file__)); BK = os.path.expanduser("~/.cache/translate_bakeoff")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 40
new = [m for m in json.load(open(f"{BK}/clips_nov14/stories/index_ctx_31b_ctx/meta.json"))]
SEG = {int(f[:-5]) for f in os.listdir(f"{W}/s14/seg") if f.endswith(".json")}
old = json.load(open(f"{BK}/clips_nov14/stories/index_ctx/meta.json")); by = {}
for m in old: by.setdefault(m["slot"], []).append(m)
n31 = [m for m in new if m["slot"] in SEG and m["type"] == "news" and m["text"].strip()]
raw = {}
for f in os.listdir(f"{W}/s14/live31b/ctx31"):
    raw.update(json.load(open(f"{W}/s14/live31b/ctx31/{f}"))["ctx"])
L = []
for m in random.Random(13).sample(n31, min(N, len(n31))):
    ov = lambda o: max(0, min(o["end_sec"], m["end_sec"]) - max(o["start_sec"], m["start_sec"]))
    o = max(by.get(m["slot"], []), key=ov, default=None)
    L.append(f"[{m['id']}] {m['channel_name']} {m['start'][11:19]} {len(m['text'].split())} w | {' '.join(m['text'].split()[:70])}\n"
             f"   31B: {m['tone']} | {m['category']} | {m['context'] or '(no line)'}   twins {len(raw.get(m['id'], {}).get('twins', []))}\n"
             + (f"   12B ({o['id']}, {o['type']}): {o['tone']} | {o['category']} | {o['context'] or '(no line)'}\n" if o and ov(o) else "   12B: (no overlap)\n"))
open(f"{W}/s14/read13.txt", "w").write("\n".join(L)); print(len(L), "written to s14/read13.txt")
