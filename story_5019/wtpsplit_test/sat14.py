"""PLAN12 prep (CPU, production running): 14 Nov clip-run Indian slot-hours (27 channels x 5 h = 135) -> segments in
broadcast order (as clippipe.clips(): latest ok asr record per clip, empty segments skipped, seg id = slot*10000 + piece*100
+ j) + SaT-12l-sm newline probability after every word (sat_probs.py method).   ~/venvs/wtpsplit/bin/python sat14.py
-> s14/units14.json"""
import datetime, json, os, sys, time
import numpy as np, torch
torch.set_num_threads(int(os.environ.get("SAT_THREADS", "8")))
from wtpsplit import SaT
B = os.path.dirname(os.path.abspath(__file__)); C = os.path.expanduser("~/.cache/translate_bakeoff/clips_nov14")
HOURS = ["08", "09", "13", "18", "19"]; PIECE = 300
S = {s["slot"]: s for h in HOURS for s in json.load(open(f"{C}/slots_2026-11-14_{h}.json")) if s["lang"] != "english"}
A = {}
for l in open(f"{C}/asr.jsonl"):
    r = json.loads(l)
    if r["ok"] and r["slot"] in S: A[(r["slot"], r["piece"])] = r
out = {}
for sid, s in sorted(S.items()):
    air = datetime.datetime.fromisoformat(s["air"]); segs = []
    for k in range(12):
        r = A.get((sid, k))
        if not r: continue
        for j, g in enumerate(r["segments"] or []):
            tx = " ".join((g.get("text") or "").split())
            if not tx: continue
            st, en = k * PIECE + float(g["start"]), k * PIECE + float(g["end"])
            segs.append({"seg": sid * 10000 + k * 100 + j, "start": st, "end": en, "text": tx,
                         "air_start": (air + datetime.timedelta(seconds=st)).strftime("%Y-%m-%d %H:%M:%S"),
                         "air_end": (air + datetime.timedelta(seconds=en)).strftime("%Y-%m-%d %H:%M:%S")})
    out[sid] = {**{x: s[x] for x in ("slot", "channel", "channel_name", "lang", "air", "hour")}, "segs": segs,
                "pieces": len({k for (a, k) in A if a == sid})}
print(len(out), "slots,", sum(len(v["segs"]) for v in out.values()), "segments", flush=True)
t = time.time(); sat = SaT("sat-12l-sm"); print("loaded", round(time.time() - t, 1), "s", flush=True)
t0 = time.time()
for n, (sid, v) in enumerate(out.items()):
    words, ws = [], []
    for i, g in enumerate(v["segs"]):
        for w in g["text"].split(): words.append(w); ws.append(i)
    text = " ".join(words); starts, p = [], 0
    for w in words: starts.append(p); p += len(w) + 1
    pr = np.asarray(sat.predict_proba(text), float) if text else np.zeros(0)
    ends = starts[1:] + [len(text)]
    v["words"], v["word_seg"] = words, ws
    v["pb"] = [round(float(pr[a:b].max()), 5) if b > a else 0.0 for a, b in zip(starts, ends)]
    if n % 10 == 0: print(n, sid, v["lang"], len(words), "words", round(time.time() - t0), "s", flush=True)
json.dump(out, open(f"{B}/s14/units14.json", "w"), ensure_ascii=False)
print("done", round(time.time() - t0), "s", flush=True)
