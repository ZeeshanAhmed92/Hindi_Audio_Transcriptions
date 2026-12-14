"""PLAN7: SaT newline probability after every word of each gold hour (CPU, 4 threads).
   python sat_probs.py <sat-12l-sm|sat-3l-sm> <regional|english>  -> probs_<model>_<input>.json
Word boundary prob after word j = max over the characters from word j's start to word j+1's start (word + its space)."""
import json, os, sys, time
import numpy as np, torch
torch.set_num_threads(4)
from wtpsplit import SaT
B = os.path.dirname(os.path.abspath(__file__)); M, INP = sys.argv[1], sys.argv[2]
H = json.load(open(f"{B}/hours.json"))
EN = {}
if INP == "english":
    for l in open(f"{B}/trans.jsonl"):
        r = json.loads(l); EN[(r["lang"], r["seg"])] = " ".join(r["en"].replace("**", "").split())
t = time.time(); sat = SaT(M); print("loaded", M, round(time.time() - t, 1), "s", flush=True)
out = {}
for lang, h in H.items():
    words, wc = [], []
    for i, c in enumerate(h["chunks"]):
        txt = c["text"] if INP == "regional" else EN[(lang, c["seg"])]
        for w in txt.split(): words.append(w); wc.append(i)
    text = " ".join(words); starts, p = [], 0
    for w in words: starts.append(p); p += len(w) + 1
    t = time.time(); pr = np.asarray(sat.predict_proba(text), float); secs = time.time() - t
    ends = starts[1:] + [len(text)]
    pb = [float(pr[a:b].max()) if b > a else 0.0 for a, b in zip(starts, ends)]
    out[lang] = {"words": words, "word_chunk": wc, "pb": [round(x, 5) for x in pb], "secs": round(secs, 2),
                 "chars": len(text)}
    print(f"{lang:9} words {len(words):5} chars {len(text):6} {secs:6.1f} s  boundaries>0.25 {sum(x > 0.25 for x in pb)}", flush=True)
json.dump(out, open(f"{B}/probs_{M}_{INP}.json", "w"), ensure_ascii=False)
