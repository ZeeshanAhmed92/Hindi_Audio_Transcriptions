"""Seeds for the 4-hour question set: 10 per new hour (20, 22, 23 of 31 Oct), md5 order with a fixed salt, per-language
caps per hour, one seed per channel. Prints each seed's first ~1500 characters (stored hour transcript) for writing."""
import hashlib, json, collections
CAP = {"hindi": 4, "english": 2, "marathi": 1, "telugu": 1, "gujarati": 1, "tamil": 1, "bengali": 1, "malayalam": 1,
       "kannada": 1, "punjabi": 1, "assamese": 1, "odia": 1}
out = []; text = []
for H in ("20", "22", "23"):
    W = json.load(open(f"../windows_2026-10-31_{H}.json"))
    order = sorted(W, key=lambda w: hashlib.md5(("sentq2-2026-11-01|" + w["id"]).encode()).hexdigest())
    n = collections.Counter(); chans = set(); k = 0
    for w in order:
        if k >= 10:
            break
        if w["channel"] in chans or n[w["lang"]] >= CAP.get(w["lang"], 0):
            continue
        n[w["lang"]] += 1; chans.add(w["channel"]); k += 1
        sid = f"T{len(out)+1:02d}"; out.append({"seed": sid, "hour": H, "id": w["id"], "lang": w["lang"], "channel": w["channel"]})
        text.append(f"===== {sid} {H}:00 {w['id']} {w['lang']} {w['channel']}\n{w['lines'][:1500]}\n")
json.dump(out, open("seeds.json", "w"), indent=1); open("seeds_text.txt", "w").write("\n".join(text))
print(len(out), collections.Counter(s["lang"] for s in out))
