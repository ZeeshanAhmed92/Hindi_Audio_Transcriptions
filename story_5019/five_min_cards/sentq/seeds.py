"""Seed windows for the sentence-query test: md5 order with a fixed salt, per-language caps, skipping windows whose
cards were read during the speed test. Prints each seed's first ~1600 characters for query writing."""
import hashlib, json, collections
W = json.load(open("../windows_2026-10-31_21.json"))
SEEN = {"285223571_00", "285223091_00", "285223422_00", "285223053_00", "285223128_00", "285223016_00", "285223274_00"}
SEEN_SLOTS = {int(i.split("_")[0]) for i in SEEN}
CAP = {"hindi": 10, "english": 5, "marathi": 3, "telugu": 3, "gujarati": 2, "tamil": 2, "bengali": 2, "malayalam": 1,
       "punjabi": 1, "assamese": 1}
order = sorted(W, key=lambda w: hashlib.md5(("sentq-2026-11-01|" + w["id"]).encode()).hexdigest())
n = collections.Counter(); S = []; slots = set()
for w in order:
    if w["slot"] in SEEN_SLOTS or w["slot"] in slots or n[w["lang"]] >= CAP.get(w["lang"], 0):
        continue
    n[w["lang"]] += 1; slots.add(w["slot"]); S.append(w)
json.dump([{"seed": f"S{i+1:02d}", "id": w["id"], "lang": w["lang"], "channel": w["channel"]} for i, w in enumerate(S)],
          open("seeds.json", "w"), indent=1)
for i, w in enumerate(S):
    print(f"===== S{i+1:02d} {w['id']} {w['lang']} {w['channel']}\n{w['lines'][:1600]}\n")
