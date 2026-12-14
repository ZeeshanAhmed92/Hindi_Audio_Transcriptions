import collections, json, os, re
B = os.path.expanduser("~/.cache/translate_bakeoff/clips_nov14"); SC = "/tmp/claude-1000/-home-mediaplanet-Projects-Hindi-Audio-Transcriptions/52406011-c3e5-4646-b35b-81e8daf721c6/scratchpad"
M = json.load(open(f"{B}/stories/index/meta.json")); T = json.load(open("trace.json"))
band = {}
for b in (6, 5):
    for r in json.load(open(f"{SC}/up_b{b}.json"))["rows"]: band[r["story_id"]] = (b, r["rr"])
EEL = re.compile(r"election|\bpolls?\b|electoral|\bS\.?\s?I\.?\s?R\b", re.I); EUP = re.compile(r"\bUP\b|Uttar Pradesh|U\.P\.")
idx = {s["id"]: s for s in M}
# carrying story per production chunk = overlapping story whose English has election + UP
carry = collections.Counter(); lost = []
for r in T:
    c = [s for s in r["stories"] if EEL.search(idx[s]["text"]) and EUP.search(idx[s]["text"])]
    if c:
        for s in c: carry[s] += 1
    else: lost.append(r)
print("production chunks:", len(T), "| carried by a story whose English says election + UP:", len(T) - len(lost), "| not:", len(lost))
print("stories carrying them:", len(carry), collections.Counter(idx[s]["type"] for s in carry))
G = [s for s in M if EEL.search(s["text"]) and EUP.search(s["text"])]
print("ALL stories in the index whose English says election + UP:", len(G), collections.Counter(s["type"] for s in G))
for t in ("news", "other", "ad"):
    L = [s for s in G if s["type"] == t]
    print(f"  {t:5}: Matches {sum(band.get(s['id'],(0,))[0]==6 for s in L)} | Lower {sum(band.get(s['id'],(0,))[0]==5 for s in L)} | neither {sum(s['id'] not in band for s in L)}")
print("stories in Matches/Lower WITHOUT election+UP words:", [ (s, band[s]) for s in band if not (EEL.search(idx[s]["text"]) and EUP.search(idx[s]["text"]))][:40])
json.dump([s["id"] for s in G], open("eng_up_election_ids.json", "w"))
print("\n--- production chunks not carried (first 25) ---")
for r in lost[:25]:
    print(r["slot"], int(r["a"]), r["types"], "| PROD:", r["prod"][:110], "| EN:", r["en"][:160])
