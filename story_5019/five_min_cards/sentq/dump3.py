"""Print pool3 pieces for blind labelling: question text + pid + evidence only (no system / band)."""
import json, sys
P = json.load(open("pool3.json")); Q = {q["q"]: q["text"] for q in json.load(open("queries2.json"))}
for k in sys.argv[1:]:
    print(f"=== {k}: {Q[k]}  ({len(P[k])} pieces)")
    for p in P[k]:
        print(f"{p['pid']} | {p['text']}")
