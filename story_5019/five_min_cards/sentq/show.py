import json, sys
P = json.load(open("pool.json")); Q = {q["q"]: q["text"] for q in json.load(open("queries.json"))}
for k in sys.argv[1].split(","):
    print(f"##### {k} | {Q[k]}")
    for p in P[k]:
        print(f"[{p['pid']}] {' '.join(p['text'].split())[:400]}")
