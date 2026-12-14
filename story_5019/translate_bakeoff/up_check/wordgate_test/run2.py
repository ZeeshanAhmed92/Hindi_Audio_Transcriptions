"""PLAN2.txt runs: S5 (questions5.json) + IN x setups on an engine COPY.   python run2.py PORT OUT.json SETUP [SETUP ...]
Setups: A live, C forms+plural+gate, N C+near=12, L (= A on the large-reranker engine)."""
import json, sys, time, urllib.parse, urllib.request
PORT, OUT, NAMES = sys.argv[1], sys.argv[2], sys.argv[3:]
QF = __import__("os").environ.get("QFILE", "questions5.json"); SET = "S6" if "6" in QF else "S5"
QS = [(SET, q) for q in json.load(open(QF))["questions"]] + \
     ([] if SET == "S6" else [("IN", q) for q in ("Stories on hindu vote", "Stories on under 19 Asia cup")])
SETUPS = {"A": {}, "L": {}, "LC": {"forms": "1", "plural": "1", "gate": "1"}, "LN": {"forms": "1", "plural": "1", "gate": "1", "near": "12"}, "C": {"forms": "1", "plural": "1", "gate": "1"},
          "N": {"forms": "1", "plural": "1", "gate": "1", "near": "12"}}
def get(q, band, kw):
    p = {"q": q, "band": band, "wait": "1", "page_size": "500", **kw}
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/dash/search?" + urllib.parse.urlencode(p), timeout=900) as r:
        return json.load(r)
out = {}
for sname, q in QS:
    out[q] = {"set": sname}
    for name in NAMES:
        kw = SETUPS[name]; t = time.time(); d6 = get(q, "6", kw); d7 = get(q, "7", kw)
        rows = [{"id": r["story_id"], "tab": "direct" if b == 6 else "context", "level": r["tag"].split(" ·")[0],
                 "p": r["p"], "sim": r["sim"], "words": bool(r.get("words"))} for b, d in ((6, d6), (7, d7)) for r in d["rows"]]
        c = d6["cards"]
        out[q][name] = {"rows": rows, "words": c.get("words"), "secs": round(time.time() - t, 1), "engine_secs": (c.get("secs") or {}),
                        "checked": c.get("checked"), "candidates": c.get("candidates"), "stop": c.get("stop"),
                        "total6": d6["total"], "total7": d7["total"]}
        w = c.get("words") or {}
        print(f"{sname} {q[:34]:34} {name} direct {d6['total']:4} context {d7['total']:3} yourwords "
              f"{sum(r['level']=='Your words' for r in rows):3} gated {w.get('gated_out', '-')} checked {c.get('checked')} "
              f"{out[q][name]['secs']} s", flush=True)
    json.dump(out, open(OUT, "w"), indent=0)
print("DONE", flush=True)
