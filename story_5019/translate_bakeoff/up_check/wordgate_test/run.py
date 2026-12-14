"""Word-step test (PLAN.txt): every question x setups A-D on the :5064 engine COPY (two tabs, wait=1) -> results.json"""
import json, time, urllib.parse, urllib.request
U = "/home/mediaplanet/.cache/translate_bakeoff/up_check"
SETS = {"S1": json.load(open(f"{U}/wordforms_test/questions.json"))["questions"] + json.load(open(f"{U}/wordforms_test/questions2.json"))["questions"],
        "S2": json.load(open(f"{U}/other_ctx_test/questions3.json"))["questions"],
        "S3": json.load(open("questions4.json"))["questions"],
        "IN": ["Stories on hindu vote", "Stories on under 19 Asia cup"]}
SETUPS = {"A": {}, "B": {"forms": "1"}, "C": {"forms": "1", "plural": "1", "gate": "1"},
          "D": {"forms": "1", "plural": "1", "gate": "1", "scope": "story"}}
def get(q, band, kw):
    p = {"q": q, "band": band, "wait": "1", "page_size": "500", **kw}
    with urllib.request.urlopen("http://127.0.0.1:5064/api/dash/search?" + urllib.parse.urlencode(p), timeout=900) as r:
        return json.load(r)
out = {}
for sname, qs in SETS.items():
    for q in qs:
        out[q] = {"set": sname}
        for name, kw in SETUPS.items():
            t = time.time(); d6 = get(q, "6", kw); d7 = get(q, "7", kw)
            rows = [{"id": r["story_id"], "tab": "direct" if b == 6 else "context", "level": r["tag"].split(" ·")[0],
                     "p": r["p"], "sim": r["sim"], "words": bool(r.get("words"))} for b, d in ((6, d6), (7, d7)) for r in d["rows"]]
            out[q][name] = {"rows": rows, "words": d6["cards"].get("words"), "secs": round(time.time() - t, 1),
                            "total6": d6["total"], "total7": d7["total"]}
            w = d6["cards"].get("words") or {}
            print(f"{sname} {q[:34]:34} {name} direct {d6['total']:4} context {d7['total']:3} yourwords "
                  f"{sum(r['level']=='Your words' for r in rows):3} gated {w.get('gated_out', '-')}  {out[q][name]['secs']} s", flush=True)
        json.dump(out, open("results.json", "w"), indent=0)
print("DONE", flush=True)
