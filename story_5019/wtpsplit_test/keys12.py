"""PLAN12 R3 keys: the stories I labelled on-topic earlier (old 14 Nov stories), Indian channels only -> s14/keys12.json
 hindu vote: hv_returned.txt minus BORDER/JUNK + hv_missed ON (recall check 20-21 Nov, make_excel.py sets)
 U19: :5019 b6+b7 rows minus the 1 junk + U19M on-topic (make_excel.py)      UP elections: judge_test.py LAB == Y (37)"""
import json, os, re
R = os.path.expanduser("~/.cache/translate_bakeoff/up_check/recall_check_nov20"); U = os.path.dirname(R)
B = os.path.dirname(os.path.abspath(__file__))
M = {m["id"]: m for m in json.load(open(os.path.expanduser("~/.cache/translate_bakeoff/clips_nov14/stories/index/meta.json")))}
src = open(f"{R}/make_excel.py").read(); ns = {}
exec(src[src.index("BORDER = {"): src.index("for n, l in enumerate(hv_lines")], ns)
hv_lines = [l for l in open(f"{R}/hv_returned.txt") if l.strip()]
hv = {l.split()[0] for n, l in enumerate(hv_lines, 1) if n not in ns["BORDER"] and n not in ns["JUNK"]}
exec(src[src.index("ON = {1, 2,"): src.index("rows = []", src.index("ON = {1, 2,"))], ns)
hv_m = re.findall(r"^## (\S+)", open(f"{R}/hv_missed.txt").read(), re.M)
hv |= {s for n, s in enumerate(hv_m, 1) if n in ns["ON"]}
u19 = {r["story_id"] for b in ("b6", "b7") for r in json.load(open(f"{R}/s5019_Stories_on_under_19_Asia_cup_{b}.json"))["rows"]} - {"357202915_045"}
exec(src[src.index("U19M = ["): src.index("rows = []", src.index("U19M = ["))], ns)
u19 |= {s for s, lab, _, _ in ns["U19M"] if lab == "on-topic"}
js = open(f"{U}/judge_test.py").read(); nj = {}; exec(js[js.index('Y = "Y"'): js.index("SYS = ")], nj)
up = {s for s, v in nj["LAB"].items() if v == "Y"}
out = {}
for q, S in (("Stories on hindu vote", hv), ("Stories on under 19 Asia cup", u19), ("UP elections", up)):
    items = [{"id": s, "slot": M[s]["slot"], "start_sec": M[s]["start_sec"], "end_sec": M[s]["end_sec"], "lang": M[s]["lang"],
              "hour": M[s]["start"][:13]} for s in sorted(S)]
    out[q] = [x for x in items if x["lang"] != "english"]
    print(f"{q:30} on-topic {len(items):3}  Indian channels {len(out[q]):3}")
json.dump(out, open(f"{B}/s14/keys12.json", "w"), indent=0)
