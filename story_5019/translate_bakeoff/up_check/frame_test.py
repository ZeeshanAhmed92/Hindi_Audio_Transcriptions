"""Frame test (user 2026-11-15 "try both changes"): 20 English topics from 14 Nov (none about UP elections), each asked plain
and with request frames, through the running :5014 engine with qclean/words off and on. -> frame_test.jsonl"""
import json, sys, time, urllib.parse, urllib.request
TOPICS = ["Delhi air pollution", "Mahadev betting app case", "Gwalior oxygen tanker blast", "gold robbery in Thiruvananthapuram",
          "bus fire on Yamuna Expressway", "Jaipur truck accident", "flights suspended in the United States",
          "Australia vs England ODI", "Rinku Singh wedding", "Rahul Gandhi phone tapping allegations",
          "Iran claims on American drones", "Zelensky says US asked Ukraine to cede land", "NHRC letter on Children's Day",
          "POCSO case against Congress MLA in Jharkhand", "FIR against Bhagwant Mann's OSD", "India foreign exchange reserves",
          "Chhath Puja", "BLA attacks on Pakistani army", "stubble burning in Punjab", "Lawrence Bishnoi gang shooters arrested"]
FRAMES = ["{}", "all stories on {}", "news about {}", "show me reports on {}", "any updates on {}", "{} news"]
RUNS = [("off", 0, 0, FRAMES), ("clean", 1, 0, FRAMES), ("clean+words", 1, 1, ["{}", "all stories on {}"])]


def get(q, qc, w, band):
    u = "http://127.0.0.1:5014/api/dash/search?" + urllib.parse.urlencode({"q": q, "qclean": qc, "words": w, "wait": 1, "band": band, "page_size": 500})
    return json.load(urllib.request.urlopen(u, timeout=900))


out = open(sys.argv[1] if len(sys.argv) > 1 else "frame_test.jsonl", "a")
for name, qc, w, frames in RUNS:
    for t in TOPICS:
        for f in frames:
            q = f.format(t); t0 = time.time()
            d = {b: get(q, qc, w, b) for b in (6, 5, 4)}
            rec = {"run": name, "topic": t, "frame": f, "q": q, "secs": round(time.time() - t0, 1),
                   "rows": {b: [[r["story_id"], r["rr"], r.get("words", False)] for r in d[b]["rows"]] for b in d},
                   "cards": {k: v for k, v in d[6]["cards"].items() if k != "coverage"}}
            out.write(json.dumps(rec) + "\n"); out.flush()
            print(name, "|", q, "|", {b: len(d[b]["rows"]) for b in d}, rec["secs"], "s", flush=True)
