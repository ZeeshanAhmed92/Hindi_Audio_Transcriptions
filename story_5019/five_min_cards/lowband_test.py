"""Lower-confidence group: 0.06 vs 0.07 (user 2026-11-04 "lower confidence group should be between 0.06 or 0.07 to 0.1,
i think 0.02 to 0.1 will bring lot un related"). The running :5014 engine with CARD_RR_LOW=0.06; the 0.07 group is the
same rows with p >= .07. The 30 context questions + misspelt twins + the user's Godavari pair: per band, labelled
relevant chunks it adds (not already in Matches), other labelled chunks it brings (wrong), and all rows it brings; a
sample of rows to read for the unlabelled part.
   python lowband_test.py      -> lowband_test.json"""
import json, sys, urllib.parse, urllib.request
import numpy as np

C = "/home/mediaplanet/.cache/five_min_cards"
sys.path.insert(0, C)
import score_tune40 as st  # noqa: E402

LABS = set(st.IDS)
CUTS = [float(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "0.06,0.07").split(",")]
OUT = sys.argv[2] if len(sys.argv) > 2 else f"{C}/lowband_test.json"
secs = []
QS = [(m, q[i], set(q[2])) for m, i in (("context", 0), ("misspelt", 1)) for q in st.CONTEXT] + \
     [("user", "is there anything on godawari river", set()), ("user", "is there anything on devotee at godavari river", set())]


def get(text, band):
    return json.load(urllib.request.urlopen("http://127.0.0.1:5014/api/dash/search?" + urllib.parse.urlencode(
        {"q": text, "page_size": 500, "band": band}), timeout=600))


out, sample = [], []
for mode, text, rel in QS:
    d6 = get(text, 6); main = d6["rows"]; low = get(text, 5)["rows"]; secs.append(d6["cards"]["secs"]["total"])
    have = {f'{r["slot_id"]}_{r["win"]:02d}' for r in main}
    r = {"mode": mode, "q": text, "matches": len(main), "found_main": len(have & rel), "secs": secs[-1]}
    for cut in CUTS:
        rows = [x for x in low if x["p"] >= cut]
        ids = {f'{x["slot_id"]}_{x["win"]:02d}' for x in rows}
        r[str(cut)] = {"rows": len(rows), "relevant_added": len((ids & rel) - have), "wrong_labelled": len((ids & LABS) - rel),
                       "from_cards": sum(not x["tag"].startswith("Lower · in transcript") for x in rows)}
    out.append(r)
    sample += [(text[:45], x["p"], x["channel_name"][:18], x["about"][:110]) for x in low[:4]]
    print(f'{mode:8s} matches {r["matches"]:3d} {secs[-1]:.1f}s | ' + " | ".join(f'{c}: +{r[str(c)]["rows"]} rows +{r[str(c)]["relevant_added"]} rel '
          f'{r[str(c)]["wrong_labelled"]} wrong' for c in CUTS) + f' | {text[:45]}', flush=True)
summ = {str(cut): {k: sum(r[str(cut)][k] for r in out) for k in ("rows", "relevant_added", "wrong_labelled", "from_cards")} for cut in CUTS}
summ["search_secs_median"] = float(np.median(secs)); summ["search_secs_p90"] = float(np.percentile(secs, 90)); summ["search_secs_max"] = max(secs)
summ["matches_total"] = sum(r["matches"] for r in out)
print(json.dumps(summ, indent=1))
json.dump({"summary": summ, "rows": out, "sample": sample}, open(OUT, "w"), indent=1, ensure_ascii=False)
