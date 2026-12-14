"""Synonym test of the running :5014 engine (user 2026-11-05 "do it"): the 30 labelled context questions, their
paraphrased twins (paraphrase30.py: same meaning, other words) and misspelt twins, each sent once to a freshly started
engine (cold). Per set: labelled relevant chunks in Matches (and Matches + Lower confidence), other labelled chunks in
Matches (wrong), search seconds; and how far a paraphrase agrees with its original (shared chunks / union, Matches).
   python para_test.py <tag>      -> para_<tag>.json"""
import json, sys, time, urllib.parse, urllib.request
import numpy as np

C = "/home/mediaplanet/.cache/five_min_cards"
sys.path.insert(0, C)
import score_tune40 as st  # noqa: E402
import paraphrase30 as pp  # noqa: E402

TAG = sys.argv[1]
LABS = set(st.IDS)
health = json.load(urllib.request.urlopen("http://127.0.0.1:5014/api/health", timeout=10))


def get(text, band, **kw):
    """every row of the band (pages of 500), so a relevant chunk past row 500 still counts"""
    d = json.load(urllib.request.urlopen("http://127.0.0.1:5014/api/dash/search?" + urllib.parse.urlencode(
        {"q": text, "page_size": 500, "band": band, **kw}), timeout=3600))
    page = 1
    while len(d["rows"]) < d["total"]:
        page += 1
        d["rows"] += json.load(urllib.request.urlopen("http://127.0.0.1:5014/api/dash/search?" + urllib.parse.urlencode(
            {"q": text, "page_size": 500, "band": band, "page": page, **kw}), timeout=3600))["rows"]
    return d


SETS = {"original": [q[0] for q in st.CONTEXT], "paraphrase": pp.PARA, "misspelt": [q[1] for q in st.CONTEXT]}
if len(sys.argv) > 2:
    SETS = {k: v for k, v in SETS.items() if k in sys.argv[2].split(",")}
rows, got = [], {}
for name, qs in SETS.items():
    for k, text in enumerate(qs):
        rel = set(st.CONTEXT[k][2])
        t = time.time(); d6 = get(text, 6); secs = time.time() - t
        first_rows = {f'{r["slot_id"]}_{r["win"]:02d}' for r in d6["rows"]}
        if d6.get("rerank_pending"):                     # progressive engine: the first answer, then the finished one
            d6 = get(text, 6, wait=1)
        total_s = time.time() - t; d5 = get(text, 5, wait=1)
        m = {f'{r["slot_id"]}_{r["win"]:02d}' for r in d6["rows"]}; low = {f'{r["slot_id"]}_{r["win"]:02d}' for r in d5["rows"]}
        got[(name, k)] = m
        c = d6["cards"]
        rows.append({"set": name, "k": k, "q": text, "rel": len(rel), "found": len(m & rel), "found_with_lower": len((m | low) & rel),
                     "wrong": len((m & LABS) - rel), "matches": len(m), "lower": len(low), "secs": round(secs, 2),
                     "first_found": len(first_rows & rel), "first_matches": len(first_rows), "total_s": round(total_s, 2),
                     "rerank_s": c["secs"]["rerank"], "checked": c["checked"], "candidates": c["candidates"], "stop": c["stop"]})
        print(f'{TAG} {name:10s} {k:2d} found {rows[-1]["found"]}/{len(rel)} (+lower {rows[-1]["found_with_lower"]}) wrong {rows[-1]["wrong"]} '
              f'matches {len(m):3d} {secs:4.1f}s checked {c["checked"]}/{c["candidates"]} | {text[:50]}', flush=True)
summ = {"health": {k: health.get(k) for k in ("cut", "cut_multi", "rr_low", "skip_matched", "rr_sub", "rr_budget_s", "stop_empty")}}
for name in SETS:
    R = [r for r in rows if r["set"] == name]
    summ[name] = {"found": f'{sum(r["found"] for r in R)}/{sum(r["rel"] for r in R)}',
                  "found_with_lower": sum(r["found_with_lower"] for r in R), "wrong": sum(r["wrong"] for r in R),
                  "matches": sum(r["matches"] for r in R), "secs_median": round(float(np.median([r["secs"] for r in R])), 2),
                  "secs_p90": round(float(np.percentile([r["secs"] for r in R], 90)), 2), "secs_max": max(r["secs"] for r in R),
                  "first_found": sum(r.get("first_found", 0) for r in R), "first_matches": sum(r.get("first_matches", 0) for r in R),
                  "finish_median": round(float(np.median([r.get("total_s", r["secs"]) for r in R])), 2),
                  "finish_p90": round(float(np.percentile([r.get("total_s", r["secs"]) for r in R], 90)), 2),
                  "finish_max": max(r.get("total_s", r["secs"]) for r in R)}
jac = [len(got[("original", k)] & got[("paraphrase", k)]) / max(1, len(got[("original", k)] | got[("paraphrase", k)])) for k in range(30)
       if ("original", k) in got and ("paraphrase", k) in got] or [0]
summ["paraphrase_vs_original_overlap_median"] = round(float(np.median(jac)), 3)
summ["paraphrase_vs_original_overlap_mean"] = round(float(np.mean(jac)), 3)
print(json.dumps(summ, indent=1))
json.dump({"summary": summ, "rows": rows}, open(f"{C}/para_{TAG}.json", "w"), indent=1, ensure_ascii=False)
