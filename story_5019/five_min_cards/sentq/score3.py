"""Score the no-limit test from blind labels (labels2.tsv: pid<TAB>G|P|N), written before any label existed.
Per question and search: estimated relevant units in the WHOLE result list = sum over strata of (units in stratum x
relevant share of its labelled units). Pooled recall: est. relevant found / est. relevant found by either search, where
the union = new search's relevant + relevant units only the current search found (and symmetrically; the two are averaged).
Relevant = G (exact) or G+P (exact + close), reported separately. Card search also at stricter cuts (>=.25, >=.10)."""
import json, os, statistics as st

D = os.path.dirname(os.path.abspath(__file__))
Q = json.load(open(f"{D}/queries2.json")); P = json.load(open(f"{D}/pool2.json")); STR = json.load(open(f"{D}/pool2_strata.json"))
L = dict(l.rstrip("\n").split("\t")[:2] for l in open(f"{D}/labels2.tsv") if "\t" in l)
card = json.load(open(f"{D}/card_out2.json")); live = json.load(open(f"{D}/live_out2.json"))
REL = {"exact": "G", "exact+close": "GP"}
CUTS = {"card(p>=.05)": {"p>=.50", "p.25-.50", "p.10-.25", "p.05-.10"}, "card(p>=.10)": {"p>=.50", "p.25-.50", "p.10-.25"},
        "card(p>=.25)": {"p>=.50", "p.25-.50"}}


def est(k, sysn, rel, bands=None, only=None):
    """(units, est. relevant) for one search over its strata; only=False keeps units the other search did not find."""
    n = r = 0.0
    for s in STR[k]["strata"]:
        if s["sys"] != sysn or (bands and s["band"] not in bands) or (only is not None and s["also_other"] != only):
            continue
        labs = [L[p["pid"]] for p in P[k] if p["sys"] == sysn and p["band"] == s["band"] and p["also_other"] == s["also_other"]]
        n += s["n"]; r += s["n"] * (sum(x in rel for x in labs) / len(labs) if labs else 0.0)
    return n, r


rows = []
for q in Q:
    if q.get("neg"):
        continue
    k = q["q"]; row = {"q": k, "style": q["style"], "text": q["text"]}
    for rn, rel in REL.items():
        cn, cr = est(k, "card", rel); ln, lr = est(k, "live", rel)
        union = ((cr + est(k, "live", rel, only=False)[1]) + (lr + est(k, "card", rel, only=False)[1])) / 2
        row[rn] = {"union": union, "live": {"units": ln, "rel": lr}}
        for name, bands in CUTS.items():
            n, r = est(k, "card", rel, bands)
            row[rn][name] = {"units": n, "rel": r}
    rows.append(row)


def agg(rs, rn, sysn):
    u = sum(r[rn][sysn]["units"] for r in rs); g = sum(r[rn][sysn]["rel"] for r in rs); un = sum(r[rn]["union"] for r in rs)
    rec = [min(1.0, r[rn][sysn]["rel"] / r[rn]["union"]) for r in rs if r[rn]["union"] > 0]
    return {"results_returned": round(u), "est_relevant_found": round(g, 1), "precision": round(g / u, 3) if u else None,
            "recall_pooled": round(g / un, 3) if un else None, "recall_mean_per_question": round(st.mean(rec), 3) if rec else None,
            "questions_with_0_relevant": sum(r[rn][sysn]["rel"] < 0.5 for r in rs)}


out = {rn: {s: agg(rows, rn, s) for s in ["card(p>=.05)", "card(p>=.10)", "card(p>=.25)", "live"]} for rn in REL}
for rn in REL:
    out[rn]["union_est_relevant"] = round(sum(r[rn]["union"] for r in rows), 1)
    out[rn]["by_style"] = {sty: {s: agg([r for r in rows if r["style"] == sty], rn, s) for s in ("card(p>=.05)", "live")}
                           for sty in sorted({r["style"] for r in rows})}
out["negatives"] = {q["q"]: {"card_units_p>=.05": len({(h["slot"], h["win"]) for h in card[q["q"]]["hits"] if h["p"] >= .05}),
                             "live_rows": live[q["q"]]["total"]} for q in Q if q.get("neg")}
out["time_s"] = {"card_exhaustive_median": st.median(v["secs"] for v in card.values()),
                 "live_median": st.median(v["done_s"] for v in live.values())}
json.dump({"summary": out, "per_question": rows}, open(f"{D}/score3.json", "w"), indent=1)
print(json.dumps(out, indent=1))
for r in rows:
    e, c = r["exact"], r["exact+close"]
    print(r["q"], r["style"], "| exact: card", round(e["card(p>=.05)"]["rel"]), "live", round(e["live"]["rel"]), "union", round(e["union"]),
          "| ex+close: card", round(c["card(p>=.05)"]["rel"]), "live", round(c["live"]["rel"]), "union", round(c["union"]))
