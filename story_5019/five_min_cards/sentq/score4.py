"""Score the card-embedding benchmark from blind labels (labels3.tsv: pid<TAB>G|P|N), written before any label existed.
Per question and search: est. relevant windows in the whole result list = sum over strata of (windows in stratum x
relevant share of its labelled windows). Pooled recall = est. relevant found / est. relevant found by either search
(union = this search's relevant + relevant windows only the other search found; both directions averaged). Relevant = G
(exact) or G+P (exact + close), reported separately. Embedding search at cuts .50/.45/.40/.35/.30."""
import json, os, statistics as st

D = os.path.dirname(os.path.abspath(__file__))
Q = json.load(open(f"{D}/queries2.json")); P = json.load(open(f"{D}/pool3.json")); STR = json.load(open(f"{D}/pool3_strata.json"))
L = dict(l.rstrip("\n").split("\t")[:2] for l in open(f"{D}/labels3.tsv") if "\t" in l)
emb = json.load(open(f"{D}/emb_out.json")); live = json.load(open(f"{D}/live_out2.json"))
REL = {"exact": "G", "exact+close": "GP"}
ORDER = ["s>=.50", "s.45-.50", "s.40-.45", "s.35-.40", "s.30-.35"]
CUTS = {f"emb(>={c})": set(ORDER[:i + 1]) for i, c in enumerate([".50", ".45", ".40", ".35", ".30"])}
SYSTEMS = list(CUTS) + ["live"]


def est(k, sysn, rel, bands=None, only=None):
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
        en, er = est(k, "emb", rel); ln, lr = est(k, "live", rel)
        union = ((er + est(k, "live", rel, only=False)[1]) + (lr + est(k, "emb", rel, only=False)[1])) / 2
        row[rn] = {"union": union, "live": {"units": ln, "rel": lr}}
        for name, bands in CUTS.items():
            n, r = est(k, "emb", rel, bands)
            row[rn][name] = {"units": n, "rel": r}
    rows.append(row)


def agg(rs, rn, sysn):
    u = sum(r[rn][sysn]["units"] for r in rs); g = sum(r[rn][sysn]["rel"] for r in rs); un = sum(r[rn]["union"] for r in rs)
    rec = [min(1.0, r[rn][sysn]["rel"] / r[rn]["union"]) for r in rs if r[rn]["union"] > 0]
    return {"results_returned": round(u), "est_relevant_found": round(g, 1), "precision": round(g / u, 3) if u else None,
            "recall_pooled": round(g / un, 3) if un else None, "recall_mean_per_question": round(st.mean(rec), 3) if rec else None,
            "questions_with_0_relevant": sum(r[rn][sysn]["rel"] < 0.5 for r in rs)}


out = {rn: {s: agg(rows, rn, s) for s in SYSTEMS} for rn in REL}
for rn in REL:
    out[rn]["union_est_relevant"] = round(sum(r[rn]["union"] for r in rows), 1)
    out[rn]["by_style"] = {sty: {s: agg([r for r in rows if r["style"] == sty], rn, s) for s in SYSTEMS}
                           for sty in sorted({r["style"] for r in rows})}


def neg_units(k, c):
    return len({(h["slot"], h["win"]) for h in emb[k]["hits"] if h["sim"] >= c})


out["negatives"] = {q["q"]: {**{f"emb_windows>={c}": neg_units(q["q"], c) for c in (.30, .35, .40, .45, .50)},
                             "live_rows": live[q["q"]]["total"]} for q in Q if q.get("neg")}
out["time_s"] = {"emb_median_cpu": st.median(v["secs"] for v in emb.values()),
                 "live_median": st.median(v["done_s"] for v in live.values())}
json.dump({"summary": out, "per_question": rows}, open(f"{D}/score4.json", "w"), indent=1)
print(json.dumps(out, indent=1))
for r in rows:
    e, c = r["exact"], r["exact+close"]
    print(r["q"], r["style"], "| exact: emb.40", round(e["emb(>=.40)"]["rel"]), "emb.30", round(e["emb(>=.30)"]["rel"]),
          "live", round(e["live"]["rel"]), "union", round(e["union"]),
          "| ex+close: emb.40", round(c["emb(>=.40)"]["rel"]), "live", round(c["live"]["rel"]), "union", round(c["union"]))
