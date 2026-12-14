"""Score the blind labels (labels.tsv) for card search (12B cards) vs today's live search, 30 sentence queries + 4 negatives.
Unit = (slot, 5-min window). Relevant = G (exact) or G+P (exact + close in context), reported separately.
Per system: top-10 precision; relevant units in the top 10; estimated relevant units in the WHOLE list
(top 10 + tail units x relevant share of a random 3-unit tail sample); pooled recall in the top 10 vs the union of both."""
import json, os, statistics as st, collections

D = os.path.dirname(os.path.abspath(__file__))
Q = json.load(open(f"{D}/queries.json")); P = json.load(open(f"{D}/pool.json")); depth = json.load(open(f"{D}/pool_depth.json"))
L = dict(l.rstrip("\n").split("\t")[:2] for l in open(f"{D}/labels.tsv") if "\t" in l)
live = json.load(open(f"{D}/live_out.json")); card = json.load(open(f"{D}/card_out.json"))
REL = {"exact": {"G"}, "exact+close": {"G", "P"}}
rows = []
for q in Q:
    if q.get("neg"):
        continue
    k = q["q"]; pcs = P[k]; r = {"q": k, "style": q["style"]}
    for rel_name, rel in REL.items():
        union = {p["unit"] for p in pcs if not p["tail"] and L[p["pid"]] in rel}
        for sysn in ("card", "live"):
            top = [p for p in pcs if p["sys"] == sysn and not p["tail"]]
            tail = [p for p in pcs if p["sys"] == sysn and p["tail"]]
            rt = sum(L[p["pid"]] in rel for p in top)
            tail_rate = (sum(L[p["pid"]] in rel for p in tail) / len(tail)) if tail else 0.0
            est_total = rt + depth[k][sysn]["tail_units"] * tail_rate
            r[(rel_name, sysn)] = {"n_top": len(top), "rel_top": rt, "prec": rt / len(top) if top else None,
                                   "recall_top": len({p["unit"] for p in top if L[p["pid"]] in rel}) / len(union) if union else None,
                                   "est_total": est_total, "units": depth[k][sysn]["units"]}
        r[(rel_name, "union_top")] = len(union)
    rows.append(r)


def agg(rs, rel_name, sysn):
    x = [r[(rel_name, sysn)] for r in rs]
    n = sum(v["n_top"] for v in x); g = sum(v["rel_top"] for v in x)
    rec = [v["recall_top"] for v in x if v["recall_top"] is not None]
    return {"returned_units": sum(v["units"] for v in x), "top10_units": n, "top10_relevant": g,
            "top10_precision": round(g / n, 3) if n else None,
            "precision_mean_per_query": round(st.mean(v["prec"] if v["prec"] is not None else 0 for v in x), 3),
            "top10_recall_vs_union_mean": round(st.mean(rec), 3) if rec else None,
            "est_relevant_in_whole_list": round(sum(v["est_total"] for v in x)),
            "queries_with_0_relevant": sum(v["rel_top"] == 0 for v in x)}


out = {}
for rel_name in REL:
    out[rel_name] = {s: agg(rows, rel_name, s) for s in ("card", "live")}
    out[rel_name]["union_top10_relevant_units"] = sum(r[(rel_name, "union_top")] for r in rows)
    out[rel_name]["by_style"] = {sty: {s: agg([r for r in rows if r["style"] == sty], rel_name, s) for s in ("card", "live")}
                                 for sty in sorted({r["style"] for r in rows})}
    wins = collections.Counter()
    for r in rows:
        a, b = r[(rel_name, "card")]["est_total"], r[(rel_name, "live")]["est_total"]
        wins["card" if a > b + 0.5 else "live" if b > a + 0.5 else "tie"] += 1
    out[rel_name]["queries_more_relevant_found"] = dict(wins)
out["negatives"] = {q["q"]: {"card_strict": card[q["q"]]["n_strict"], "card_wide": card[q["q"]]["n_wide"],
                             "live_rows": live[q["q"]]["total"]} for q in Q if q.get("neg")}
first = json.load(open(f"{D}/live_out_first.json"))
out["query_time_s"] = {"card_median": st.median(v["secs"] for v in card.values()),
                       "card_max": max(v["secs"] for v in card.values()),
                       "live_median_first_run": st.median(v["done_s"] for v in first.values()),
                       "live_max_first_run": max(v["done_s"] for v in first.values())}
json.dump({"summary": out, "per_query": [{"q": r["q"], **{f"{a}|{b}": v for (a, b), v in [(kk, vv) for kk, vv in r.items() if isinstance(kk, tuple)]}} for r in rows]},
          open(f"{D}/score2.json", "w"), indent=1, default=str)
print(json.dumps(out, indent=1))
print("\nper query: est. relevant (exact+close) card vs live | exact card vs live")
for r in rows:
    print(r["q"], r["style"], round(r[("exact+close", "card")]["est_total"]), round(r[("exact+close", "live")]["est_total"]), "|",
          round(r[("exact", "card")]["est_total"]), round(r[("exact", "live")]["est_total"]))
