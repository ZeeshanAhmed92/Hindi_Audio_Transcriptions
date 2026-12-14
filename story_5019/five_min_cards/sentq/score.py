"""Score the blind labels (labels.tsv: pid<TAB>G|P|N) per system, written before any label existed.
Unit = (slot, 5-min window). A unit is genuine if any evidence for it was labelled G. Per query and system (top 10
distinct units): G share (precision), G+P share, genuine units found, share of the union of genuine units both systems
found (pooled recall). Card search also at the strict cut (p >= .25 only). Negatives: units each system returns."""
import json, os, collections, statistics as st

D = os.path.dirname(os.path.abspath(__file__))
Q = json.load(open(f"{D}/queries.json")); P = json.load(open(f"{D}/pool.json"))
L = dict(l.rstrip("\n").split("\t")[:2] for l in open(f"{D}/labels.tsv") if "\t" in l)
live = json.load(open(f"{D}/live_out.json")); card = json.load(open(f"{D}/card_out.json"))
rows = []
for q in Q:
    if q.get("neg"):
        continue
    pcs = P[q["q"]]; gu = {p["unit"] for p in pcs if L.get(p["pid"]) == "G"}
    r = {"q": q["q"], "style": q["style"], "union_G": len(gu)}
    for name, keep in (("live", lambda p: p["sys"] == "live"), ("card", lambda p: p["sys"] == "card"),
                       ("card_strict", lambda p: p["sys"] == "card" and p.get("p", 0) >= .25)):
        mine = [p for p in pcs if keep(p)]
        lab = [L.get(p["pid"], "?") for p in mine]
        r[name] = {"n": len(mine), "G": lab.count("G"), "P": lab.count("P"), "N": lab.count("N"),
                   "prec": round(lab.count("G") / len(mine), 3) if mine else None,
                   "rel": round((lab.count("G") + lab.count("P")) / len(mine), 3) if mine else None,
                   "recall": round(len({p["unit"] for p in mine if L.get(p["pid"]) == "G"}) / len(gu), 3) if gu else None}
    r["live_secs"] = live[q["q"]]["done_s"]; r["card_secs"] = card[q["q"]]["secs"]
    rows.append(r)


def agg(rs, name):
    n = sum(r[name]["n"] for r in rs); g = sum(r[name]["G"] for r in rs); p = sum(r[name]["P"] for r in rs)
    rec = [r[name]["recall"] for r in rs if r[name]["recall"] is not None]
    pq = [r[name]["prec"] if r[name]["prec"] is not None else 0.0 for r in rs]
    return {"units": n, "G": g, "prec_pooled": round(g / n, 3) if n else None, "rel_pooled": round((g + p) / n, 3) if n else None,
            "prec_mean_per_query": round(st.mean(pq), 3), "recall_mean": round(st.mean(rec), 3) if rec else None,
            "queries_with_0_G": sum(r[name]["G"] == 0 for r in rs)}


out = {"per_query": rows, "all": {}, "by_style": {}, "negatives": {}, "time": {}}
for name in ("live", "card", "card_strict"):
    out["all"][name] = agg(rows, name)
    for s in sorted({r["style"] for r in rows}):
        out["by_style"].setdefault(s, {})[name] = agg([r for r in rows if r["style"] == s], name)
for q in Q:
    if q.get("neg"):
        out["negatives"][q["q"]] = {"live_rows": live[q["q"]]["total"],
                                    "live_units": len({(x["slot_id"], int(x["start_sec"] // 300)) for x in live[q["q"]]["rows"]}),
                                    "card_strict": card[q["q"]]["n_strict"], "card_wide": card[q["q"]]["n_wide"]}
out["time"] = {"live_median_s": st.median(r["live_secs"] for r in rows), "card_median_s": st.median(r["card_secs"] for r in rows)}
json.dump(out, open(f"{D}/score.json", "w"), indent=1)
print(json.dumps({k: out[k] for k in ("all", "by_style", "negatives", "time")}, indent=1))
for r in rows:
    print(r["q"], r["style"], "unionG", r["union_G"], "| live", r["live"]["G"], "/", r["live"]["n"],
          "| card", r["card"]["G"], "/", r["card"]["n"], "| strict", r["card_strict"]["G"], "/", r["card_strict"]["n"])
