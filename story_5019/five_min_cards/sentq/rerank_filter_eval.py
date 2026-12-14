"""Embedding search + reranker check on the embedding's OWN candidates (not every card), scored on the blind labels of the
card-embedding benchmark (labels3.tsv, pool3). Reranker cuts .05 / .25 are the 24 Oct v3 card-test cuts (not tuned here).
A window is kept when one of its card entries with similarity >= C has reranker probability >= T (card_out2.json holds
the probability of every entry >= .01 for these 30 questions). Kept counts are exact; relevant kept is estimated per
stratum = stratum size x share of its labelled windows that are kept AND relevant. Recall vs score4's union."""
import json, collections
P = json.load(open("pool3.json")); L = dict(l.rstrip("\n").split("\t")[:2] for l in open("labels3.tsv") if "\t" in l)
E = json.load(open("emb_out.json")); R = json.load(open("card_out2.json")); LV = json.load(open("live_out2.json"))
S4 = {r["q"]: r for r in json.load(open("score4.json"))["per_question"]}
BANDS = [(0.50, 9, "s>=.50"), (0.45, 0.50, "s.45-.50"), (0.40, 0.45, "s.40-.45"), (0.35, 0.40, "s.35-.40"), (0.30, 0.35, "s.30-.35")]
Q = [k for k in P]
VARIANTS = [("emb>=.45", .45, None), ("emb>=.40", .40, None), ("emb>=.35", .35, None),
            ("emb>=.35 + rr>=.05", .35, .05), ("emb>=.35 + rr>=.25", .35, .25), ("emb>=.30 + rr>=.05", .30, .05),
            ("emb>=.30 + rr>=.25", .30, .25)]
tot = {v[0]: collections.Counter() for v in VARIANTS}; cand = collections.Counter()
for k in Q:
    p = {h["item"]: h["p"] for h in R[k]["hits"]}
    win = collections.defaultdict(list)
    for h in E[k]["hits"]:
        win[(h["slot"], h["win"])].append((h["sim"], p.get(h["item"], 0.0)))
    lu = {(r["slot_id"], int(r["start_sec"] // 300)) for r in LV[k]["rows"]}
    strata = collections.defaultdict(list)
    for u, xs in win.items():
        b = max(s for s, _ in xs)
        if b >= .30:
            strata[(next(n for lo, hi, n in BANDS if lo <= b < hi), u in lu)].append(u)
    lab = collections.defaultdict(list)
    for pc in P[k]:
        if pc["sys"] == "emb":
            s, w = pc["unit"].rsplit("_", 1)
            lab[(pc["band"], pc["also_other"])].append(((int(s), int(w)), L[pc["pid"]]))
    for name, C, T in VARIANTS:
        keep = lambda u: any(s >= C and (T is None or pp >= T) for s, pp in win[u])
        for key, units in strata.items():
            labs = lab.get(key, [])
            n = len(units); kept = sum(keep(u) for u in units)
            tot[name]["results"] += kept
            if labs:
                tot[name]["exact"] += n * sum(keep(u) and l == "G" for u, l in labs) / len(labs)
                tot[name]["close"] += n * sum(keep(u) and l in "GP" for u, l in labs) / len(labs)
    cand["items>=.35"] += sum(1 for h in E[k]["hits"] if h["sim"] >= .35)
    cand["items>=.30"] += sum(1 for h in E[k]["hits"] if h["sim"] >= .30)
UE = sum(S4[k]["exact"]["union"] for k in Q); UC = sum(S4[k]["exact+close"]["union"] for k in Q)
print(f"{'variant':22s} {'results':>7s} {'exact':>6s} {'%exact':>6s} {'%ex+cl':>6s} {'exact recall':>12s} {'ex+cl recall':>12s}")
for name, _, _ in VARIANTS:
    t = tot[name]; r = t["results"]
    print(f"{name:22s} {r:7d} {t['exact']:6.0f} {t['exact']/r:6.2f} {t['close']/r:6.2f} {t['exact']/UE:12.2f} {t['close']/UC:12.2f}")
print("live: results 1005, exact 450, %exact .45, %ex+cl .82, exact recall .51")
print("reranker pairs per question (mean): items>=.35", round(cand["items>=.35"] / len(Q)), "| items>=.30", round(cand["items>=.30"] / len(Q)))
