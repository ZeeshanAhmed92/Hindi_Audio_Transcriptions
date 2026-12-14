"""How many real results does the embedding step lose because one card entry holds several stories (headline roundups)?
(1) Reranker-confirmed entries (p >= .05, card_out2 = reranker over EVERY entry) whose similarity is below .35, so the
    embedding never passes them on; split by multi-story entries (several headlines in one summary) vs single stories.
(2) Windows labelled exact (G) from live search that the embedding (>= .35) did not return: what their best card entry
    looks like (similarity, reranker p, multi-story or not, or no entry about it at all)."""
import json, re, collections
E = json.load(open("emb_out.json")); R = json.load(open("card_out2.json")); I = json.load(open("items_4h.json"))
P = json.load(open("pool3.json")); L = dict(l.rstrip("\n").split("\t")[:2] for l in open("labels3.tsv") if "\t" in l)
Q = [q["q"] for q in json.load(open("queries2.json")) if not q.get("neg")]
about = lambda i: I[i]["doc"].split(" People: ")[0]
MULTI = re.compile(r"\b(while|meanwhile|headlines?|bulletin|top news|also|in other news)\b|; |, and (?:the|a|an) ", re.I)
multi = lambda i: bool(MULTI.search(about(i))) or about(i).count(".") >= 2
c = collections.Counter(); ex = []
for k in Q:
    sim = {h["item"]: h["sim"] for h in E[k]["hits"]}
    for h in R[k]["hits"]:
        if h["p"] < .05:
            continue
        s = sim.get(h["item"], 0.0); m = multi(h["item"])
        c[("all", m)] += 1
        if s < .35:
            c[("lost", m)] += 1
            if m and len(ex) < 8:
                ex.append(f"   {k} sim {s:.2f} p {h['p']:.2f} | {about(h['item'])[:150]}")
print("(1) reranker-confirmed entries:")
for m, name in ((True, "multi-story entries"), (False, "single-story entries")):
    print(f"   {name}: {c[('all', m)]} confirmed, {c[('lost', m)]} below similarity .35 ({c[('lost', m)] / max(1, c[('all', m)]):.1%})")
print("\n".join(ex))
print("(2) exact windows found by live search but not by the embedding (>= .35):")
why = collections.Counter(); rows = []
for k in Q:
    sim = {h["item"]: h["sim"] for h in E[k]["hits"]}; p = {h["item"]: h["p"] for h in R[k]["hits"]}
    emb = {(I[i]["slot"], I[i]["win"]) for i, s in sim.items() if s >= .35}
    byw = collections.defaultdict(list)
    for n, it in enumerate(I):
        byw[(it["slot"], it["win"])].append(n)
    for pc in P[k]:
        if pc["sys"] != "live" or L[pc["pid"]] != "G":
            continue
        s_, w = pc["unit"].rsplit("_", 1); u = (int(s_), int(w))
        if u in emb:
            continue
        ents = byw.get(u, [])
        best = max(ents, key=lambda i: p.get(i, 0), default=None)
        if best is None:
            why["no card for this window"] += 1; continue
        bp, bs = p.get(best, 0), sim.get(best, 0)
        tag = ("card has it (reranker p >= .05)" if bp >= .05 else "card does not have it (reranker p < .05)") + \
              (", multi-story entry" if multi(best) else ", single-story entry")
        why[tag] += 1
        rows.append(f"   {k} sim {bs:.2f} p {bp:.2f} | {about(best)[:140]}")
for t, n in why.most_common():
    print(f"   {n:3d}  {t}")
print("\n".join(rows[:14]))
print("(3) let multi-story entries through at a lower cut (single-story entries stay at .35):")
I_multi = [multi(i) for i in range(len(I))]
for cm in (.35, .32, .30, .28):
    n = conf = 0
    for k in Q:
        p = {h["item"]: h["p"] for h in R[k]["hits"]}
        for h in E[k]["hits"]:
            if h["sim"] >= (cm if I_multi[h["item"]] else .35):
                n += 1; conf += p.get(h["item"], 0) >= .05
    print(f"   multi-story cut {cm}: {n} entries to the reranker ({n / 30:.0f} per question), {conf} confirmed")
print("   share of entries that are multi-story:", f"{sum(I_multi) / len(I):.0%}")
