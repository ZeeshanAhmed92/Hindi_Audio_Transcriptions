"""Score a split of the Aaj Tak hour against the 104 hand-marked story starts (2-3 Oct 2026), at chunk level:
per 25-s DB chunk, gold starts G and predicted starts P; matched = min(G, P) in the same chunk, leftovers may match in
the next/previous chunk. Ad tag: a chunk is a gold ad chunk when >= half of it lies inside a hand-marked ad/promo item;
predicted ad when >= half of its sentences are in 'ad' items.   python eval_seg.py seg_aajtak_<model>_<prompt>.json"""
import json, sys, collections
B = __import__("os").path.dirname(__import__("os").path.abspath(__file__))
G = json.load(open(f"{B}/gold_aajtak_0900.json")); R = json.load(open(sys.argv[1]))
CH = [c for r in json.load(open(f"{B}/aajtak_0900.json")) for c in r["chunks"]]
sec = lambda hms: int(hms[:2]) * 3600 + int(hms[3:5]) * 60 + int(hms[6:8])
cs = [(sec(c["air_start"][11:]), sec(c["air_end"][11:])) for c in CH]; idx = {c["seg"]: i for i, c in enumerate(CH)}
def chunk_of(t):
    for i, (a, b) in enumerate(cs):
        if a <= t < b or t < a: return i
    return len(cs) - 1
g = collections.Counter(chunk_of(sec(x["start"])) for x in G); gk = collections.defaultdict(list)
for x in G: gk[chunk_of(sec(x["start"]))].append(x["kind"])
p = collections.Counter(idx[s["segs"][0]] for s in R["stories"])
tp, gl, pl, by_kind = 0, collections.Counter(), collections.Counter(), collections.Counter()
for i in set(g) | set(p):
    m = min(g[i], p[i]); tp += m; gl[i] = g[i] - m; pl[i] = p[i] - m
    for k in gk[i][:m]: by_kind[k] += 1
for i in sorted(gl):                                   # one chunk of slack
    for j in (i - 1, i + 1):
        m = min(gl[i], pl[j])
        if m: tp += m; gl[i] -= m; pl[j] -= m; [by_kind.__setitem__(k, by_kind[k] + 1) for k in gk[i][-m:]]
P, Rc = tp / max(1, sum(p.values())), tp / max(1, sum(g.values())); F = 2 * P * Rc / max(1e-9, P + Rc)
kinds = collections.Counter(x["kind"] for x in G)
ads = [(sec(x["start"]), sec(x["end"])) for x in G if x["kind"] == "ad/promo"]
gold_ad = [sum(max(0, min(b, e) - max(a, s)) for s, e in ads) >= (b - a) / 2 for a, b in cs]
sent = collections.defaultdict(list)
for u in R["units"]: sent[idx[u["seg"]]].append(u["type"])
pred_ad = [bool(sent[i]) and sum(t == "ad" for t in sent[i]) >= len(sent[i]) / 2 for i in range(len(cs))]
ga, pa = sum(gold_ad), sum(a and b for a, b in zip(gold_ad, pred_ad))
fa = sum(b and not a for a, b in zip(gold_ad, pred_ad))
print(f"{R['model']} {R['prompt']}: stories {sum(p.values())} vs gold {sum(g.values())} | P {P:.2f} R {Rc:.2f} F1 {F:.2f} | "
      f"found headline {by_kind['headline']}/{kinds['headline']} report {by_kind['report']}/{kinds['report']} ad {by_kind['ad/promo']}/{kinds['ad/promo']} | "
      f"ad chunks tagged {pa}/{ga}, news chunks tagged ad {fa}/{len(cs) - ga} | {R['secs']} s")
