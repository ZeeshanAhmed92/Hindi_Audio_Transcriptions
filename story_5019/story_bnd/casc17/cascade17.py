"""PLAN17 (see PLAN17.txt, pre-registered): 31B cascade with the PLAN14 boundary model, replayed on 31B's SAVED answers.
   python cascade17.py probs     CPU: boundary p(start) + type for the 19 dev slots and the 10 gold hours -> bprobs17.json
   python cascade17.py run       dev grids, choice on dev, gold ONCE per method -> dev17.json, gold17.txt"""
import os
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "8"
import collections, json, math, sys, time
B = os.path.dirname(os.path.abspath(__file__)); SB = os.path.dirname(B); sys.path.insert(0, SB)
W = os.path.expanduser("~/.cache/wtpsplit_test")
LO = [0.005, 0.01, 0.02, 0.03, 0.05, 0.08]; HI = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
WIN_S, CHK_S, N28 = 3445 / 23215, 1415 / 1715, 123120
MIX = {"Hindi": 24, "Telugu": 15, "English": 10, "Kannada": 8, "Tamil": 6, "Gujarati": 1}
def log(*a): print(time.strftime("%T"), *a, flush=True)


def docs():
    """dev + gold docs: text, ci, lang, win, cut31 (pre-check cuts), same31, types31, final31 (unit indices)."""
    D = json.load(open(f"{SB}/data.json")); out = []
    for d in D:
        if not d["dev"]: continue
        f = f"{W}/s14/seg/{d['slot']}.json" if d["src"] == "14nov" else f"{SB}/teacher/{d['slot']}.json"
        v = json.load(open(f)); U = v["units"]; assert [u["text"] for u in U] == d["text"]
        out.append({"set": "dev", "name": str(d["slot"]), "lang": d["lang"], "text": d["text"], "ci": d["ci"], "win": [u["win"] for u in U],
                    "cut31": sorted({x["i"] for x in v["verify"]}), "same31": sorted({x["i"] for x in v["verify"] if x["v"] == "SAME"}),
                    "types31": [u["type"] for u in U], "final31": [i for i in range(len(U)) if i == 0 or d["start"][i]], "gold": None})
    H = json.load(open(f"{W}/hours.json"))
    for l in H:
        v = json.load(open(f"{W}/seg12/{l}_regional_31b.json")); U = v["u"]
        out.append({"set": "gold", "name": l, "lang": l, "text": [u["text"] for u in U], "ci": [u["ci"] for u in U], "win": [u["ci"] // 24 for u in U],
                    "cut31": sorted({x["i"] for x in v["verify"]}), "same31": sorted({x["i"] for x in v["verify"] if x["v"] == "SAME"}),
                    "types31": [u["type"] for u in U], "final31": [i for i, u in enumerate(U) if i == 0 or u["start"]],
                    "gold": [H[l]["word_chunk"][g["word"]] for g in H[l]["gold"]]})
    return out


def probs():
    import torch, bnd
    torch.set_num_threads(8); X = docs(); E = bnd.Enc("xlmr"); m = bnd.M(bnd.ENC["xlmr"])
    m.load_state_dict(torch.load(f"{SB}/ck_xlmr.pt", map_location="cpu")); t0 = time.time()
    P = bnd.predict(m, E, [E.examples(E.ids(x["text"])) for x in X], torch.device("cpu"))
    json.dump({x["set"] + "|" + x["name"]: {"p": [round(p, 5) for p in ps], "t": ts} for x, (ps, ts) in zip(X, P)}, open(f"{B}/bprobs17.json", "w"))
    log("probs:", len(X), "docs,", sum(len(x["text"]) for x in X), "units in", round(time.time() - t0), "s on CPU")


def admerge(st, types):
    st = set(st) | {0}
    return sorted(i for i in st if not (i and types[i] == "ad" and types[i - 1] == "ad"))


def simulate(x, p, bt, method, lo=None, hi=None):
    """-> (starts, units read by 31B windows, 31B checks)"""
    n = len(x["text"]); cut, same, T31, fin = set(x["cut31"]), set(x["same31"]), x["types31"], set(x["final31"])
    BT = [["news", "ad", "other"][t] for t in bt]
    if method == "FULL": return sorted(fin), n, len(cut)
    if method == "BND": return admerge([i for i in range(1, n) if p[i] > 0.15], BT), 0, 0
    if method == "V0": return admerge(cut, T31), n, 0
    if method == "V1":
        chk = [i for i in cut if p[i] < hi]
        return admerge([i for i in cut if not (i in chk and i in same)], T31), n, len(chk)
    if method == "W":
        sure_w = {w for w in set(x["win"]) if all(p[i] <= lo or p[i] >= hi for i in range(1, n) if x["win"][i] == w)}
        types = [BT[i] if x["win"][i] in sure_w else T31[i] for i in range(n)]
        st = [i for i in range(1, n) if (x["win"][i] in sure_w and p[i] >= hi) or (x["win"][i] not in sure_w and i in cut and i not in same)]
        read = sum(1 for i in range(n) if x["win"][i] not in sure_w); chk = sum(1 for i in cut if x["win"][i] not in sure_w)
        return admerge(st, types), read, chk
    if method == "C":
        doubt = [i for i in range(1, n) if lo < p[i] < hi]
        st = [i for i in range(1, n) if p[i] >= hi] + [i for i in doubt if i in fin]
        return admerge(st, BT), 0, len(doubt)
    raise ValueError(method)


def f1_vs(x, st, truth_chunks):
    import bnd
    return bnd.chunk_match(collections.Counter(truth_chunks), collections.Counter(x["ci"][i] for i in st))


def settings(m):
    if m in ("FULL", "BND", "V0"): return [(None, None)]
    if m == "V1": return [(None, h) for h in HI]
    return [(l, h) for l in LO for h in HI]


def run():
    import bnd
    X = docs(); PB = json.load(open(f"{B}/bprobs17.json")); dev = [x for x in X if x["set"] == "dev"]; gold = [x for x in X if x["set"] == "gold"]
    U = sum(len(x["text"]) for x in dev); R, pick = {}, {}
    for m in ("FULL", "BND", "V0", "V1", "W", "C"):
        R[m] = []
        for lo, hi in settings(m):
            per, read, chk = collections.defaultdict(list), 0, 0
            for x in dev:
                pp = PB["dev|" + x["name"]]; st, r, c = simulate(x, pp["p"], pp["t"], m, lo, hi); read += r; chk += c
                per[x["lang"]].append(f1_vs(x, st, [x["ci"][i] for i in x["final31"]]))
            L = {l: round(bnd.pooled(v), 4) for l, v in per.items()}; ml = round(sum(L.values()) / len(L), 4)
            hours = N28 * (read / U * WIN_S + chk / U * CHK_S) / 3600
            R[m].append({"lo": lo, "hi": hi, "mean_lang": ml, "lang": L, "read_share": round(read / U, 4), "checks_per_unit": round(chk / U, 4), "hours_28nov": round(hours, 2)})
        ok = [r for r in R[m] if r["mean_lang"] >= 0.95] or ([] if m not in ("FULL", "BND") else R[m])
        pick[m] = min(ok, key=lambda r: (r["hours_28nov"], -r["mean_lang"])) if ok else None
        b = max(R[m], key=lambda r: r["mean_lang"])
        log(f"dev {m:4} pick {json.dumps({k: pick[m][k] for k in ('lo', 'hi', 'mean_lang', 'hours_28nov', 'read_share', 'checks_per_unit')}) if pick[m] else 'NONE reaches .95'} | best dev {b['mean_lang']} ({b['lo']},{b['hi']}) {b['hours_28nov']} h")
    json.dump({"rows": R, "pick": pick, "dev_units": U, "dev_slots": collections.Counter(x["lang"] for x in dev)}, open(f"{B}/dev17.json", "w"), indent=1)
    lines = []
    for m in ("FULL", "BND", "V0", "V1", "W", "C"):
        if not pick[m]: lines.append(f"{m:4} no setting reaches dev .95 -> not scored"); continue
        S = {}
        for x in gold:
            pp = PB["gold|" + x["name"]]; st, _, _ = simulate(x, pp["p"], pp["t"], m, pick[m]["lo"], pick[m]["hi"]); S[x["lang"]] = f1_vs(x, st, x["gold"])
        NINE = [l for l in S if l != "English"]; p9 = bnd.pooled([S[l] for l in NINE]); mix = sum(bnd.f1(*S[l]) * n for l, n in MIX.items()) / sum(MIX.values())
        ok = p9 >= 0.887 and mix >= 0.87
        lines.append(f"{m:4} lo {pick[m]['lo']} hi {pick[m]['hi']} | gold pooled-9 {p9:.3f} mix {mix:.3f} English {bnd.f1(*S['English']):.3f} | 28 Nov 31B time "
                     f"{pick[m]['hours_28nov']:.2f} h (dev agreement {pick[m]['mean_lang']}) | {'PASS' if ok and m not in ('FULL', 'BND') else ('reference' if m in ('FULL', 'BND') else 'FAIL')}")
        lines.append("     " + " ".join(f"{l[:3]} {bnd.f1(*S[l]):.2f}" for l in S))
    open(f"{B}/gold17.txt", "w").write("\n".join(lines) + "\n"); print("\n".join(lines), flush=True)


if __name__ == "__main__":
    {"probs": probs, "run": run}[sys.argv[1]]()
