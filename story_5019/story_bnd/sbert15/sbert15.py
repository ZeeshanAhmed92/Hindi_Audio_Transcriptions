"""PLAN15: l3cube-pune/indic-sentence-bert-nli as a story splitter on SaT units (see PLAN15.txt, pre-registered).
CPU only (6 threads); production untouched.  Scoring helpers = story_bnd/bnd.py (= score13 chunk rule), unchanged.
   python sbert15.py            -> encode (cached emb_*.npy), A dev grid, B train + dev grid, gold once each -> gold_score15.txt
SBERT_SMOKE=1 = tiny run of the code path only (writes *_smoke files)."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "6"
import collections, json, sys, time
import numpy as np
B = os.path.dirname(os.path.abspath(__file__)); SB = os.path.dirname(B); sys.path.insert(0, SB)
import bnd                                                     # chunk_match, f1, pooled, starts_of, TYPES, W
import torch
torch.set_num_threads(6)
SMOKE = os.environ.get("SBERT_SMOKE") == "1"; SFX = "_smoke" if SMOKE else ""
MODEL = "l3cube-pune/indic-sentence-bert-nli"; KS = [1, 2, 3, 5, 8]
GRID_A = [round(0.02 * k, 2) for k in range(0, 31)]; GRID_B = [round(0.05 * k, 2) for k in range(1, 19)]
MIX = {"Hindi": 24, "Telugu": 15, "English": 10, "Kannada": 8, "Tamil": 6, "Gujarati": 1}; UNSEEN = ["Marathi", "Punjabi", "Bengali", "Odia"]
def log(*a): print(time.strftime("%T"), *a, flush=True)


def gold_units():
    H = json.load(open(f"{bnd.W}/hours.json")); PR = json.load(open(f"{bnd.W}/probs_sat-12l-sm_regional.json")); G = {}
    for l in (list(H)[:2] if SMOKE else H):
        P = PR[l]; w, pb, wc = P["words"], P["pb"], P["word_chunk"]; U, cur = [], []
        for j in range(len(w)):
            cur.append(w[j])
            if j + 1 == len(w) or wc[j + 1] != wc[j] or pb[j] > 0.25: U.append((wc[j], " ".join(cur))); cur = []
        G[l] = {"ci": [c for c, _ in U], "text": [t for _, t in U], "gc": collections.Counter(H[l]["word_chunk"][g["word"]] for g in H[l]["gold"])}
    return G


def encode(D, G):
    f = f"{B}/emb{SFX}.npz"
    if os.path.exists(f):
        z = np.load(f); return [z[f"d{k}"] for k in range(len(D))], {l: z[f"g_{l}"] for l in G}, json.load(open(f"{B}/encode{SFX}.json"))
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(MODEL, device="cpu"); m.max_seq_length = 128
    T = [t for d in D for t in d["text"]] + [t for l in G for t in G[l]["text"]]
    log("encoding", len(T), "units on CPU, 6 threads"); t0 = time.time(); E = []
    for a in range(0, len(T), 4000):
        E.append(m.encode(T[a:a + 4000], batch_size=64, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32))
        log(f"  {min(a + 4000, len(T))}/{len(T)} {time.time() - t0:.0f} s")
    E = np.concatenate(E); secs = time.time() - t0; out, o, k = {}, 0, 0
    for k, d in enumerate(D): out[f"d{k}"] = E[o:o + len(d["text"])]; o += len(d["text"])
    for l in G: out[f"g_{l}"] = E[o:o + len(G[l]["text"])]; o += len(G[l]["text"])
    np.savez(f, **out); info = {"units": len(T), "secs": round(secs, 1), "units_per_s": round(len(T) / secs, 1)}
    json.dump(info, open(f"{B}/encode{SFX}.json", "w")); log("encoded", info)
    return [out[f"d{k}"] for k in range(len(D))], {l: out[f"g_{l}"] for l in G}, info


def sims(E):
    """s[k][i] = cos(mean E[i-k:i], mean E[i:i+k]) for i >= 1 (s[k][0] = 1); depth[k][i] TextTiling; locmin[k][i]."""
    n = len(E); C = np.vstack([np.zeros((1, E.shape[1]), np.float32), np.cumsum(E, 0)]); S, DP, LM = {}, {}, {}
    for k in KS:
        s = np.ones(n, np.float32)
        for i in range(1, n):
            a, b = C[i] - C[max(0, i - k)], C[min(n, i + k)] - C[i]
            s[i] = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
        dp, lm = np.zeros(n, np.float32), np.zeros(n, bool)
        for i in range(1, n):
            L = i
            while L - 1 >= 1 and s[L - 1] >= s[L]: L -= 1
            R = i
            while R + 1 < n and s[R + 1] >= s[R]: R += 1
            dp[i] = (s[L] - s[i]) + (s[R] - s[i])
            lm[i] = (i == 1 or s[i] <= s[i - 1]) and (i == n - 1 or s[i] <= s[i + 1])
        S[k], DP[k], LM[k] = s, dp, lm
    return S, DP, LM


def feats(E, S, DP):
    n = len(E); C = np.vstack([np.zeros((1, E.shape[1]), np.float32), np.cumsum(E, 0)])
    prv = np.r_[1.0, np.sum(E[1:] * E[:-1], 1)].astype(np.float32); nxt = np.r_[np.sum(E[1:] * E[:-1], 1), 1.0].astype(np.float32)
    dif = np.stack([np.abs((C[i] - C[max(0, i - 3)]) / max(1, i - max(0, i - 3)) - (C[min(n, i + 3)] - C[i]) / max(1, min(n, i + 3) - i)) for i in range(n)])
    sc = np.stack([S[k] for k in KS] + [DP[k] for k in KS] + [prv, nxt], 1)
    ctx = np.stack([E[max(0, i - 1):i + 2].mean(0) for i in range(n)])
    return np.hstack([sc, E, dif]).astype(np.float32), np.hstack([E, ctx]).astype(np.float32)


def score(docs_starts, per_lang_truth):
    per = collections.defaultdict(list)
    for (lang, ci, truth), st in zip(per_lang_truth, docs_starts):
        per[lang].append(bnd.chunk_match(truth, collections.Counter(ci[i] for i in st)))
    L = {l: round(bnd.pooled(v), 4) for l, v in per.items()}
    return {"mean_lang": round(sum(L.values()) / len(L), 4), "pooled": round(bnd.pooled([x for v in per.values() for x in v]), 4), "lang": L}


def starts_A(S, DP, LM, k, thr): return [0] + [i for i in range(1, len(S[k])) if LM[k][i] and DP[k][i] >= thr]


def gold_report(name, G, gstarts, setting):
    R, lines = {}, []
    for l in G:
        st = gstarts[l]; R[l] = bnd.chunk_match(G[l]["gc"], collections.Counter(G[l]["ci"][i] for i in st))
        lines.append(f"{l:9} F1 {bnd.f1(*R[l]):.3f}  stories {R[l][1]:4} (gold {R[l][2]:4})")
    if not SMOKE:
        NINE = [l for l in G if l != "English"]
        lines += [f"pooled 9   {bnd.pooled([R[l] for l in NINE]):.3f}   (PASS = 31B level: >= .887 and mix >= .87; trained xlmr .750, Qwen .742)",
                  f"English    {bnd.f1(*R['English']):.3f}",
                  f"28 Nov mix {sum(bnd.f1(*R[l]) * n for l, n in MIX.items()) / sum(MIX.values()):.3f}   (31B .88, trained xlmr .738)",
                  f"seen langs pooled {bnd.pooled([R[l] for l in MIX]):.3f} | unseen (mr pa bn or) pooled {bnd.pooled([R[l] for l in UNSEEN]):.3f}"]
    return [f"== {name}: {setting}"] + lines


def main():
    D = json.load(open(f"{SB}/data.json"))
    if SMOKE: D = [d for d in D if d["dev"]][:2] + [d for d in D if not d["dev"]][:2]; D = [{**d, **{k: d[k][:120] for k in ("text", "ci", "start", "type")}} for d in D]
    G = gold_units(); ED, EG, enc = encode(D, G); t0 = time.time()
    SD = [sims(e) for e in ED]; SG = {l: sims(EG[l]) for l in G}; log("similarities", round(time.time() - t0), "s")
    truth = [(d["lang"], d["ci"], collections.Counter(d["ci"][i] for i in range(len(d["ci"])) if i == 0 or d["start"][i])) for d in D]
    dv = [k for k, d in enumerate(D) if d["dev"]]; tr = [k for k, d in enumerate(D) if not d["dev"]]
    # ---- A: TextTiling on the embeddings, (k, thr) on DEV
    RA = {(k, t): score([starts_A(*SD[j], k, t) for j in dv], [truth[j] for j in dv]) for k in KS for t in GRID_A}
    kA, tA = max(RA, key=lambda x: RA[x]["mean_lang"]); log("A dev best", kA, tA, json.dumps(RA[(kA, tA)]))
    # ---- B: logistic regression on the embedding features, threshold on DEV
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    FD = [feats(ED[j], *SD[j][:2]) for j in range(len(D))]
    Xs = np.vstack([FD[j][0][1:] for j in tr]); ys = np.concatenate([np.array(D[j]["start"][1:]) for j in tr])
    Xt = np.vstack([FD[j][1] for j in tr]); yt = np.concatenate([np.array([bnd.TYPES.index(t) for t in D[j]["type"]]) for j in tr])
    t1 = time.time(); ms = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)).fit(Xs, ys)
    mt = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)).fit(Xt, yt); log("B trained on", len(ys), "units in", round(time.time() - t1), "s")
    def predB(F): p = ms.predict_proba(F[0])[:, 1]; p[0] = 1.0; return list(p), list(mt.predict(F[1]))
    PD = {j: predB(FD[j]) for j in dv}
    RB = {t: score([bnd.starts_of(*PD[j], t) for j in dv], [truth[j] for j in dv]) for t in GRID_B}
    tB = max(RB, key=lambda t: RB[t]["mean_lang"])
    tacc = np.mean([bnd.TYPES[t] == D[j]["type"][i] for j in dv for i, t in enumerate(PD[j][1])])
    log("B dev best", tB, json.dumps(RB[tB]), "type agreement", round(float(tacc), 4))
    json.dump({"A": {f"{k}|{t}": v for (k, t), v in RA.items()}, "A_pick": [kA, tA], "B": RB, "B_pick": tB, "B_type_acc": round(float(tacc), 4),
               "dev_slots": {l: sum(1 for j in dv if D[j]["lang"] == l) for l in sorted({D[j]["lang"] for j in dv})}},
              open(f"{B}/dev15{SFX}.json", "w"), indent=1)
    # ---- gold, ONCE each with the dev setting
    gA = {l: starts_A(*SG[l], kA, tA) for l in G}
    gB = {}
    for l in G: FG = feats(EG[l], *SG[l][:2]); gB[l] = bnd.starts_of(*predB(FG), tB)
    n192 = 123120; lines = gold_report("A TextTiling", G, gA, f"k {kA}, depth >= {tA} (dev mean-lang {RA[(kA, tA)]['mean_lang']})") + \
        gold_report("B logistic regression", G, gB, f"threshold {tB} (dev mean-lang {RB[tB]['mean_lang']}, type agreement {tacc:.3f})") + \
        [f"CPU encode {enc['units_per_s']} units/s (6 threads) -> all 192 28 Nov slot-hours ({n192} units) ~{n192 / enc['units_per_s'] / 60:.0f} min on CPU"]
    open(f"{B}/gold_score15{SFX}.txt", "w").write("\n".join(lines) + "\n"); print("\n".join(lines), flush=True)


if __name__ == "__main__": main()
