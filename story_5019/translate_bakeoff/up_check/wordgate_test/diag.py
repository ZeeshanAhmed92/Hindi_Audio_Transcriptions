"""PART 2 of PLAN.txt: do we need a better reranker / embedding / similarity rule?  (CPU; no new index, no bulk encode)
Labelled stories (my reading): Hindu vote + U19 keys (recall_check_nov20), UP elections (judge_test.py LAB).
Per story: best passage similarity (live Arctic + EmbeddingGemma vectors of index_ctx) and rank; best reranker score over
its passages (context line + text, as live) for mxbai-rerank-base-v1 (live), mxbai-rerank-large-v1, bge-reranker-v2-m3.
-> diag.json + printed report.    python -I diag.py"""
import collections, json, os, re, sys, time
import numpy as np, torch
from sentence_transformers import CrossEncoder, SentenceTransformer
sys.path.insert(0, "/home/mediaplanet/.cache/five_min_cards/sentq"); import cardsearch as cs
torch.set_num_threads(6)
B = "/home/mediaplanet/.cache/translate_bakeoff"; D = f"{B}/clips_nov14/stories/index_ctx"; U = f"{B}/up_check"; R = f"{U}/recall_check_nov20"
ST = json.load(open(f"{D}/meta.json")); PAS = json.load(open(f"{D}/passages.json")); V = np.load(f"{D}/vecs.npz")
VEC = {k: V[k] for k in cs.SPEC}; PST = np.array([p[0] for p in PAS]); SID = {s["id"]: i for i, s in enumerate(ST)}
BY = collections.defaultdict(list)
for i, p in enumerate(PAS): BY[int(p[0])].append(i)

# ---- labels: pos = on-topic, neg = junk / off-topic / correctly left out; borderline and '?' left out
L = {}
hv = {}
lines = [l for l in open(f"{R}/hv_returned.txt") if l.strip()]
BORDER = {100, 102, 113, 119, 126, 130, 150, 152, 160, 164, 165}
JUNK = {93, 99, 101, 109, 111, 115, 120, 132, 133, 136, 137, 138, 140, 143, 157, 158, 161, 162, 166, 167, 168, 169, 173}
for n, l in enumerate(lines, 1): hv[l.split()[0]] = ("neg" if n in JUNK else None if n in BORDER else "pos", True)
ON = {1, 2, 5, 6, 9, 15, 16, 17, 18, 19, 22, 23, 24, 27, 28, 29, 31, 33, 34, 36, 37, 39, 40, 42, 43, 44, 48}; OFF = {8, 32}
for n, sid in enumerate(re.findall(r"^## (\S+)", open(f"{R}/hv_missed.txt").read(), re.M), 1):
    hv[sid] = ("pos" if n in ON else "neg" if n in OFF else None, False)
L["hindu vote"] = hv
u = {}
for b in ("b6", "b7"):
    for r in json.load(open(f"{R}/s5019_Stories_on_under_19_Asia_cup_{b}.json"))["rows"]:
        u[r["story_id"]] = ("neg" if r["story_id"] == "357202915_045" else "pos", True)
for sid in "357203336_033 357203336_034 357203336_035 357824021_049 357966065_002 357965794_002 357966065_003 357966031_003 357824354_035 357966133_053".split():
    u[sid] = ("pos", False)
for sid in "356656645_019 356656692_081 356759768_024 356759917_062 356759719_082 357203812_003 357203700_018 357966606_082".split():
    u[sid] = ("neg", False)
L["under 19 Asia cup"] = u
s = open(f"{U}/judge_test.py").read(); a = s.index("LAB = {"); d = 0
for k in range(a + 6, len(s)):
    d += (s[k] == "{") - (s[k] == "}")
    if d == 0: break
LAB = eval(s[a + 6:k + 1], {"Y": "Y", "N": "N", "U": "?"})
L["UP elections"] = {sid: ({"Y": "pos", "N": "neg"}.get(v), None) for sid, v in LAB.items()}

# ---- similarity (live models on CPU, as the engine embeds the cleaned question)
enc = {k: SentenceTransformer(repo, device="cpu") for k, (repo, _, _) in cs.SPEC.items()}
def qvec(t):
    return {k: (lambda v: v / np.linalg.norm(v))(enc[k].encode([t], prompt_name=cs.SPEC[k][1], normalize_embeddings=True,
            convert_to_numpy=True)[0, :512].astype(np.float32)) for k in cs.SPEC}
out = {}
for q, lab in L.items():
    qv = qvec(q); sim = sum(VEC[k] @ qv[k] for k in cs.SPEC) / len(cs.SPEC)
    order = np.argsort(-sim); rank = np.empty(len(sim), int); rank[order] = np.arange(1, len(sim) + 1)
    rows = {}
    for sid, (y, live_found) in lab.items():
        si = SID[sid]; ps = BY[si]; b = max(ps, key=lambda i: sim[i])
        rows[sid] = {"y": y, "live_found": live_found, "sim": round(float(sim[b]), 3), "rank": int(rank[b]), "passages": ps}
    out[q] = {"rows": rows, "n_ge30": int((sim >= .30).sum()), "n_25_30": int(((sim >= .25) & (sim < .30)).sum()),
              "n_20_25": int(((sim >= .20) & (sim < .25)).sum())}
    print(q, "passages >= .30:", out[q]["n_ge30"], " .25-.30:", out[q]["n_25_30"], flush=True)
del enc

# ---- rerankers (CPU fp32; live runs mxbai base fp16 on GPU -> tiny differences)
MODELS = {"mxbai_base (live)": "mixedbread-ai/mxbai-rerank-base-v1", "mxbai_large": "mixedbread-ai/mxbai-rerank-large-v1",
          "bge_m3": "BAAI/bge-reranker-v2-m3"}
for name, repo in MODELS.items():
    t = time.time(); m = CrossEncoder(repo, device="cpu", max_length=256); n = 0
    for q, o in out.items():
        for sid, r in o["rows"].items():
            if r["y"] is None: continue
            ps = m.predict([(q, PAS[i][1]) for i in r["passages"]], batch_size=16, activation_fn=torch.nn.Sigmoid(), show_progress_bar=False)
            r[name] = round(float(max(ps)), 3); n += len(r["passages"])
    print(name, f"{n} pairs in {time.time() - t:.0f} s", flush=True); del m
for o in out.values():
    for r in o["rows"].values(): r.pop("passages")
json.dump(out, open("diag.json", "w"), indent=1)


def auc(pos, neg):
    if not pos or not neg: return None
    return round(sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg)), 3)


for q, o in out.items():
    R_ = [r for r in o["rows"].values() if r["y"]]
    P, N = [r for r in R_ if r["y"] == "pos"], [r for r in R_ if r["y"] == "neg"]
    print(f"\n=== {q}: on-topic {len(P)}, junk/off {len(N)}; on-topic with sim < .30: {sum(r['sim'] < .30 for r in P)} "
          f"(.25-.30: {sum(.25 <= r['sim'] < .30 for r in P)}); junk/off with sim < .30: {sum(r['sim'] < .30 for r in N)}")
    print(f"    reading cost: passages >= .30 {o['n_ge30']}, +{o['n_25_30']} at .25, +{o['n_20_25']} more at .20")
    print(f"    similarity AUC {auc([r['sim'] for r in P], [r['sim'] for r in N])}")
    k_live = sum(r["mxbai_base (live)"] >= .33 for r in N)
    for name in MODELS:
        ps, ns = [r[name] for r in P], sorted((r[name] for r in N), reverse=True)
        thr = ns[k_live - 1] if k_live else (ns[0] + 1e-6 if ns else 0)
        cand = [r[name] for r in P if r["sim"] >= .30]
        print(f"    {name:18} AUC {auc(ps, ns)}   on-topic kept at live's junk count ({k_live}): {sum(p >= thr for p in ps)}/{len(ps)}"
              f"   (of those with sim >= .30: {sum(p >= thr for p in cand)}/{len(cand)})")
