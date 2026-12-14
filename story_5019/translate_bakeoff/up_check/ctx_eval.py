"""Old index (stories) vs new index (stories + 12B context lines), no LLM judge (user 2026-11-16). Same steps as the
:5014 engine for Matches / Lower: Arctic+Gemma similarity >= .30, best 4,000 passages, stop after a 256-passage block with
nothing >= Lower, mxbai-rerank-base-v1 (Match .56, Lower .33), story = best passage. 31 questions (rerank_wide + UP).
-> ctx_eval.json (per question: old/new bands, new-only and lost stories) + UP labels (by reading) + printed samples.
   CUDA_VISIBLE_DEVICES=1 PYTHONUTF8=1 python ctx_eval.py"""
import ast, json, random, sys, time
import numpy as np, torch
from sentence_transformers import CrossEncoder, SentenceTransformer
sys.path.insert(0, "/home/mediaplanet/.cache/five_min_cards/sentq"); import cardsearch as cs
S = "/home/mediaplanet/.cache/translate_bakeoff/clips_nov14/stories"
src = open("rerank_wide.py").read()
QS = ast.literal_eval(src[src.index("TOPICS = ") + 9: src.index("\nBROAD")]) + ast.literal_eval(src[src.index("BROAD = ") + 8: src.index("\nMODELS")]) + ["UP elections"]
HI, LO, CUT, CAP, BLOCK = 0.56, 0.33, 0.30, 4000, 256
QV = np.load("mxe_q.npz")
rr = CrossEncoder("mixedbread-ai/mxbai-rerank-base-v1", device="cuda", max_length=256, model_kwargs={"torch_dtype": torch.float16})


def search(ix, n):
    PAS, PST, V = ix["pas"], ix["pst"], ix["v"]
    sim = sum(V[k] @ QV[k][n] for k in cs.SPEC) / len(cs.SPEC)
    cand = np.where(sim >= CUT)[0]; cand = cand[np.argsort(-sim[cand])][:CAP]; best = {}
    for b0 in range(0, len(cand), BLOCK):
        blk = cand[b0:b0 + BLOCK]
        with torch.inference_mode():
            ps = np.ravel(rr.predict([(QS[n], PAS[i][1]) for i in blk], batch_size=32, activation_fn=torch.nn.Sigmoid(), show_progress_bar=False))
        for i, x in zip(blk, ps):
            si = int(PST[i]); best[si] = max(best.get(si, -1.0), float(x))
        if not (ps >= LO).any(): break
    return best, len(cand)


IX = {}
for name, d in (("old", f"{S}/index"), ("new", f"{S}/index_ctx")):
    pas = json.load(open(f"{d}/passages.json")); V = np.load(f"{d}/vecs.npz")
    IX[name] = {"pas": pas, "pst": np.array([p[0] for p in pas]), "v": {k: V[k] for k in cs.SPEC}, "meta": json.load(open(f"{d}/meta.json"))}
meta = IX["new"]["meta"]; out = {}; t0 = time.time()
for n, q in enumerate(QS):
    r = {}
    for name in ("old", "new"):
        best, nc = search(IX[name], n); r[name] = {"best": best, "cand": nc}
    o, w = r["old"]["best"], r["new"]["best"]
    band = lambda b, si: 6 if b.get(si, -1) >= HI else 5 if b.get(si, -1) >= LO else 0
    sis = set(o) | set(w)
    out[q] = {"old": {"match": sum(band(o, s) == 6 for s in sis), "lower": sum(band(o, s) == 5 for s in sis), "cand": r["old"]["cand"]},
              "new": {"match": sum(band(w, s) == 6 for s in sis), "lower": sum(band(w, s) == 5 for s in sis), "cand": r["new"]["cand"]},
              "new_only": sorted([s, round(w[s], 3), round(o.get(s, -1), 3)] for s in sis if band(w, s) and not band(o, s)),
              "lost": sorted([s, round(o[s], 3), round(w.get(s, -1), 3)] for s in sis if band(o, s) and not band(w, s)),
              "up": sorted([s] for s in sis if band(w, s) == 6 and band(o, s) == 5),
              "down": sorted([s] for s in sis if band(w, s) == 5 and band(o, s) == 6)}
    x = out[q]
    print(f"{q[:38]:38} old M {x['old']['match']:3} L {x['old']['lower']:3} | new M {x['new']['match']:3} L {x['new']['lower']:3} | "
          f"new-only {len(x['new_only']):3} lost {len(x['lost']):3} | Lower->Match {len(x['up'])} Match->Lower {len(x['down'])}", flush=True)
json.dump(out, open("ctx_eval.json", "w"))
tot = lambda k, b: sum(v[k][b] for v in out.values())
print(f"\nTOTAL 31 Qs: old Match {tot('old', 'match')} Lower {tot('old', 'lower')} | new Match {tot('new', 'match')} Lower {tot('new', 'lower')}"
      f" | new-only {sum(len(v['new_only']) for v in out.values())} lost {sum(len(v['lost']) for v in out.values())} | {time.time() - t0:.0f} s")
# UP labels (by reading)
ns = {}; js = open("judge_test.py").read(); exec(js[js.index('Y = "Y"'): js.index("SYS = ")], ns); LAB, CTX = ns["LAB"], ns["CONTEXT"]
IDX = {m["id"]: i for i, m in enumerate(meta)}; n = QS.index("UP elections")
print("\nUP elections, my labels (37 relevant, 16 context-only, 49 traps):")
for name in ("old", "new"):
    best, _ = search(IX[name], n)
    for cut, lab in ((HI, "Match"), (LO, "Match+Lower")):
        y = sum(best.get(IDX[s], -1) >= cut for s in LAB if LAB[s] == "Y"); c = sum(best.get(IDX[s], -1) >= cut for s in CTX)
        f = sum(best.get(IDX[s], -1) >= cut for s in LAB if LAB[s] == "N")
        print(f"   {name} {lab:12} relevant {y}/37 (context-only {c}/16), wrong {f}/49")
random.seed(16)
pool = [(q, s, a, b) for q, v in out.items() for s, a, b in v["new_only"]]
print(f"\n=== sample of stories found ONLY with context lines ({len(pool)} in all) ===")
for q, s, a, b in random.sample(pool, min(40, len(pool))):
    m = meta[s]; print(f"\n[{q}] new {a:.2f} old {b:.2f} | {m['channel_name']} | CONTEXT: {m.get('context')}\n   STORY: {m['text'][:260]}")
pool = [(q, s, a, b) for q, v in out.items() for s, a, b in v["lost"]]
print(f"\n=== sample of stories LOST with context lines ({len(pool)} in all) ===")
for q, s, a, b in random.sample(pool, min(12, len(pool))):
    m = meta[s]; print(f"\n[{q}] old {a:.2f} new {b:.2f} | {m['channel_name']} | CONTEXT: {m.get('context')}\n   STORY: {m['text'][:200]}")
