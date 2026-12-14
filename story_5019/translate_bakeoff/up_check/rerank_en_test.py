"""English (monolingual) rerankers vs bge-reranker-v2-m3 on the English stories (user 2026-11-16: "what if we use a
monolingual reranker only for english data, to give us better context base matching"). Same 96 labelled 14 Nov stories
and query "UP elections" as judge_test.py; a story's score = its best passage (as the engine). Threshold-free:
AUC relevant-vs-trap, AUC context-only-vs-trap, relevant found before the 1st / 3rd trap. Speed on 2,048 passages.
   CUDA_VISIBLE_DEVICES=1 python rerank_en_test.py model_id [model_id ...]"""
import json, os, random, re, sys, time
import numpy as np, torch
from sentence_transformers import CrossEncoder

D = os.path.expanduser("~/.cache/translate_bakeoff/clips_nov14/stories/index")
ST = json.load(open(f"{D}/meta.json")); PAS = json.load(open(f"{D}/passages.json"))
IDX = {s["id"]: i for i, s in enumerate(ST)}
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "judge_test.py")).read()
ns = {}; exec(src[src.index('Y = "Y"'): src.index("SYS = ")], ns)
LAB, CONTEXT = ns["LAB"], ns["CONTEXT"]
Q = "UP elections"
ids = sorted(s for s in LAB if LAB[s] != "?")
by_story = {}
for k, p in enumerate(PAS): by_story.setdefault(int(p[0]), []).append(k)
pairs = [(sid, k) for sid in ids for k in by_story[IDX[sid]]]
random.seed(3); speed_set = random.sample(range(len(PAS)), 2048)


def auc(pos, neg):
    return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))


def run(name):
    dt = torch.bfloat16 if "deberta" in name or "mxbai-rerank-large-v1" in name else torch.float16
    m = CrossEncoder(name, device="cuda", max_length=256, model_kwargs={"torch_dtype": dt}, trust_remote_code=True)
    with torch.inference_mode():
        sc = m.predict([(Q, PAS[k][1]) for _, k in pairs], batch_size=32, show_progress_bar=False)
        best = {}
        for (sid, _), x in zip(pairs, map(float, np.ravel(sc))): best[sid] = max(best.get(sid, -1e9), x)
        txt = sorted((PAS[k][1] for k in speed_set), key=len); torch.cuda.synchronize(); t = time.time()
        m.predict([(Q, x) for x in txt], batch_size=32, show_progress_bar=False); torch.cuda.synchronize()
        pps = len(txt) / (time.time() - t)
    Yv = [best[s] for s in ids if LAB[s] == "Y"]; Nv = [best[s] for s in ids if LAB[s] == "N"]
    Cv = [best[s] for s in CONTEXT]
    order = sorted(ids, key=lambda s: -best[s]); before = []; traps = 0; y = 0; yc = 0
    for s in order:
        if LAB[s] == "N":
            traps += 1; before.append((y, yc))
            if traps == 3: break
        else: y += 1; yc += s in CONTEXT
    r = {"model": name, "auc": auc(Yv, Nv), "auc_ctx": auc(Cv, Nv), "before_trap1": before[0], "before_trap3": before[2],
         "pps": pps, "vram_gb": torch.cuda.max_memory_allocated() / 2**30,
         "scores": {s: round(best[s], 4) for s in ids}}
    print(f"{name:48} AUC {r['auc']:.3f} ctx {r['auc_ctx']:.3f} | before 1st trap {before[0][0]}/37 (ctx {before[0][1]}/16)"
          f" | before 3rd trap {before[2][0]}/37 (ctx {before[2][1]}/16) | {pps:.0f} passages/s | {r['vram_gb']:.1f} GB", flush=True)
    del m; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    return r


out = []
for name in sys.argv[1:]:
    try: out.append(run(name))
    except Exception as e: print(name, "FAILED", repr(e)[:300], flush=True)
    json.dump(out, open("rerank_en_" + re.sub(r"\W+", "_", "_".join(a.split("/")[-1] for a in sys.argv[1:]))[:80] + ".json", "w"))
