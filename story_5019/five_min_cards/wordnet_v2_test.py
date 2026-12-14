"""Second net round 2 (user 2026-11-03 20:15 "do it" + "i searched Piyush Goel joined pad Yatra anything?? ... didnt
return me anything from 31 oct data on abp news channel"): word_net v1 (names-first, live since 20:05) vs v2 (y out of
the key + vowel glide: Goel ~ गोयल; typed names may match common words up to .60: Suvendu ~ শুভেন্দু; joined words: pad
yatra ~ पदयात्रा; up to 3 snippets per window, best reranker score kept).
Same measure as namesfirst_test.py: windows the cards did NOT match (the running :5014 engine's own card matches), the
60 context/misspelt questions + the user's question; reranker bge-reranker-v2-m3 fp16 on GPU 1.
   python wordnet_v2_test.py      -> wordnet_v2_test.json
2026-11-03 20:30 (user: "i dont want any query based fixes, i want in general"): live vs any-word (every rare word on its
own, up to 3 snippets) vs any-word + the round-2 sound rules."""
import json, sys, time, urllib.parse, urllib.request
import numpy as np, torch

C = "/home/mediaplanet/.cache/five_min_cards"
sys.path.insert(0, f"{C}/sentq"); sys.path.insert(0, C)
import score_tune40 as st  # noqa: E402
import word_net as wn  # noqa: E402
from sentence_transformers import CrossEncoder  # noqa: E402

USER_Q = ("Piyush Goel joined pad Yatra anything??", {"285587481_01", "285680399_06"})   # the two ABP News chunks
LABS = set(st.IDS) | USER_Q[1]
W = json.load(open(f"{C}/windows_v4_7h.json")); WID = [w["id"] for w in W]
QS = [(m, q[i], set(q[2])) for m, i in (("context", 0), ("misspelt", 1)) for q in st.CONTEXT] + [("user", *USER_Q)]
nets = {}
for name, v2, aw in (("live", False, False), ("anyword", False, True), ("anyword+v2", True, True)):
    t = time.time(); nets[name] = wn.WordNet(W, v2=v2, any_word=aw); print(f"{name} built {time.time() - t:.0f} s", flush=True)
rr = CrossEncoder("BAAI/bge-reranker-v2-m3", device="cuda:1", max_length=256); rr.model.half()
res = {k: [] for k in nets}; shown = []
for mode, text, rel in QS:
    d = json.load(urllib.request.urlopen("http://127.0.0.1:5014/api/dash/search?" +
                                         urllib.parse.urlencode({"q": text, "page_size": 500}), timeout=300))
    have = {f'{r["slot_id"]}_{r["win"]:02d}' for r in d["rows"] if not r["tag"].startswith("In transcript")}
    line = []
    for name, net in nets.items():
        t0 = time.time()
        cands = [c for c in net.candidates(text)[0] if WID[c["wi"]] not in have]
        t1 = time.time()
        flat = [(j, s) for j, c in enumerate(cands) for s in (c.get("snippets") or [c])]
        fp = rr.predict([(text, s["snippet"]) for _, s in flat], batch_size=64, activation_fn=torch.nn.Sigmoid(),
                        show_progress_bar=False) if flat else []
        best = {}
        for (j, s), x in zip(flat, map(float, fp)):
            if x > best.get(j, (-1,))[0]:
                best[j] = (x, s["snippet"])
        got = {WID[cands[j]["wi"]]: v for j, v in best.items() if v[0] >= .10}
        r = {"mode": mode, "q": text, "cands": len(cands), "snippets": len(flat), "returned": len(got),
             "found": len((set(got) & rel) - have), "missed_by_cards": len(rel - have), "wrong": len((set(got) & LABS) - rel),
             "lookup_s": round(t1 - t0, 2), "rerank_s": round(time.time() - t1, 2),
             "user_chunks": {w: (round(best[j][0], 3) if j in best else None) for w in rel
                             for j, c in enumerate(cands) if WID[c["wi"]] == w} if mode == "user" else None}
        res[name].append(r)
        line.append(f'{name[:6]}: cand {r["cands"]:3d} found {r["found"]} wrong {r["wrong"]} ret {r["returned"]:3d} '
                    f'{r["lookup_s"] + r["rerank_s"]:.1f}s')
        if name == "anyword" and mode == "user":
            shown += [(w, round(x, 2), W[WID.index(w)]["channel"], s[:170]) for w, (x, s) in got.items()]
    print(f'{mode:8s} missed by cards {res["live"][-1]["missed_by_cards"]} | ' + " | ".join(line) + f' | {text[:50]}', flush=True)
summ = {}
for name, R in res.items():
    summ[name] = {"relevant_missed_by_cards": sum(r["missed_by_cards"] for r in R), "found": sum(r["found"] for r in R),
                  "other_labelled_returned": sum(r["wrong"] for r in R), "chunks_returned": sum(r["returned"] for r in R),
                  "candidates_median": int(np.median([r["cands"] for r in R])),
                  "secs_median": round(float(np.median([r["lookup_s"] + r["rerank_s"] for r in R])), 2),
                  "secs_max": round(max(r["lookup_s"] + r["rerank_s"] for r in R), 2),
                  "user_question": R[-1]}
print(json.dumps(summ, indent=1, ensure_ascii=False))
print("any-word returns for the user's question:")
for x in shown:
    print("  ", json.dumps(x, ensure_ascii=False)[:260])
json.dump({"summary": summ, "rows": res, "user_returns": shown}, open(f"{C}/wordnet_v2_test.json", "w"), indent=1, ensure_ascii=False)
