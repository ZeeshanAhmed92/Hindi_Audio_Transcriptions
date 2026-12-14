"""Full-engine test of the :5014 card engine (cards + second net), user 2026-11-03: "i am ok with the second net time as
long as it brings relevant chunks". The 30 context questions of score_tune40 and their misspelt twins, sent to the
running engine as the :5019 page sends them (cold: each question once, the engine's cache is empty for them).
Relevant chunks are labelled only among the 40 tuning chunks (31 Oct 22-23), so "other labelled" counts returns of the
other tuning chunks; returns elsewhere in the 7 hours are not judged.
For a relevant chunk the engine did not return: was it a second-net candidate at all (word_net.py on CPU), and what did
the reranker give its snippet (CPU) -> "never looked" vs "looked, rejected".
   python e2e_test.py [port]       -> e2e_test.json"""
import json, sys, time, urllib.parse, urllib.request
import numpy as np

C = "/home/mediaplanet/.cache/five_min_cards"
sys.path.insert(0, f"{C}/sentq"); sys.path.insert(0, C)
import score_tune40 as st  # noqa: E402

PORT = sys.argv[1] if len(sys.argv) > 1 else "5014"
LABS = set(st.IDS)
health = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/health", timeout=10))
print("engine:", json.dumps(health), flush=True)
rows, miss = [], []
for mode, qi in (("context", 0), ("misspelt", 1)):
    for q in st.CONTEXT:
        text, rel = q[qi], set(q[2])
        t = time.time()
        d = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/dash/search?" +
                                             urllib.parse.urlencode({"q": text, "page_size": 500}), timeout=300))
        secs = time.time() - t
        got = {}
        for r in d["rows"]:
            wid = f'{r["slot_id"]}_{r["win"]:02d}'
            got.setdefault(wid, "transcript" if r["tag"].startswith("In transcript") else "card")
        info = d.get("cards", {})
        rows.append({"mode": mode, "q": text, "secs": round(secs, 2), "results": d["summary"]["results"],
                     "rel": len(rel), "by_card": sum(got.get(w) == "card" for w in rel),
                     "by_second_net": sum(got.get(w) == "transcript" for w in rel),
                     "other_labelled": len((set(got) & LABS) - rel), "engine_secs": info.get("secs"),
                     "card_checked": f'{info.get("checked")}/{info.get("candidates")}', "card_stop": info.get("stop"),
                     "words": {k: (info.get("words") or {}).get(k) for k in ("candidates", "checked", "confirmed", "stop")}})
        miss += [(mode, text, w) for w in rel if w not in got]
        print(f'{mode:8s} {secs:5.1f}s card {rows[-1]["by_card"]} net {rows[-1]["by_second_net"]} of {len(rel)} '
              f'other {rows[-1]["other_labelled"]} | {text[:60]}', flush=True)

# why the misses: second-net candidate? reranker on its snippet?
import torch  # noqa: E402
import word_net  # noqa: E402
from sentence_transformers import CrossEncoder  # noqa: E402
W = json.load(open(f"{C}/windows_v4_7h.json")); WI = {w["id"]: k for k, w in enumerate(W)}
WN = word_net.WordNet(W)
rr = CrossEncoder("BAAI/bge-reranker-v2-m3", device="cpu", max_length=256)
why = []
for mode, text, wid in miss:
    cands, info = WN.candidates(text)
    c = next((x for x in cands if x["wi"] == WI[wid]), None)
    p = float(rr.predict([(text, c["snippet"])], activation_fn=torch.nn.Sigmoid(), show_progress_bar=False)[0]) if c else None
    rare = [w["word"] for w in info["words"] if w["use"] == "rare"]
    why.append({"mode": mode, "q": text, "chunk": wid, "second_net": "candidate" if c else "not a candidate",
                "snippet_p": None if p is None else round(p, 3), "rare_words": rare,
                "words": [f'{w["word"]}:{w["use"]}' for w in info["words"]]})
    print("MISS", json.dumps(why[-1], ensure_ascii=False)[:300], flush=True)

S = lambda m, k: sum(r[k] for r in rows if r["mode"] == m)
secs = np.array([r["secs"] for r in rows])
summary = {m: {"relevant": S(m, "rel"), "found_by_card": S(m, "by_card"), "found_by_second_net": S(m, "by_second_net"),
               "found_total": S(m, "by_card") + S(m, "by_second_net"), "other_labelled_chunks": S(m, "other_labelled")}
           for m in ("context", "misspelt")}
summary["search_secs"] = {"median": round(float(np.median(secs)), 2), "p90": round(float(np.percentile(secs, 90)), 2),
                          "max": round(float(secs.max()), 2)}
print(json.dumps(summary, indent=1))
json.dump({"health": health, "summary": summary, "rows": rows, "misses": why}, open(f"{C}/e2e_test.json", "w"),
          indent=1, ensure_ascii=False)
