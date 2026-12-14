"""One 5-minute round, everything live at once: GPU 1 transcribes piece K of all 92 sources (Indic + English services),
and the moment a source's transcript lands its card is made on GPU 0 (llama-server) and the moment the card is done it is
indexed (Arctic + EmbeddingGemma) on GPU 0. Times are measured, not replayed.
   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python stream_bench.py <tag> <card port> <card workers> <K> [--index-cpu]
Writes bench_<tag>.jsonl (per source) and bench_<tag>_summary.json."""
import concurrent.futures as cf, importlib.util, json, os, queue, sys, threading, time, urllib.request
import numpy as np, requests

D = os.path.dirname(os.path.abspath(__file__)); S = f"{D}/sentq"
sys.path.insert(0, os.path.expanduser("~/Projects/Hindi_Audio_Transcriptions"))
from languages import LANG_ID_MAP
tag, port, workers, K = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
DEV = "cpu" if "--index-cpu" in sys.argv else "cuda"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m); return m


cards5, cs = load("cards5", f"{D}/cards5.py"), load("cardsearch", f"{S}/cardsearch.py")
SL = [s for s in json.load(open(f"{D}/slots_2026-10-31_21.json")) if any(p["i"] == K for p in s.get("pieces", []))]
# the previous 5 minutes' last lines (context), from the earlier full-hour 5-min run
prev = {}
for l in open(f"{D}/asr_ticks.jsonl"):
    r = json.loads(l)
    if r["ok"] and r["piece"] == K - 1:
        prev[r["slot"]] = [" ".join(s["text"].split()) for s in r["segments"] if s["text"].strip()][-2:]

import torch
from sentence_transformers import SentenceTransformer
ENC = {k: SentenceTransformer(repo, device=DEV, model_kwargs={"torch_dtype": torch.float16} if DEV == "cuda" else {})
       for k, (repo, _, _) in cs.SPEC.items()}
for k, (_, _, dp) in cs.SPEC.items():          # warm up before the clock starts
    ENC[k].encode(["warm up"], **({"prompt_name": dp} if dp else {}))
urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=10).read()

log = {}; card_q = queue.Queue(); index_q = queue.Queue(); items = []


def asr(s):
    p = next(x for x in s["pieces"] if x["i"] == K)
    if s["lang"] == "english":
        r = requests.post("http://127.0.0.1:5006/transcribe", json={"path": p["path"], "chunk_sec": 30, "overlap_sec": 5}, timeout=1800)
    else:
        r = requests.post("http://127.0.0.1:5007/transcribe", json={"path": p["path"], "lang": LANG_ID_MAP[s["lang"]]}, timeout=1800)
    segs = r.json().get("segments") if r.status_code == 200 else None
    g = log[s["id"]]; g["asr_done"] = round(time.time() - T0, 1); g["asr_ok"] = segs is not None
    L = [f"[{int(300 * K + x['start']) // 60:02d}:{int(300 * K + x['start']) % 60:02d}] {' '.join(x['text'].split())}"
         for x in (segs or []) if x["text"].strip()]
    if L:
        card_q.put({"id": f"{s['id']}_{K:02d}", "slot": s["id"], "win": K, "channel": s["slug"], "lang": s["lang"],
                    "lines": "\n".join(L), "before": " ".join(prev.get(s["id"], [])) or "(start)"})
    else:
        g["no_text"] = True


def card_worker():
    while True:
        w = card_q.get()
        if w is None:
            return
        g = log[w["slot"]]; g["card_start"] = round(time.time() - T0, 1)
        body = {"messages": [{"role": "user", "content": cards5.CARD5_V3.format(lang=w["lang"].title(), channel=w["channel"],
                before=w["before"], lines=w["lines"])}], "temperature": 0, "max_tokens": 2048, "response_format": {"type": "json_object"}}
        try:
            d = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=1800))
            u = d.get("usage", {}); g.update(in_tokens=u.get("prompt_tokens"), out_tokens=u.get("completion_tokens"))
            try:
                card = json.loads(d["choices"][0]["message"].get("content") or "")
            except Exception:
                card = {"error": "bad json"}
        except Exception as e:
            card = {"error": str(e)[:200]}
        g["card_done"] = round(time.time() - T0, 1); g["card_error"] = card.get("error")
        with open(f"{D}/cards_{tag}.jsonl", "a") as f:
            f.write(json.dumps({"id": w["id"], "slot": w["slot"], "win": K, "lang": w["lang"], "card": card}, ensure_ascii=False) + "\n")
        index_q.put((w, card if not card.get("error") else {"items": []}))


def indexer():
    while True:
        got = [index_q.get()]
        if got[0] is None:
            return
        while True:                                  # whatever else finished meanwhile goes in the same batch
            try:
                got.append(index_q.get_nowait())
            except queue.Empty:
                break
        last = got[-1] is None; got = [x for x in got if x is not None]
        new = []
        for w, card in got:
            its = [x for x in card.get("items", []) if isinstance(x, dict) and not x.get("ad")]
            new += [{"wid": w["id"], "doc": cs.doc(it)} for it in its]
        if new:
            for k, (_, _, dp) in cs.SPEC.items():
                ENC[k].encode([x["doc"] for x in new], batch_size=32, normalize_embeddings=True,
                              **({"prompt_name": dp} if dp else {}))
            items.extend(new)
        t = round(time.time() - T0, 1)
        for w, _ in got:
            log[w["slot"]]["indexed"] = t
        if last:
            return


open(f"{D}/cards_{tag}.jsonl", "w").close()
for s in SL:
    log[s["id"]] = {"slot": s["id"], "lang": s["lang"]}
T0 = time.time(); start_clock = time.strftime("%H:%M:%S")
ix = threading.Thread(target=indexer); ix.start()
cw = [threading.Thread(target=card_worker) for _ in range(workers)]; [t.start() for t in cw]
with cf.ThreadPoolExecutor(6) as ex_i, cf.ThreadPoolExecutor(2) as ex_e:
    futs = [ex_i.submit(asr, s) for s in SL if s["lang"] != "english"] + [ex_e.submit(asr, s) for s in SL if s["lang"] == "english"]
    for f in cf.as_completed(futs):
        f.result()
asr_all = round(time.time() - T0, 1)
for _ in cw:
    card_q.put(None)
[t.join() for t in cw]
index_q.put(None); ix.join()
G = list(log.values())


def stats(k):
    x = sorted(g[k] for g in G if k in g)
    return {"first": x[0], "median": x[len(x) // 2], "last": x[-1]} if x else None


cd = [g["card_done"] - g["card_start"] for g in G if "card_done" in g]
summ = {"tag": tag, "round": K, "started": start_clock, "sources": len(G), "index_device": DEV, "card_workers": workers,
        "asr_all_done_s": asr_all, "asr_done_s": stats("asr_done"),
        "card_done_s": stats("card_done"), "indexed_s": stats("indexed"),
        "ALL_SEARCHABLE_s": max((g["indexed"] for g in G if "indexed" in g), default=None),
        "cards_after_last_transcript_s": round(max((g["indexed"] for g in G if "indexed" in g), default=0) - asr_all, 1),
        "card_secs_each": {"median": round(sorted(cd)[len(cd) // 2], 1), "max": round(max(cd), 1)} if cd else None,
        "card_errors": sum(bool(g.get("card_error")) for g in G), "asr_errors": sum(g.get("asr_ok") is False for g in G),
        "no_text": sum(bool(g.get("no_text")) for g in G), "items_indexed": len(items),
        "out_tokens_mean": round(np.mean([g["out_tokens"] for g in G if g.get("out_tokens")]))}
with open(f"{D}/bench_{tag}.jsonl", "w") as f:
    for g in sorted(G, key=lambda g: g.get("asr_done", 1e9)):
        f.write(json.dumps(g) + "\n")
json.dump(summ, open(f"{D}/bench_{tag}_summary.json", "w"), indent=1); print(json.dumps(summ), flush=True)
