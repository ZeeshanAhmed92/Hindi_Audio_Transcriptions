"""Real-time replay of the 5-minute pipeline for one broadcast hour (31 Oct 21:00, 92 sources), card side.
ASR side = the measured full-hour 5-min run (asr_ticks.jsonl): source s's window k transcript is ready at
  300*(k+1) + FETCH + its measured finish time within round k            (seconds after 21:00:00)
The replay hands each window to Gemma at exactly that moment (T0 = replay start stands for 21:00:00), each finished card
goes straight to the indexer (Arctic + EmbeddingGemma on CPU: both GPUs hold the card model, as on the card machine),
and every window's times are logged. Card text = the 5-minute-mode transcript itself (not the hour file).
   python pipeline.py <tag> <ports e.g. 11441,11442> <workers> [--stop-at HH:MM] [--threads N]
Writes pipe_<tag>.jsonl (per window), pipe_<tag>_summary.json, sentq/items_<tag>.json + item_vecs_<tag>.npz."""
import importlib.util, json, os, queue, sys, threading, time, urllib.request
import numpy as np

D = os.path.dirname(os.path.abspath(__file__)); S = f"{D}/sentq"
FETCH = 10.0                     # recorder 5-min export measured 7.4 s + download + wav
a = sys.argv; tag, ports, workers = a[1], [int(p) for p in a[2].split(",")], int(a[3])
stop_at = None
if "--stop-at" in a:
    h, m = a[a.index("--stop-at") + 1].split(":"); lt = time.localtime()
    stop_at = time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, int(h), int(m), 0, 0, 0, -1))
THREADS = int(a[a.index("--threads") + 1]) if "--threads" in a else 10
SPEED = float(a[a.index("--speed") + 1]) if "--speed" in a else 1.0   # >1 only for a functional test


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m); return m


cards5, cs = load("cards5", f"{D}/cards5.py"), load("cardsearch", f"{S}/cardsearch.py")

# ---- windows from the 5-min ASR output, with their arrival times
R = [json.loads(l) for l in open(f"{D}/asr_ticks.jsonl")]
R = [r for r in R if r["ok"]]
lines = {}
for r in R:
    L = [f"[{cs_m}] {' '.join(s['text'].split())}" for s in r["segments"] if s["text"].strip()
         for cs_m in [f"{int(300 * r['piece'] + s['start']) // 60:02d}:{int(300 * r['piece'] + s['start']) % 60:02d}"]]
    lines[(r["slot"], r["piece"])] = L
W = []
for r in R:
    L = lines[(r["slot"], r["piece"])]
    if not L:
        continue
    prev = lines.get((r["slot"], r["piece"] - 1), [])
    W.append({"id": f"{r['slot']}_{r['piece']:02d}", "slot": r["slot"], "win": r["piece"], "channel": r["slug"],
              "lang": r["lang"], "lines": "\n".join(L), "before": " ".join(prev[-2:]) or "(start)",
              "arrive": 300 * (r["piece"] + 1) + FETCH + r["since_tick_s"]})
W.sort(key=lambda w: w["arrive"])
json.dump([{k: v for k, v in w.items() if k != "arrive"} for w in W], open(f"{D}/windows_chunks_2026-10-31_21.json", "w"),
          ensure_ascii=False)

# ---- indexer (CPU)
import torch
torch.set_num_threads(THREADS)
from sentence_transformers import SentenceTransformer
ENC = {k: SentenceTransformer(repo, device="cpu") for k, (repo, _, _) in cs.SPEC.items()}
log = {w["id"]: {"id": w["id"], "slot": w["slot"], "win": w["win"], "lang": w["lang"], "arrive": round(w["arrive"], 1),
                 "win_end": 300 * (w["win"] + 1)} for w in W}
items, vecs = [], {k: [] for k in cs.SPEC}
done_q = queue.Queue(); ix_stats = []


def indexer():
    while True:
        got = [done_q.get()]
        if got[0] is None:
            return
        time.sleep(1.0)                     # gather what finished meanwhile into one batch
        while True:
            try:
                got.append(done_q.get_nowait())
            except queue.Empty:
                break
        last = got[-1] is None; got = [g for g in got if g is not None]
        t = time.time(); new = []
        for w, card in got:
            its = [x for x in card.get("items", []) if isinstance(x, dict)]
            st = [cs.mmss_to_s(x.get("at")) for x in its]
            for k, it in enumerate(its):
                if it.get("ad"):
                    continue
                s0 = st[k] if st[k] is not None else w["win"] * 300
                nx = next((s for s in st[k + 1:] if s is not None and s > s0), w["win"] * 300 + 300)
                new.append({"n": len(items) + len(new), "wid": w["id"], "slot": w["slot"], "win": w["win"],
                            "channel": w["channel"], "lang": w["lang"], "start": s0, "end": nx, "doc": cs.doc(it)})
        if new:
            for k, (repo, _, dp) in cs.SPEC.items():
                kw = {"prompt_name": dp} if dp else {}
                v = ENC[k].encode([x["doc"] for x in new], batch_size=32, normalize_embeddings=True, convert_to_numpy=True, **kw)[:, :512]
                vecs[k].append(v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12))
            items.extend(new)
        now = time.time() - T0
        for w, _ in got:
            log[w["id"]]["indexed"] = round(now, 1)
        ix_stats.append({"cards": len(got), "items": len(new), "secs": round(time.time() - t, 2)})
        if last:
            return


# ---- card workers
work_q = queue.Queue()


def worker(i):
    port = ports[i % len(ports)]
    while True:
        w = work_q.get()
        if w is None:
            return
        if stop_at and time.time() >= stop_at:          # hard stop: leave the rest unprocessed (counted below)
            log[w["id"]]["dropped"] = True; continue
        g = log[w["id"]]; g["card_start"] = round(time.time() - T0, 1)
        p = cards5.CARD5_V3.format(lang=w["lang"].title(), channel=w["channel"], before=w["before"], lines=w["lines"])
        body = {"messages": [{"role": "user", "content": p}], "temperature": 0, "max_tokens": 2048,
                "response_format": {"type": "json_object"}}
        try:
            d = json.load(urllib.request.urlopen(urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                {"Content-Type": "application/json"}), timeout=1800))
            raw = d["choices"][0]["message"].get("content") or ""; u = d.get("usage", {})
            g.update(in_tokens=u.get("prompt_tokens"), out_tokens=u.get("completion_tokens"),
                     finish=d["choices"][0].get("finish_reason"))
            try:
                card = json.loads(raw)
            except Exception:
                card = {"error": "bad json"}
        except Exception as e:
            card = {"error": str(e)[:200]}
        g["card_end"] = round(time.time() - T0, 1); g["card_error"] = card.get("error")
        with open(f"{D}/cards_{tag}.jsonl", "a") as f:
            f.write(json.dumps({"id": w["id"], "slot": w["slot"], "win": w["win"], "lang": w["lang"], "card": card},
                               ensure_ascii=False) + "\n")
        done_q.put((w, card if not card.get("error") else {"items": []}))


open(f"{D}/cards_{tag}.jsonl", "w").close()
T0 = time.time(); print(f"T0 {time.strftime('%H:%M:%S')} = 21:00:00; {len(W)} windows", flush=True)
ix = threading.Thread(target=indexer); ix.start()
ths = [threading.Thread(target=worker, args=(i,)) for i in range(workers)]
[t.start() for t in ths]
fed = 0
for w in W:
    while (time.time() - T0) * SPEED < w["arrive"]:
        time.sleep(0.2)
    if stop_at and time.time() >= stop_at:
        print("stop-at reached: fed", fed, "of", len(W), flush=True); break
    work_q.put(w); fed += 1
for _ in ths:
    work_q.put(None)
[t.join() for t in ths]
done_q.put(None); ix.join()

# ---- save index + timeline
json.dump(items, open(f"{S}/items_{tag}.json", "w"), ensure_ascii=False)
np.savez(f"{S}/item_vecs_{tag}.npz", **{k: np.concatenate(v) if v else np.zeros((0, 512)) for k, v in vecs.items()})
G = [g for g in log.values() if "indexed" in g]
with open(f"{D}/pipe_{tag}.jsonl", "w") as f:
    for g in sorted(G, key=lambda g: g["arrive"]):
        f.write(json.dumps(g) + "\n")


def q(xs, p):
    xs = sorted(xs); return round(xs[min(len(xs) - 1, int(p * len(xs)))], 1) if xs else None


lat = [g["indexed"] - g["win_end"] for g in G]; card_lat = [g["card_end"] - g["win_end"] for g in G]
asr_lat = [g["arrive"] - g["win_end"] for g in G]; wait = [g["card_start"] - g["arrive"] for g in G]
per_tick = {}
for k in sorted({g["win"] for g in G}):
    x = [g["indexed"] - g["win_end"] for g in G if g["win"] == k]
    per_tick[k] = {"n": len(x), "median_s": q(x, .5), "max_s": q(x, 1.0)}
summ = {"tag": tag, "ports": ports, "workers": workers, "windows_fed": fed, "windows_indexed": len(G),
        "windows_total": len(W), "dropped_at_stop": sum(bool(g.get("dropped")) for g in log.values()),
        "card_errors": sum(bool(g.get("card_error")) for g in G),
        "searchable_after_window_end_s": {"median": q(lat, .5), "p90": q(lat, .9), "max": q(lat, 1.0)},
        "transcript_after_window_end_s": {"median": q(asr_lat, .5), "max": q(asr_lat, 1.0)},
        "queue_wait_s": {"median": q(wait, .5), "p90": q(wait, .9), "max": q(wait, 1.0)},
        "card_done_after_window_end_s": {"median": q(card_lat, .5), "max": q(card_lat, 1.0)},
        "hour_fully_searchable_after_hour_end_s": round(max(g["indexed"] for g in G) - 3600, 1) if G else None,
        "per_tick": per_tick, "index_batches": len(ix_stats), "index_items": len(items),
        "index_secs_total": round(sum(x["secs"] for x in ix_stats), 1),
        "index_batch_secs_max": max((x["secs"] for x in ix_stats), default=0),
        "out_tokens_mean": round(np.mean([g["out_tokens"] for g in G if g.get("out_tokens")]), 0)}
json.dump(summ, open(f"{D}/pipe_{tag}_summary.json", "w"), indent=1); print(json.dumps(summ), flush=True)
