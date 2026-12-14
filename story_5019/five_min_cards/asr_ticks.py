"""Transcribe 5-min pieces tick by tick: tick k = piece k of every slot, sent at once (Indic -> :5007 with
INDIC_CLIENTS in flight, English -> :5006 with 2), like a live system that gets a new 5-min file per source every
5 minutes. Measures tick wall time (all sources done) and per-piece latency; saves the segments.
   python asr_ticks.py <slots json> <ticks e.g. 0,1,2> [indic_clients]"""
import concurrent.futures as cf, json, os, sys, time, requests
sys.path.insert(0, os.path.expanduser("~/Projects/Hindi_Audio_Transcriptions"))
from languages import LANG_ID_MAP

D = os.path.dirname(os.path.abspath(__file__))
S = [s for s in json.load(open(sys.argv[1])) if s.get("pieces")]
ticks = [int(x) for x in sys.argv[2].split(",")]
INDIC_CLIENTS = int(sys.argv[3]) if len(sys.argv) > 3 else 6


def one(s, p):
    t = time.time()
    if s["lang"] == "english":
        r = requests.post("http://127.0.0.1:5006/transcribe", json={"path": p["path"], "chunk_sec": 30, "overlap_sec": 5}, timeout=1800)
    else:
        r = requests.post("http://127.0.0.1:5007/transcribe", json={"path": p["path"], "lang": LANG_ID_MAP[s["lang"]]}, timeout=1800)
    ok = r.status_code == 200 and "segments" in r.json()
    return {"slot": s["id"], "slug": s["slug"], "lang": s["lang"], "piece": p["i"], "audio_sec": p["sec"],
            "secs": round(time.time() - t, 2), "end": time.time(), "ok": ok,
            "segments": r.json().get("segments") if ok else None, "error": None if ok else r.text[-300:]}


out = open(f"{D}/asr_ticks.jsonl", "a"); summ = []
for k in ticks:
    jobs = [(s, p) for s in S for p in s["pieces"] if p["i"] == k]
    ind = [j for j in jobs if j[0]["lang"] != "english"]; eng = [j for j in jobs if j[0]["lang"] == "english"]
    t0 = time.time(); R = []
    with cf.ThreadPoolExecutor(INDIC_CLIENTS) as ex_i, cf.ThreadPoolExecutor(2) as ex_e:
        futs = [ex_i.submit(one, *j) for j in ind] + [ex_e.submit(one, *j) for j in eng]
        for f in cf.as_completed(futs):
            r = f.result(); r["tick"] = k; r["since_tick_s"] = round(r["end"] - t0, 1); R.append(r)
            out.write(json.dumps(r, ensure_ascii=False) + "\n"); out.flush()
    L = sorted(r["secs"] for r in R)
    s = {"tick": k, "pieces": len(R), "errors": sum(not r["ok"] for r in R), "wall_s": round(time.time() - t0, 1),
         "indic_done_s": max((r["since_tick_s"] for r in R if r["lang"] != "english"), default=0),
         "english_done_s": max((r["since_tick_s"] for r in R if r["lang"] == "english"), default=0),
         "piece_secs_median": L[len(L) // 2], "audio_min": round(sum(r["audio_sec"] for r in R) / 60, 1)}
    summ.append(s); print(json.dumps(s), flush=True)
json.dump(summ, open(f"{D}/asr_ticks_summary.json", "w"), indent=1)
