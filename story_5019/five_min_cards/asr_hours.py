"""Transcribe every 5-minute piece of one hour as fast as both GPUs allow: Indic pieces shared by the Indic services on
INDIC_PORTS (one queue, WORKERS_PER_PORT threads each), English pieces to :5006. Same record format as asr_ticks.jsonl.
   python asr_hours.py <slots json> <out jsonl>      env INDIC_PORTS=5007:6,5017:4"""
import json, os, queue, sys, threading, time, requests
sys.path.insert(0, os.path.expanduser("~/Projects/Hindi_Audio_Transcriptions"))
from languages import LANG_ID_MAP

S = [s for s in json.load(open(sys.argv[1])) if s.get("pieces")]
OUT = sys.argv[2]
PORTS = [(int(p.split(":")[0]), int(p.split(":")[1])) for p in os.environ.get("INDIC_PORTS", "5007:6").split(",")]
iq, eq = queue.Queue(), queue.Queue()
for s in S:
    for p in s["pieces"]:
        (eq if s["lang"] == "english" else iq).put((s, p))
lock = threading.Lock(); out = open(OUT, "a"); n = [0, 0]


def call(s, p, port):
    if s["lang"] == "english":
        return requests.post("http://127.0.0.1:5006/transcribe", json={"path": p["path"], "chunk_sec": 30, "overlap_sec": 5}, timeout=1800)
    return requests.post(f"http://127.0.0.1:{port}/transcribe", json={"path": p["path"], "lang": LANG_ID_MAP[s["lang"]]}, timeout=1800)


def worker(q, port):
    while True:
        try:
            s, p = q.get_nowait()
        except queue.Empty:
            return
        t = time.time(); seg = None; err = None
        for attempt in range(2):
            try:
                r = call(s, p, port)
                if r.status_code == 200 and "segments" in r.json():
                    seg = r.json()["segments"]; break
                err = r.text[-200:]
            except Exception as e:
                err = str(e)[:200]
            time.sleep(3)
        rec = {"slot": s["id"], "slug": s["slug"], "lang": s["lang"], "piece": p["i"], "audio_sec": p["sec"], "port": port,
               "secs": round(time.time() - t, 2), "ok": seg is not None, "segments": seg, "error": None if seg is not None else err}
        with lock:
            out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush(); n[0] += 1; n[1] += seg is None


t0 = time.time()
ths = [threading.Thread(target=worker, args=(iq, port)) for port, k in PORTS for _ in range(k)]
ths += [threading.Thread(target=worker, args=(eq, 5006)) for _ in range(2)]
[t.start() for t in ths]; [t.join() for t in ths]
print(json.dumps({"slots_json": sys.argv[1], "pieces": n[0], "errors": n[1], "wall_s": round(time.time() - t0, 1)}), flush=True)
