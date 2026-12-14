"""28 Nov 2026 8-11 PM clip run (user 2026-11-29: "do same for 28 November, time 8PM to 11PM, stop all services, note down
time for transcription, translation, story splitting, context etc; 5 min clips with 5 sec overlap for next clips").
As translate_bakeoff/clippipe.py (14 Nov), with: clip k of an hour = [300k - 5 s, 300(k+1)) (the first clip starts at 0),
so the last 5 s of clip k-1 are decoded again at the start of clip k (joined in units28.py).
   python pipe28.py fetch <hour 20|21|22>   hour .wav from the recorder -> 12 clips (overlapping by 5 s)
   python pipe28.py asr <hour>              clip k of every channel at once: Indian -> :5007 (6 in flight), English ->
                                            :5006 (2), = the live layout; logs every tick's wall time
   python pipe28.py report                  timing.jsonl -> timing summary (per stage, per broadcast hour, per 5-min tick)
Output in this folder: slots_<day>_<hour>.json, asr.jsonl, timing.jsonl, audio/ (clips deleted after ASR)."""
import concurrent.futures as cf, json, os, sys, threading, time, wave
import requests
D = os.path.dirname(os.path.abspath(__file__)); DAY = "2026-11-28"; PIECE, OV = 300, 5
APP = os.path.expanduser("~/Projects/Hindi_Audio_Transcriptions"); sys.path.insert(0, APP)
_wl = threading.Lock()


def jl_write(name, rec):
    with _wl:
        with open(f"{D}/{name}", "a") as f: f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def jl_read(name):
    p = f"{D}/{name}"
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def slots(hour):
    import psycopg2
    con = psycopg2.connect(host=os.path.expanduser("~/pg_hindi_test"), port=5433, dbname="transcriptions"); cur = con.cursor()
    cur.execute("SELECT s.id, s.channel_slug, s.date, s.basename, s.language, s.air_time, c.name FROM slots s JOIN channel_config c "
                "ON c.slug = s.channel_slug WHERE substr(s.air_time::text, 1, 13) = %s AND s.status = 'done' ORDER BY s.air_time, s.id",
                (f"{DAY} {hour}",))
    r = [dict(zip(("slot", "channel", "date", "base", "lang", "air", "channel_name"), x)) for x in cur.fetchall()]; con.close()
    for s in r: s["air"] = str(s["air"]); s["hour"] = s["air"][:13]
    return r


def fetch(hour):
    os.environ.setdefault("RECORDER_BASE_URL", "http://192.168.39.7:5005")
    import recorder_client as rec
    S = slots(hour); t0 = time.time()

    def one(s):
        d = f"{D}/audio/{s['channel']}"; os.makedirs(d, exist_ok=True); wav = f"{d}/{s['base']}.wav"; t = time.time()
        if not rec.download(f"{s['channel']}/{s['date']}/{s['base']}.wav", wav):
            return {**s, "error": "no wav", "fetch_s": round(time.time() - t, 1)}
        pieces = []
        with wave.open(wav) as w:
            sr, nf, params = w.getframerate(), w.getnframes(), w.getparams()
            for i in range((nf + sr * PIECE - 1) // (sr * PIECE)):
                a = max(0, i * PIECE - OV)                         # 5 s before the nominal start (none for the first clip)
                w.setpos(a * sr); fr = w.readframes(sr * (PIECE * (i + 1) - a))
                if len(fr) < sr * params.sampwidth * params.nchannels * (5 + (a < i * PIECE) * OV): continue
                p = f"{d}/{s['base']}_p{i:02d}.wav"
                with wave.open(p, "wb") as o: o.setparams(params); o.writeframes(fr)
                pieces.append({"i": i, "path": p, "offset": a, "sec": round(len(fr) / params.sampwidth / params.nchannels / sr, 2)})
        os.remove(wav)
        return {**s, "pieces": pieces, "fetch_s": round(time.time() - t, 1)}
    with cf.ThreadPoolExecutor(8) as ex: R = list(ex.map(one, S))
    json.dump(R, open(f"{D}/slots_{DAY}_{hour}.json", "w"), indent=1)
    w = round(time.time() - t0, 1)
    jl_write("timing.jsonl", {"stage": "fetch", "hour": f"{DAY} {hour}", "wall_s": w, "slots": len(R), "errors": sum("error" in r for r in R),
                              "pieces": sum(len(r.get("pieces", [])) for r in R)})
    print("fetch", hour, len(R), "slots", w, "s", flush=True)


def asr(hour):
    from languages import LANG_ID_MAP
    S = [s for s in json.load(open(f"{D}/slots_{DAY}_{hour}.json")) if s.get("pieces")]
    done = {(r["slot"], r["piece"]) for r in jl_read("asr.jsonl") if r["ok"]}

    def one(s, p):
        t = time.time(); err = None; seg = None
        for attempt in range(2):
            try:
                if s["lang"] == "english":
                    r = requests.post("http://127.0.0.1:5006/transcribe", json={"path": p["path"], "chunk_sec": 30, "overlap_sec": 5}, timeout=1800)
                else:
                    r = requests.post("http://127.0.0.1:5007/transcribe", json={"path": p["path"], "lang": LANG_ID_MAP[s["lang"]]}, timeout=1800)
                if r.status_code == 200 and "segments" in r.json(): seg = r.json()["segments"]; break
                err = r.text[-200:]
            except Exception as e:
                err = str(e)[:200]
            time.sleep(3)
        return {"slot": s["slot"], "channel": s["channel"], "lang": s["lang"], "hour": s["hour"], "piece": p["i"], "offset": p["offset"],
                "audio_sec": p["sec"], "secs": round(time.time() - t, 2), "ok": seg is not None, "segments": seg, "error": err}
    for k in range(12):
        jobs = [(s, p) for s in S for p in s["pieces"] if p["i"] == k and (s["slot"], k) not in done]
        if not jobs: continue
        ind = [j for j in jobs if j[0]["lang"] != "english"]; eng = [j for j in jobs if j[0]["lang"] == "english"]
        t0 = time.time(); R = []
        with cf.ThreadPoolExecutor(6) as ei, cf.ThreadPoolExecutor(2) as ee:
            fs = [ei.submit(one, *j) for j in ind] + [ee.submit(one, *j) for j in eng]
            for f in cf.as_completed(fs):
                r = f.result(); r["done_s"] = round(time.time() - t0, 1); R.append(r); jl_write("asr.jsonl", r)
        w = round(time.time() - t0, 1)
        jl_write("timing.jsonl", {"stage": "asr", "hour": f"{DAY} {hour}", "tick": k, "wall_s": w, "clips": len(R), "errors": sum(not r["ok"] for r in R),
                                  "indian_done_s": max((r["done_s"] for r in R if r["lang"] != "english"), default=0),
                                  "english_done_s": max((r["done_s"] for r in R if r["lang"] == "english"), default=0),
                                  "audio_min": round(sum(r["audio_sec"] for r in R) / 60, 1)})
        print("asr", hour, "tick", k, len(R), "clips", w, "s", flush=True)
    for s in S:                                                    # the recorder keeps the audio
        for p in s["pieces"]:
            if os.path.exists(p["path"]): os.remove(p["path"])


def report():
    R = jl_read("timing.jsonl"); out = {}
    for st in ("fetch", "asr", "sat", "split", "translate", "index_plain", "context", "index", "parts", "window_production_down"):
        L = [r for r in R if r["stage"] == st]
        if L: out[st] = {"runs": len(L), "total_s": round(sum(r["wall_s"] for r in L)), **({k: v for k, v in L[-1].items() if k not in ("stage", "wall_s")} if len(L) == 1 else {})}
    A = [r for r in R if r["stage"] == "asr"]
    if A:
        w = sorted(r["wall_s"] for r in A); out["asr"].update(ticks=len(A), tick_mean_s=round(sum(w) / len(w), 1), tick_median_s=w[len(w) // 2], tick_max_s=w[-1])
    json.dump(out, open(f"{D}/timing_summary.json", "w"), indent=1); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "fetch": fetch(sys.argv[2])
    elif cmd == "asr": asr(sys.argv[2])
    else: report()
