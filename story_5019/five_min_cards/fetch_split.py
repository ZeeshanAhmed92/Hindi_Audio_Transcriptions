"""Download the 2026-10-31 21:00 hour .wav of every slot (as ingest does) and cut it into 12 x 300 s wavs.
   python fetch_split.py <air_hour like '2026-10-31 21'> [workers]
Writes audio/<slug>/<basename>.wav, audio/<slug>/<basename>_p<NN>.wav and slots_<hour>.json (+ download timing)."""
import concurrent.futures as cf, json, os, sys, time, wave
sys.path.insert(0, os.path.expanduser("~/Projects/Hindi_Audio_Transcriptions"))
os.environ.setdefault("RECORDER_BASE_URL", "http://192.168.39.7:5005")
import psycopg2, recorder_client as rec

D = os.path.dirname(os.path.abspath(__file__))
hour = sys.argv[1]; workers = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 8
PIECE = 300
con = psycopg2.connect(host=os.path.expanduser("~/pg_hindi_test"), port=5433, dbname="transcriptions")
cur = con.cursor()
cur.execute("select id, channel_slug, date, basename, language, duration_sec from slots "
            "where air_time like %s and status='done' order by id", (hour + "%",))
S = [dict(zip(["id", "slug", "date", "base", "lang", "dur"], r)) for r in cur.fetchall()]


def one(s):
    d = f"{D}/audio/{s['slug']}"; os.makedirs(d, exist_ok=True)
    wav = f"{d}/{s['base']}.wav"; t = time.time()
    ok = rec.download(f"{s['slug']}/{s['date']}/{s['base']}.wav", wav)
    s["fetch_sec"] = round(time.time() - t, 2)
    if not ok:
        s["error"] = "no wav"; return s
    s["mb"] = round(os.path.getsize(wav) / 1e6, 1)
    with wave.open(wav) as w:
        sr, nf, params = w.getframerate(), w.getnframes(), w.getparams()
        s["pieces"] = []
        for i in range(0, (nf + sr * PIECE - 1) // (sr * PIECE)):
            w.setpos(i * sr * PIECE)
            fr = w.readframes(sr * PIECE)
            if len(fr) < sr * 2 * 5:            # drop a tail shorter than 5 s
                continue
            p = f"{d}/{s['base']}_p{i:02d}.wav"
            with wave.open(p, "wb") as o:
                o.setparams(params); o.writeframes(fr)
            s["pieces"].append({"i": i, "path": p, "sec": round(len(fr) / 2 / sr, 2)})
    if "--delete-full" in sys.argv:          # keep only the 5-min pieces (disk); the recorder keeps the original
        os.remove(wav)
    return s


t0 = time.time()
with cf.ThreadPoolExecutor(workers) as ex:
    R = list(ex.map(one, S))
json.dump(R, open(f"{D}/slots_{hour.replace(' ', '_')}.json", "w"), indent=1)
print(json.dumps({"slots": len(R), "errors": sum("error" in r for r in R), "wall_s": round(time.time() - t0),
                  "fetch_s_median": sorted(r["fetch_sec"] for r in R)[len(R) // 2],
                  "pieces": sum(len(r.get("pieces", [])) for r in R)}))
