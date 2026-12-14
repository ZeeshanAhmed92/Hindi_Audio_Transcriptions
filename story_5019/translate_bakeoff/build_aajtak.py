"""The hand-marked Aaj Tak hour (1 Oct 2026 09:00, slot 134808345; 104 story starts marked 2-3 Oct) as 12 five-minute runs
of DATABASE chunks, same format as sample.json -> aajtak_0900.json (frozen)."""
import json, os, datetime, psycopg2
B = os.path.dirname(os.path.abspath(__file__)); OUT = f"{B}/aajtak_0900.json"
assert not os.path.exists(OUT), "frozen"
con = psycopg2.connect(host=os.path.expanduser("~/pg_hindi_test"), port=5433, dbname="transcriptions"); cur = con.cursor()
cur.execute("SELECT air_time FROM slots WHERE id = 134808345"); air = datetime.datetime.fromisoformat(str(cur.fetchone()[0]))
cur.execute("SELECT id, start_sec, end_sec, text FROM segments WHERE slot_id = 134808345 ORDER BY start_sec")
ch = [{"seg": i, "start": float(s), "end": float(e), "text": " ".join((t or "").split()),
       "air_start": (air + datetime.timedelta(seconds=float(s))).strftime("%Y-%m-%d %H:%M:%S"),
       "air_end": (air + datetime.timedelta(seconds=float(e))).strftime("%Y-%m-%d %H:%M:%S")} for i, s, e, t in cur.fetchall()]
runs = [{"run": f"134808345_{a}", "slot": 134808345, "channel": "AajTakYT", "channel_name": "Aaj Tak", "lang": "hindi", "from_sec": a,
         "why": "hand-marked hour", "chunks": [c for c in ch if a <= c["start"] < a + 300 and c["text"]]} for a in range(0, 3600, 300)]
json.dump(runs, open(OUT, "w"), ensure_ascii=False, indent=1); print(OUT, len(runs), sum(len(r["chunks"]) for r in runs))
