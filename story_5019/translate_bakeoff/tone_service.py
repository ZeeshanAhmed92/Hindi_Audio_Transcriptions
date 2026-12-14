"""Tone of alerted chunks for the :5019 Alerts page (user 2026-11-15: "neutral, positive and negative tagging only on
alerts page like when a user will enter keyword or query and the matched chunks should be categorized between these
three"). GET /api/chunk_tone?segs=1,2,3 -> {"tones": {seg: positive|negative|neutral}, "model": ..}. A chunk not seen
before is read from the database (corrected text if any, else the transcript, in its own language: no translation) and
asked of Gemma through llama-server (TONE_LLM_PORT); every answer is kept in tone_cache.sqlite, so a chunk is asked once.
   TONE_LLM_PORT=11480 TONE_MODEL="Gemma 4 E4B" python tone_service.py      (port TONE_PORT, default 5016)"""
import concurrent.futures as cf, os, sqlite3, sys, threading, time
from flask import Flask, jsonify, request
import psycopg2
B = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, B)
from tone_check import tone_of
PORT = int(os.environ.get("TONE_PORT", "5016")); LLM = int(os.environ.get("TONE_LLM_PORT", "11480"))
MODEL = os.environ.get("TONE_MODEL", "Gemma 4 E4B"); DB = f"{B}/tone_cache.sqlite"; WORKERS = int(os.environ.get("TONE_WORKERS", "4"))
app = Flask(__name__); _lock = threading.Lock(); _pool = cf.ThreadPoolExecutor(WORKERS)
with sqlite3.connect(DB) as c:
    c.execute("CREATE TABLE IF NOT EXISTS tone (seg INTEGER PRIMARY KEY, tone TEXT, model TEXT, raw TEXT, secs REAL, at TEXT)")


def cached(segs):
    with sqlite3.connect(DB) as c:
        q = ",".join("?" * len(segs))
        return {s: t for s, t in c.execute(f"SELECT seg, tone FROM tone WHERE model = ? AND seg IN ({q})", [MODEL, *segs])}


def texts(segs):
    con = psycopg2.connect(host=os.path.expanduser("~/pg_hindi_test"), port=5433, dbname="transcriptions")
    try:
        cur = con.cursor()
        cur.execute("SELECT g.id, s.language, COALESCE(NULLIF(g.corrected_text, ''), g.text) FROM segments g "
                    "JOIN slots s ON s.id = g.slot_id WHERE g.id = ANY(%s)", (list(segs),))
        return {a: (b, " ".join((c or "").split())) for a, b, c in cur.fetchall()}
    finally:
        con.close()


@app.after_request
def cors(resp):
    resp.headers["Access-Control-Allow-Origin"] = "*"; return resp


@app.route("/api/health")
def health():
    with sqlite3.connect(DB) as c: n = c.execute("SELECT count(*) FROM tone WHERE model = ?", [MODEL]).fetchone()[0]
    return jsonify({"ok": True, "model": MODEL, "llm_port": LLM, "cached_chunks": n})


@app.route("/api/chunk_tone")
def chunk_tone():
    t0 = time.time()
    segs = list(dict.fromkeys(int(x) for x in (request.args.get("segs") or "").split(",") if x.strip().isdigit()))[:200]
    if not segs: return jsonify({"tones": {}, "model": MODEL})
    have = cached(segs); todo = [s for s in segs if s not in have]
    if todo:
        T = texts(todo)
        jobs = [(s, *T[s]) for s in todo if s in T and T[s][1]]
        for (s, lang, _), (tone, raw, secs) in zip(jobs, _pool.map(lambda j: tone_of(LLM, j[2], j[1]), jobs)):
            have[s] = tone
            if tone:
                with _lock, sqlite3.connect(DB) as c:
                    c.execute("INSERT OR REPLACE INTO tone VALUES (?,?,?,?,?,?)", (s, tone, MODEL, raw, secs, time.strftime("%F %T")))
    return jsonify({"tones": {str(s): have.get(s) for s in segs}, "model": MODEL, "asked": len(todo), "secs": round(time.time() - t0, 2)})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=PORT, threaded=True)
