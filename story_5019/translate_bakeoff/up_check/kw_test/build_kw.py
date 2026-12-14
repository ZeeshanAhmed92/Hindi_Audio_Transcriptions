"""PLAN6 keyword index: SQLite FTS5 (porter) over the 14 Nov index_ctx stories live searches.
body = the story's live context line + its own text; sid = the engine's story index (meta.json order); only stories
that have passages (what the engine can score).  -> kw_index/fts.sqlite"""
import json, os, sqlite3, time
D = "/home/mediaplanet/.cache/translate_bakeoff/clips_nov14/stories/index_ctx"; O = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kw_index")
os.makedirs(O, exist_ok=True); t = time.time()
ST = json.load(open(f"{D}/meta.json")); has = {int(p[0]) for p in json.load(open(f"{D}/passages.json"))}
db = f"{O}/fts.sqlite.tmp"
if os.path.exists(db): os.remove(db)
c = sqlite3.connect(db)
c.execute('CREATE VIRTUAL TABLE fts_story USING fts5(sid UNINDEXED, body, tokenize="porter unicode61 remove_diacritics 2")')
c.executemany("INSERT INTO fts_story VALUES (?, ?)", [(k, ((s.get("context") or "") + " " + (s.get("text") or "")).strip()) for k, s in enumerate(ST) if k in has])
c.commit(); n = c.execute("SELECT count(*) FROM fts_story").fetchone()[0]; c.close(); os.replace(db, f"{O}/fts.sqlite")
print(n, "stories indexed in", round(time.time() - t, 1), "s")
