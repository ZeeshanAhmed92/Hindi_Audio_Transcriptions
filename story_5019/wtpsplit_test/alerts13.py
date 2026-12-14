"""Alerts list for the 31B context-line index (window13.sh).
   python alerts13.py make  <new db>                 keywords + clock from the current story_alerts_31b.sqlite, upto 0, no alerts
   python alerts13.py carry <new db> <index> [--dry] after the engine's first sweep: earlier alerts on the same story keep
       their 'viewed' status and their first found_at. Sources: story_alerts.sqlite (12B-split ids, index_ctx) and
       story_alerts_31b.sqlite (31B ids). 12B ids in the 31B slots map to the 31B stories of the same slot that overlap
       >= 50% of the shorter story (the match12.py rule); keywords match by text."""
import json, os, sqlite3, sys
BK = os.path.expanduser("~/.cache/translate_bakeoff"); W = os.path.dirname(os.path.abspath(__file__))
SEG = {int(f[:-5]) for f in os.listdir(f"{W}/s14/seg") if f.endswith(".json")}
CUR, OLD = f"{BK}/story_alerts_31b.sqlite", f"{BK}/story_alerts.sqlite"
cmd, NEWDB = sys.argv[1], sys.argv[2]
if cmd == "make":
    assert not os.path.exists(NEWDB), NEWDB
    cur = sqlite3.connect(CUR); c = sqlite3.connect(NEWDB)
    c.execute("CREATE TABLE kw (id INTEGER PRIMARY KEY, text TEXT UNIQUE, created_at TEXT, upto INTEGER DEFAULT 0)")
    c.execute("CREATE TABLE alert (kw INTEGER, story TEXT, rr REAL, sim REAL, found_at TEXT, status TEXT DEFAULT 'new', PRIMARY KEY (kw, story))")
    c.execute("CREATE TABLE state (k TEXT PRIMARY KEY, v TEXT)")
    for i, t, ca, _ in cur.execute("SELECT id, text, created_at, upto FROM kw"): c.execute("INSERT INTO kw VALUES (?,?,?,0)", (i, t, ca))
    for k, v in cur.execute("SELECT k, v FROM state"): c.execute("INSERT INTO state VALUES (?,?)", (k, v))
    c.commit(); print("made", NEWDB, c.execute("SELECT id, text FROM kw").fetchall(), c.execute("SELECT * FROM state").fetchall())
    sys.exit()
IX = sys.argv[3]; DRY = "--dry" in sys.argv
mn = json.load(open(f"{IX}/meta.json")); NID = {m["id"]: m for m in mn}
mo = {m["id"]: m for m in json.load(open(f"{BK}/clips_nov14/stories/index_ctx/meta.json"))}
by_slot = {}
for m in mn: by_slot.setdefault(m["slot"], []).append(m)


def ov(a, b):
    o = min(a["end_sec"], b["end_sec"]) - max(a["start_sec"], b["start_sec"])
    return max(0.0, o) / max(1e-6, min(a["end_sec"] - a["start_sec"], b["end_sec"] - b["start_sec"]))


def targets(sid, src):
    if src == "old":
        m = mo.get(sid)
        if not m: return []
        if m["slot"] not in SEG: return [sid] if sid in NID else []
        return [x["id"] for x in by_slot.get(m["slot"], []) if ov(m, x) >= 0.5]
    return [sid] if sid in NID else []


c = sqlite3.connect(NEWDB); kwid = {t: i for i, t in c.execute("SELECT id, text FROM kw")}
have = {(k, s): f for k, s, f in c.execute("SELECT kw, story, found_at FROM alert")}
viewed, first, unmapped = set(), {}, 0
for src, db in (("old", OLD), ("31b", CUR)):
    s = sqlite3.connect(db)
    for t, sid, fa, st in s.execute("SELECT k.text, a.story, a.found_at, a.status FROM alert a JOIN kw k ON k.id = a.kw"):
        if t not in kwid: continue
        tg = [x for x in targets(sid, src) if (kwid[t], x) in have]
        if not tg: unmapped += st == "viewed"; continue
        for x in tg:
            key = (kwid[t], x); first[key] = min(first.get(key, fa), fa)
            if st == "viewed": viewed.add(key)
print(f"new alerts {len(have)}; earlier alert on the same story {len(first)}; viewed carried {len(viewed)}; viewed with no new alert {unmapped}")
for k, x in sorted(viewed): print("  viewed:", k, x, NID[x]["channel_name"], NID[x]["start"][11:], NID[x]["text"][:90])
if not DRY:
    with c:
        for key, fa in first.items(): c.execute("UPDATE alert SET found_at = ? WHERE kw = ? AND story = ? AND found_at > ?", (fa, key[0], key[1], fa))
        for key in viewed: c.execute("UPDATE alert SET status = 'viewed' WHERE kw = ? AND story = ?", key)
    print("written")
