"""Translation bake-off sample (user 2026-11-14): 5-minute runs of DATABASE chunks (25-s segments), all Indian languages
of the card test days (31 Oct 20-24, 1 Nov 17-20), incl. the pieces where the v13 cards failed. Frozen once written."""
import json, os, random, datetime, collections, psycopg2
B = os.path.dirname(os.path.abspath(__file__)); OUT = f"{B}/sample.json"
assert not os.path.exists(OUT), "sample is frozen"
con = psycopg2.connect(host=os.path.expanduser("~/pg_hindi_test"), port=5433, dbname="transcriptions"); cur = con.cursor()
cur.execute("""SELECT s.id, s.channel_slug, c.language, c.name, s.air_time FROM slots s JOIN channel_config c ON c.slug = s.channel_slug
               WHERE ((s.air_time >= '2026-10-31 20:00' AND s.air_time < '2026-11-01 00:00') OR (s.air_time >= '2026-11-01 17:00' AND s.air_time < '2026-11-01 20:00'))
                 AND c.language <> 'english' AND s.status = 'done'""")
SL = {r[0]: r[1:] for r in cur.fetchall()}
def run(slot, a, why):
    cur.execute("SELECT id, start_sec, end_sec, text FROM segments WHERE slot_id = %s AND start_sec >= %s AND start_sec < %s ORDER BY start_sec", (slot, a, a + 300))
    ch = [{"seg": i, "start": float(s), "end": float(e), "text": " ".join((t or "").split())} for i, s, e, t in cur.fetchall()]
    ch = [c for c in ch if c["text"]]
    slug, lang, name, air = SL[slot]; air = datetime.datetime.fromisoformat(str(air))
    for c in ch:
        c["air_start"] = (air + datetime.timedelta(seconds=c["start"])).strftime("%Y-%m-%d %H:%M:%S")
        c["air_end"] = (air + datetime.timedelta(seconds=c["end"])).strftime("%Y-%m-%d %H:%M:%S")
    return {"run": f"{slot}_{int(a)}", "slot": slot, "channel": slug, "channel_name": name, "lang": lang, "from_sec": a, "why": why, "chunks": ch}
forced = [(284868985, 2580, "Zee News: headline round-up the v13 cards merged into one story"),
          (285223164, 3300, "Times Now Navbharat: v13 cards called the whole piece ads; 10 PM headlines at the end"),
          (285584371, 2160, "NDTV India: Piyush Goyal padyatra, v13 story placed ~1 min late"),
          (285223877, 480, "NDTV Marathi: Piyush Goyal padyatra"),
          (284870049, 2400, "Tv9 Marathi: Piyush Goyal padyatra"),
          (288720761, 240, "Thanthi TV: cyclone + harbour storm signals")]
want = {"hindi": 5, "marathi": 3, "bengali": 3, "telugu": 3, "gujarati": 3, "tamil": 3, "malayalam": 2, "punjabi": 2, "assamese": 2}
runs = [run(s, a, w) for s, a, w in forced]
have = collections.Counter(r["lang"] for r in runs); used = {r["channel"] for r in runs}
rng = random.Random(1114)
for lang, n in want.items():
    slots = sorted(s for s, v in SL.items() if v[1] == lang)
    tries = 0
    while have[lang] < n and tries < 500:
        tries += 1
        s = rng.choice(slots)
        if SL[s][0] in used: continue
        r = run(s, rng.randrange(0, 12) * 300, "random")
        if len(r["chunks"]) < 8: continue
        runs.append(r); have[lang] += 1; used.add(SL[s][0])
json.dump(runs, open(OUT, "w"), ensure_ascii=False, indent=1)
print(len(runs), "runs", sum(len(r["chunks"]) for r in runs), "chunks", dict(collections.Counter(r["lang"] for r in runs)),
      "words", sum(len(c["text"].split()) for r in runs for c in r["chunks"]))
for r in runs: print(r["run"], r["channel_name"], r["lang"], len(r["chunks"]), r["chunks"][0]["air_start"] if r["chunks"] else "-", r["why"][:40])
