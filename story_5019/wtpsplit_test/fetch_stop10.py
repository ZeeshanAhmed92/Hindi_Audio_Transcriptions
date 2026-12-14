"""PLAN10 stopwords: per language, the 150 word forms with the highest chunk document frequency on the 2 days before
the gold date (else after). Read-only DB.  python fetch_stop10.py -> stop10.json"""
import collections, json, os, sys
sys.path.insert(0, "/home/mediaplanet/Projects/Hindi_Audio_Transcriptions")
import db
B = os.path.dirname(os.path.abspath(__file__)); H = json.load(open(f"{B}/hours.json"))
import unicodedata
def _p(c): return unicodedata.category(c)[0] in "PS"
def norm(w):
    a, b = 0, len(w)
    while a < b and _p(w[a]): a += 1
    while b > a and _p(w[b - 1]): b -= 1
    return w[a:b].lower()
out = {}
for l, h in H.items():
    # nearest days with data, gold date itself excluded (deviation from PLAN10 "2 days before": Aug has few days)
    rs = db.query("SELECT id, date FROM slots WHERE language=%s AND status='done' AND date <> %s "
                  "ORDER BY abs(date::int - %s::int), id LIMIT 40", (h["db_lang"], str(h["date"]), str(h["date"])))
    slots = [r["id"] for r in rs]; dates = sorted({r["date"] for r in rs})
    rows = db.query("SELECT text FROM segments WHERE slot_id = ANY(%s)", (slots,))
    df = collections.Counter()
    for r in rows: df.update({norm(w) for w in (r["text"] or "").split()} - {""})
    out[l] = {"stop": [w for w, _ in df.most_common(150)], "chunks": len(rows), "slots": len(slots), "dates": dates}
    print(f"{l:9} {dates[0]}..{dates[-1]} slots {len(slots):2} chunks {len(rows):5}  head: {' '.join(out[l]['stop'][:25])}", flush=True)
json.dump(out, open(f"{B}/stop10.json", "w"), ensure_ascii=False)
