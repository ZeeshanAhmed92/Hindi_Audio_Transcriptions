"""PLAN7 data: the 10 gold hours' DB chunks + gold story starts as DB word positions (difflib alignment of gold words to
DB words). Read-only DB.  python fetch_hours.py  -> hours.json"""
import difflib, json, os, sys
sys.path.insert(0, "/home/mediaplanet/Projects/Hindi_Audio_Transcriptions")
import db
G = json.load(open(os.path.expanduser("~/.cache/story_test/gold/gold_hours.json")))
out = {}
for lang, h in G.items():
    rows = db.query("""SELECT s.id, s.seg_index, s.start_sec, s.end_sec, s.text, sl.channel_slug, sl.date, sl.basename,
                              sl.language FROM segments s JOIN slots sl ON sl.id = s.slot_id WHERE s.slot_id = %s
                       ORDER BY s.seg_index""", (h["slot"],))
    chunks = [{"seg": r["id"], "idx": r["seg_index"], "start": float(r["start_sec"] or 0), "end": float(r["end_sec"] or 0),
               "text": " ".join((r["text"] or "").split())} for r in rows]
    dw, cw = [], []                                   # DB words and the chunk of each word
    for i, c in enumerate(chunks):
        for w in c["text"].split(): dw.append(w); cw.append(i)
    gw, gstart = [], []
    for s in h["stories"]:
        gstart.append(len(gw)); gw += (s["text"] or "").split()
    sm = difflib.SequenceMatcher(None, gw, dw, autojunk=False)
    g2d = {}
    for a, b, n in sm.get_matching_blocks():
        for k in range(n): g2d[a + k] = b + k
    starts = []
    for gi, s in zip(gstart, h["stories"]):
        k = gi
        while k < len(gw) and k not in g2d: k += 1      # first aligned word at/after the gold start
        starts.append({"sid": s["sid"], "word": g2d.get(k, len(dw) - 1) if k < len(gw) else len(dw) - 1,
                       "kind": s["kind"], "exact": gi in g2d, "start_sec": s["start"]})
    r0 = rows[0] if rows else {}
    out[lang] = {"slot": h["slot"], "channel": r0.get("channel_slug"), "date": r0.get("date"), "base": r0.get("basename"),
                 "db_lang": r0.get("language"), "chunks": chunks, "word_chunk": cw, "n_words": len(dw),
                 "gold": starts, "align_ratio": round(sm.ratio(), 4), "gold_words": len(gw)}
    print(f"{lang:9} {r0.get('channel_slug')!s:18} {r0.get('date')} chunks {len(chunks):3} words db {len(dw):5} gold {len(gw):5} "
          f"ratio {sm.ratio():.3f} stories {len(starts):3} exact-start {sum(x['exact'] for x in starts)}", flush=True)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "hours.json"), "w"), ensure_ascii=False)
