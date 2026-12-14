"""Word agreement of the 5-min-piece transcripts (asr_ticks.jsonl) with the stored whole-hour transcript of the same
minutes. Words of the hour transcript whose segment starts in [300k, 300k+300) vs all words of piece k.
Also: words in the first/last 10 s of each piece (where the 5:00 cut falls)."""
import difflib, json, os, collections, psycopg2

D = os.path.dirname(os.path.abspath(__file__))
P = [json.loads(l) for l in open(f"{D}/asr_ticks.jsonl")]
con = psycopg2.connect(host=os.path.expanduser("~/pg_hindi_test"), port=5433, dbname="transcriptions")
cur = con.cursor()
agg = collections.defaultdict(lambda: [0, 0, 0])            # lang -> [matched words, hour words, piece words]
for p in P:
    if not p["ok"]:
        continue
    k = p["piece"]
    cur.execute("select text from segments where slot_id=%s and start_sec >= %s and start_sec < %s order by start_sec",
                (p["slot"], 300 * k, 300 * k + 300))
    hw = " ".join(r[0] for r in cur.fetchall()).split()
    pw = " ".join(s["text"] for s in p["segments"]).split()
    m = sum(b.size for b in difflib.SequenceMatcher(None, hw, pw, autojunk=False).get_matching_blocks())
    a = agg[p["lang"]]; a[0] += m; a[1] += len(hw); a[2] += len(pw)
    t = agg["ALL"]; t[0] += m; t[1] += len(hw); t[2] += len(pw)
res = {lang: {"hour_words": h, "piece_words": pw, "same_words_share_of_hour": round(m / max(h, 1), 3),
              "word_count_ratio": round(pw / max(h, 1), 3)} for lang, (m, h, pw) in sorted(agg.items())}
json.dump(res, open(f"{D}/asr_compare.json", "w"), indent=1)
for k, v in res.items():
    print(k, v)
