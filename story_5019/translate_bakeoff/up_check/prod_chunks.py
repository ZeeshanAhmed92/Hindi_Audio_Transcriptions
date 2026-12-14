"""UP-elections check (user 2026-11-15): production DB chunks of the same 195 slots the 14 Nov clip run used, marked by words."""
import glob, json, os, re, psycopg2
B = os.path.expanduser("~/.cache/translate_bakeoff/clips_nov14")
S = {s["slot"]: s for f in sorted(glob.glob(f"{B}/slots_*.json")) for s in json.load(open(f))}
con = psycopg2.connect(host=os.path.expanduser("~/pg_hindi_test"), port=5433, dbname="transcriptions"); cur = con.cursor()
cur.execute("SELECT id, slot_id, seg_index, start_sec, end_sec, coalesce(corrected_text, text) FROM segments WHERE slot_id = ANY(%s) ORDER BY slot_id, seg_index", (list(S),))
rows = cur.fetchall()
ELEC = re.compile(r"चुनाव|इलेक्शन|निर्वाचन|मतदाता सूची|वोटर लिस्ट|एसआईआर|एस आई आर|एसआइआर|\belection|\bpolls?\b|\bS\.?I\.?R\b|\bvoter list|വോട്ടെടുപ്പ്|തിരഞ്ഞെടുപ്പ്|ચૂંટણી", re.I)
UP = re.compile(r"यूपी|यू पी|उत्तर प्रदेश|उत्तरप्रदेश|\bUP\b|Uttar Pradesh|ഉത്തർപ്രദേശ്|ઉત્તર પ્રદેશ")
CUE = re.compile(r"योगी|अखिलेश|सपा\b|समाजवादी|मायावती|बसपा|केशव|पंकज चौधरी|मथुरा|मेरठ|लखनऊ|सत्ताईस|2027|पश्चिमी|Yogi|Akhilesh|Samajwadi|Mathura|Meerut|Lucknow|2027")
out = []
for i, sl, k, a, b, t in rows:
    t = t or ""; e, u, c = bool(ELEC.search(t)), bool(UP.search(t)), bool(CUE.search(t))
    out.append({"id": i, "slot": sl, "k": k, "a": a, "b": b, "e": e, "u": u, "c": c, "text": t})
json.dump(out, open("prod.json", "w"), ensure_ascii=False)
n = lambda f: sum(1 for x in out if f(x))
print(len(S), "slots", len(out), "chunks | election+UP", n(lambda x: x["e"] and x["u"]), "| election+UP cue only", n(lambda x: x["e"] and not x["u"] and x["c"]),
      "| UP only", n(lambda x: x["u"] and not x["e"]), "| election only", n(lambda x: x["e"] and not x["u"] and not x["c"]))
import collections
print(collections.Counter(S[x["slot"]]["channel"] for x in out if x["e"] and x["u"]).most_common())
