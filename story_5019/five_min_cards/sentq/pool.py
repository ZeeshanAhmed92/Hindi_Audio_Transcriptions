"""Blind label pool: per query, each system's first 10 distinct (slot, 5-min window) units, with the evidence that system
points to (card: the story's lines from its start to the next story; live: the matched segment with its neighbours),
cut to MAXC characters around the start. Shuffled per query, no system names.
   python pool.py  -> pool.json (keys) + pool_to_label.txt (what is read)"""
import hashlib, json, os, random, psycopg2

D = os.path.dirname(os.path.abspath(__file__)); C = os.path.dirname(D)
TOP, MAXC, TAIL = 10, 520, 3        # top 10 units each + 3 random units from rank 11 on (depth estimate)
Q = [q for q in json.load(open(f"{D}/queries.json")) if not q.get("neg")]
W = {w["id"]: w for w in json.load(open(f"{C}/windows_chunks_2026-10-31_21.json"))}  # cards came from 5-min ASR text
live = json.load(open(f"{D}/live_out.json")); card = json.load(open(f"{D}/card_out.json"))
con = psycopg2.connect(host=os.path.expanduser("~/pg_hindi_test"), port=5433, dbname="transcriptions"); cur = con.cursor()


def card_ev(h):
    w = W[f"{h['slot']}_{h['win']:02d}"]; out = []
    for line in w["lines"].split("\n"):
        m, s = line[1:6].split(":"); t = int(m) * 60 + int(s)
        if h["start"] <= t < h["end"]:
            out.append(line)
    return " ".join(out)[:MAXC]


def live_ev(r):
    cur.execute("select text from segments where slot_id=%s and start_sec >= %s and start_sec <= %s order by start_sec",
                (r["slot_id"], r["start_sec"] - 30, r["start_sec"] + 30))
    txt = " ".join(x[0] for x in cur.fetchall()); i = txt.find(r["text"][:40])
    return txt[max(0, i - 160):][:MAXC] if i >= 0 else txt[:MAXC]


P = {}; depth = {}
for q in Q:
    units = {}; depth[q["q"]] = {}
    for sysn, seq in (("card", card[q["q"]]["hits"]), ("live", live[q["q"]]["rows"])):
        first = {}
        for x in seq:                                   # first hit of each distinct unit, in the system's order
            k = (x["slot"], x["win"]) if sysn == "card" else (x["slot_id"], int(x["start_sec"] // 300))
            first.setdefault(k, x)
        ks = list(first)
        tail = ks[TOP:]; pick = random.Random(f"tail|{q['q']}|{sysn}").sample(tail, min(TAIL, len(tail)))
        depth[q["q"]][sysn] = {"units": len(ks), "tail_units": len(tail), "tail_sampled": len(pick)}
        for k in ks[:TOP] + pick:
            x = first[k]
            u = units.setdefault(f"{k[0]}_{k[1]:02d}", {"unit": f"{k[0]}_{k[1]:02d}", "ev": {}})
            u["ev"][sysn] = {"rank": ks.index(k) + 1, "tail": k in pick, "text": card_ev(x) if sysn == "card" else live_ev(x),
                             **({"p": x["p"]} if sysn == "card" else {"band": x["match_band"]})}
    pieces = []
    for u in units.values():
        for sysn, e in u["ev"].items():
            pid = hashlib.md5(f"{q['q']}|{u['unit']}|{sysn}".encode()).hexdigest()[:8]
            pieces.append({"pid": pid, "unit": u["unit"], "sys": sysn, **e})
    random.Random(q["q"]).shuffle(pieces)
    P[q["q"]] = pieces
json.dump(P, open(f"{D}/pool.json", "w"), ensure_ascii=False, indent=0)
json.dump(depth, open(f"{D}/pool_depth.json", "w"), indent=0)
with open(f"{D}/pool_to_label.txt", "w") as f:
    for q in Q:
        f.write(f"##### {q['q']} | {q['text']}\n")
        for p in P[q["q"]]:
            f.write(f"[{p['pid']}] {p['text']}\n")
print(sum(len(v) for v in P.values()), "pieces;", sum(len({p['unit'] for p in v}) for v in P.values()), "units")
