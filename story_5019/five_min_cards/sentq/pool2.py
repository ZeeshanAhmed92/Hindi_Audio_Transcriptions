"""Blind label pool for the no-limit test (written 2026-11-01 before any result was seen). Unit = (slot, 5-min window).
Per question and search, the WHOLE result list is judged:
  - a search returning <= ALL_MAX units: every unit is labelled;
  - otherwise stratified: card search by re-ranker band (>=.5, .25-.5, .1-.25, .05-.1) x whether live search also found the
    unit; live search by match band x whether card search also found it; K random units per stratum.
Evidence = what that search points to (card: the story's lines from its start to the next story, 5-min ASR text; live: the
matched segment with its neighbours, hour-file text), cut to MAXC characters. Pieces shuffled per question, no names.
   python pool2.py  -> pool2.json + pool2_strata.json"""
import hashlib, json, os, random, psycopg2

D = os.path.dirname(os.path.abspath(__file__)); C = os.path.dirname(D)
ALL_MAX, K, MAXC, CUT = 12, 3, 480, 0.05
BANDS = [(0.5, 1.01, "p>=.50"), (0.25, 0.5, "p.25-.50"), (0.1, 0.25, "p.10-.25"), (0.05, 0.1, "p.05-.10")]
Q = [q for q in json.load(open(f"{D}/queries2.json")) if not q.get("neg")]
W = {w["id"]: w for w in json.load(open(f"{C}/windows_chunks_4h.json"))}
card = json.load(open(f"{D}/card_out2.json")); live = json.load(open(f"{D}/live_out2.json"))
con = psycopg2.connect(host=os.path.expanduser("~/pg_hindi_test"), port=5433, dbname="transcriptions"); cur = con.cursor()


def card_ev(h):
    out = []
    for line in W[f"{h['slot']}_{h['win']:02d}"]["lines"].split("\n"):
        m, s = line[1:6].split(":"); t = int(m) * 60 + int(s)
        if h["start"] <= t < h["end"]:
            out.append(line)
    return " ".join(out)[:MAXC]


def live_ev(r):
    cur.execute("select text from segments where slot_id=%s and start_sec >= %s and start_sec <= %s order by start_sec",
                (r["slot_id"], r["start_sec"] - 30, r["start_sec"] + 30))
    txt = " ".join(x[0] for x in cur.fetchall()); i = txt.find(r["text"][:40])
    return txt[max(0, i - 140):][:MAXC] if i >= 0 else txt[:MAXC]


P, STR = {}, {}
for q in Q:
    k = q["q"]
    cu = {}
    for h in card[k]["hits"]:
        if h["p"] >= CUT:
            u = (h["slot"], h["win"])
            if u not in cu or h["p"] > cu[u]["p"]:
                cu[u] = h
    lu = {}
    for r in live[k]["rows"]:
        u = (r["slot_id"], int(r["start_sec"] // 300))
        if u not in lu:
            lu[u] = r
    strata = {}
    for u, h in cu.items():
        band = next(b for lo, hi, b in BANDS if lo <= h["p"] < hi)
        strata.setdefault(("card", band, u in lu), []).append(u)
    for u, r in lu.items():
        strata.setdefault(("live", f"band{r.get('match_band')}", u in cu), []).append(u)
    pieces, sinfo = [], []
    for (sysn, band, both), units in sorted(strata.items(), key=lambda kv: str(kv[0])):
        total = len(cu) if sysn == "card" else len(lu)
        pick = sorted(units) if total <= ALL_MAX else random.Random(f"{k}|{sysn}|{band}|{both}").sample(sorted(units), min(K, len(units)))
        sinfo.append({"sys": sysn, "band": band, "also_other": both, "n": len(units), "labelled": len(pick)})
        for u in pick:
            x = cu[u] if sysn == "card" else lu[u]
            pid = hashlib.md5(f"{k}|{u}|{sysn}".encode()).hexdigest()[:8]
            pieces.append({"pid": pid, "unit": f"{u[0]}_{u[1]:02d}", "sys": sysn, "band": band, "also_other": both,
                           "text": card_ev(x) if sysn == "card" else live_ev(x)})
    random.Random(k).shuffle(pieces)
    P[k] = pieces; STR[k] = {"card_units": len(cu), "live_units": len(lu), "both": len(set(cu) & set(lu)), "strata": sinfo}
json.dump(P, open(f"{D}/pool2.json", "w"), ensure_ascii=False, indent=0); json.dump(STR, open(f"{D}/pool2_strata.json", "w"), indent=0)
print(sum(len(v) for v in P.values()), "pieces to label;",
      "card units", sum(s["card_units"] for s in STR.values()), "live units", sum(s["live_units"] for s in STR.values()))
