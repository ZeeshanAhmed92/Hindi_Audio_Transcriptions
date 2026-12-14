"""Blind label pool for the CARD-EMBEDDING benchmark (written 2026-11-01 ~22:10, before live_out2.json or any label
existed). No reranker, no top-N: a 5-min window (slot, win) is a result when its best card entry's similarity to the
question (mean cosine Arctic-L-v2 + EmbeddingGemma, emb_out.json) is >= a cut. Cuts scored: .30 .35 .40 .45 .50.
Per question, the WHOLE result lists are judged:
  - embedding windows >= .30, strata = similarity band x whether live search also found the window;
  - live search windows (slot, start//300), strata = match_band x whether embedding search (>= .30) also found it;
  - a search with <= ALL_MAX windows: every window labelled; otherwise K random per stratum.
Evidence: embedding = the best entry's story lines (5-min ASR); live = matched segment +-30 s (hour-file ASR); <= MAXC
chars. Pieces shuffled per question, no system names.   python pool3.py -> pool3.json + pool3_strata.json"""
import hashlib, json, os, random, psycopg2

D = os.path.dirname(os.path.abspath(__file__)); C = os.path.dirname(D)
ALL_MAX, K, MAXC, FLOOR = 10, 2, 480, 0.30
BANDS = [(0.50, 9, "s>=.50"), (0.45, 0.50, "s.45-.50"), (0.40, 0.45, "s.40-.45"), (0.35, 0.40, "s.35-.40"), (0.30, 0.35, "s.30-.35")]
Q = [q for q in json.load(open(f"{D}/queries2.json")) if not q.get("neg")]
W = {w["id"]: w for w in json.load(open(f"{C}/windows_chunks_4h.json"))}
emb = json.load(open(f"{D}/emb_out.json")); live = json.load(open(f"{D}/live_out2.json"))
con = psycopg2.connect(host=os.path.expanduser("~/pg_hindi_test"), port=5433, dbname="transcriptions"); cur = con.cursor()


def emb_ev(h):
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
    eu = {}
    for h in emb[k]["hits"]:
        if h["sim"] >= FLOOR:
            u = (h["slot"], h["win"])
            if u not in eu or h["sim"] > eu[u]["sim"]:
                eu[u] = h
    lu = {}
    for r in live[k]["rows"]:
        u = (r["slot_id"], int(r["start_sec"] // 300))
        if u not in lu:
            lu[u] = r
    strata = {}
    for u, h in eu.items():
        band = next(b for lo, hi, b in BANDS if lo <= h["sim"] < hi)
        strata.setdefault(("emb", band, u in lu), []).append(u)
    for u, r in lu.items():
        strata.setdefault(("live", f"band{r.get('match_band')}", u in eu), []).append(u)
    pieces, sinfo = [], []
    for (sysn, band, both), units in sorted(strata.items(), key=lambda kv: str(kv[0])):
        total = len(eu) if sysn == "emb" else len(lu)
        pick = sorted(units) if total <= ALL_MAX else random.Random(f"{k}|{sysn}|{band}|{both}").sample(sorted(units), min(K, len(units)))
        sinfo.append({"sys": sysn, "band": band, "also_other": both, "n": len(units), "labelled": len(pick)})
        for u in pick:
            x = eu[u] if sysn == "emb" else lu[u]
            pid = hashlib.md5(f"{k}|{u}|{sysn}|emb3".encode()).hexdigest()[:8]
            pieces.append({"pid": pid, "unit": f"{u[0]}_{u[1]:02d}", "sys": sysn, "band": band, "also_other": both,
                           "text": emb_ev(x) if sysn == "emb" else live_ev(x)})
    random.Random(k).shuffle(pieces)
    P[k] = pieces; STR[k] = {"emb_units": len(eu), "live_units": len(lu), "both": len(set(eu) & set(lu)), "strata": sinfo}
json.dump(P, open(f"{D}/pool3.json", "w"), ensure_ascii=False, indent=0); json.dump(STR, open(f"{D}/pool3_strata.json", "w"), indent=0)
print(sum(len(v) for v in P.values()), "pieces to label;",
      "emb units", sum(s["emb_units"] for s in STR.values()), "live units", sum(s["live_units"] for s in STR.values()))
