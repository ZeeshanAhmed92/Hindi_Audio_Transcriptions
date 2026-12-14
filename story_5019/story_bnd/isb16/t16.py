"""PLAN16 (see PLAN16.txt, pre-registered): IndicSBERT (l3cube-pune/indic-sentence-bert-nli) for (1) same story on other
channels and (2) an extra net for questions, on :5019's 14 Nov index.
   python t16.py prep                 CPU: pool16.json (stories with original text; 31B Indian = SaT units, English = sentences)
   python t16.py encode <cuda|cpu>    iv16.npz: unit vectors (31B units copied from PLAN15 emb.npz) + English sentences + questions
   python t16.py twins                twins16.json + read16_twins.txt (blind) + key16_twins.json
   python t16.py live <port>          live16.json: live rows of the 30 questions from the engine COPY (polled like the page)
   python t16.py query <cuda|cpu>     query16.json + read16_query.txt (blind) + key16_query.json
T16_SMOKE=1 = tiny run (suffix _smoke)."""
import collections, json, os, random, re, sys, time, urllib.parse, urllib.request
import numpy as np
B = os.path.dirname(os.path.abspath(__file__)); SB = os.path.dirname(B)
TB = os.path.expanduser("~/.cache/translate_bakeoff"); IDX = f"{TB}/clips_nov14/stories/index_ctx_31b_ctx_fix15"
WT = os.path.expanduser("~/.cache/wtpsplit_test"); MODEL = "l3cube-pune/indic-sentence-bert-nli"
SMOKE = os.environ.get("T16_SMOKE") == "1"; SFX = "_smoke" if SMOKE else ""
RR_MIN, RR_LOW = 0.5986, 0.3174
def log(*a): print(time.strftime("%T"), *a, flush=True)
def sents(t): return [s.strip() for s in re.split(r"(?<=[.?!।])\s+", t) if s.strip()]


def prep():
    M = json.load(open(f"{IDX}/meta.json")); D = json.load(open(f"{SB}/data.json"))
    dk = {str(d["slot"]): k for k, d in enumerate(D) if d["src"] == "14nov"}
    seg = {}
    for slot in dk:
        v = json.load(open(f"{WT}/s14/seg/{slot}.json")); st = sorted(set(v["story_starts"]) | {0}); n = len(v["units"])
        seg[slot] = (v, st, n)
    P, bad = [], collections.Counter()
    for si, m in enumerate(M):
        slot = str(m["slot"])
        if m["lang"] == "english":
            u = sents(m["text"]) or [m["text"]]
            P.append({"si": si, "id": m["id"], "lang": "english", "channel": m["channel"], "type": m["type"], "start": m["start"], "src": "en", "units": u})
        elif slot in seg:
            v, st, n = seg[slot]; k = int(m["id"].rsplit("_", 1)[1]) - 1
            if k >= len(st): bad["index"] += 1; continue
            a, b = st[k], (st[k + 1] if k + 1 < len(st) else n)
            if b - a != int(m["n_sent"]): bad["n_sent"] += 1; continue
            P.append({"si": si, "id": m["id"], "lang": m["lang"], "channel": m["channel"], "type": m["type"], "start": m["start"], "src": "31b",
                      "doc": dk[slot], "u0": a, "u1": b, "units": [u["text"] for u in v["units"][a:b]]})
    json.dump(P, open(f"{B}/pool16.json", "w"), ensure_ascii=False)
    c = collections.Counter((p["src"], p["type"]) for p in P)
    log("pool", len(P), "stories", dict(c), "| 31B stories not mapped:", dict(bad), "| 31B slots", len(seg))


def encode(device):
    from sentence_transformers import SentenceTransformer
    P = json.load(open(f"{B}/pool16.json")); Q = json.load(open(f"{B}/questions9.json"))["questions"]
    if SMOKE: P = [p for p in P if p["src"] == "en"][:30] + [p for p in P if p["src"] == "31b"][:30]
    z = np.load(f"{SB}/sbert15/emb.npz"); m = SentenceTransformer(MODEL, device=device); m.max_seq_length = 128
    en = [u for p in P if p["src"] == "en" for u in p["units"]]; t0 = time.time()
    E = m.encode(en + Q, batch_size=128, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
    secs = time.time() - t0; log("encoded", len(en), "English sentences +", len(Q), "questions on", device, f"in {secs:.0f} s")
    U, off, o = [], [], 0; eo = 0
    for p in P:
        if p["src"] == "en": x = E[eo:eo + len(p["units"])]; eo += len(p["units"])
        else: x = z[f"d{p['doc']}"][p["u0"]:p["u1"]]
        off.append(o); o += len(x); U.append(x)
    U = np.concatenate(U); off = np.array(off + [o])
    SV = np.stack([(lambda v: v / max(np.linalg.norm(v), 1e-9))(U[off[k]:off[k + 1]].mean(0)) for k in range(len(P))])
    np.savez(f"{B}/iv16{SFX}.npz", units=U, off=off, story=SV, q=E[len(en):])
    json.dump({"pool": len(P), "units": int(o), "english_sentences": len(en), "secs": round(secs, 1), "device": device}, open(f"{B}/encode16{SFX}.json", "w"))
    if SMOKE: json.dump(P, open(f"{B}/pool16_smoke.json", "w"), ensure_ascii=False)


def load():
    P = json.load(open(f"{B}/pool16{SFX}.json")); z = np.load(f"{B}/iv16{SFX}.npz")
    return P, z["units"], z["off"], z["story"], z["q"]


def eng_story_vecs(sis):
    """E = the engine's own models: per model the normalised mean of the story's passage vectors (Sarvam English)."""
    PAS = json.load(open(f"{IDX}/passages.json")); V = np.load(f"{IDX}/vecs.npz"); by = collections.defaultdict(list)
    for i, p in enumerate(PAS): by[int(p[0])].append(i)
    out = {}
    for k in ("arc", "gem"):
        X = []
        for si in sis:
            v = V[k][by[si]].mean(0) if by.get(si) else np.zeros(V[k].shape[1], np.float32); X.append(v / max(np.linalg.norm(v), 1e-9))
        out[k] = np.stack(X).astype(np.float32)
    return out


REG = {}                                                             # si -> original regional text (31B stories)


def text_of(si, M, n=420):
    t = M[si]["text"]; t = t if len(t) <= n else t[:n].rsplit(" ", 1)[0] + " [...]"
    r = REG.get(si)
    return t + (f"  || {r[:260]}{' [...]' if len(r) > 260 else ''}" if r else "")


def twins():
    P, U, off, SV, _ = load(); M = json.load(open(f"{IDX}/meta.json"))
    REG.update({p["si"]: " ".join(p["units"]) for p in P if p["src"] == "31b"})
    news = [k for k, p in enumerate(P) if p["type"] == "news"]; sis = [P[k]["si"] for k in news]
    EV = eng_story_vecs(sis); IV = SV[news]; ch = np.array([P[k]["channel"] for k in news])
    smp = list(range(len(news))); random.Random(16).shuffle(smp); smp = smp[:5 if SMOKE else 50]
    out, read, key = [], [], {}
    for n, a in enumerate(smp):
        other = ch != ch[a]
        si_ = IV @ IV[a]; se = (EV["arc"] @ EV["arc"][a] + EV["gem"] @ EV["gem"][a]) / 2
        top = lambda s: [int(b) for b in np.argsort(-np.where(other, s, -9))[:2]]
        I, E = top(si_), top(se)
        cands = sorted(set(I) | set(E)); random.Random(1600 + n).shuffle(cands)
        out.append({"n": n + 1, "story": sis[a], "id": M[sis[a]]["id"], "I": [[sis[b], round(float(si_[b]), 3)] for b in I],
                    "E": [[sis[b], round(float(se[b]), 3)] for b in E]})
        m = M[sis[a]]; read.append(f"### {n + 1}  [{m['channel_name']} {m['lang']} {m['start'][11:16]}]  {text_of(sis[a], M, 700)}")
        for L, b in zip("abcd", cands):
            mb = M[sis[b]]; read.append(f"  {n + 1}{L} [{mb['channel_name']} {mb['lang']} {mb['start'][11:16]}] {text_of(sis[b], M)}")
            key[f"{n + 1}{L}"] = {"story": sis[b], "I": b in I, "E": b in E, "I_rank": I.index(b) + 1 if b in I else None, "E_rank": E.index(b) + 1 if b in E else None}
        read.append("")
    json.dump(out, open(f"{B}/twins16{SFX}.json", "w"), indent=0); json.dump(key, open(f"{B}/key16_twins{SFX}.json", "w"), indent=0)
    open(f"{B}/read16_twins{SFX}.txt", "w").write("\n".join(read)); log("twins", len(out), "samples,", len(key), "pairs to read")


def live(port):
    Q = json.load(open(f"{B}/questions9.json"))["questions"][:2 if SMOKE else None]; out = {}
    get = lambda p: json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/dash/search?" + urllib.parse.urlencode(p), timeout=900))
    for q in Q:
        t = time.time(); rows = []
        while not (c := get({"q": q, "band": "6", "page_size": "1"})["cards"]).get("done"): time.sleep(1)
        for band in ("6", "7"):
            for page in range(1, 100):
                d = get({"q": q, "band": band, "page_size": "500", "page": str(page)})
                rows += [{"id": x["story_id"], "band": band, "tag": x.get("tag"), "p": x.get("p")} for x in d["rows"]]
                if len(d["rows"]) < 500: break
        out[q] = {"rows": rows, "secs": round(time.time() - t, 1), "stop": c.get("stop"), "checked": c.get("checked"), "candidates": c.get("candidates")}
        log(f"live {q[:28]:28} direct {sum(r['band'] == '6' for r in rows):4} context {sum(r['band'] == '7' for r in rows):3} {out[q]['secs']} s {c.get('stop')}")
    json.dump(out, open(f"{B}/live16{SFX}.json", "w"), ensure_ascii=False)


def query(device):
    import torch
    from sentence_transformers import CrossEncoder
    sys.path.insert(0, TB); import story_query as sq
    P, U, off, SV, QV = load(); M = json.load(open(f"{IDX}/meta.json")); PAS = json.load(open(f"{IDX}/passages.json"))
    REG.update({p["si"]: " ".join(p["units"]) for p in P if p["src"] == "31b"})
    by = collections.defaultdict(list)
    for i, p in enumerate(PAS): by[int(p[0])].append(i)
    LV = json.load(open(f"{B}/live16{SFX}.json")); Q = json.load(open(f"{B}/questions9.json"))["questions"][:len(LV)]
    # window vectors: 3 consecutive sentences (whole story if shorter), normalised mean
    W, WS = [], []
    for k in range(len(P)):
        x = U[off[k]:off[k + 1]]; n = len(x)
        for a in range(max(1, n - 2)):
            v = x[a:a + 3].mean(0); W.append(v / max(np.linalg.norm(v), 1e-9)); WS.append(k)
    W = np.stack(W).astype(np.float32); WS = np.array(WS)
    rr = CrossEncoder("mixedbread-ai/mxbai-rerank-large-v1", device=device, max_length=256,
                      model_kwargs={"torch_dtype": torch.float16} if device == "cuda" else {})
    sid = {m["id"]: i for i, m in enumerate(M)}; out, read, key = {}, [], {}
    for n, q in enumerate(Q):
        t = time.time(); live_si = {sid[r["id"]] for r in LV[q]["rows"] if r["id"] in sid}
        s = np.full(len(P), -9.0, np.float32); np.maximum.at(s, WS, W @ QV[n])
        order = [k for k in np.argsort(-s) if P[k]["si"] not in live_si and P[k]["type"] != "ad"][:30]
        qc = sq.clean(q); res = []
        for k in order:
            si = P[k]["si"]; ps = by.get(si, [])
            if not ps: res.append({"si": si, "isim": round(float(s[k]), 3), "rr": None, "band": "no passages"}); continue
            with torch.inference_mode():
                x = [float(v) for v in rr.predict([(qc, PAS[i][1]) for i in ps], batch_size=32, activation_fn=torch.nn.Sigmoid(), show_progress_bar=False)]
            best = max(x); band = "Match" if best >= RR_MIN else "Lower" if best >= RR_LOW else "dropped"
            if band != "dropped" and len(PAS[ps[0]]) > 2 and M[si].get("context"):
                with torch.inference_mode():
                    plain = max(float(v) for v in rr.predict([(qc, PAS[i][2]) for i in ps], batch_size=32, activation_fn=torch.nn.Sigmoid(), show_progress_bar=False))
                if plain < RR_LOW: band = "Context"
            res.append({"si": si, "isim": round(float(s[k]), 3), "rr": round(best, 4), "band": band})
        added = [r for r in res if r["band"] in ("Match", "Lower", "Context")]; raw = res[:3]
        out[q] = {"live_rows": len(live_si), "added": added, "raw3": raw, "secs": round(time.time() - t, 1)}
        log(f"query {q[:28]:28} live {len(live_si):4} added Match {sum(r['band'] == 'Match' for r in added)} Lower {sum(r['band'] == 'Lower' for r in added)} "
            f"Context {sum(r['band'] == 'Context' for r in added)} | raw3 isim {[r['isim'] for r in raw]} {out[q]['secs']} s")
        rows = {r["si"]: r for r in added + raw}; ids = list(rows); random.Random(1700 + n).shuffle(ids)
        read.append(f"### Q{n + 1}: {q}")
        for L, si in zip("abcdefghijklmnopqrstuvwxyz" * 2, ids):
            m = M[si]; tag = f"Q{n + 1}{L}"
            read.append(f"  {tag} [{m['channel_name']} {m['lang']} {m['start'][11:16]}] {text_of(si, M, 600)}")
            key[tag] = {"q": q, "story": si, "added": rows[si] in added, "band": rows[si]["band"], "raw3": rows[si] in raw, "isim": rows[si]["isim"], "rr": rows[si]["rr"]}
        read.append("")
    json.dump(out, open(f"{B}/query16{SFX}.json", "w"), indent=0); json.dump(key, open(f"{B}/key16_query{SFX}.json", "w"), indent=0)
    open(f"{B}/read16_query{SFX}.txt", "w").write("\n".join(read)); log("query done;", len(key), "rows to read")


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "prep": prep()
    elif c == "encode": encode(sys.argv[2])
    elif c == "twins": twins()
    elif c == "live": live(sys.argv[2])
    elif c == "query": query(sys.argv[2])
