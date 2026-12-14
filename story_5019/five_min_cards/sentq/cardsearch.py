"""Sentence search over 5-minute Gemma cards (frozen 2026-11-01 before any test query ran).
   python cardsearch.py index <cards tag,...> [--reuse <prefix>] [--devices cuda:1,cuda:0] [--procs 8]
                                                  -> items.json + item vectors (Arctic + EmbeddingGemma,
                                                     live settings) + ads.json (ad time per window); later tags win
   python cardsearch.py search <queries.json> <out.json> [--device cpu|cuda]
Item = one non-ad news item: about + English names + names as said + keywords; it points to (slot, window, at..next at).
Query: Arctic + EmbeddingGemma cosine (mean) top 100  U  BM25 top 50 over item words -> bge-reranker-v2-m3 probability;
kept at >= T_STRICT (0.25), also reported at T_WIDE (0.05): both are the 24 Oct v3 card-test cuts, not tuned here."""
import collections, concurrent.futures, json, math, multiprocessing, os, re, sys, time
import numpy as np

D = os.path.dirname(os.path.abspath(__file__)); C = os.path.dirname(D)
T_STRICT, T_WIDE, N_DENSE, N_BM25 = 0.25, 0.05, 100, 50
SPEC = {"arc": ("Snowflake/snowflake-arctic-embed-l-v2.0", "query", None),
        "gem": ("google/embeddinggemma-300m", "query", "document")}
STOP = set("""a an the of in on at for to and or is are was were be been by with from about after before during why what how
many much did does do will not no has have had says said say who whom when which that this these those it its as into over
under than then there their they them he she his her we our you your i me my all any some more most also only just tell
ka ki ke ko ne se me mein par aur hai hain tha the ek""".split())


def words(s):
    return [w for w in re.findall(r"\w+", (s or "").lower()) if w not in STOP]


def doc(it):
    """The entry text that is embedded and that the reranker reads. Cards v10-v13 list English names in "names" (v13
    has no names_as_said): they go under Names with the names as said; empty parts are left out (2026-11-03, before the
    first v13 index: the older layout dropped "names" entirely)."""
    j = lambda k: ", ".join(x for x in (it.get(k) or []) if isinstance(x, str)) if isinstance(it.get(k), list) else ""
    parts = [it.get("about") or ""]
    for label, keys in (("People", ("people",)), ("Organisations", ("organisations",)), ("Places", ("places",)),
                        ("Names", ("names", "names_as_said")), ("Keywords", ("keywords",))):
        v = ", ".join(s for s in (j(k) for k in keys) if s)
        if v:
            parts.append(f"{label}: {v}.")
    return " ".join(parts)


def locate_starts(lines, starts):
    """Seconds into the hour where a story's first words ("starts", cards v7+) stand in the window's lines: best fuzzy
    match over word positions, time interpolated inside the 30-second line (cards_v7.locate)."""
    import difflib
    words = []
    for l in lines.split("\n"):
        m = re.match(r"\[(\d+):(\d\d)\] ?(.*)", l)
        if m:
            t0, ws = int(m.group(1)) * 60 + int(m.group(2)), m.group(3).split()
            words += [(x, t0, k / max(1, len(ws))) for k, x in enumerate(ws)]
    q = str(starts or "").split()
    if not q or not words:
        return None
    best, bi = 0.0, 0
    for i in range(len(words)):
        r = difflib.SequenceMatcher(None, q, [x for x, _, _ in words[i:i + len(q)]]).ratio()
        if r > best:
            best, bi = r, i
    return int(words[bi][1] + 30 * words[bi][2]) if best >= 0.5 else None


def mmss_to_s(v):
    try:
        m, s = str(v).split(":")[:2]; return int(m) * 60 + int(s)
    except Exception:
        return None


def _win_starts(job):
    lines, its = job
    return [mmss_to_s(x.get("at")) if x.get("at") else locate_starts(lines, x.get("starts")) for x in its]


def index(tags):
    WF = sys.argv[sys.argv.index("--windows") + 1] if "--windows" in sys.argv else f"{C}/windows_2026-10-31_21.json"
    W = {w["id"]: w for w in json.load(open(WF))}
    cards = {}
    t_all = time.time()
    for t in tags:
        for l in open(f"{C}/cards_{t}.jsonl"):
            r = json.loads(l)
            if not r["card"].get("error"):
                cards[r["id"]] = r
    I, ADS = [], {}
    # where each story starts: difflib over every word position is CPU-bound (13 min for 7,651 windows on one core),
    # so the windows are spread over --procs processes (user 2026-11-03 19:20: "utilize both gpus" -- and the cores)
    jobs = [(W[wid]["lines"], [x for x in r["card"].get("items", []) if isinstance(x, dict)]) for wid, r in cards.items()]
    t = time.time()
    with multiprocessing.get_context("fork").Pool(PROCS) as pool:
        ST = pool.map(_win_starts, jobs, chunksize=8)
    print(f"story starts located in {time.time() - t:.0f} s ({PROCS} processes)", flush=True)
    for (wid, r), (_, its), starts in zip(cards.items(), jobs, ST):
        w = W[wid]
        for k, it in enumerate(its):
            st = starts[k] if starts[k] is not None else w["win"] * 300
            nxt = next((s for s in starts[k + 1:] if s is not None and s > st), w["win"] * 300 + 300)
            if it.get("ad"):
                # ad time, from where the ad starts to where the next item starts (user 2026-11-03: "in my search i dont
                # want ads transcribed data, i only want news data"): card_engine leaves it out of the transcript net
                if starts[k] is not None or k == 0:
                    ADS.setdefault(wid, []).append([st, nxt])
                continue
            I.append({"n": len(I), "wid": wid, "slot": w["slot"], "win": w["win"], "channel": w["channel"],
                      "lang": w["lang"], "start": st, "end": nxt, "doc": doc(it)})
    from sentence_transformers import SentenceTransformer
    # --reuse <prefix>: vectors of entries whose text is unchanged are taken from that index, only new text is encoded
    old = {}
    if "--reuse" in sys.argv:
        RP = sys.argv[sys.argv.index("--reuse") + 1]
        OV = np.load(f"{D}/item_vecs{RP}.npz"); OV = {k: OV[k] for k in SPEC}   # in memory: NpzFile re-reads on every [k]
        old = {x["doc"]: (OV, x["n"]) for x in json.load(open(f"{D}/items{RP}.json"))}
    new = [x["doc"] for x in I if x["doc"] not in old]
    # --devices cuda:1,cuda:0: the two models encode at the same time, one per GPU (in model order: arc, gem)
    devs = sys.argv[sys.argv.index("--devices") + 1].split(",") if "--devices" in sys.argv else [DEV]

    def encode(j, k, repo, dp):
        if not new:
            return k, {}
        dev = devs[j % len(devs)]
        m = SentenceTransformer(repo, device=dev)
        kw = {"prompt_name": dp} if dp else {}
        t = time.time()
        e = m.encode(new, batch_size=32, normalize_embeddings=True, convert_to_numpy=True, **kw)[:, :512]
        e = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)
        print(k, e.shape, "encoded on", dev, round(time.time() - t), "s", flush=True)
        return k, dict(zip(new, e))

    with concurrent.futures.ThreadPoolExecutor(len(devs)) as ex:
        got = dict(ex.map(lambda a: encode(*a), [(j, k, repo, dp) for j, (k, (repo, _, dp)) in enumerate(SPEC.items())]))
    vec = {}
    for k in SPEC:
        v = np.zeros((len(I), 512), dtype=np.float32)
        for x in I:
            v[x["n"]] = old[x["doc"]][0][k][old[x["doc"]][1]] if x["doc"] in old else got[k][x["doc"]]
        vec[k] = v
    print(len(I) - len(new), "entries reused,", len(new), "encoded", flush=True)
    json.dump(I, open(f"{D}/items{PFX}.json", "w"), ensure_ascii=False)
    np.savez(f"{D}/item_vecs{PFX}.npz", **vec)
    json.dump(ADS, open(f"{D}/ads{PFX}.json", "w"))
    print(len(I), "items from", len(cards), "cards;", sum(map(len, ADS.values())), "ad spans in", len(ADS),
          "windows; index total", round(time.time() - t_all, 1), "s")


def search(qpath, out, device):
    I = json.load(open(f"{D}/items{PFX}.json")); V = np.load(f"{D}/item_vecs{PFX}.npz")
    import torch
    from sentence_transformers import SentenceTransformer, CrossEncoder
    enc = {k: SentenceTransformer(repo, device=device) for k, (repo, _, _) in SPEC.items()}
    rr = CrossEncoder("BAAI/bge-reranker-v2-m3", device=device, max_length=512)
    toks = [words(x["doc"]) for x in I]; df = collections.Counter(w for t in toks for w in set(t))
    N = len(toks); avg = sum(map(len, toks)) / N
    def bm25(q):
        s = np.zeros(N)
        for w in set(words(q)):
            if w not in df:
                continue
            idf = math.log(1 + (N - df[w] + .5) / (df[w] + .5))
            for i, t in enumerate(toks):
                f = t.count(w)
                if f:
                    s[i] += idf * f * 2.2 / (f + 1.2 * (.25 + .75 * len(t) / avg))
        return s
    R = {}
    for q in json.load(open(qpath)):
        t0 = time.time()
        dense = sum(V[k] @ (lambda v: v / np.linalg.norm(v))(enc[k].encode([q["text"]], prompt_name=SPEC[k][1],
                    normalize_embeddings=True, convert_to_numpy=True)[0, :512]) for k in SPEC) / len(SPEC)
        b = bm25(q["text"])
        cand = list(dict.fromkeys(list(np.argsort(-dense)[:N_DENSE]) + [i for i in np.argsort(-b)[:N_BM25] if b[i] > 0]))
        t1 = time.time()
        prob = np.asarray(rr.predict([(q["text"], I[i]["doc"]) for i in cand], batch_size=32,
                                     activation_fn=torch.nn.Sigmoid()), dtype=float)
        hits = sorted(({"item": int(i), "slot": I[i]["slot"], "win": I[i]["win"], "start": I[i]["start"],
                        "end": I[i]["end"], "channel": I[i]["channel"], "lang": I[i]["lang"], "p": round(float(s), 4),
                        "dense": round(float(dense[i]), 4)} for i, s in zip(cand, prob) if s >= T_WIDE),
                      key=lambda h: -h["p"])
        R[q["q"]] = {"hits": hits, "n_strict": sum(h["p"] >= T_STRICT for h in hits), "n_wide": len(hits),
                     "cand": len(cand), "secs": round(time.time() - t0, 2), "rerank_secs": round(time.time() - t1, 2)}
        print(q["q"], R[q["q"]]["n_strict"], R[q["q"]]["n_wide"], R[q["q"]]["secs"], "s", flush=True)
    json.dump(R, open(out, "w"), ensure_ascii=False, indent=0)


DEV = sys.argv[sys.argv.index("--device") + 1] if "--device" in sys.argv else "cpu"
PFX = sys.argv[sys.argv.index("--prefix") + 1] if "--prefix" in sys.argv else ""  # 2026-11-01: paths only
PROCS = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 8

if __name__ == "__main__":
    if sys.argv[1] == "index":
        index(sys.argv[2].split(","))
    else:
        search(sys.argv[2], sys.argv[3], DEV)
