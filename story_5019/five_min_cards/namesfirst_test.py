"""Names-first second net (user 2026-11-03 19:50 "ok"): the full-engine test found 0 relevant chunks by the second net
(e2e_test.json). Its rule -- a window must hold 40% of the question's rare-word weight -- cannot work for an Indian-
language chunk: the question's topic words are English and only its names can sound alike in the transcript. Changes:
  1. names-first: a window also qualifies when it holds at least half the weight of the question's rare NAME words
     (rare words not in the English word list /usr/share/dict/words, lower-case entries; a two-word name still has to
     stand together); the reranker then reads the snippet around the name and decides, as before;
  2. sound keys: v ~ b/bh (Suvendu শুভেন্দু, Vande बंदे) and ज्ञ read as "gy" (Gyanesh ज्ञानेश) -- the lookup key only;
     the phonetic distance check after it is unchanged;
  3. an abbreviation typed in capitals or as spaced letters (UGC, U G C) also sounds as its letter names (यूजीसी);
  4. more stop words: against, amid, despite, ...
Measured on the 30 context questions + misspelt twins, over the windows the cards did NOT match (the running :5014
engine's own matches), old vs new second net, reranker bge-reranker-v2-m3 fp16 on GPU 1 (beside indic ASR):
relevant chunks found, other labelled chunks returned (wrong), all chunks returned, lookup + reranker seconds.
   python namesfirst_test.py      -> namesfirst_test.json"""
import json, re, sys, time, urllib.parse, urllib.request
import numpy as np, torch

C = "/home/mediaplanet/.cache/five_min_cards"
sys.path.insert(0, f"{C}/sentq"); sys.path.insert(0, C)
import score_tune40 as st  # noqa: E402
import word_net as wn  # noqa: E402
from sentence_transformers import CrossEncoder  # noqa: E402

DICT = {w.strip() for w in open("/usr/share/dict/words") if re.fullmatch(r"[a-z]+", w.strip())}
LETTER = dict(zip("abcdefghijklmnopqrstuvwxyz", "e bi si di i ef ji ech ai je ke el em en o pi kyu ar es ti yu vi dablyu eks vai zed".split()))
MORE_STOP = set("against amid amidst despite between among across through without within toward towards upon via near "
                "regarding concerning following".split())
LABS = set(st.IDS)
W = json.load(open(f"{C}/windows_v4_7h.json")); WID = [w["id"] for w in W]

WIX = {w: k for k, w in enumerate(WID)}
QS = [(mode, q[qi], set(q[2])) for mode, qi in (("context", 0), ("misspelt", 1)) for q in st.CONTEXT]
t = time.time(); OLD = wn.WordNet(W); print(f"old net built {time.time() - t:.0f} s", flush=True)
OLDC = []
for mode, text, rel in QS:
    t0 = time.time(); OLDC.append((OLD.candidates(text)[0], time.time() - t0))
del OLD
_old_loose = wn.loose


def loose_new(p):
    s = _old_loose(p).replace("v", "p")          # v ~ b ~ bh (b, bh are p in the skeleton)
    return "sn" + s[3:] if s.startswith("kyn") else s   # ज्ञ (j-ny -> s-n) ~ gy-n


wn.loose = loose_new
wn.STOP = wn.STOP | MORE_STOP
t = time.time(); NEW = wn.WordNet(W); print(f"new net built {time.time() - t:.0f} s", flush=True)


def letters(q):
    """UGC / U G C -> ugc and its letter names (yusiji...)"""
    out = {}
    for m in re.finditer(r"\b(?:[A-Z]{2,5}|(?:[A-Za-z] ){1,4}[A-Za-z])\b", q):
        ab = m.group(0).replace(" ", "").lower()
        if ab not in DICT or m.group(0).isupper():
            out[ab] = "".join(LETTER[c] for c in ab)
    return out


def new_candidates(net, q):
    """the old candidates() with names-first qualification and letter-name readings"""
    ab = letters(q)
    text = q
    for k in ab:                                   # "U G C" -> "ugc" so it is one word
        text = re.sub(r"\b" + r" ?".join(k) + r"\b", k, text, flags=re.I)
    words = [w for w in re.findall(r"[a-z]+", text.lower()) if w not in wn.STOP and len(w) >= 3]
    an = []
    for k, w in enumerate(words):
        sp = dict(net.spellings(w))
        if w in ab:
            for i, d in net.spellings(ab[w]).items():
                sp[i] = min(d, sp.get(i, 9))
        wins = set()
        for i in sp:
            wins.update(net.post[i].tolist())
        an.append({"word": w, "pos": k, "sp": sp, "wins": wins, "df": len(wins) / net.N,
                   "name": w not in DICT or w in ab})
    rare = [a for a in an if 0 < a["df"] <= wn.DF_MAX]
    if not rare:
        return [], an
    for a in rare:
        a["w"] = np.log(net.N / len(a["wins"]))
    total = sum(a["w"] for a in rare); names = [a for a in rare if a["name"]]; ntotal = sum(a["w"] for a in names)
    pairs = [(a, b) for a, b in zip(rare, rare[1:]) if b["pos"] == a["pos"] + 1]
    hit = set()
    for a in rare:
        hit |= a["wins"]
    out = []
    for wi in hit:
        seq = net.seq[wi]
        pos = {id(a): [k for k, (i, _, _) in enumerate(seq) if i in a["sp"]] for a in rare}
        val = lambda a: a["w"] * (1 - min(a["sp"][seq[k][0]] for k in pos[id(a)]) / 2)
        s = sum(val(a) for a in rare if pos[id(a)])
        sn = sum(val(a) for a in names if pos[id(a)])
        for a, b in pairs:
            if pos[id(a)] and pos[id(b)] and not any(abs(x - y) <= wn.NEAR for x in pos[id(a)] for y in pos[id(b)]):
                s -= min(a["w"], b["w"])
                if a["name"] and b["name"]:
                    sn -= min(a["w"], b["w"])
        if s < 0.4 * total and not (names and sn >= 0.5 * ntotal):
            continue
        best = max(rare, key=lambda a: (pos[id(a)] != [], a["name"], a["w"]))
        k = pos[id(best)][0]
        lo, hi = max(0, k - wn.SNIP), min(len(seq), k + wn.SNIP)
        out.append({"wi": wi, "score": round(s / total, 3), "sec": seq[k][1], "snippet": " ".join(x for _, _, x in seq[lo:hi])})
    out.sort(key=lambda c: -c["score"])
    return out, an


rr = CrossEncoder("BAAI/bge-reranker-v2-m3", device="cuda:1", max_length=256); rr.model.half()
res = {"old": [], "new": []}; show = []
for qn, (mode, text, rel) in enumerate(QS):
    if True:
        d = json.load(urllib.request.urlopen("http://127.0.0.1:5014/api/dash/search?" +
                                             urllib.parse.urlencode({"q": text, "page_size": 500}), timeout=300))
        have = {f'{r["slot_id"]}_{r["win"]:02d}' for r in d["rows"] if not r["tag"].startswith("In transcript")}
        for name in ("old", "new"):
            t0 = time.time()
            if name == "old":
                cands, lk = OLDC[qn]
            else:
                cands = new_candidates(NEW, text)[0]; lk = time.time() - t0
            cands = [c for c in cands if WID[c["wi"]] not in have]
            t1 = time.time()
            p = rr.predict([(text, c["snippet"]) for c in cands], batch_size=64, activation_fn=torch.nn.Sigmoid(),
                           show_progress_bar=False) if cands else []
            got = {WID[c["wi"]]: (float(x), c["snippet"]) for c, x in zip(cands, p) if x >= .10}
            res[name].append({"mode": mode, "q": text, "cands": len(cands), "returned": len(got),
                              "found": len((set(got) & rel) - have), "missed_by_cards": len(rel - have),
                              "wrong": len((set(got) & LABS) - rel), "lookup_s": round(lk, 2),
                              "rerank_s": round(time.time() - t1, 2)})
            if name == "new":
                show += [(mode, text, wid, round(x, 2), W[WIX[wid]]["channel"], s[:160])
                         for wid, (x, s) in got.items()]
        o, n = res["old"][-1], res["new"][-1]
        print(f'{mode:8s} cards missed {n["missed_by_cards"]} | old: cand {o["cands"]:3d} found {o["found"]} ret {o["returned"]:3d} '
              f'| new: cand {n["cands"]:3d} found {n["found"]} wrong {n["wrong"]} ret {n["returned"]:3d} '
              f'{n["lookup_s"] + n["rerank_s"]:.1f}s | {text[:55]}', flush=True)
summ = {}
for name in res:
    R = res[name]
    summ[name] = {"relevant_missed_by_cards": sum(r["missed_by_cards"] for r in R), "found": sum(r["found"] for r in R),
                  "other_labelled_returned": sum(r["wrong"] for r in R), "chunks_returned": sum(r["returned"] for r in R),
                  "candidates_median": int(np.median([r["cands"] for r in R])),
                  "secs_median": round(float(np.median([r["lookup_s"] + r["rerank_s"] for r in R])), 2),
                  "secs_max": round(max(r["lookup_s"] + r["rerank_s"] for r in R), 2)}
print(json.dumps(summ, indent=1))
print("sample of what the new net returns (unjudged unless labelled):")
for x in show[:40]:
    print("  ", json.dumps(x, ensure_ascii=False)[:260])
json.dump({"summary": summ, "rows": res, "returned": show}, open(f"{C}/namesfirst_test.json", "w"), indent=1, ensure_ascii=False)
