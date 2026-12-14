"""PLAN10: SeLeCT (Stokes et al. 2004) re-implemented, best paper config = noun / proper-noun repetition chains.
python select10.py  (pyenv 3.12.3: spaCy 3.8 + en_core_web_sm)  -> prints tables; select10_runs.json"""
import collections, json, os, time, unicodedata
import spacy
B = os.path.dirname(os.path.abspath(__file__)); H = json.load(open(f"{B}/hours.json")); STOP = json.load(open(f"{B}/stop10.json"))
T = {(r["lang"], r["seg"]): " ".join(r["en"].replace("**", "").split()) for r in map(json.loads, open(f"{B}/trans.jsonl"))}
LANGS = list(H); NINE = [l for l in LANGS if l != "English"]
DS = [50, 100, 200, 400, 800, 10 ** 9]; XS = {"chunk": [1, 2, 3, 4, 6, 8], "sentence": [1, 2, 3, 4, 6, 8, 12, 16]}
nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])

def gold_chunks(l): return collections.Counter(H[l]["word_chunk"][g["word"]] for g in H[l]["gold"])
def chunk_match(gc, pc):                                   # = score.py / eval_seg.py rule
    tp, gl, pl = 0, collections.Counter(), collections.Counter()
    for i in set(gc) | set(pc):
        m = min(gc[i], pc[i]); tp += m; gl[i] = gc[i] - m; pl[i] = pc[i] - m
    for i in sorted(gl):
        for j in (i - 1, i + 1):
            m = min(gl[i], pl[j])
            if m: tp += m; gl[i] -= m; pl[j] -= m
    return tp, sum(pc.values()), sum(gc.values())
def f1(tp, p, g): P, R = tp / max(p, 1), tp / max(g, 1); return 2 * P * R / (P + R) if P + R else 0.0

def _p(c): return unicodedata.category(c)[0] in "PS"
def norm(w):
    a, b = 0, len(w)
    while a < b and _p(w[a]): a += 1
    while b > a and _p(w[b - 1]): b -= 1
    return w[a:b].lower()

# ---------- tokenisers: list of (word position, unit, set of keys)
def tok_english(texts):
    out, pos = [], 0
    for u, doc in enumerate(nlp.pipe(texts, batch_size=64)):
        run = []
        def flush():
            while run and run[-1].pos_ == "ADJ": run.pop()
            keys = {t.lemma_.lower() for t in run if t.pos_ in ("NOUN", "PROPN") and not t.is_stop
                    and len(t.lemma_) >= 2 and any(ch.isalpha() for ch in t.lemma_)}
            if keys: out.append((pos + run[0].i, u, keys))
            run.clear()
        for t in doc:
            if t.pos_ in ("ADJ", "NOUN", "PROPN"): run.append(t)
            else: flush()
        flush(); pos += len(doc)
    return out
def tok_regional(texts, stop, prefix):
    out, pos = [], 0
    for u, t in enumerate(texts):
        for w in t.split():
            f = norm(w)
            if (f and f not in stop and sum(unicodedata.category(c)[0] == "L" for c in f) >= 2
                    and not any(unicodedata.category(c) == "Nd" for c in f)):
                out.append((pos, u, {f[:5] if prefix and len(f) >= 5 else f}))
            pos += 1
    return out

# ---------- chainer + detector
def chains(toks, D):
    ch, idx = [], collections.defaultdict(set)              # chain: [members, first_unit, last_unit, updated, {key: last pos}]
    for k, (pos, u, keys) in enumerate(toks):
        cand = [c for w in keys for c in idx[w] if pos - ch[c][4][w] < D]
        if cand:
            c = max(cand, key=lambda c: ch[c][3]); ch[c][0] += 1; ch[c][2] = u; ch[c][3] = k
        else:
            c = len(ch); ch.append([1, u, u, k, {}])
        for w in keys: ch[c][4][w] = pos; idx[w].add(c)
    return [(c[1], c[2]) for c in ch if c[0] >= 2]
def detect(spans, n_units, x):
    w = [0] * max(n_units - 1, 0)
    for a, b in spans:
        if b < n_units - 1: w[b] += 1                       # chain ends at unit b -> gap (b, b+1)
        if a >= 1: w[a - 1] += 1                            # chain begins at unit a -> gap (a-1, a)
    nz = [v for v in w if v > 0]; mean = sum(nz) / len(nz) if nz else 0
    cand = sorted([n for n, v in enumerate(w) if v > mean], key=lambda n: (-w[n], -n))
    kept = []
    for n in cand:
        if all(abs(n - k) >= x for k in kept): kept.append(n)
    return [0] + sorted(n + 1 for n in kept)

# ---------- run every hour x input x unit x (D, x)
t0 = time.time(); R = {}; info = {}
for l in LANGS:
    h = H[l]; stop = set(STOP[l]["stop"])
    for inp in ("english", "regional", "regional-prefix"):
        for unit in ("chunk", "sentence"):
            if unit == "chunk":
                texts = [T[(l, c["seg"])] for c in h["chunks"]] if inp == "english" else [c["text"] for c in h["chunks"]]
                uci = list(range(len(texts)))
            else:
                u = json.load(open(f"{B}/seg8/{l}_{'english' if inp == 'english' else 'regional'}.json"))["u"]
                texts = [x["text"] for x in u]; uci = [x["ci"] for x in u]
            ts = time.time()
            toks = tok_english(texts) if (inp == "english" or l == "English" and inp == "regional") else \
                tok_regional(texts, stop, inp == "regional-prefix")
            for D in DS:
                sp = chains(toks, D)
                if D == 400: info[(l, inp, unit)] = {"tokens": len(toks), "chains": len(sp), "units": len(texts)}
                for x in XS[unit]:
                    st = detect(sp, len(texts), x)
                    R[(l, inp, unit, D, x)] = chunk_match(gold_chunks(l), collections.Counter(uci[s] for s in st))
            info[(l, inp, unit)]["s"] = round(time.time() - ts, 1)
    print(f"{l:9} done {time.time() - t0:5.0f} s", flush=True)

def pooled(rs): return f1(*[sum(r[k] for r in rs) for k in range(3)])
print("\nSeLeCT story cutter, F1 (eval_seg chunk rule). LOO = (D, x) picked on the other 8 hours. English hour: params from the 9.")
print(f"{'hour':9} " + " ".join(f"{i[:10]:>10}-{u[:4]}" for i in ("english", "regional", "regional-prefix") for u in ("chunk", "sentence")))
rows = collections.defaultdict(list); picks = collections.defaultdict(list); table = collections.defaultdict(dict)
for inp in ("english", "regional", "regional-prefix"):
    for unit in ("chunk", "sentence"):
        grid = [(D, x) for D in DS for x in XS[unit]]
        for l in NINE:
            others = [o for o in NINE if o != l]
            best = max(grid, key=lambda p: pooled([R[(o, inp, unit) + p] for o in others]))
            r = R[(l, inp, unit) + best]; rows[(inp, unit)].append(r); picks[(inp, unit)].append(best)
            table[l][(inp, unit)] = (f1(*r), r[1])
        b9 = max(grid, key=lambda p: pooled([R[(o, inp, unit) + p] for o in NINE]))
        r = R[("English", inp, unit) + b9]; table["English"][(inp, unit)] = (f1(*r), r[1])
        table["_oracle"][(inp, unit)] = (pooled([R[(o, inp, unit) + b9] for o in NINE]), b9)
for l in LANGS:
    print(f"{l:9} " + " ".join(f"{table[l][(i, u)][0]:7.2f}({table[l][(i, u)][1]:3})" for i in ("english", "regional", "regional-prefix")
                               for u in ("chunk", "sentence")) + f"   gold {len(H[l]['gold'])}")
print(f"{'pooled 9':9} " + " ".join(f"{pooled(rows[(i, u)]):7.2f}     " for i in ("english", "regional", "regional-prefix") for u in ("chunk", "sentence")))
print(f"{'oracle 9':9} " + " ".join(f"{table['_oracle'][(i, u)][0]:7.2f}     " for i in ("english", "regional", "regional-prefix") for u in ("chunk", "sentence")))
print("oracle (D, x):", {f"{i}/{u}": table["_oracle"][(i, u)][1] for i in ("english", "regional", "regional-prefix") for u in ("chunk", "sentence")})
print("LOO picks:", {f"{i}/{u}": collections.Counter(picks[(i, u)]).most_common(2) for i in ("english", "regional", "regional-prefix") for u in ("chunk", "sentence")})
every = [chunk_match(gold_chunks(l), collections.Counter(range(len(H[l]["chunks"])))) for l in NINE]
best = max(pooled(v) for v in rows.values())
print(f"every-chunk baseline pooled 9 = {pooled(every):.3f} | wtpsplit alone 0.19-0.24 | L3Cube best 0.42 | Gemma 12B english 0.684 / regional 0.721")
print(f"RULE usable if pooled LOO F1 >= 0.67 -> {'USABLE' if best >= 0.67 else 'NOT usable'} (best {best:.3f})")
print("tokens / chains / units / CPU s at D=400:")
for l in LANGS:
    print(f"  {l:9} " + "  ".join(f"{i[:6]}-{u[:4]} {info[(l, i, u)]['tokens']}/{info[(l, i, u)]['chains']}/{info[(l, i, u)]['units']}/{info[(l, i, u)]['s']}"
                                for i in ("english", "regional") for u in ("chunk", "sentence")))
print(f"total {time.time() - t0:.0f} s")
json.dump({"|".join(map(str, k)): v for k, v in R.items()}, open(f"{B}/select10_runs.json", "w"))
