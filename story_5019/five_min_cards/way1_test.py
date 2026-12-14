"""Way 1 (user 2026-11-03 16:20 "try it 1"): fix v13's over-splitting in the INDEX, no new cards.
v13 cuts a debate into 16-25 fragment entries ("The speaker recalls ...") that lose the topic: 5 of 37 relevant chunks
never found, and 2.3x the entries -> 2.3x the reranker work (rr_budget.py). Within a chunk, consecutive news entries
whose vectors are close (mean Arctic/EmbeddingGemma cosine >= TAU) are one topic group:
  join  - one entry per group: abouts in order, names and keywords merged (no repeats)
  label - every entry stays, its text led by the group's names and keywords ("Topic: ...")
Vectors: the members' vectors averaged (join: the members; label: own + group mean), NOT re-encoded -- the GPUs are making
cards; a winner is encoded for real when the index is built.
Real search path over the whole 31 Oct 20-24 index: candidates >= CUT (.35, .32 multi), checked best similarity first,
the 3 s budget = the first 384 checks; reranker bge-reranker-v2-m3, 256 tokens, fp16 on GPU 0 (beside E4B, a few minutes),
only the 40 labelled chunks' entries are reranked (relevance is known only there).
  topics   - 173 labelled topics, the topic as the question: its chunk found within 384 checks (and with no limit)
  context  - 30 questions: relevant chunks found (of 37) within 384, other labelled chunks returned within 384
  misspelt - the same with names misspelt
  candidates per question (median / over 384) -> reranker time
   python way1_test.py"""
import collections, json, re, sys, time
import numpy as np, torch

C = "/home/mediaplanet/.cache/five_min_cards"; S = f"{C}/sentq"
sys.path.insert(0, S); sys.path.insert(0, C)
import cardsearch as cs  # noqa: E402
import score_tune40 as st  # noqa: E402
from sentence_transformers import SentenceTransformer, CrossEncoder  # noqa: E402

BUDGET, TAUS = 384, (0.5, 0.6, 0.7)
MULTI = re.compile(r"\b(while|meanwhile|headlines?|bulletin|top news|also|in other news)\b|; |, and (?:the|a|an) ", re.I)
torch.set_num_threads(8)
L = lambda x, k: [s for s in (x.get(k) or []) if isinstance(s, str)] if isinstance(x.get(k), list) else []

# --- the v13 index, with each entry's card fields (rebuilt exactly as cardsearch.index does)
I = json.load(open(f"{S}/items_v13.json")); V = np.load(f"{S}/item_vecs_v13.npz"); V = {k: V[k] for k in cs.SPEC}
cards = {}
for t in ("v13_31oct", "v13_276"):
    for l in open(f"{C}/cards_{t}.jsonl"):
        r = json.loads(l)
        if not r["card"].get("error"):
            cards[r["id"]] = r
F = []
for wid, r in cards.items():
    F += [x for x in r["card"].get("items", []) if isinstance(x, dict) and not x.get("ad")]
assert len(F) == len(I) and all(cs.doc(f) == i["doc"] for f, i in zip(F, I)), "index and cards differ"
byw = collections.defaultdict(list)
for i in I:
    byw[i["wid"]].append(i["n"])
nxt = np.array([sum(float(V[k][a] @ V[k][b]) for k in cs.SPEC) / len(cs.SPEC) for w in byw.values() for a, b in zip(w, w[1:])])
print(f"{len(I)} entries in {len(byw)} chunks; neighbour similarity quartiles {np.percentile(nxt, [25, 50, 75]).round(2)}",
      flush=True)
LABT = {d["id"]: d["type"] for d in st.LAB}
for ty in ("roundup", "report", "interview"):
    v = [sum(float(V[k][a] @ V[k][b]) for k in cs.SPEC) / 2 for wid, w in byw.items() if wid in LABT and LABT[wid].startswith(ty)
         for a, b in zip(w, w[1:])]
    if v:
        print(f"   labelled {ty:9s} chunks: neighbour similarity median {np.median(v):.2f} (n={len(v)})")


def groups(tau):
    out = []
    for w in byw.values():
        g = [w[0]]
        for a, b in zip(w, w[1:]):
            if sum(float(V[k][a] @ V[k][b]) for k in cs.SPEC) / len(cs.SPEC) >= tau:
                g.append(b)
            else:
                out.append(g); g = [b]
        out.append(g)
    return out


def uniq(xs):
    seen, out = set(), []
    for x in xs:
        if x.lower() not in seen:
            seen.add(x.lower()); out.append(x)
    return out


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def variant(kind, tau):
    """[(wid, doc, about)], {model: vectors}"""
    if kind == "v13":
        return [(i["wid"], i["doc"], F[i["n"]].get("about") or "") for i in I], V
    E, vec = [], {k: [] for k in cs.SPEC}
    for g in groups(tau):
        names = uniq([n for m in g for n in L(F[m], "names")]); kws = uniq([n for m in g for n in L(F[m], "keywords")])
        gm = {k: unit(V[k][g].mean(0)) for k in cs.SPEC}
        if kind == "join":
            about = " ".join(F[m].get("about") or "" for m in g)
            E.append((I[g[0]]["wid"], cs.doc({"about": about, "names": names, "keywords": kws}), about))
            for k in cs.SPEC:
                vec[k].append(gm[k])
        else:
            for m in g:
                head = f"Topic: {', '.join(names[:10] + kws[:6])}. " if len(g) > 1 else ""
                E.append((I[m]["wid"], head + I[m]["doc"], F[m].get("about") or ""))
                for k in cs.SPEC:
                    vec[k].append(unit(V[k][m] + gm[k]) if len(g) > 1 else V[k][m])
    return E, {k: np.asarray(v, dtype=np.float32) for k, v in vec.items()}


enc = {k: SentenceTransformer(repo, device="cpu") for k, (repo, _, _) in cs.SPEC.items()}
rr = CrossEncoder("BAAI/bge-reranker-v2-m3", device="cuda", max_length=256); rr.model.half()
Q = [(t["t"], [d["id"]], "topics") for d in st.LAB for t in d["topics"]] + \
    [(q[0], q[2], "context") for q in st.CONTEXT] + [(q[1], q[2], "misspelt") for q in st.CONTEXT]
qv = {k: unit(enc[k].encode([q for q, _, _ in Q], prompt_name=cs.SPEC[k][1], batch_size=32, normalize_embeddings=True)[:, :512])
      for k in cs.SPEC}
LABS = set(st.IDS); cache = {}
res = {}
for kind, tau in [("v13", None)] + [(k, t) for k in ("join", "label") for t in TAUS]:
    t0 = time.time(); E, EV = variant(kind, tau)
    cut = np.array([.32 if (MULTI.search(a) or a.count(".") >= 2) else .35 for _, _, a in E], dtype=np.float32)
    sims = sum(qv[k] @ EV[k].T for k in cs.SPEC) / len(cs.SPEC)
    need = []
    cands = []
    for qi, (q, rel, mode) in enumerate(Q):
        c = np.where(sims[qi] >= cut)[0]; c = c[np.argsort(-sims[qi][c])]; cands.append(c)
        need += [(q, E[i][1]) for i in c if E[i][0] in LABS and (q, E[i][1]) not in cache]
    need = list(dict.fromkeys(need))
    if need:
        p = rr.predict(need, batch_size=64, activation_fn=torch.nn.Sigmoid(), show_progress_bar=False)
        cache.update(zip(need, map(float, p)))
    agg = {m: collections.Counter() for m in ("topics", "context", "misspelt")}
    for qi, (q, rel, mode) in enumerate(Q):
        hit_b, hit_all = set(), set()
        for r, i in enumerate(cands[qi]):
            if E[i][0] in LABS and cache[(q, E[i][1])] >= .10:
                hit_all.add(E[i][0])
                if r < BUDGET:
                    hit_b.add(E[i][0])
        a = agg[mode]; a["rel"] += len(rel); a["found"] += len(hit_b & set(rel)); a["found_nolimit"] += len(hit_all & set(rel))
        a["wrong"] += len(hit_b - set(rel)); a["over"] += len(cands[qi]) > BUDGET; a["q"] += 1
    nc = [len(c) for c in cands[len(Q) - 60:]]
    name = kind if tau is None else f"{kind} {tau}"
    res[name] = {"entries": len(E), "cand_median_ctx": int(np.median(nc)), "ctx_over_384": sum(n > BUDGET for n in nc),
                 "topics": f'{agg["topics"]["found"]}/{agg["topics"]["rel"]} (no limit {agg["topics"]["found_nolimit"]})',
                 "context": f'{agg["context"]["found"]}/{agg["context"]["rel"]} wrong {agg["context"]["wrong"]} (no limit {agg["context"]["found_nolimit"]})',
                 "misspelt": f'{agg["misspelt"]["found"]}/{agg["misspelt"]["rel"]} wrong {agg["misspelt"]["wrong"]} (no limit {agg["misspelt"]["found_nolimit"]})',
                 "pairs": len(need), "secs": round(time.time() - t0)}
    print(f"{name:10s} {json.dumps(res[name])}", flush=True)
json.dump(res, open(f"{C}/way1_test.json", "w"), indent=1)
