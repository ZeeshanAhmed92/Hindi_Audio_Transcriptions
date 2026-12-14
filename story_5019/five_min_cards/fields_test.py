"""Which card fields matter for matching (user 2026-11-03 "then run your suggested fix"): the real search path over the
40 labelled tuning chunks' v12 cards, in 7 layouts of the entry text.
  search = Arctic + EmbeddingGemma similarity >= .35 (live CUT) as candidates, then bge-reranker-v2-m3 p >= .10 (RR_MIN)
  queries: the 173 labelled topics (found = their own chunk returned), the 30 context questions (relevant chunks
  found, other chunks returned) and their 30 misspelt twins.
Layouts: today's indexer (cardsearch.doc: v12's English "names" field is not in it; names_as_said before keywords;
reranker reads 160 tokens as in card_engine), the fixed order (about, English names, keywords, names as said), the fixed
order with a 256-token reranker, and the 256 layout without each field in turn.
   python fields_test.py <cards jsonl>   (encoders on ENC_DEVICE, default cpu; reranker on RR_DEVICE, default cuda, fp16;
                                          ONLY="names as said,about" runs just the layouts whose names contain these)"""
import json, os, sys, time
import numpy as np

D = "/home/mediaplanet/.cache/five_min_cards"
sys.path.insert(0, f"{D}/sentq"); sys.path.insert(0, D)
import cardsearch as cs  # noqa: E402
import score_tune40 as st  # noqa: E402

CUT, RR_MIN = 0.35, 0.10
J = lambda x, k: [s for s in (x.get(k) or []) if isinstance(s, str)] if isinstance(x.get(k), list) else []


def fixed(x, about=True, names=True, kw=True, said=True):
    parts = []
    if about: parts.append(x.get("about") or "")
    if names: parts.append("Names: " + ", ".join(J(x, "names") + J(x, "people") + J(x, "organisations") + J(x, "places")) + ".")
    if kw: parts.append("Keywords: " + ", ".join(J(x, "keywords")) + ".")
    if said: parts.append("As said: " + ", ".join(J(x, "names_as_said")) + ".")
    return " ".join(parts)


LAYOUTS = [("today's indexer, reranker 160", cs.doc, 160),
           ("fixed order, reranker 160", fixed, 160),
           ("fixed order, reranker 256", fixed, 256),
           ("  without keywords", lambda x: fixed(x, kw=False), 256),
           ("  without English names", lambda x: fixed(x, names=False), 256),
           ("  without names as said", lambda x: fixed(x, said=False), 256),
           ("  without about", lambda x: fixed(x, about=False), 256)]


def main():
    from sentence_transformers import SentenceTransformer, CrossEncoder
    import torch
    torch.set_num_threads(8)
    cards = {}
    for f in sys.argv[1].split("+"):
        for l in open(f):
            r = json.loads(l)
            if r["id"] in st.IDS and (r["id"] not in cards or (not r["card"].get("error") and r.get("finish") != "length")):
                cards[r["id"]] = r
    ents = [(i, x) for i in st.IDS for x in (cards[i]["card"].get("items", []) if i in cards and not cards[i]["card"].get("error") else [])
            if isinstance(x, dict) and not x.get("ad")]
    enc = {k: SentenceTransformer(repo, device=os.environ.get("ENC_DEVICE", "cpu")) for k, (repo, _, _) in cs.SPEC.items()}  # fp32: EmbeddingGemma gives NaN in fp16
    dev = os.environ.get("RR_DEVICE", "cuda")
    rrs = {}
    topics = [(d["id"], t["t"]) for d in st.LAB for t in d["topics"]]
    qs = [t for _, t in topics] + [q[0] for q in st.CONTEXT] + [q[1] for q in st.CONTEXT]
    qv = {k: enc[k].encode(qs, prompt_name=cs.SPEC[k][1], normalize_embeddings=True, batch_size=32)[:, :512] for k in cs.SPEC}
    qv = {k: v / np.linalg.norm(v, axis=1, keepdims=True) for k, v in qv.items()}
    print(f"{len(ents)} entries from {len(cards)} cards, {len(qs)} queries", flush=True)
    out = {}
    only = [o.strip() for o in os.environ.get("ONLY", "").split(",") if o.strip()]
    for name, fn, mlen in LAYOUTS:
        if only and not any(o in name for o in only):
            continue
        t0 = time.time()
        docs = [fn(x) for _, x in ents]
        if mlen not in rrs:
            rrs[mlen] = CrossEncoder("BAAI/bge-reranker-v2-m3", device=dev, max_length=mlen)
            if dev.startswith("cuda"):
                rrs[mlen].model.half()
        sims = 0
        for k, (repo, _, dp) in cs.SPEC.items():
            v = enc[k].encode(docs, normalize_embeddings=True, batch_size=32, **({"prompt_name": dp} if dp else {}))[:, :512]
            sims = sims + qv[k] @ (v / np.linalg.norm(v, axis=1, keepdims=True)).T
        sims = sims / len(cs.SPEC)
        pairs, where = [], []
        for qi, q in enumerate(qs):
            for ei in np.nonzero(sims[qi] >= CUT)[0]:
                pairs.append((q, docs[ei])); where.append((qi, ei))
        p = rrs[mlen].predict(pairs, batch_size=64, activation_fn=torch.nn.Sigmoid(), show_progress_bar=False) if pairs else []
        hit = {}
        for (qi, ei), s in zip(where, p):
            if s >= RR_MIN:
                hit.setdefault(qi, set()).add(ents[ei][0])
        nt = len(topics)
        tf = sum(1 for qi, (cid, _) in enumerate(topics) if cid in hit.get(qi, set()))
        res = {}
        for mode, off in (("context", nt), ("misspelt", nt + len(st.CONTEXT))):
            rel = found = wrong = 0
            for j, q in enumerate(st.CONTEXT):
                h = hit.get(off + j, set()); rel += len(q[2]); found += len(h & set(q[2])); wrong += len(h - set(q[2]))
            res[mode] = (found, rel, wrong)
        out[name] = {"topics": f"{tf}/{nt} = {tf / nt:.1%}", "context": f"{res['context'][0]}/{res['context'][1]} (wrong {res['context'][2]})",
                     "misspelt": f"{res['misspelt'][0]}/{res['misspelt'][1]} (wrong {res['misspelt'][2]})",
                     "candidates": len(pairs), "secs": round(time.time() - t0)}
        print(f"{name:32s} {json.dumps(out[name])}", flush=True)
    prev = json.load(open(f"{D}/fields_test.json")) if os.path.exists(f"{D}/fields_test.json") else {}
    json.dump({**prev, **out}, open(f"{D}/fields_test.json", "w"), indent=1)


if __name__ == "__main__":
    main()
