"""PLAN9: every L3Cube <lang>-topic-all-doc model (own-language text) vs english-topic-all-doc (Sarvam English) on the 10 gold
hours, CPU 4 threads.  python topic9.py   -> prints (a) cutter, (b) labels; probs cached in topic9_probs.json"""
import collections, hashlib, json, os, sys, time
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
torch.set_num_threads(4)
B = os.path.dirname(os.path.abspath(__file__)); HF = os.path.expanduser("~/.cache/l3topic/hf")
H = json.load(open(f"{B}/hours.json")); G = json.load(open(os.path.expanduser("~/.cache/story_test/gold/gold_hours.json")))
T = {(r["lang"], r["seg"]): " ".join(r["en"].replace("**", "").split()) for r in map(json.loads, open(f"{B}/trans.jsonl"))}
SAMPLE = json.load(open(f"{B}/sample9.json")); MINE = {}
for line in open(f"{B}/labels9_en.txt"):
    if line.strip() and not line.startswith("#"):
        l, sid, lab = line.split("\t")[:3]; MINE[(l, int(sid))] = lab.strip()
for line in open(f"{B}/labels_en_punjabi.txt"):
    if line.strip() and not line.startswith("#"):
        sid, lab = line.split("\t")[:2]; MINE[("Punjabi", int(sid))] = lab.strip()
SAMPLE["Punjabi"] = [s["sid"] for s in G["Punjabi"]["stories"]]
def gold_chunks(l): return collections.Counter(H[l]["word_chunk"][g["word"]] for g in H[l]["gold"])
def chunk_match(gc, pc):
    tp, gl, pl = 0, collections.Counter(), collections.Counter()
    for i in set(gc) | set(pc):
        m = min(gc[i], pc[i]); tp += m; gl[i] = gc[i] - m; pl[i] = pc[i] - m
    for i in sorted(gl):
        for j in (i - 1, i + 1):
            m = min(gl[i], pl[j])
            if m: tp += m; gl[i] -= m; pl[j] -= m
    return tp, sum(pc.values()), sum(gc.values())
def f1(tp, p, g): P, R = tp / max(p, 1), tp / max(g, 1); return 2 * P * R / (P + R) if P + R else 0.0
CACHE = f"{B}/topic9_probs.json"; C = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
models = {}
def probs(name, xs, bs=32):
    if name not in models:
        tok = AutoTokenizer.from_pretrained(f"{HF}/{name}-topic-all-doc")
        m = AutoModelForSequenceClassification.from_pretrained(f"{HF}/{name}-topic-all-doc").eval()
        models.clear(); models[name] = (tok, m, [m.config.id2label[k] for k in range(m.config.num_labels)])
    tok, m, lab = models[name]; out = np.zeros((len(xs), len(lab)), np.float32)
    order = np.argsort([-len(x) for x in xs])
    for k in range(0, len(xs), bs):
        ix = order[k:k + bs]
        b = tok([xs[j] or "." for j in ix], padding=True, truncation=True, max_length=512, return_tensors="pt")
        with torch.no_grad(): out[ix] = torch.softmax(m(**b).logits, -1).numpy()
    return out, lab
t0 = time.time()
for l, h in H.items():
    wc = h["word_chunk"]; gw = [g["word"] for g in h["gold"]] + [h["n_words"]]; st = G[l]["stories"]
    own = collections.defaultdict(collections.Counter)
    for k in range(len(st)):
        for w in range(gw[k], gw[k + 1]): own[wc[w]][k] += 1
    dom = {ci: c.most_common(1)[0][0] for ci, c in own.items()}
    sc = collections.defaultdict(list)
    for ci, k in dom.items(): sc[k].append(ci)
    words = " ".join(c["text"] for c in h["chunks"]).split()
    for inp in ("regional", "translation"):
        key = f"{l}|{inp}"
        if key in C: continue
        name = l.lower() if inp == "regional" else "english"
        if inp == "regional":
            chunks = [c["text"] for c in h["chunks"]]
            u = json.load(open(f"{B}/seg8/{l}_regional.json"))["u"]
            stories = [" ".join(words[gw[k]:gw[k + 1]]) for k in range(len(st))]
        else:
            chunks = [T[(l, c["seg"])] for c in h["chunks"]]
            u = json.load(open(f"{B}/seg8/{l}_english.json"))["u"]
            stories = [" ".join(chunks[c] for c in sorted(sc.get(k, [wc[gw[k]]]))) for k in range(len(st))]
        pieces, owner = [], []
        for k, s in enumerate(stories):
            ws = s.split() or [""]
            for a in range(0, len(ws), 300): pieces.append(" ".join(ws[a:a + 300])); owner.append(k)
        pc, lab = probs(name, chunks); pu, _ = probs(name, [x["text"] for x in u]); pp, _ = probs(name, pieces)
        ps = np.zeros((len(st), len(lab)))
        for k, row in zip(owner, pp): ps[k] += row
        C[key] = {"labels": lab, "chunk": pc.argmax(1).tolist(), "chunk_p": np.round(pc, 4).tolist(),
                  "unit_top": pu.argmax(1).tolist(), "unit_ci": [x["ci"] for x in u], "story": ps.argmax(1).tolist(), "dom": dom}
        print(f"{l:9} {inp:11} {name:9} chunks {len(chunks)} units {len(u)} pieces {len(pieces)}  {time.time() - t0:.0f} s", flush=True)
    json.dump(C, open(CACHE, "w"))
# ---------------- (a) cutter
print("\n(a) CUTTER = cut where the top label changes. F1 (eval_seg chunk rule)")
nine = [l for l in H if l != "English"]; pooled = collections.defaultdict(lambda: [0, 0, 0])
print(f"{'hour':9} " + " ".join(f"{i[:5]}-{p:8}" for i in ("regional", "translation") for p in ("chunk", "chunk3", "sentence")))
for l in H:
    row = []
    for inp in ("regional", "translation"):
        c = C[f"{l}|{inp}"]; pcp = np.array(c["chunk_p"])
        sm = np.array([pcp[max(0, i - 1):i + 2].mean(0) for i in range(len(pcp))]).argmax(1)
        for piece, top, ci in (("chunk", c["chunk"], range(len(c["chunk"]))), ("chunk3", sm.tolist(), range(len(sm))),
                               ("sentence", c["unit_top"], c["unit_ci"])):
            ci = list(ci); cuts = collections.Counter([ci[0]] + [ci[k] for k in range(1, len(top)) if top[k] != top[k - 1]])
            r = chunk_match(gold_chunks(l), cuts); row.append(f"{f1(*r):5.2f} ({sum(cuts.values()):3})")
            if l in nine:
                for k in range(3): pooled[(inp, piece)][k] += r[k]
    print(f"{l:9} " + "  ".join(row))
print("pooled 9  " + "  ".join(f"{f1(*pooled[(i, p)]):5.2f}      " for i in ("regional", "translation") for p in ("chunk", "chunk3", "sentence")))
best = max(f1(*v) for v in pooled.values())
print(f"   (cuts in brackets; gold stories per hour {', '.join(str(len(H[l]['gold'])) for l in H)})")
print(f"   compare (9 hours): every chunk 0.282 | wtpsplit alone 0.19-0.21 | Gemma 12B english 0.684, regional 0.721")
print(f"   RULE usable if pooled F1 >= 0.67 -> {'USABLE' if best >= 0.67 else 'NOT usable'} (best {best:.2f})")
# ---------------- (b) labels
print("\n(b) LABELS (regional model on own-language text; correct if in the gold slash list; ad/promo + no-fit not scored)")
tot = collections.Counter()
print(f"{'hour':9} chunks-right  stories-right  | sample: regional  english(on Sarvam)  no-fit in English list | top label share")
for l in H:
    c = C[f"{l}|regional"]; lab = c["labels"]; st = G[l]["stories"]
    ok = lambda k, pred: pred in [x.strip() for x in st[k]["kind"].split("/")]
    scor = [k for k in range(len(st)) if not st[k]["kind"].startswith("ad") and not st[k]["kind"].startswith("(no")]
    dom = {int(a): b for a, b in c["dom"].items()}
    ch = [(ci, k) for ci, k in dom.items() if k in scor]
    cr = sum(ok(k, lab[c["chunk"][ci]]) for ci, k in ch); sr = sum(ok(k, lab[c["story"][k]]) for k in scor)
    skew = collections.Counter(lab[x] for x in c["chunk"]).most_common(1)[0]
    line = f"{l:9} {cr:4}/{len(ch):<4} {cr / max(len(ch), 1):4.0%}  {sr:3}/{len(scor):<3} {sr / max(len(scor), 1):4.0%}  |"
    tot.update(cr=cr, cn=len(ch), sr=sr, sn=len(scor))
    if l in SAMPLE:
        e = C[f"{l}|translation"]; elab = e["labels"]; ids = [s - 1 for s in SAMPLE[l] if s - 1 in scor or l != "Punjabi"]
        ids = [k for k in ids if k in scor]
        rr = sum(ok(k, lab[c["story"][k]]) for k in ids)
        mine = [(k, MINE.get((l, k + 1), "?")) for k in ids]; fit = [(k, m) for k, m in mine if m != "(no fit)"]
        er = sum(elab[e["story"][k]] in [x.strip() for x in m.split("/")] for k, m in fit)
        tot.update(rs=rr, rn=len(ids), es=er, en=len(fit), nf=len(ids) - len(fit))
        line += f" {rr:2}/{len(ids):<2}       {er:2}/{len(fit):<2}               {len(ids) - len(fit):2}/{len(ids):<2}            |"
    else:
        line += "  (English hour: no translation)                          |"
    print(line + f" {skew[0]} {skew[1] / len(c['chunk']):.0%}")
print(f"{'all':9} {tot['cr']:4}/{tot['cn']:<4} {tot['cr'] / tot['cn']:4.0%}  {tot['sr']:3}/{tot['sn']:<3} {tot['sr'] / tot['sn']:4.0%}  | "
      f"{tot['rs']}/{tot['rn']} = {tot['rs'] / tot['rn']:.0%}   {tot['es']}/{tot['en']} = {tot['es'] / max(tot['en'], 1):.0%}   no-fit {tot['nf']}/{tot['rn']}")
eng = C["English|regional"]; print("english-topic on its own label use (all hours, translation chunks):",
      dict(collections.Counter(C[f'{l}|translation']['labels'][x] for l in nine for x in C[f'{l}|translation']['chunk']).most_common(5)))
