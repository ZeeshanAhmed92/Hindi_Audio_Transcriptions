"""PLAN7 R4: L3Cube topic models on the Punjabi gold hour, CPU.
 (a) cutter: label each sentence, cut where the top label changes. Regional = SaT-12l-sm sentences (t 0.25) of the Punjabi
     text with punjabi-topic-all-doc; English = Sarvam punctuation sentences with english-topic-all-doc.
 (b) whole gold stories (300-word pieces, probs averaged): Punjabi model vs Oct gold label (correct if in the slash list;
     ad/promo items have no class); English model vs labels_en_punjabi.txt (my labels, written before this run).
   python topic.py <regional|english>"""
import collections, json, os, sys
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
torch.set_num_threads(4)
B = os.path.dirname(os.path.abspath(__file__)); INP = sys.argv[1]; L = "Punjabi"
H = json.load(open(f"{B}/hours.json")); h = H[L]; HF = os.path.expanduser("~/.cache/l3topic/hf")
sys.path.insert(0, B); import score as S            # chunk_match / f1 / gold_chunks (score.py runs its report on import)
GOLD = json.load(open(os.path.expanduser("~/.cache/story_test/gold/gold_hours.json")))[L]["stories"]
name = "punjabi" if INP == "regional" else "english"
tok = AutoTokenizer.from_pretrained(f"{HF}/{name}-topic-all-doc")
m = AutoModelForSequenceClassification.from_pretrained(f"{HF}/{name}-topic-all-doc").eval()
LAB = [m.config.id2label[k] for k in range(m.config.num_labels)]
def probs(xs, bs=32):
    out = np.zeros((len(xs), len(LAB)), np.float32)
    for k in range(0, len(xs), bs):
        b = tok(xs[k:k + bs], padding=True, truncation=True, max_length=512, return_tensors="pt")
        with torch.no_grad(): out[k:k + bs] = torch.softmax(m(**b).logits, -1).numpy()
    return out
# sentences with their chunk
if INP == "regional":
    pr = json.load(open(f"{B}/probs_sat-12l-sm_regional.json"))[L]
    st = S.pred_words(pr["pb"], 0.25); ends = st[1:] + [len(pr["words"])]
    sents = [(" ".join(pr["words"][a:b]), pr["word_chunk"][a]) for a, b in zip(st, ends)]
    ctext = [c["text"] for c in h["chunks"]]
else:
    import sents as sp
    T = {r["seg"]: r["en"] for r in map(json.loads, open(f"{B}/trans.jsonl")) if r["lang"] == L}
    sents = [(x, i) for i, c in enumerate(h["chunks"]) for x in (sp.sentences(T[c["seg"]]) or [""])]
    ctext = [" ".join(T[c["seg"]].replace("**", "").split()) for c in h["chunks"]]
p = probs([s for s, _ in sents]); top = p.argmax(1)
pc = collections.Counter([sents[0][1]] + [sents[k][1] for k in range(1, len(sents)) if top[k] != top[k - 1]])
r = S.chunk_match(S.gold_chunks(L), pc); F, P, R = S.f1(*r)
print(f"(a) {INP} {name}-topic cutter: sentences {len(sents)}, cuts {sum(pc.values())} vs gold {r[2]} | F1 {F:.2f} P {P:.2f} R {R:.2f}"
      f" -> {'usable' if F >= 0.70 else 'NOT usable'} (rule F1 >= 0.70)")
print("    sentence labels:", dict(collections.Counter(LAB[k] for k in top).most_common()))
# (b) whole stories: chunks assigned to the gold story holding most of their words
wc = h["word_chunk"]; gw = [g["word"] for g in h["gold"]] + [h["n_words"]]
own = collections.defaultdict(collections.Counter)
for s in range(len(GOLD)):
    for w in range(gw[s], gw[s + 1]): own[wc[w]][s] += 1
story_chunks = collections.defaultdict(list)
for ci, cnt in own.items(): story_chunks[cnt.most_common(1)[0][0]].append(ci)
mine = {}
if INP == "english":
    for line in open(f"{B}/labels_en_punjabi.txt"):
        if line.strip() and not line.startswith("#"):
            sid, lab = line.split("\t")[:2]; mine[int(sid)] = lab.strip()
ok = n = 0; rows = []
for s, g in enumerate(GOLD):
    if INP == "regional":
        a, b = gw[s], gw[s + 1]; words = h["chunks"] and " ".join(pr["words"][a:b]).split()
    else:
        cs = sorted(story_chunks.get(s, [wc[gw[s]]])); words = " ".join(ctext[c] for c in cs).split()
    pieces = [" ".join(words[k:k + 300]) for k in range(0, max(len(words), 1), 300)] or [""]
    lab = LAB[int(probs(pieces).mean(0).argmax())]
    want = [x.strip() for x in (g["kind"] if INP == "regional" else mine.get(g["sid"], "?")).split("/")]
    scorable = not g["kind"].startswith("ad") and want != ["(no fit)"]
    if scorable: n += 1; ok += lab in want
    rows.append((g["sid"], g["kind"], mine.get(g["sid"], "") if INP == "english" else "", lab, scorable and lab in want, len(words)))
for x in rows: print("   ", x)
print(f"(b) {INP} {name}-topic whole stories: {ok}/{n} correct = {ok / max(n, 1):.2f} "
      f"(ad/promo items and stories with no fitting label not scored: {len(GOLD) - n})")
