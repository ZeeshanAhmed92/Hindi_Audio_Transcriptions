"""CONTEXT-LINE variant (user 2026-11-16, "make backup of current stories then go ahead"): as story_index.py, plus the
12B context line of stories/ctx/<slot>.json (ctxpipe.py): every passage of a news story is "Context: <line>. <passage>"
(embedded, reranked and word-searched with the story), the plain passage is kept as a 3rd field (the engine's "via
context" check), and meta carries "context" for the page. Writes stories/index_ctx; the old stories/index is untouched.
   PYTHONUTF8=1 CUDA_VISIBLE_DEVICES=0 python story_index_ctx.py
Story index for the :5019 test (user 2026-11-14): every story of stories/split + its tone/category from stories/tags ->
stories/index/meta.json (all stories, ads included so the Alerts page can say "ad"), passages.json (news + other stories
only -- ads are never searched -- cut at sentence ends into passages of <= ~110 words, so the reranker reads the whole of
a long report, not its first 256 tokens) and vecs.npz (Arctic-L-v2 + EmbeddingGemma-300m, 512-d, normalised, as the
card index did).   CUDA_VISIBLE_DEVICES=0 python story_index.py"""
import json, os, re, sys, time
import numpy as np
B = os.path.dirname(os.path.abspath(__file__)); S = os.environ.get("STORY_DIR", f"{B}/stories"); OUT = os.environ.get("STORY_INDEX_DIR", f"{S}/index_ctx"); os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, "/home/mediaplanet/.cache/five_min_cards/sentq")
import cardsearch as cs
from sentence_transformers import SentenceTransformer
MAXW = 110
CTX_DIRS = os.environ.get("STORY_CTX_DIRS", "ctx").split(",")


def sentences(text):
    return [p.strip() for p in re.split(r"(?<=[.!?])[\"”’']?\s+(?=[\"“‘'A-Z0-9(])", text) if p.strip()] or [text]


t0 = time.time(); meta, pas = [], []
for f in sorted(os.listdir(f"{S}/split")):
    if not f.endswith(".json"): continue
    d = json.load(open(f"{S}/split/{f}"))
    tags = json.load(open(f"{S}/tags/{f}"))["tags"] if os.path.exists(f"{S}/tags/{f}") else {}
    ctx = {}
    for cd in CTX_DIRS:                         # 2026-11-21: "ctx,ctx_other" adds the 'other' story lines (ctxpipe_other.py)
        if os.path.exists(f"{S}/{cd}/{f}"): ctx.update(json.load(open(f"{S}/{cd}/{f}"))["ctx"])
    for x in d["stories"]:
        t = tags.get(x["id"]) or {}
        m = {"id": x["id"], "slot": d["slot"], "channel": d["channel"], "channel_name": d["channel_name"], "lang": d["lang"],
             "type": x["type"], "start": x["start"], "end": x["end"], "start_sec": x["start_sec"], "end_sec": x["end_sec"],
             "segs": x["segs"], "n_sent": x["n_sent"], "text": x["text"], "tone": t.get("tone") or x.get("tone"),
             "category": t.get("category") or x.get("category"), "context": (ctx.get(x["id"]) or {}).get("context") or ""}
        k = len(meta); meta.append(m)
        if x["type"] == "ad" or not x["text"].strip():
            continue
        pre = f"Context: {m['context']}. " if m["context"] else ""
        cur = []
        for s in sentences(x["text"]):
            if cur and len(" ".join(cur + [s]).split()) > MAXW:
                pas.append([k, pre + " ".join(cur), " ".join(cur)]); cur = []
            cur.append(s)
        if cur: pas.append([k, pre + " ".join(cur), " ".join(cur)])
print(len(meta), "stories,", len(pas), "passages", flush=True)
texts = [p[1] for p in pas]; vec = {}
# 2026-11-21 STORY_REUSE_INDEX=<index dir>: a passage whose text is already in that index keeps its vectors (same models);
# only new / changed passages are encoded (the 'other' story lines change ~2k passages, not the 20k news ones)
REUSE = os.environ.get("STORY_REUSE_INDEX", ""); old_rows, ov = {}, None
if REUSE:
    old_rows = {q[1]: j for j, q in enumerate(json.load(open(f"{REUSE}/passages.json", encoding="utf-8")))}; ov = np.load(f"{REUSE}/vecs.npz")
todo = [i for i, x in enumerate(texts) if x not in old_rows]
print("vectors reused", len(texts) - len(todo), "to encode", len(todo), flush=True)
for key, (repo, _, dp) in cs.SPEC.items():
    full = np.zeros((len(texts), 512), np.float32); t = time.time()
    if ov is not None:
        ovk = ov[key]
        for i, x in enumerate(texts):
            if x in old_rows: full[i] = ovk[old_rows[x]]
    if todo:
        m = SentenceTransformer(repo, device="cuda")
        e = m.encode([texts[i] for i in todo], batch_size=32, normalize_embeddings=True, convert_to_numpy=True, **({"prompt_name": dp} if dp else {}))[:, :512]
        full[todo] = (e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)).astype(np.float32); del m
    vec[key] = full
    print(key, vec[key].shape, round(time.time() - t), "s", flush=True)
json.dump(meta, open(f"{OUT}/meta.json.tmp", "w"), ensure_ascii=False); json.dump(pas, open(f"{OUT}/passages.json", "w"), ensure_ascii=False)
np.savez(f"{OUT}/vecs.npz", **vec); os.replace(f"{OUT}/meta.json.tmp", f"{OUT}/meta.json")
print("index built in", round(time.time() - t0), "s", flush=True)
