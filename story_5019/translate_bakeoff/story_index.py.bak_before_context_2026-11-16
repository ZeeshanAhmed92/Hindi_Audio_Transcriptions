"""Story index for the :5019 test (user 2026-11-14): every story of stories/split + its tone/category from stories/tags ->
stories/index/meta.json (all stories, ads included so the Alerts page can say "ad"), passages.json (news + other stories
only -- ads are never searched -- cut at sentence ends into passages of <= ~110 words, so the reranker reads the whole of
a long report, not its first 256 tokens) and vecs.npz (Arctic-L-v2 + EmbeddingGemma-300m, 512-d, normalised, as the
card index did).   CUDA_VISIBLE_DEVICES=0 python story_index.py"""
import json, os, re, sys, time
import numpy as np
B = os.path.dirname(os.path.abspath(__file__)); S = os.environ.get("STORY_DIR", f"{B}/stories"); OUT = os.environ.get("STORY_INDEX_DIR", f"{S}/index"); os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, "/home/mediaplanet/.cache/five_min_cards/sentq")
import cardsearch as cs
from sentence_transformers import SentenceTransformer
MAXW = 110


def sentences(text):
    return [p.strip() for p in re.split(r"(?<=[.!?])[\"”’']?\s+(?=[\"“‘'A-Z0-9(])", text) if p.strip()] or [text]


t0 = time.time(); meta, pas = [], []
for f in sorted(os.listdir(f"{S}/split")):
    if not f.endswith(".json"): continue
    d = json.load(open(f"{S}/split/{f}"))
    tags = json.load(open(f"{S}/tags/{f}"))["tags"] if os.path.exists(f"{S}/tags/{f}") else {}
    for x in d["stories"]:
        t = tags.get(x["id"]) or {}
        m = {"id": x["id"], "slot": d["slot"], "channel": d["channel"], "channel_name": d["channel_name"], "lang": d["lang"],
             "type": x["type"], "start": x["start"], "end": x["end"], "start_sec": x["start_sec"], "end_sec": x["end_sec"],
             "segs": x["segs"], "n_sent": x["n_sent"], "text": x["text"], "tone": t.get("tone") or x.get("tone"),
             "category": t.get("category") or x.get("category")}
        k = len(meta); meta.append(m)
        if x["type"] == "ad" or not x["text"].strip():
            continue
        cur = []
        for s in sentences(x["text"]):
            if cur and len(" ".join(cur + [s]).split()) > MAXW:
                pas.append([k, " ".join(cur)]); cur = []
            cur.append(s)
        if cur: pas.append([k, " ".join(cur)])
print(len(meta), "stories,", len(pas), "passages", flush=True)
texts = [p[1] for p in pas]; vec = {}
for key, (repo, _, dp) in cs.SPEC.items():
    m = SentenceTransformer(repo, device="cuda"); t = time.time()
    e = m.encode(texts, batch_size=32, normalize_embeddings=True, convert_to_numpy=True, **({"prompt_name": dp} if dp else {}))[:, :512]
    vec[key] = (e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)).astype(np.float32)
    print(key, vec[key].shape, round(time.time() - t), "s", flush=True); del m
json.dump(meta, open(f"{OUT}/meta.json.tmp", "w"), ensure_ascii=False); json.dump(pas, open(f"{OUT}/passages.json", "w"), ensure_ascii=False)
np.savez(f"{OUT}/vecs.npz", **vec); os.replace(f"{OUT}/meta.json.tmp", f"{OUT}/meta.json")
print("index built in", round(time.time() - t0), "s", flush=True)
