"""v2 index (developer spec "Part B2", user 2026-11-24 "do all now"): from ingest/stories_v2.json build, in index/:
  meta.json        stories (ads kept for ids, never searched)
  passages.json    [story, "Context: <v2 context sentence> " + text, text], <= 110 words, sentence-bounded (as live)
  cards.json       [story, Summary + Themes + Entities + Context]     (one per news story with a v2 summary)
  windows.json     [story, text]  2- and 3-sentence windows of the story's OWN text, stride 1 sentence (news + other)
  vecs_<part>.npz  Arctic-L-v2 + EmbeddingGemma vectors (512 dims, fp16 encode on GPU), part = passages | cards | windows
  fts.sqlite       FTS5 (porter stemmer): fts_story (own text + entities + summary), fts_sentence (the windows)
Qdrant is NOT used (user 2026-11-24: skip until there is 14-day story data); vectors stay in memory.
   CUDA_VISIBLE_DEVICES=0 python v2_index.py [--no-vectors]"""
import json, os, re, sqlite3, sys, time
import numpy as np
sys.path.insert(0, "/home/mediaplanet/.cache/five_min_cards/sentq"); import cardsearch as cs
V = "/home/mediaplanet/.cache/v2_test"; IN = os.environ.get("V2_INGEST", f"{V}/ingest/stories_v2.json"); OUT = os.environ.get("V2_INDEX_OUT", f"{V}/index"); os.makedirs(OUT, exist_ok=True)
MAXW = 110


def sentences(text):
    return [p.strip() for p in re.split(r"(?<=[.!?])[\"”’']?\s+(?=[\"“‘'A-Z0-9(])", text) if p.strip()] or [text]


def card_text(x):
    parts = [x.get("summary") or ""]
    if x.get("themes"): parts.append(f"Themes: {x['themes'].rstrip('.')}.")
    if x.get("entities"): parts.append(f"Entities: {x['entities'].rstrip('.')}.")
    if x.get("context"): parts.append(x["context"])
    return " ".join(p for p in parts if p).strip()


def main():
    t0 = time.time(); st = json.load(open(IN)); meta, pas, cards, wins = [], [], [], []
    for k, x in enumerate(st):
        segs = x["segs"] if isinstance(x["segs"], list) else json.loads(x["segs"])
        meta.append({kk: x.get(kk) for kk in ("id", "slot", "channel", "channel_name", "lang", "type", "start", "end", "summary",
                                              "themes", "entities", "context", "context_v1", "tone", "category", "v2_from", "text", "asr_text")}
                    | {"segs": segs, "start_sec": float(x["start_sec"]), "end_sec": float(x["end_sec"]), "n_sent": int(x["n_sent"])})
        if x["type"] == "ad" or not x["text"].strip(): continue
        c = (x.get("context") or "").strip(); pre = f"Context: {c.rstrip('.')}. " if c else ""
        ss = sentences(x["text"]); cur = []
        for s in ss:
            if cur and len(" ".join(cur + [s]).split()) > MAXW: pas.append([k, pre + " ".join(cur), " ".join(cur)]); cur = []
            cur.append(s)
        if cur: pas.append([k, pre + " ".join(cur), " ".join(cur)])
        if x["type"] == "news" and x.get("summary"): cards.append([k, card_text(x)])
        if len(ss) == 1: wins.append([k, ss[0]])
        for n in (2, 3):
            for i in range(0, len(ss) - n + 1): wins.append([k, " ".join(ss[i:i + n])])
    json.dump(meta, open(f"{OUT}/meta.json", "w"), ensure_ascii=False); json.dump(pas, open(f"{OUT}/passages.json", "w"), ensure_ascii=False)
    json.dump(cards, open(f"{OUT}/cards.json", "w"), ensure_ascii=False); json.dump(wins, open(f"{OUT}/windows.json", "w"), ensure_ascii=False)
    print(f"{len(meta)} stories, {len(pas)} passages, {len(cards)} cards, {len(wins)} windows", flush=True)
    db = f"{OUT}/fts.sqlite.tmp"
    if os.path.exists(db): os.remove(db)
    con = sqlite3.connect(db)
    con.execute('CREATE VIRTUAL TABLE fts_story USING fts5(sid UNINDEXED, body, tokenize="porter unicode61 remove_diacritics 2")')
    con.execute('CREATE VIRTUAL TABLE fts_sentence USING fts5(sid UNINDEXED, wid UNINDEXED, body, tokenize="porter unicode61 remove_diacritics 2")')
    con.executemany("INSERT INTO fts_story VALUES (?, ?)", [(k, " ".join([x["text"], x.get("entities") or "", x.get("summary") or ""]))
                                                            for k, x in enumerate(meta) if x["type"] != "ad" and x["text"].strip()])
    con.executemany("INSERT INTO fts_sentence VALUES (?, ?, ?)", [(k, w, t) for w, (k, t) in enumerate(wins)])
    con.commit(); con.close(); os.replace(db, f"{OUT}/fts.sqlite"); print("fts built", round(time.time() - t0), "s", flush=True)
    if "--no-vectors" in sys.argv: return
    import torch
    from sentence_transformers import SentenceTransformer
    for part, rows in (("passages", [p[1] for p in pas]), ("cards", [c[1] for c in cards]), ("windows", [w[1] for w in wins])):
        vec = {}
        for key, (repo, _, dp) in cs.SPEC.items():
            t = time.time(); m = SentenceTransformer(repo, device="cuda"); m.half()
            e = m.encode(rows, batch_size=64, normalize_embeddings=True, convert_to_numpy=True, **({"prompt_name": dp} if dp else {}))[:, :512].astype(np.float32)
            vec[key] = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12); del m; torch.cuda.empty_cache()
            print(part, key, vec[key].shape, round(time.time() - t), "s", flush=True)
        np.savez(f"{OUT}/vecs_{part}.npz", **vec)
    print("index built in", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
