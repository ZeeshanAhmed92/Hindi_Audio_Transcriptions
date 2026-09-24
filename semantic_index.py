"""Semantic channel for hybrid_search: segment embeddings + FAISS.

Measured 2026-09-23 on a 7-language pool with English queries (memory:
semantic-hybrid-layered-measured): bge-m3 beat e5-small/large and LaBSE, but
dense retrieval ALONE lost to lexical search on exact mentions (mAP 0.528 vs
0.745) -- it finds segments ABOUT a subject. So here it only adds candidates
BELOW the exact/phonetic bands ("related") and contributes the plan's 10%
semantic_score to every result's rank; it never outranks a spelled match.

Storage, per model, under SEMANTIC_DIR/<model>/:
  vectors.f16.npy   float16 [n, dim], L2-normalised, append-only
  ids.npy           int64 segment ids, ascending (matches vectors row for row)
  index.faiss       FAISS index over the same rows (Flat below 500k, IVF-SQ8 above)
  meta.json         model, dim, last segment id, counts

Segments under MIN_WORDS words are not embedded: one-character and one-word
segments were a third of the semantic junk (measured).

The query encoder runs on the CPU unless HSEARCH_SEM_DEVICE says otherwise, so
search never takes GPU memory from the ASR, translit and translate services.
"""
import json
import os
import threading
import time

import numpy as np

MODEL = os.environ.get("HSEARCH_SEM_MODEL", "BAAI/bge-m3")
SEMANTIC_DIR = os.environ.get("HSEARCH_SEM_DIR", os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "Models", "semantic_index"))
DEVICE = os.environ.get("HSEARCH_SEM_DEVICE", "cpu")
MIN_WORDS = int(os.environ.get("HSEARCH_SEM_MIN_WORDS", "4"))
FLAT_BELOW = 500_000
NPROBE = int(os.environ.get("HSEARCH_SEM_NPROBE", "32"))


def model_dir(model=MODEL):
    return os.path.join(SEMANTIC_DIR, model.replace("/", "__"))


_encoder, _enc_lock = None, threading.Lock()


def encoder(device=None):
    global _encoder
    with _enc_lock:
        if _encoder is None:
            import torch
            from sentence_transformers import SentenceTransformer
            dev = device or DEVICE
            kw = {"torch_dtype": torch.float16} if dev.startswith("cuda") else {}
            _encoder = SentenceTransformer(MODEL, device=dev, model_kwargs=kw)
            _encoder.max_seq_length = 256
        return _encoder


def encode(texts, device=None, batch_size=64):
    v = encoder(device).encode(list(texts), batch_size=batch_size, normalize_embeddings=True,
                               convert_to_numpy=True, show_progress_bar=False)
    return v.astype(np.float32)


class SemanticIndex:
    def __init__(self, ids, vectors, index=None):
        import faiss
        self.ids = np.asarray(ids, dtype=np.int64)
        self.vectors = vectors                      # float16, possibly a memmap
        if index is None:
            index = faiss.IndexFlatIP(vectors.shape[1])
            index.add(np.asarray(vectors, dtype=np.float32))
        self.index = index
        if hasattr(self.index, "nprobe"):
            self.index.nprobe = NPROBE

    @classmethod
    def load(cls, model=MODEL):
        import faiss
        d = model_dir(model)
        if not os.path.exists(os.path.join(d, "index.faiss")):
            return None
        ids = np.load(os.path.join(d, "ids.npy"))
        vec = np.load(os.path.join(d, "vectors.f16.npy"), mmap_mode="r")
        return cls(ids, vec, faiss.read_index(os.path.join(d, "index.faiss")))

    def __len__(self):
        return len(self.ids)

    def search(self, qvec, k=500, restrict=None):
        """[(segment id, cosine)] best first."""
        import faiss
        q = np.asarray(qvec, dtype=np.float32).reshape(1, -1)
        params = None
        if restrict is not None:
            rows = np.nonzero(np.isin(self.ids, np.asarray(restrict, dtype=np.int64)))[0]
            params = faiss.SearchParameters(sel=faiss.IDSelectorBatch(rows.astype(np.int64)))
        D, I = self.index.search(q, k, params=params) if params else self.index.search(q, k)
        return [(int(self.ids[i]), float(d)) for d, i in zip(D[0], I[0]) if i >= 0]

    def similarity(self, qvec, seg_ids):
        """Cosine of the query to each given segment (0.0 if not embedded)."""
        seg_ids = np.asarray(list(seg_ids), dtype=np.int64)
        pos = np.searchsorted(self.ids, seg_ids)
        pos = np.clip(pos, 0, len(self.ids) - 1)
        ok = self.ids[pos] == seg_ids
        out = np.zeros(len(seg_ids), dtype=np.float32)
        if ok.any():
            out[ok] = np.asarray(self.vectors[pos[ok]], dtype=np.float32) @ np.asarray(qvec, dtype=np.float32)
        return dict(zip(seg_ids.tolist(), out.tolist()))


def build_index(vectors, dim):
    """Flat below FLAT_BELOW rows (exact); IVF-SQ8 above (about 1 byte/dim)."""
    import faiss
    n = len(vectors)
    if n < FLAT_BELOW:
        index = faiss.IndexFlatIP(dim)
    else:
        nlist = int(min(16384, max(1024, 4 * np.sqrt(n))))
        index = faiss.index_factory(dim, f"IVF{nlist},SQ8", faiss.METRIC_INNER_PRODUCT)
        sample = np.asarray(vectors[np.random.default_rng(0).choice(n, min(n, 50 * nlist), replace=False)],
                            dtype=np.float32)
        index.train(sample)
    for a in range(0, n, 200_000):
        index.add(np.asarray(vectors[a:a + 200_000], dtype=np.float32))
    return index


def save(ids, vectors, meta, model=MODEL):
    import faiss
    d = model_dir(model)
    os.makedirs(d, exist_ok=True)
    np.save(os.path.join(d, "ids.npy"), np.asarray(ids, dtype=np.int64))
    np.save(os.path.join(d, "vectors.f16.npy"), np.asarray(vectors, dtype=np.float16))
    t = time.time()
    index = build_index(np.load(os.path.join(d, "vectors.f16.npy"), mmap_mode="r"), vectors.shape[1])
    faiss.write_index(index, os.path.join(d, "index.faiss"))
    meta = dict(meta, model=model, dim=int(vectors.shape[1]), rows=int(len(ids)),
                index=type(index).__name__, index_secs=round(time.time() - t, 1))
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"), indent=1)
    return meta
