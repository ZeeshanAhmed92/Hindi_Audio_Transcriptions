"""The Related layer's vector store and scorer (no models here; related_service.py embeds, hsearch_app.py asks).

One folder per SAID day (air_time + start_sec, local time) under RELATED_STORE, append-only raw files, one row per
segment:
    ids.i8   int64    segment id
    ts.f8    float64  said time, epoch seconds as hsearch_app._said_ts computes it
    lang.u1  uint8    index into codes.json "lang"
    chan.u2  uint16   index into codes.json "chan"
    nw.u2    uint16   words in the text (Related shows chunks of >= 6 words)
    arc.i1   int8 x 512   Arctic-Embed-L v2.0, first 512 dims renormalised, / scale_arc.npy
    gem.i1   int8 x 512   EmbeddingGemma-300m, the same
Rows are appended to every file in turn; a crash mid-append leaves files of different lengths, and the shortest one
says how many rows are whole (load ignores the rest; the next append truncates them first).
scale_arc.npy / scale_gem.npy are fixed for good (copied from the 16-18 Oct preview, where they were measured): every
stored vector is quantised with them, so changing them means re-embedding everything.

Score of a chunk for a query = z(Arctic cosine) + z(Gemma cosine), each z taken over every stored chunk said inside
the searched window (all channels, so picking a channel does not move the cut-offs). As measured on 16-18 Oct: >= 9 is
"Related" (88% genuine held out), 7-9 "More related"."""
import datetime
import json
import os
import shutil
import threading

import numpy as np

DIM = 512
STORE = os.path.expanduser(os.environ.get("RELATED_STORE", "~/.cache/hsearch/related"))
FIELDS = (("ids", ".i8", np.int64, ()), ("ts", ".f8", np.float64, ()), ("lang", ".u1", np.uint8, ()),
          ("chan", ".u2", np.uint16, ()), ("nw", ".u2", np.uint16, ()),
          ("arc", ".i1", np.int8, (DIM,)), ("gem", ".i1", np.int8, (DIM,)))
MODELS = ("arc", "gem")
BLOCK = 100_000                      # rows scored at a time (two 100k x 512 float32 copies, ~0.4 GB at most)
_lock = threading.RLock()


def _rowbytes(dt, shape):
    return np.dtype(dt).itemsize * int(np.prod(shape or (1,)))


class Codes:
    """Language and channel names <-> small ints, kept in codes.json (only ever appended to)."""

    def __init__(self):
        self.path = os.path.join(STORE, "codes.json")
        self.d = json.load(open(self.path)) if os.path.exists(self.path) else {"lang": [], "chan": []}
        self.ix = {k: {v: i for i, v in enumerate(vs)} for k, vs in self.d.items()}

    def code(self, kind, value):
        value = value or ""
        i = self.ix[kind].get(value)
        if i is None:
            with _lock:
                i = self.ix[kind].get(value)
                if i is None:
                    i = len(self.d[kind]); self.d[kind].append(value); self.ix[kind][value] = i
                    tmp = self.path + ".tmp"
                    json.dump(self.d, open(tmp, "w")); os.replace(tmp, self.path)
        return i

    def name(self, kind, i):
        vs = self.d[kind]
        return vs[i] if 0 <= i < len(vs) else ""


def scales():
    return {m: np.load(os.path.join(STORE, f"scale_{m}.npy")).astype(np.float32) for m in MODELS}


def quantise(x, scale):
    """Unit vectors (n, >= 512) -> int8 (n, 512): first 512 dims, renormalised, / scale, rounded, clipped."""
    x = np.asarray(x, np.float32)[:, :DIM]
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    return np.clip(np.round(x / scale), -127, 127).astype(np.int8)


def day_of(ts):
    return datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d")


def days_on_disk():
    if not os.path.isdir(STORE):
        return []
    return sorted(d for d in os.listdir(STORE) if len(d) == 10 and d[4] == "-" and os.path.isdir(os.path.join(STORE, d)))


def _whole_rows(folder):
    n = None
    for name, ext, dt, shape in FIELDS:
        p = os.path.join(folder, name + ext)
        k = os.path.getsize(p) // _rowbytes(dt, shape) if os.path.exists(p) else 0
        n = k if n is None else min(n, k)
    return n or 0


def append(rows_by_day):
    """rows_by_day: {day: dict(field -> array)} with the same row count in every field."""
    with _lock:
        for day, cols in rows_by_day.items():
            folder = os.path.join(STORE, day)
            os.makedirs(folder, exist_ok=True)
            whole = _whole_rows(folder)
            for name, ext, dt, shape in FIELDS:
                p = os.path.join(folder, name + ext)
                a = np.ascontiguousarray(cols[name], dtype=dt)
                with open(p, "ab") as f:
                    if f.tell() != whole * _rowbytes(dt, shape):
                        f.truncate(whole * _rowbytes(dt, shape))      # a torn append from a crash
                        f.seek(whole * _rowbytes(dt, shape))
                    f.write(a.tobytes())
                    f.flush(); os.fsync(f.fileno())
            _maps.pop(day, None)


_maps = {}       # day -> (rows, {field: memmap})


def load_day(day):
    folder = os.path.join(STORE, day)
    n = _whole_rows(folder)
    hit = _maps.get(day)
    if hit and hit[0] == n:
        return hit
    m = {}
    for name, ext, dt, shape in FIELDS:
        m[name] = (np.memmap(os.path.join(folder, name + ext), dtype=dt, mode="r", shape=(n,) + shape)
                   if n else np.zeros((0,) + shape, dt))
    _maps[day] = (n, m)
    return _maps[day]


def stored_ids():
    """Every stored segment id, sorted."""
    parts = [np.array(load_day(d)[1]["ids"]) for d in days_on_disk()]
    return np.sort(np.concatenate(parts)) if parts else np.zeros(0, np.int64)


def prune(keep_days):
    """Delete day folders older than the last keep_days days (today counts)."""
    first = (datetime.date.today() - datetime.timedelta(days=keep_days - 1)).strftime("%Y-%m-%d")
    gone = []
    with _lock:
        for d in days_on_disk():
            if d < first:
                shutil.rmtree(os.path.join(STORE, d), ignore_errors=True); _maps.pop(d, None); gone.append(d)
    return gone


def _ts(s, default):
    if not s:
        return default
    return datetime.datetime.fromisoformat(s.replace("T", " ")).timestamp()


def score(qvecs, frm="", to="", channels=(), min_scores=None, cap=20000, per_lang=0):
    """qvecs: {model: (k, 512) float32 unit query vectors}, k leaves in the same order for both models.
    Returns (per-leaf list of (ids, scores) above min_scores[j], meta {id: (ts, chan, lang, nw)}, rows scanned).
    per_lang: past the cap, each language's per_lang best are kept as well (sentence search)."""
    sc = scales()
    k = len(qvecs["arc"])
    lo, hi = _ts(frm, 0.0), _ts(to, 4e9)
    first, last = day_of(lo) if lo else "0000-00-00", day_of(min(hi, 4e9 - 1)) if hi < 4e9 else "9999-99-99"
    days = [d for d in days_on_disk() if first <= d <= last]
    W = {m: (np.asarray(qvecs[m], np.float32) * sc[m]).T.astype(np.float32) for m in MODELS}      # (512, k)
    raw = {m: [] for m in MODELS}; keep_ix = []
    for d in days:
        n, f = load_day(d)
        if not n:
            continue
        ts = np.asarray(f["ts"])
        sel = np.where((ts >= lo) & (ts <= hi))[0]
        if not len(sel):
            continue
        keep_ix.append((d, sel))
        for m in MODELS:
            D = f[m]
            out = np.empty((len(sel), k), np.float32)
            for b in range(0, len(sel), BLOCK):
                ix = sel[b:b + BLOCK]
                blk = D[ix[0]:ix[-1] + 1] if ix[-1] - ix[0] + 1 == len(ix) else D[ix]
                out[b:b + len(ix)] = np.asarray(blk, np.float32) @ W[m]
            raw[m].append(out)
    if not keep_ix:
        return [(np.zeros(0, np.int64), np.zeros(0, np.float32)) for _ in range(k)], {}, 0
    fused = None
    for m in MODELS:
        s = np.concatenate(raw[m]); raw[m] = None
        z = (s - s.mean(0)) / np.maximum(s.std(0), 1e-9)
        fused = z if fused is None else fused + z
    ids = np.concatenate([np.asarray(load_day(d)[1]["ids"])[sel] for d, sel in keep_ix])
    chan = np.concatenate([np.asarray(load_day(d)[1]["chan"])[sel] for d, sel in keep_ix])
    ok = np.ones(len(ids), bool)
    if channels:
        codes = Codes()
        want = [codes.ix["chan"].get(c) for c in channels]
        ok = np.isin(chan, [c for c in want if c is not None])
    leaves, hit = [], set()
    for j in range(k):
        thr = (min_scores or [7.0] * k)[j]
        ix = np.where(ok & (fused[:, j] >= thr))[0]
        if len(ix) > cap:
            top = ix[np.argsort(-fused[ix, j])[:cap]]
            if per_lang:
                lang_all = np.concatenate([np.asarray(load_day(d)[1]["lang"])[sel] for d, sel in keep_ix])
                more = [li[np.argsort(-fused[li, j])[:per_lang]] for li in (ix[lang_all[ix] == l] for l in np.unique(lang_all[ix]))]
                top = np.union1d(top, np.concatenate(more))
            ix = top
        leaves.append((ids[ix], fused[ix, j]))
        hit.update(ix.tolist())
    meta = {}
    if hit:
        hit = np.array(sorted(hit))
        ts = np.concatenate([np.asarray(load_day(d)[1]["ts"])[sel] for d, sel in keep_ix])[hit]
        lang = np.concatenate([np.asarray(load_day(d)[1]["lang"])[sel] for d, sel in keep_ix])[hit]
        nw = np.concatenate([np.asarray(load_day(d)[1]["nw"])[sel] for d, sel in keep_ix])[hit]
        codes = Codes()
        for i, t, c, l, w in zip(ids[hit].tolist(), ts.tolist(), chan[hit].tolist(), lang.tolist(), nw.tolist()):
            meta[i] = (t, codes.name("chan", c), codes.name("lang", l), w)
    return leaves, meta, len(ids)


# ---------------------------------------------------------------------------
# Sentence search (2026-10-22, test): raw per-model cosines of a sentence, for chosen ids or the window's best.
# The stored int8 vector times the scaled query is the cosine of the 512-d renormalised vectors, as in score().
_order = {}      # day -> (rows, argsort of its ids)


def _day_index(day):
    n, f = load_day(day)
    hit = _order.get(day)
    if hit and hit[0] == n:
        return hit[1], f
    order = np.argsort(np.asarray(f["ids"]), kind="stable")
    _order[day] = (n, order)
    return order, f


def sentence_ids(qvecs, ids):
    """{id: (arc cosine, gem cosine, ts, chan, lang, nw)} for the stored ids among `ids` (any day)."""
    sc = scales()
    want = np.unique(np.asarray(list(ids), np.int64))
    W = {m: (np.asarray(qvecs[m], np.float32).reshape(-1) * sc[m]).astype(np.float32) for m in MODELS}
    codes, out = Codes(), {}
    for d in days_on_disk():
        order, f = _day_index(d)
        if not len(order):
            continue
        dids = np.asarray(f["ids"])
        pos = np.searchsorted(dids[order], want)
        pos = np.clip(pos, 0, len(order) - 1)
        hit = dids[order][pos] == want
        if not hit.any():
            continue
        rows = np.sort(order[pos[hit]])
        cos = {m: np.asarray(f[m][rows], np.float32) @ W[m] for m in MODELS}
        for j, r in enumerate(rows.tolist()):
            out[int(dids[r])] = (float(cos["arc"][j]), float(cos["gem"][j]), float(f["ts"][r]),
                                 codes.name("chan", int(f["chan"][r])), codes.name("lang", int(f["lang"][r])),
                                 int(f["nw"][r]))
    return out


def sentence_top(qvecs, frm="", to="", channels=(), k=3000, per_lang=0):
    """The window's k best chunks for a sentence -- and each language's per_lang best: candidates from score() (the
    fused z, the same fast pass the Related tabs use), then their raw cosines (sentence_ids)."""
    got, _meta, _n = score(qvecs, frm, to, channels, [-1e9], cap=k, per_lang=per_lang)
    ids, _z = got[0]
    return sentence_ids(qvecs, ids.tolist())
