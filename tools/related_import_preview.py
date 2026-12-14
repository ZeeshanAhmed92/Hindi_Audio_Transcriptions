"""One-off: seed the Related store with the 16-18 Oct preview vectors (654,209 segments, already embedded on 2026-10-19
with the same models, prompts, 512-dim cut and int8 scale), so related_service.py does not embed them again.
Parity checked 2026-10-20: the service's own encoding of 300 of them vs the stored ones, cosine >= 0.9999 (Arctic),
>= 0.998 (Gemma).
Run BEFORE the first start of related_service.py (both append to the same day files):
    python tools/related_import_preview.py [/dev/shm/embed_eval/preview]"""
import datetime
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import related_store as rs  # noqa: E402

P = sys.argv[1] if len(sys.argv) > 1 else "/dev/shm/embed_eval/preview"
for m in rs.MODELS:
    a, b = np.load(f"{P}/{m}/scale_512.npy"), np.load(os.path.join(rs.STORE, f"scale_{m}.npy"))
    assert np.array_equal(a, b), f"{m}: preview scale differs from the store's"
have = rs.stored_ids()
S = json.load(open(f"{P}/set.json"))
ids = np.array(S["ids"], np.int64)
ts = np.array([datetime.datetime.fromisoformat(a).timestamp() + float(o or 0) for a, o in zip(S["air"], S["off"])])
nw = np.array([min(65535, len(t.split())) for t in S["text"]], np.uint16)
lang, chan = S["lang"], S["chan"]; del S
codes = rs.Codes()
L = np.array([codes.code("lang", x) for x in lang], np.uint8); C = np.array([codes.code("chan", x) for x in chan], np.uint16)
V = {m: np.load(f"{P}/{m}/int8_512.npy", mmap_mode="r") for m in rs.MODELS}
new = ~np.isin(ids, have)
days = np.array([rs.day_of(t) for t in ts])
for d in sorted(set(days[new])):
    ix = np.where(new & (days == d))[0]
    rs.append({d: {"ids": ids[ix], "ts": ts[ix], "lang": L[ix], "chan": C[ix], "nw": nw[ix],
                   "arc": np.asarray(V["arc"][ix]), "gem": np.asarray(V["gem"][ix])}})
    print(d, len(ix), "rows", flush=True)
print("imported", int(new.sum()), "of", len(ids), "; already there", int((~new).sum()))
