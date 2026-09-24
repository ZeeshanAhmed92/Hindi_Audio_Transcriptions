#!/usr/bin/env python
"""Embed segments for hybrid_search's semantic channel (semantic_index.py).

NOT RUN AUTOMATICALLY. It needs the GPU for hours at full scale (bge-m3 ~310
segments/s on the RTX 3060: 6.2M segments ~5.5 h; ~1M, the last 7 days, ~1 h)
and the GPU is shared with ASR, translit and translate -- when it fills, those
fail SILENTLY (memory: GPU-full => banding off; translations dropped). Run it
when the operator has agreed to the GPU time, ideally when ASR is idle.

Incremental: segments with id above meta.json's last_id are appended, and the
FAISS index is rebuilt over the whole store.

  python tools/build_semantic_index.py --days 7          # recent window first
  python tools/build_semantic_index.py --all             # everything
  python tools/build_semantic_index.py --since-last      # new segments only (cron)
  options: --device cuda|cpu  --batch 64  --max-gpu-frac 0.5
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import psycopg2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import semantic_index as SI  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--days", type=int)
    g.add_argument("--all", action="store_true")
    g.add_argument("--since-last", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--chunk", type=int, default=20000)
    a = ap.parse_args()

    d = SI.model_dir()
    meta_path = os.path.join(d, "meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    old_ids = np.load(os.path.join(d, "ids.npy")) if os.path.exists(os.path.join(d, "ids.npy")) else np.zeros(0, np.int64)
    old_vec = (np.load(os.path.join(d, "vectors.f16.npy")) if len(old_ids) else None)

    con = psycopg2.connect(os.environ["PG_DSN"])
    cur = con.cursor(name="seg_text")
    cur.itersize = a.chunk
    where, args = ["array_length(regexp_split_to_array(trim(s.text), '\\s+'), 1) >= %s"], [SI.MIN_WORDS]
    if a.since_last:
        where.append("s.id > %s"); args.append(int(meta.get("last_id", 0)))
    elif a.days:
        where.append("sl.date >= to_char(now() - make_interval(days => %s), 'YYYYMMDD')"); args.append(a.days)
    if len(old_ids):
        where.append("s.id > %s"); args.append(int(old_ids.max()))
    cur.execute("SELECT s.id, s.text FROM segments s JOIN slots sl ON sl.id = s.slot_id WHERE "
                + " AND ".join(where) + " ORDER BY s.id", args)
    new_ids, new_vec, t0, n = [], [], time.time(), 0
    while True:
        rows = cur.fetchmany(a.chunk)
        if not rows:
            break
        new_ids.append(np.array([r[0] for r in rows], np.int64))
        new_vec.append(SI.encode([r[1] for r in rows], device=a.device, batch_size=a.batch).astype(np.float16))
        n += len(rows)
        print(f"  {n:,} embedded ({n / (time.time() - t0):.0f}/s)", flush=True)
    if not n:
        print("nothing new to embed"); return
    ids = np.concatenate([old_ids] + new_ids)
    vec = np.concatenate(([old_vec] if old_vec is not None else []) + new_vec)
    order = np.argsort(ids, kind="stable")
    meta = SI.save(ids[order], vec[order], {"last_id": int(ids.max()), "built": time.strftime("%Y-%m-%d %H:%M:%S")})
    print("semantic index:", meta)


if __name__ == "__main__":
    main()
