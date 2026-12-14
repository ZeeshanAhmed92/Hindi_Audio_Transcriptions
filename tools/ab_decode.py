#!/usr/bin/env python
"""Decode fixed wav files under a named config and dump the result to JSON.

Used to prove decode-path changes are safe. It works on already-downloaded
wavs so the recorder, the queue and the pool are all out of the loop — the
only thing under test is utils.chunk_and_transcribe_batched.

  # capture a baseline
  python tools/ab_decode.py --out base.json transcription_data/audio/*/*/0800.wav

  # after a change, capture again and compare
  python tools/ab_decode.py --out new.json  transcription_data/audio/*/*/0800.wav
  python tools/ab_decode.py --compare base.json new.json

--compare exits non-zero when transcripts differ, so it can gate a phase.
Use --max-sec for a quick smoke run; a full 1-hour slot takes ~1-3 min.
"""
import argparse
import inspect
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MODEL_PATHS = {
    "hindi":   "./Models/indicconformer_stt_hi_hybrid_rnnt_large.nemo",
    "kannada": "./Models/indicconformer_stt_kn_hybrid_rnnt_large.nemo",
    "tamil":   "./Models/indicconformer_stt_ta_hybrid_rnnt_large.nemo",
    "telugu":  "./Models/indicconformer_stt_te_hybrid_rnnt_large.nemo",
}
LANG_ID_MAP = {"hindi": "hi", "kannada": "kn", "tamil": "ta", "telugu": "te"}


def load_model(language):
    if not os.path.exists(MODEL_PATHS[language]):
        sys.exit(f"{MODEL_PATHS[language]} not found: the IndicConformer .nemo "
                 f"files were deleted 2026-10-19 (live ASR is the :5007 service). "
                 f"Re-download it to use this tool.")
    import nemo.collections.asr as nemo_asr
    from omegaconf import OmegaConf
    m = nemo_asr.models.EncDecCTCModel.restore_from(MODEL_PATHS[language])
    m.change_decoding_strategy(
        OmegaConf.create({"strategy": "greedy_batch"}), decoder_type="rnnt")
    m.eval()
    return m


def config_label():
    """Whatever knobs currently affect decoding, recorded alongside results so
    a comparison can't silently mix configs."""
    return {
        "ASR_FEED":  os.environ.get("ASR_FEED", "file"),
        "ASR_BATCH": int(os.environ.get("ASR_BATCH", "1")),
    }


def run(paths, language, max_sec, out_path):
    import utils

    model = load_model(language)
    results = []
    for p in paths:
        if not os.path.exists(p):
            print(f"  !! missing, skipped: {p}", file=sys.stderr)
            continue
        src = p
        if max_sec:
            src = _trim(p, max_sec)
        stats = {}
        # The pre-Phase-0 signature has no `stats` param — pass it only when
        # it exists so this harness can capture a baseline from an older
        # checkout and compare it against the current tree.
        kw = {"out_dir": os.path.join("transcription_data", "ab_chunks")}
        if "stats" in inspect.signature(
                utils.chunk_and_transcribe_batched).parameters:
            kw["stats"] = stats
        t0 = time.perf_counter()
        segments = utils.chunk_and_transcribe_batched(
            src, model, LANG_ID_MAP[language], "ab-harness", [], **kw)
        proc = round(time.perf_counter() - t0, 3)
        results.append({
            "path": p, "proc_sec": proc, "segments": segments, **stats,
        })
        text = "".join(s["text"] for s in segments)
        print(f"  {p}: {proc:.1f}s, {stats.get('n_chunks')} chunks, "
              f"{len(segments)} segments, {len(text)} chars, "
              f"{stats.get('ctc_fallbacks')} ctc-fallbacks", flush=True)

    payload = {"config": config_label(), "language": language,
               "max_sec": max_sec, "results": results}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    print(f"wrote {out_path}")


def _trim(path, max_sec):
    """Cut the first max_sec into a scratch wav so smoke runs are quick.
    Sample-exact via soundfile so the audio is bit-identical to the head of
    the original (no ffmpeg re-encode).

    The cache key includes a digest of the full path: slot basenames are only
    the hour ("2100"), so keying on basename alone silently serves one
    channel's audio for another's — the same collision this repo has in
    ingest_chunks/."""
    import hashlib
    import soundfile as sf
    d = os.path.join("transcription_data", "ab_trim")
    os.makedirs(d, exist_ok=True)
    tag = hashlib.md5(os.path.abspath(path).encode()).hexdigest()[:8]
    dst = os.path.join(d, f"{max_sec}s_{tag}_{os.path.basename(path)}")
    if not os.path.exists(dst):
        with sf.SoundFile(path) as f:
            data = f.read(int(max_sec * f.samplerate), dtype="float32")
            sf.write(dst, data, f.samplerate, subtype="PCM_16")
    return dst


def compare(a_path, b_path):
    a = json.load(open(a_path, encoding="utf-8"))
    b = json.load(open(b_path, encoding="utf-8"))
    print(f"A config: {a['config']}")
    print(f"B config: {b['config']}")

    ra = {r["path"]: r for r in a["results"]}
    rb = {r["path"]: r for r in b["results"]}
    shared = [p for p in ra if p in rb]
    if not shared:
        print("!! no overlapping files between the two runs")
        return 1

    identical = True
    ta = tb = 0.0
    for p in shared:
        x, y = ra[p], rb[p]
        ta += x["proc_sec"]
        tb += y["proc_sec"]
        sx = [(s["start"], s["end"], s["text"]) for s in x["segments"]]
        sy = [(s["start"], s["end"], s["text"]) for s in y["segments"]]
        tx = "".join(s["text"] for s in x["segments"])
        ty = "".join(s["text"] for s in y["segments"])
        same = sx == sy
        identical &= same
        speed = f"{x['proc_sec'] / y['proc_sec']:.2f}x" if y["proc_sec"] else "n/a"
        print(f"\n{p}")
        print(f"  segments: {len(sx)} -> {len(sy)}"
              f"{'' if len(sx) == len(sy) else '   <-- COUNT CHANGED'}")
        print(f"  chars:    {len(tx)} -> {len(ty)}")
        print(f"  time:     {x['proc_sec']:.1f}s -> {y['proc_sec']:.1f}s  ({speed} speedup)")
        print(f"  text:     {'IDENTICAL' if same else 'DIFFERS'}")
        if not same:
            for i, (u, v) in enumerate(zip(sx, sy)):
                if u != v:
                    print(f"    first diff at segment {i}:")
                    print(f"      A: {u[2][:160]!r}")
                    print(f"      B: {v[2][:160]!r}")
                    break

    speed = f"{ta / tb:.2f}x" if tb else "n/a"
    print(f"\n{'=' * 60}")
    print(f"TOTAL: {ta:.1f}s -> {tb:.1f}s  ({speed} speedup)")
    print(f"VERDICT: {'IDENTICAL' if identical else 'TRANSCRIPTS DIFFER'}")
    return 0 if identical else 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*", help="wav files to decode")
    ap.add_argument("--out", default="ab_out.json")
    ap.add_argument("--language", default="hindi", choices=list(MODEL_PATHS))
    ap.add_argument("--max-sec", type=float, default=0,
                    help="only decode the first N seconds of each file")
    ap.add_argument("--compare", nargs=2, metavar=("A.json", "B.json"))
    args = ap.parse_args()

    if args.compare:
        sys.exit(compare(*args.compare))
    if not args.paths:
        ap.error("give some wav paths, or use --compare")
    run(args.paths, args.language, args.max_sec, args.out)


if __name__ == "__main__":
    main()
