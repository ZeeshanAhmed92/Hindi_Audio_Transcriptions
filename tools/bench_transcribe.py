#!/usr/bin/env python
"""Single-file transcription benchmark: load the model, decode one file, time it.

This measures the *uncontended* per-file cost — one model, one process, the
whole GPU — which is the number the queue path can never show you, because
there the governor keeps ~3 slots decoding at once and they share the card.

Model load and decode are timed separately: loading a .nemo is a one-time cost
per worker process in production, so folding it into the per-file number (as an
end-to-end API timing does) overstates the steady-state rate.

The decode path is the production one — app._ensure_model for the model and its
RNNT greedy_batch config, utils.chunk_and_transcribe_batched for the chunking,
CTC fallback and overlap merge — so the result is directly comparable to
slots.proc_sec rather than being a separate implementation that drifts.

  tools/bench_transcribe.py                        # auto-pick a 1-hour wav
  tools/bench_transcribe.py --file path/to.wav
  tools/bench_transcribe.py --repeat 3             # median of 3 decodes
  tools/bench_transcribe.py --batch 8 --feed file  # A/B a decode setting

Run it from the repo root with the dashboard venv:
  ~/.pyenv/versions/3.10.12/envs/hindi_transcription/bin/python tools/bench_transcribe.py
"""
import argparse
import os
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--file", help="audio file to transcribe (default: auto-pick ~1 h wav)")
    p.add_argument("--lang", default="hindi",
                   choices=["hindi", "kannada", "tamil", "telugu"])
    # Defaults mirror run_dashboard.sh, not utils.py's own (file/1) defaults, so
    # an unflagged run reproduces production rather than a config nobody uses.
    p.add_argument("--feed", default="mem", choices=["mem", "file"])
    p.add_argument("--batch", type=int, default=4)
    # Read the same env the pipeline does, so an unflagged bench tracks whatever
    # run_dashboard.sh currently sets instead of drifting from a stale literal.
    p.add_argument("--chunk-sec", type=int, default=int(os.environ.get("ASR_CHUNK_SEC", 20)))
    p.add_argument("--overlap-sec", type=int, default=int(os.environ.get("ASR_OVERLAP_SEC", 5)))
    p.add_argument("--repeat", type=int, default=1, help="decode N times, report median")
    p.add_argument("--keep-text", metavar="PATH", help="write the transcript here")
    p.add_argument("--force", action="store_true",
                   help="run even when the GPU is busy (result will not be a clean baseline)")
    return p.parse_args()


def pick_file():
    """Largest .wav under transcription_data/audio — the recorder's 16 kHz mono
    sidecars are ~115 MB per hour, so the largest is a full slot."""
    best, best_size = None, 0
    audio_root = os.path.join(ROOT, "transcription_data", "audio")
    for dirpath, _, names in os.walk(audio_root):
        for n in names:
            if not n.endswith(".wav"):
                continue
            fp = os.path.join(dirpath, n)
            try:
                sz = os.path.getsize(fp)
            except OSError:
                continue
            if sz > best_size:
                best, best_size = fp, sz
    return best


def _smi(query, extra=""):
    flags = ["--format=csv,noheader,nounits"]
    return subprocess.run(["nvidia-smi", f"--query-{query}"] + flags + ([extra] if extra else []),
                          capture_output=True, text=True, timeout=10).stdout


def gpu_state(samples=3):
    """(used_mib, total_mib, [pids], mean_util_pct) or None without nvidia-smi.

    Utilization is sampled, not read once: the dashboard's workers sit resident
    on the card holding ~700 MiB each while decoding nothing, so *presence* of
    other processes says nothing about whether they will actually contend. Only
    sustained utilization does.
    """
    try:
        mem = _smi("gpu=memory.used,memory.total").strip().split(", ")
        procs = [p for p in _smi("compute-apps=pid").split() if p.strip()]
        utils_ = []
        for i in range(samples):
            utils_.append(int(_smi("gpu=utilization.gpu").split()[0]))
            if i < samples - 1:
                time.sleep(0.5)
        return int(mem[0]), int(mem[1]), procs, sum(utils_) / len(utils_)
    except Exception:
        return None


def main():
    args = parse_args()

    # utils reads ASR_FEED / ASR_BATCH at import time, so these must be set
    # before the import below — not after.
    os.environ["ASR_FEED"] = args.feed
    os.environ["ASR_BATCH"] = str(args.batch)

    path = args.file or pick_file()
    if not path or not os.path.exists(path):
        sys.exit(f"no audio file found (looked under transcription_data/audio) — pass --file")

    # Two independent preconditions for a trustworthy baseline: nobody else is
    # *computing* on the card, and there is room for this model on it.
    NEED_MIB = 3000            # ~2560 for the model at batch 4, plus headroom
    BUSY_PCT = 10
    gpu = gpu_state()
    if gpu:
        used, total, procs, util = gpu
        free = total - used
        if util >= BUSY_PCT and not args.force:
            print(f"REFUSING: GPU is {util:.0f}% busy ({len(procs)} process(es): "
                  f"{', '.join(procs)}).\n"
                  f"          Decode would contend with them and the timing would NOT be a\n"
                  f"          clean single-file baseline. Free the card first:\n"
                  f"            ./run_all.sh stop dashboard\n"
                  f"          …or re-run with --force to measure it under load as-is.")
            sys.exit(2)
        if free < NEED_MIB and not args.force:
            print(f"REFUSING: only {free} MiB free of {total} MiB — the model needs ~{NEED_MIB}.\n"
                  f"          Free the card (./run_all.sh stop dashboard) or use --force.")
            sys.exit(2)
        if procs:
            print(f"note: {len(procs)} idle process(es) resident on the GPU holding "
                  f"{used} MiB, but utilization is {util:.0f}% — they hold memory, not\n"
                  f"      compute, so this still measures an uncontended decode. "
                  f"{free} MiB free.")

    os.chdir(ROOT)   # MODEL_PATHS in app.py are relative to the repo root
    sys.path.insert(0, ROOT)

    import languages
    model_path = languages.MODEL_PATHS.get(args.lang, "")
    if not os.path.exists(model_path):
        sys.exit(f"{model_path or args.lang} not found: the IndicConformer .nemo "
                 f"files were deleted 2026-10-19 (live ASR is the :5007 service). "
                 f"Re-download it to use this tool.")

    print("importing torch/nemo…", flush=True)
    _t = time.perf_counter()
    import soundfile as sf
    import torch
    import utils
    import app                      # safe: all startup is under __main__
    import_sec = time.perf_counter() - _t

    info = sf.info(path)
    audio_sec = info.duration

    print(f"\nfile      {path}")
    print(f"audio     {audio_sec:.1f}s ({audio_sec/60:.1f} min), "
          f"{info.samplerate} Hz, {info.channels}ch")
    print(f"config    lang={args.lang} feed={args.feed} batch={args.batch} "
          f"chunk={args.chunk_sec}s overlap={args.overlap_sec}s")
    print(f"device    {'cuda' if torch.cuda.is_available() else 'CPU (no CUDA!)'}"
          + (f" — {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else ""))
    print(f"import    {import_sec:.1f}s")

    # --- model load: once per worker process in production ------------------
    print("\nloading model…", flush=True)
    _t = time.perf_counter()
    app._ensure_model(args.lang)     # restore_from + greedy_batch RNNT + eval
    model = app.asr_model
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    load_sec = time.perf_counter() - _t
    print(f"model load  {load_sec:6.1f}s")

    # --- decode -------------------------------------------------------------
    lang_id = app.LANG_ID_MAP[args.lang]
    out_dir = os.path.join(ROOT, "transcription_data", "bench_chunks")
    runs = []
    for i in range(args.repeat):
        stats = {}
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        _t = time.perf_counter()
        segments = utils.chunk_and_transcribe_batched(
            path, model, lang_id, f"bench-{i}", [],     # [] = nothing cancelled
            chunk_sec=args.chunk_sec, overlap_sec=args.overlap_sec,
            out_dir=out_dir, stats=stats,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        proc_sec = time.perf_counter() - _t
        runs.append((proc_sec, stats, segments))
        print(f"decode {i+1}/{args.repeat}  {proc_sec:6.1f}s  "
              f"({audio_sec/proc_sec:5.1f}x realtime)", flush=True)

    proc_sec, stats, segments = min(runs, key=lambda r: r[0])   # report the best
    times = [r[0] for r in runs]

    # --- report -------------------------------------------------------------
    chars = sum(len(s.get("text", "")) for s in segments)
    print("\n" + "=" * 62)
    print(f"{'audio':<22}{audio_sec:>10.1f}s   ({audio_sec/60:.1f} min)")
    print(f"{'model load (one-time)':<22}{load_sec:>10.1f}s")
    print(f"{'decode (best of %d)' % args.repeat:<22}{proc_sec:>10.1f}s")
    if args.repeat > 1:
        print(f"{'  median / worst':<22}{statistics.median(times):>10.1f}s   "
              f"/ {max(times):.1f}s")
    print(f"{'  of which audio io':<22}{stats.get('io_sec', 0):>10.1f}s")
    print(f"{'  of which decode':<22}{stats.get('decode_sec', 0):>10.1f}s")
    print(f"{'load + decode':<22}{load_sec + proc_sec:>10.1f}s   "
          f"(what an end-to-end API call costs on a cold worker)")
    print("-" * 62)
    print(f"{'REALTIME FACTOR':<22}{audio_sec/proc_sec:>10.1f}x   "
          f"(steady state, one file alone on the GPU)")
    print(f"{'chunks':<22}{stats.get('n_chunks', 0):>10}")
    print(f"{'segments / chars':<22}{len(segments):>10} / {chars}")
    ctc_f, ctc_r = stats.get("ctc_fallbacks", 0), stats.get("ctc_recovered", 0)
    print(f"{'ctc fallbacks':<22}{ctc_f:>10}   ({ctc_r} recovered by the CTC re-pass)")
    if torch.cuda.is_available():
        print(f"{'peak torch vram':<22}{torch.cuda.max_memory_reserved()/2**20:>10.0f} MiB")
    print("=" * 62)
    print(f"\nExtrapolation (this rate, ignoring contention):")
    for n in (10, 55, 100):
        print(f"  {n:>3} one-hour files, serial : {n*proc_sec/60:6.1f} min")
    print("  Real queue runs decode ~3 slots at once, so per-file time there is\n"
          "  higher while total throughput is several times better — compare\n"
          "  against slots.proc_sec, not against wall time.")

    if args.keep_text:
        with open(args.keep_text, "w", encoding="utf-8") as fh:
            for s in segments:
                fh.write(f"[{s.get('start', 0):.1f}-{s.get('end', 0):.1f}] "
                         f"{s.get('text', '')}\n")
        print(f"\ntranscript -> {args.keep_text}")


if __name__ == "__main__":
    main()
