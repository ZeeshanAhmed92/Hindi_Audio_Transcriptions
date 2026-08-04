#!/usr/bin/env python
"""Run ByT5 correction over already-exported .txt transcripts.

Correction normally happens once, inline in ingest (`_apply_corrections`), so
a slot transcribed while the ByT5 service was down keeps `corrected_text`
NULL forever and `export_job_txt.py --corrected` just re-emits the original.
This is the backfill path: it takes the .txt files themselves, corrects the
text of each line, and writes a parallel set of files.

Unlike `correct.correct_texts`, this FAILS LOUDLY when the service is
unreachable. Silent pass-through is right for ingest (a down service must
never stall the pipeline or drop an alert) and wrong here: it would hand back
files labelled "corrected" that are byte-identical to the input.

Line format matches app.py / export_job_txt.py -- "START - END: text" with
seconds to 2dp. Anything that does not parse as such (blank lines, the
`===== ... =====` slot headers in _all.txt) passes through untouched.

  tools/correct_txt.py FILE [FILE ...] --out-dir DIR
  tools/correct_txt.py FILE --out-dir DIR --suffix .corrected   # naming
  tools/correct_txt.py FILE --out-dir DIR --report              # per-line diff

Needs the correction service up (byt5_correction_service/run.sh, :5007),
which in turn needs the checkpoint at Models/byt5-asr-correction. Any venv
with `requests` will do -- the model runs service-side, not here:
  ~/.pyenv/versions/3.10.12/envs/hindi_transcription/bin/python tools/correct_txt.py ...
"""
import argparse
import os
import re
import sys

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import correct  # noqa: E402  (needs ROOT on the path)

# "0.00 - 20.00: text" -- tolerant of int seconds, strict about the separator
# so a colon inside the transcript text can never be mistaken for the split.
LINE_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?):\s?(.*)$")
# Server-side BYT5_BATCH is 8; send a larger unit and let it sub-batch, but
# keep requests small enough that one failure costs little.
POST_BATCH = int(os.environ.get("CORRECT_TXT_BATCH", "32"))
# NOT correct.TIMEOUT (120s): that is sized for ingest's per-slot calls. Byte-
# level generation on CPU runs ~3s per 20s-segment line, so a 32-line request
# is ~100s and lands right on that limit. Own, generous default.
TIMEOUT = int(os.environ.get("CORRECT_TXT_TIMEOUT", "1800"))
RETRIES = int(os.environ.get("CORRECT_TXT_RETRIES", "2"))


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+", help="exported .txt transcript(s)")
    p.add_argument("--out-dir", required=True,
                   help="where to write corrected copies")
    p.add_argument("--suffix", default="",
                   help="inserted before .txt (default: same name, new dir)")
    p.add_argument("--report", action="store_true",
                   help="also write <name>.diff.txt listing changed lines")
    return p.parse_args()


def check_service():
    """Verify the service is up and has a model loaded, or exit non-zero."""
    url = f"{correct.SERVICE_URL}/health"
    try:
        r = requests.get(url, timeout=10)
        r.raise_for_status()
        h = r.json()
    except Exception as e:
        sys.exit(f"correction service unreachable at {url}: {e}\n"
                 f"start it with byt5_correction_service/run.sh")
    if not h.get("ok"):
        sys.exit(f"correction service at {url} has no model loaded: {h}")
    print(f"service ok: model={h.get('model')} device={h.get('device')}")


def _post(batch):
    """One /correct call, retried on transport errors. Raises once retries are
    exhausted rather than falling back to the original (see module docstring)."""
    for attempt in range(1, RETRIES + 1):
        try:
            r = requests.post(f"{correct.SERVICE_URL}/correct",
                              json={"texts": batch}, timeout=TIMEOUT)
            r.raise_for_status()
        except (requests.Timeout, requests.ConnectionError) as e:
            if attempt == RETRIES:
                raise
            print(f"    {type(e).__name__}, retry {attempt}/{RETRIES - 1}",
                  flush=True)
            continue
        got = r.json().get("corrected")
        if not isinstance(got, list) or len(got) != len(batch):
            raise RuntimeError(
                f"service returned {type(got).__name__} of "
                f"{len(got) if isinstance(got, list) else '?'} for a batch of "
                f"{len(batch)}")
        return got


def correct_all(texts):
    """Correct every text; returns a list aligned 1:1 with `texts`.

    Batches are formed over length-sorted indices: the service pads each batch
    to its longest member, and these lines run 6..891 bytes, so grouping
    similar lengths cuts a lot of wasted generation. Results are written back
    by original index, so the sort never affects output order.
    """
    order = sorted(range(len(texts)), key=lambda i: len(texts[i].encode()))
    out = [None] * len(texts)
    for b in range(0, len(order), POST_BATCH):
        chunk = order[b:b + POST_BATCH]
        for i, c in zip(chunk, _post([texts[i] for i in chunk])):
            out[i] = c
        print(f"  {min(b + POST_BATCH, len(order))}/{len(order)} lines",
              flush=True)
    if any(c is None for c in out):
        raise RuntimeError("internal: some lines were never corrected")
    return out


def _max_repeat_run(text, max_n=3):
    """Longest run of an immediately-repeated 1..max_n word phrase."""
    w = text.split()
    best = 1
    for n in range(1, max_n + 1):
        run = 1
        for i in range(n, len(w) - n + 1, n):
            run = run + 1 if w[i:i + n] == w[i - n:i] else 1
            best = max(best, run)
    return best


def is_degenerate(original, corrected):
    """True when generation collapsed into a repetition loop.

    Greedy decoding (the service runs NUM_BEAMS=1) occasionally locks onto a
    phrase and emits it until the length cap -- e.g. a 5-word garble came back
    as 'बारह सौ' x6. Measured at ~0.5% of lines. Correction is additive in the
    ingest path so a bad rewrite is harmless there, but a .txt export has no
    original alongside it, so we keep the original line instead.

    Guarded against false positives by requiring the repetition to be NEW:
    genuine repetition in the source (a presenter repeating a price) is left
    alone.
    """
    if len(corrected.split()) < 6:
        return False
    return (_max_repeat_run(corrected) >= 4
            and _max_repeat_run(corrected) > _max_repeat_run(original) + 1)


def process(path, out_dir, suffix, report):
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()

    # Index the transcript lines; everything else is passed through verbatim.
    parsed = {}
    for i, line in enumerate(lines):
        m = LINE_RE.match(line)
        if m and m.group(3).strip():
            parsed[i] = (m.group(1), m.group(2), m.group(3))

    base = os.path.basename(path)
    print(f"{base}: {len(parsed)} transcript lines of {len(lines)}")
    if not parsed:
        print("  nothing to correct")
        return 0

    idxs = list(parsed)
    corrected = correct_all([parsed[i][2] for i in idxs])

    changed, reverted = [], []
    for i, c in zip(idxs, corrected):
        start, end, orig = parsed[i]
        # Never let an empty generation blank a line.
        new = c.strip() if c and c.strip() else orig
        if is_degenerate(orig, new):
            reverted.append((i, new))
            new = orig
        lines[i] = f"{float(start):.2f} - {float(end):.2f}: {new}"
        if new != orig:
            changed.append((i, orig, new))

    stem = base[:-4] if base.endswith(".txt") else base
    out_path = os.path.join(out_dir, f"{stem}{suffix}.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  {len(changed)} line(s) changed -> {out_path}")
    if reverted:
        print(f"  {len(reverted)} line(s) kept as original (degenerate "
              f"repetition): {', '.join(str(i + 1) for i, _ in reverted)}")

    if report:
        diff_path = os.path.join(out_dir, f"{stem}{suffix}.diff.txt")
        with open(diff_path, "w", encoding="utf-8") as f:
            for i, orig, new in changed:
                f.write(f"--- line {i + 1}\n- {orig}\n+ {new}\n")
                for r in correct.diff_words(orig, new):
                    f.write(f"    [{r['word_index']}] "
                            f"{r['original_word']!r} -> {r['corrected_word']!r}\n")
                f.write("\n")
        print(f"  diff -> {diff_path}")
    return len(changed)


def main():
    args = parse_args()
    missing = [f for f in args.files if not os.path.isfile(f)]
    if missing:
        sys.exit("no such file(s): " + ", ".join(missing))

    check_service()
    os.makedirs(args.out_dir, exist_ok=True)
    total = sum(process(f, args.out_dir, args.suffix, args.report)
                for f in args.files)
    print(f"\ndone: {total} line(s) changed across {len(args.files)} file(s)")


if __name__ == "__main__":
    main()
