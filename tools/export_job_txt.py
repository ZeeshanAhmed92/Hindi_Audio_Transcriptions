#!/usr/bin/env python
"""Export a queue job's transcripts to .txt files.

Queue jobs store their text in the `segments` table, not on disk — only the
deprecated /transcribe path ever wrote .txt. This reproduces that file format
for a job, so a finished job can be handed to someone who wants files.

A job owns no segments directly: the join is job_slots -> slots -> segments,
and a slot can belong to several jobs (see db.py), so exporting by job_id is
the only way to get exactly the slots that job covered.

Output is one file per slot, named the way the legacy path named them
(<channel>_<date>_<basename>.txt), plus a combined _all.txt in slot order.
Lines are "START - END: text" with seconds to 2dp, matching app.py.

  tools/export_job_txt.py <job_id>
  tools/export_job_txt.py <job_id> --out-dir /tmp/handoff
  tools/export_job_txt.py <job_id> --corrected     # prefer corrected text
  tools/export_job_txt.py <job_id> --no-combined

Run it from the repo root with the dashboard venv:
  ~/.pyenv/versions/3.10.12/envs/hindi_transcription/bin/python tools/export_job_txt.py <job_id>
"""
import argparse
import json
import os
import sqlite3
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

DB_PATH = os.environ.get("TRANSCRIPTION_DB_PATH",
                         os.path.join(ROOT, "transcriptions.db"))
BASE_PATH = os.environ.get("TRANSCRIPTION_BASE_PATH",
                           os.path.join(ROOT, "transcription_data"))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("job_id")
    p.add_argument("--out-dir", help="default: transcription_data/exports/<job_id>")
    # corrected_text is NULL for every segment no correction ever touched, so
    # a plain read of that column would blank most of the transcript; COALESCE
    # either way.
    p.add_argument("--corrected", action="store_true",
                   help="prefer corrected_text where present (default: raw text)")
    p.add_argument("--no-combined", action="store_true",
                   help="skip the single _all.txt")
    return p.parse_args()


def fmt_line(start, end, text):
    return f"{start:.2f} - {end:.2f}: {text}\n"


def main():
    args = parse_args()
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row

    job = con.execute("SELECT * FROM queue_jobs WHERE job_id = ?",
                      (args.job_id,)).fetchone()
    if job is None:
        sys.exit(f"no queue job {args.job_id} in {DB_PATH}")

    slots = con.execute(
        """SELECT s.id, s.channel_slug, s.date, s.basename, s.air_time,
                  s.status, s.duration_sec
           FROM job_slots js JOIN slots s ON s.id = js.slot_id
           WHERE js.job_id = ?
           ORDER BY s.channel_slug, s.date, s.basename""",
        (args.job_id,)).fetchall()

    out_dir = args.out_dir or os.path.join(BASE_PATH, "exports", args.job_id)
    os.makedirs(out_dir, exist_ok=True)

    col = "COALESCE(corrected_text, text)" if args.corrected else "text"
    written, empty, total_segs = [], [], 0
    combined = []

    for slot in slots:
        segs = con.execute(
            f"""SELECT seg_index, start_sec, end_sec, {col} AS text
                FROM segments WHERE slot_id = ? ORDER BY seg_index""",
            (slot["id"],)).fetchall()

        name = f"{slot['channel_slug']}_{slot['date']}_{slot['basename']}.txt"
        path = os.path.join(out_dir, name)
        with open(path, "w", encoding="utf-8") as f:
            for s in segs:
                f.write(fmt_line(s["start_sec"], s["end_sec"], s["text"]))

        total_segs += len(segs)
        (written if segs else empty).append(name)

        if not args.no_combined:
            combined.append(f"===== {slot['channel_slug']} {slot['date']} "
                            f"{slot['basename']} (slot {slot['id']}, "
                            f"{slot['status']}, {len(segs)} segments) =====\n")
            combined.extend(fmt_line(s["start_sec"], s["end_sec"], s["text"])
                            for s in segs)
            combined.append("\n")

    if not args.no_combined:
        with open(os.path.join(out_dir, "_all.txt"), "w", encoding="utf-8") as f:
            f.writelines(combined)

    # A manifest so the export is self-describing once it leaves the repo.
    with open(os.path.join(out_dir, "_manifest.json"), "w", encoding="utf-8") as f:
        json.dump({
            "job_id": job["job_id"], "label": job["label"],
            "language": job["language"], "spec": json.loads(job["spec"] or "{}"),
            "status": job["status"], "finished_at": job["finished_at"],
            "slots": len(slots), "segments": total_segs,
            "source_column": "corrected_text|text" if args.corrected else "text",
            "files": [f"{s['channel_slug']}_{s['date']}_{s['basename']}.txt"
                      for s in slots],
        }, f, ensure_ascii=False, indent=2)

    print(f"{job['label']} [{job['status']}]")
    print(f"{len(slots)} slots, {total_segs} segments -> {out_dir}")
    if empty:
        print(f"{len(empty)} slot(s) produced an empty file: {', '.join(empty)}")


if __name__ == "__main__":
    main()
