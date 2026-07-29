"""Ad-hoc keyword search over the whole corpus -> Excel report.

Answers "does keyword X appear anywhere, and in which channel/chunk?" for
words that are NOT in the `keywords` table. Nothing is alerted on and the DB
is opened read-only, so the live alerts pipeline is untouched.

Variants come from transliterate.variants_for (IndicXlit via translit_service
on :5004) and matching from matcher.match_text — the same two components the
dashboard's /api/dash/search uses, so a hit here is a hit the UI can reproduce.
Nothing about any particular keyword is baked in.

The run ABORTS if translit_service is down. Its ITRANS fallback produces
unmatchable garbage ("Bike rally" -> "Bइके रल्ल्य्"), which would silently
turn a real hit into a clean-looking "0 found" report.

Usage:  python3 tools/keyword_report.py "Ravinder" "Bike rally" "Tiranga"
"""
import argparse
import datetime as dt
import os
import sqlite3
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matcher        # noqa: E402
import transliterate  # noqa: E402

DB = os.environ.get("TRANSCRIPTION_DB_PATH", "./transcriptions.db")
CONTEXT_TOKENS = 4


def build_variants(keywords):
    """[(kid, keyword, [variant, ...])] straight from the transliterator."""
    out = []
    for kid, kw in enumerate(keywords, 1):
        vmap, source = transliterate.variants_for(kw)
        if source == "rule-based":
            sys.exit(
                f"translit_service (:5004) is down — '{kw}' fell back to "
                f"ITRANS, whose output does not match ASR text. Start it "
                f"with:\n  cd translit_service && "
                f"~/.pyenv/versions/translit/bin/python app.py")
        variants = list(dict.fromkeys(
            [kw] + [v for vl in vmap.values() for v in vl]))
        out.append((kid, kw, variants))
    return out


def hms(sec):
    if sec is None:
        return ""
    s = int(round(sec))
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def clock(air_time, offset_sec):
    """Wall-clock time of the hit = slot air time + offset into the file."""
    if not air_time or offset_sec is None:
        return ""
    try:
        base = dt.datetime.strptime(air_time, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return ""
    return (base + dt.timedelta(seconds=float(offset_sec))
            ).strftime("%Y-%m-%d %H:%M:%S")


def context(text, span):
    """+-CONTEXT_TOKENS words around the match, so the operator can tell a
    real hit from a same-spelling different name without opening the clip."""
    pos = text.find(span)
    if pos < 0:
        return span
    before = text[:pos].split()[-CONTEXT_TOKENS:]
    after = text[pos + len(span):].split()[:CONTEXT_TOKENS]
    return " ".join([*before, f"[{span}]", *after])


def scan(con, kwdefs):
    rows = con.execute("""
        SELECT s.id, s.seg_index, s.start_sec, s.end_sec, s.text,
               sl.id AS slot_id, sl.channel_slug, sl.date, sl.basename,
               sl.air_time, sl.language
          FROM segments s
          JOIN slots sl ON sl.id = s.slot_id
         ORDER BY sl.channel_slug, sl.date, sl.basename, s.seg_index
    """).fetchall()

    labels = {kid: kw for kid, kw, _ in kwdefs}
    # whole_word=False: matcher._find_span enforces a left word boundary
    # regardless (that is what keeps रविन्द off अरविन्द/Arvind), while the
    # open right side lets a stem cover inflections (तिरंग -> तिरंगा/तिरंगे).
    variant_rows = [(kid, "medium", v, False)
                    for kid, _, vs in kwdefs for v in vs]
    all_forms = {v.replace(" ", "") for _, _, vs in kwdefs for v in vs}

    out = []
    for r in rows:
        hits = matcher.match_text(r["text"], variant_rows,
                                  all_forms=all_forms, language=r["language"])
        for kid, (_sev, span, mtype) in hits.items():
            out.append({
                "Keyword": labels[kid],
                "Found as": span,
                "Match type": mtype,
                # Tiers 1-2 matched a real spelling of the word; tier 3 only
                # matched something within an edit-distance budget, which on
                # this corpus pulls in unrelated words (बिक्वाली "selling"
                # for "bike rally"). Sort them apart rather than mixing.
                "Confidence": "High" if mtype in ("exact", "phonetic")
                              else "Review",
                "Context": context(r["text"], span),
                "Channel": r["channel_slug"],
                "Date": r["date"],
                "Slot (hour)": r["basename"],
                "Chunk #": r["seg_index"],
                "Chunk start": hms(r["start_sec"]),
                "Chunk end": hms(r["end_sec"]),
                "Start (sec)": round(r["start_sec"], 2),
                "Clock time": clock(r["air_time"], r["start_sec"]),
                "Transcript (full chunk)": r["text"],
                "Slot ID": r["slot_id"],
                "Segment ID": r["id"],
            })
    return out, len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("keywords", nargs="+")
    ap.add_argument("-o", "--out", default="keyword_report.xlsx")
    args = ap.parse_args()

    kwdefs = build_variants(args.keywords)
    for _, kw, vs in kwdefs:
        print(f"{kw!r}: {len(vs)} variants -> {vs[1:6]} ...")

    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    hits, n_chunks = scan(con, kwdefs)
    corpus = con.execute("""SELECT COUNT(DISTINCT channel_slug) c,
                                   MIN(date) a, MAX(date) b FROM slots""").fetchone()
    con.close()

    import pandas as pd
    df = pd.DataFrame(hits)
    if not df.empty:
        df = df.sort_values(["Keyword", "Confidence", "Channel", "Date",
                             "Slot (hour)", "Chunk #"]).reset_index(drop=True)

    # One row per keyword INCLUDING zero-hit ones — "searched and not found"
    # is the answer the report has to be able to give.
    hi = df[df.Confidence == "High"] if not df.empty else df
    found = hi.groupby("Keyword").size().to_dict() if not hi.empty else {}
    chans = (hi.groupby("Keyword")["Channel"].nunique().to_dict()
             if not hi.empty else {})
    review = (df[df.Confidence == "Review"].groupby("Keyword").size().to_dict()
              if not df.empty else {})
    overview = pd.DataFrame([{
        "Keyword": kw,
        "Found?": "YES" if found.get(kw) else "NO",
        "Chunks (high conf)": found.get(kw, 0),
        "Channels": chans.get(kw, 0),
        "Fuzzy (needs review)": review.get(kw, 0),
        "Variants searched": len(vs),
    } for _, kw, vs in kwdefs])

    # High-confidence only: a channel breakdown that silently counted fuzzy
    # noise would read as a real hit count.
    by_chan = (hi.groupby(["Keyword", "Channel"]).size()
                 .reset_index(name="Chunks (high conf)")
                 .sort_values(["Keyword", "Chunks (high conf)"],
                              ascending=[True, False])
               if not hi.empty else pd.DataFrame())

    with pd.ExcelWriter(args.out, engine="openpyxl") as xl:
        overview.to_excel(xl, sheet_name="Overview", index=False)
        (df if not df.empty else pd.DataFrame(columns=["Keyword"])
         ).to_excel(xl, sheet_name="All matches", index=False)
        by_chan.to_excel(xl, sheet_name="By channel", index=False)
        for _, kw, _ in kwdefs:
            sub = df[df["Keyword"] == kw] if not df.empty else pd.DataFrame()
            sub.to_excel(xl, sheet_name=kw[:31], index=False)
        widths = [16, 16, 11, 11, 60, 16, 11, 11, 9, 11, 11, 11, 20, 95, 9, 11]
        for ws in xl.book.worksheets:
            for i, w in enumerate(widths):
                ws.column_dimensions[chr(65 + i)].width = w
            ws.freeze_panes = "A2"

    print(f"\ncorpus: {n_chunks} chunks, {corpus['c']} channels, "
          f"{corpus['a']}-{corpus['b']}")
    print(overview.to_string(index=False))
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
