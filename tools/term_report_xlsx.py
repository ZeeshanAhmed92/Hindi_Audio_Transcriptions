#!/usr/bin/env python
"""Where does a roman search term actually occur? An .xlsx of every hit.

Expands each term through all THREE variant sources — transliteration (how it
sounds), translation (what it means) and IndoWordNet synonyms (what else it is
called) — finds every segment containing any of them, and writes a workbook
showing which channel said it, when, and which variant matched.

The `Source` column is the point of the report. It separates the hits
transliteration alone would have found from the ones only translation or a
synonym reaches, which is the difference those sources exist to make visible —
and on this corpus the synonym column is routinely the largest.

  tools/term_report_xlsx.py flood
  tools/term_report_xlsx.py profit rain weather      # one workbook, Term column
  tools/term_report_xlsx.py "prime minister" --out /tmp/pm.xlsx
  tools/term_report_xlsx.py flood --langs hindi,tamil

Matching is phrase-level through the same tsvector the dashboard searches
(`phraseto_tsquery` over `fts_norm`), so a hit here is a hit there — this is a
report ABOUT search, not a second implementation of it.

Needs TRANSLATE_VARIANTS=1 (set automatically) and both services up; with
:5008 down it degrades to transliteration-only and says so.
"""
import argparse
import datetime as dt
import os
import sys

os.environ["TRANSLATE_VARIANTS"] = "1"

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import db                # noqa: E402
import synonyms          # noqa: E402
import translate         # noqa: E402
import transliterate     # noqa: E402

SHEET_MATCHES = "Matches"
SHEET_CHANNELS = "By channel"
SHEET_VARIANTS = "Variants"


def _variants_by_source(term):
    """{lang: {variant: 'transliteration'|'translation'|'synonym'}}.

    The three stages are recomputed separately rather than diffed against the
    merged list, because translation and synonym both arrive through
    variants_for and a two-way diff would file every synonym under
    "translation" — hiding the source that, on this corpus, contributes most.
    """
    translate.ENABLED = False
    transliterate._cache.clear(); translate._cache.clear()
    base, _ = transliterate.variants_for(term)

    translate.ENABLED = True
    transliterate._cache.clear(); translate._cache.clear()
    full, src = transliterate.variants_for(term)

    raw = translate.variants_for(term)
    tr_only = transliterate._postprocess(raw) if raw else {}
    syn_only = transliterate._postprocess(synonyms.expand(raw)) if raw else {}

    out = {}
    for lang, variants in full.items():
        beam = set(base.get(lang, []))
        trans = set(tr_only.get(lang, []))
        syn = set(syn_only.get(lang, []))
        marked = {}
        for v in variants:
            if not v:
                continue
            if v in beam:
                marked[v] = "transliteration"
            elif v in trans:
                marked[v] = "translation"
            elif v in syn:
                marked[v] = "synonym"
            else:
                marked[v] = "derived"
        out[lang] = marked
    return out, src


def _with_literal(by_lang, term, langs):
    """Add the term AS TYPED to every language.

    Variant expansion only ever produces Indic script, so without this the
    report never searches the roman term itself — and English transcripts are
    written in roman. A "flood" report silently omitted all 350 English
    segments containing the literal word while listing 7,339 Hindi ones.

    This mirrors the dashboard, whose first search tier is the term exactly as
    the operator typed it; the variants are what tiers 2 and 3 add.
    """
    for lang in langs:
        by_lang.setdefault(lang, {}).setdefault(term, "as typed")
    return by_lang


def _languages():
    rows = db.query("SELECT DISTINCT language FROM slots WHERE language IS NOT NULL")
    return [r["language"] for r in rows]


def _clock(air_time, start_sec):
    """Wall-clock time of a segment: the slot's air time plus its offset."""
    if not air_time:
        return ""
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            base = dt.datetime.strptime(str(air_time)[:19], fmt)
        except ValueError:
            continue
        return (base + dt.timedelta(seconds=float(start_sec or 0))) \
            .strftime("%Y-%m-%d %H:%M:%S")
    return str(air_time)


def _hms(sec):
    sec = int(float(sec or 0))
    return f"{sec // 3600:02d}:{(sec % 3600) // 60:02d}:{sec % 60:02d}"


def collect(term, langs):
    by_lang, src = _variants_by_source(term)
    by_lang = _with_literal(by_lang, term, langs)
    segs = {}           # segment id -> row
    variant_counts = []

    for lang in langs:
        for variant, source in by_lang.get(lang, {}).items():
            rows = db.query(
                """SELECT s.id, s.start_sec, s.end_sec, s.text, s.seg_index,
                          sl.channel_slug, sl.air_time, sl.date, sl.language
                     FROM segments s JOIN slots sl ON sl.id = s.slot_id
                    WHERE sl.language = %s
                      AND s.tsv @@ phraseto_tsquery('hindi_fts', fts_norm(%s))""",
                (lang, variant))
            rows = list(rows)
            if rows:
                variant_counts.append((lang, variant, source, len(rows)))
            for r in rows:
                cur = segs.setdefault(r["id"], {
                    "channel": r["channel_slug"], "language": r["language"],
                    "date": r["date"], "air_time": r["air_time"],
                    "seg_index": r["seg_index"],
                    "start_sec": r["start_sec"], "end_sec": r["end_sec"],
                    "text": r["text"], "variants": [], "sources": set(),
                })
                cur["variants"].append(variant)
                cur["sources"].add(source)
    return segs, variant_counts, src


def write_xlsx(path, term, segs, variant_counts, src, multi=False):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    head = Font(bold=True)

    ws = wb.active
    ws.title = SHEET_MATCHES
    cols = (["Term"] if multi else []) + [
        "Channel", "Language", "Date", "Air time", "Clock time",
        "Start (s)", "End (s)", "Start (h:m:s)", "Duration (s)",
        "Matched variant(s)", "Source", "Segment text"]
    ws.append(cols)
    for c in ws[1]:
        c.font = head

    def sort_key(r):
        return (r.get("term", ""), r["channel"] or "",
                str(r["air_time"] or ""), float(r["start_sec"] or 0))

    for r in sorted(segs.values(), key=sort_key):
        sources = sorted(r["sources"])
        ws.append(([r.get("term", "")] if multi else []) + [
            r["channel"], r["language"], str(r["date"] or ""),
            str(r["air_time"] or ""), _clock(r["air_time"], r["start_sec"]),
            round(float(r["start_sec"] or 0), 2),
            round(float(r["end_sec"] or 0), 2),
            _hms(r["start_sec"]),
            round(float(r["end_sec"] or 0) - float(r["start_sec"] or 0), 2),
            ", ".join(dict.fromkeys(r["variants"])),
            "+".join(sources),
            r["text"],
        ])

    ws2 = wb.create_sheet(SHEET_CHANNELS)
    ws2.append((["Term"] if multi else []) + [
        "Channel", "Language", "Segments",
        "Transliteration", "Translation", "Synonym"])
    for c in ws2[1]:
        c.font = head
    agg = {}
    for r in segs.values():
        k = (r.get("term", ""), r["channel"], r["language"])
        a = agg.setdefault(k, [0, 0, 0, 0])
        a[0] += 1
        srcs = r["sources"]
        a[1] += 1 if "transliteration" in srcs else 0
        a[2] += 1 if "translation" in srcs else 0
        a[3] += 1 if "synonym" in srcs else 0
    for (tm, ch, lang), a in sorted(agg.items(), key=lambda kv: -kv[1][0]):
        ws2.append(([tm] if multi else []) + [ch, lang, a[0], a[1], a[2], a[3]])

    ws3 = wb.create_sheet(SHEET_VARIANTS)
    ws3.append((["Term"] if multi else []) + [
        "Language", "Variant", "Source", "Segments"])
    for c in ws3[1]:
        c.font = head
    for row in sorted(variant_counts, key=lambda t: (t[0], t[1], -t[-1])):
        ws3.append(list(row) if multi else list(row))

    for sheet in (ws, ws2, ws3):
        for i, _ in enumerate(sheet[1], start=1):
            letter = get_column_letter(i)
            width = max((len(str(c.value)) for c in sheet[letter]
                         if c.value is not None), default=10)
            sheet.column_dimensions[letter].width = min(max(width + 2, 10), 60)
        sheet.freeze_panes = "A2"
    for row in ws.iter_rows(min_row=2, min_col=12, max_col=12):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")

    wb.save(path)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("term", nargs="+",
                   help="one or more terms; several go into ONE workbook, "
                        "each sheet carrying a Term column")
    p.add_argument("--out")
    p.add_argument("--langs", help="comma-separated; default: every language "
                                   "that has slots")
    args = p.parse_args()

    langs = ([l.strip() for l in args.langs.split(",") if l.strip()]
             if args.langs else _languages())
    terms = args.term
    stem = (terms[0].replace(" ", "_") if len(terms) == 1
            else f"{len(terms)}_terms")
    out = args.out or os.path.join(
        ROOT, "transcription_data", "exports", f"term_{stem}.xlsx")
    os.makedirs(os.path.dirname(out), exist_ok=True)

    all_segs, all_counts, src = {}, [], "indicxlit"
    for term in terms:
        segs, counts, s = collect(term, langs)
        for r in segs.values():
            r["term"] = term
        # Keyed by (term, segment): one segment can legitimately answer two
        # different searches, and collapsing those would undercount both.
        all_segs.update({(term, sid): r for sid, r in segs.items()})
        all_counts.extend((term,) + c for c in counts)
        src = s
        print(f"  {term:20} {len(segs):6} segments, "
              f"{len(counts)} variants with hits")

    write_xlsx(out, ", ".join(terms), all_segs, all_counts, src, multi=True)
    print(f"languages : {', '.join(langs)}")
    print(f"segments  : {len(all_segs)} rows across {len(terms)} term(s)")
    print(f"written   : {out}")


if __name__ == "__main__":
    main()
