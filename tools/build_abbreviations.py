#!/usr/bin/env python
"""Abbreviation -> full forms for the word search, from the approved sheet.

Reads the rows marked Approve = Yes in the approval sheet
(abbreviations_3000_for_approval_*.xlsx; No and blank rows are left out) and
writes search_lists/abbreviations.json, which hybrid_search loads (and reloads
when the file changes). A search-only list: not the word bank (user,
2026-10-02: "i dont want to use word bank anymore in future").

Each row searches what the sheet showed and counted for it:
  - the English full form, and the shorter form it "also searches"
    (Supreme Court of India -> Supreme Court);
  - the full form in Hindi script: every transliteration of each word
    (प्राइम / प्राईम मिनिस्टर), as the sheet counted it;
  - the translations in every language column, minus the ones the row's
    Notes say were dropped (a translation shared with another meaning, or one
    read by hand as wrong: VT -> वीडियो, Ltd -> सीमित);
  - the Hindi override, if the row has one.
Never the abbreviation translated: the translator gives it ONE meaning
unasked (MP -> सांसद) or a wrong one (AAP -> AIADMK).

The direction column decides the reverse: "Both ways" rows let the full form
find the abbreviation's letters too; "One way" rows (CM also means
centimeter; IT is also a word) do not.

Needs the transliteration service (:5004). Run with an environment that has
openpyxl:

  ~/.pyenv/versions/hindi_transcription/bin/python tools/build_abbreviations.py \
      ~/Downloads/abbreviations_3000_for_approval_2026-10-05.xlsx
"""
import argparse
import json
import os
import re
import sys
import time
import unicodedata
from datetime import datetime

import openpyxl
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "search_lists", "abbreviations.json")
TRANSLIT_URL = os.environ.get("TRANSLIT_SERVICE_URL", "http://127.0.0.1:5004").rstrip("/")
TRANSLIT_TOPK = int(os.environ.get("HSEARCH_TRANSLIT_TOPK", "5"))
_TOKEN = re.compile(r"[\wऀ-෿‌‍]+")          # hybrid_search._TOKEN
LANGS = {"Hindi": "hindi", "Marathi": "marathi", "Gujarati": "gujarati", "Punjabi": "punjabi",
         "Telugu": "telugu", "Kannada": "kannada", "Tamil": "tamil", "Bengali": "bengali", "Odia": "odia"}
_DROPPED = re.compile(r"(?:^|; )(" + "|".join(LANGS) + r") ([^;]+?) dropped:")


def norm(s):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(s or ""))).strip()


def words(text):
    """The tsvector lexemes of a form, in order: Latin lowercased."""
    text = norm(text)
    return [t.lower() if t.isascii() else t for t in _TOKEN.findall(text)]


_XL = {}


def translit_hindi(word):
    """Hindi spellings of one English word (no split readings), as search asks for them."""
    if word not in _XL:
        r = requests.get(TRANSLIT_URL + "/transliterate", timeout=60,
                         params={"word": word, "topk": TRANSLIT_TOPK, "langs": "hindi"})
        r.raise_for_status()
        _XL[word] = [norm(c) for c in (r.json() or {}).get("hindi") or [] if c and " " not in c.strip()]
    return _XL[word]


def english_words(text):
    """A form's words without a leading "the" when two or more are left: the
    channels say "Times of India" as often as "The Times of India"."""
    ws = words(text)
    return ws[1:] if len(ws) > 2 and ws[0] == "the" else ws


# The transliterator spells "the" थे / थी -- Hindi "was / were" -- so "Chief of the
# Army Staff" came out चीफ ऑफ थे आर्मी, which no channel says (they say द).
THE = ["द", "दि", "दी"]


def deva_groups(text):
    """Every word of an English full form in Hindi script, each with all its
    spellings: [["चीफ"], ["मिनिस्टर", "मिनीस्टर"]]. None if a word has none."""
    out = []
    for t in english_words(text):
        cands = THE if t == "the" else translit_hindi(t) if re.fullmatch(r"[a-z]+", t) else [t]
        cands = list(dict.fromkeys(c for c in cands if c))
        if not cands:
            return None
        out.append(cands)
    return out or None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sheet", help="the approval sheet (.xlsx)")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    t0 = time.time()

    ws = openpyxl.load_workbook(args.sheet, read_only=True, data_only=True)["Abbreviations"]
    rows = ws.iter_rows(values_only=True)
    head = [norm(h) for h in next(rows)]

    def col(prefix):
        hits = [i for i, h in enumerate(head) if h.startswith(prefix)]
        if not hits:
            sys.exit(f"no column starting {prefix!r} in {args.sheet}")
        return hits[0]

    c_ok, c_abbr, c_full = col("Approve"), col("Abbreviation"), col("Full form (English")
    c_short, c_dir, c_notes = col("Also searches"), col("Does the full form"), col("Notes")
    c_over = col("Hindi override")
    c_tr = {LANGS[h.split()[0]]: i for i, h in enumerate(head)
            if h.endswith("translation") and h.split()[0] in LANGS}

    entries, seen, tally = [], set(), {"yes": 0, "no": 0, "blank": 0}
    for r in rows:
        ok = norm(r[c_ok]).lower()
        abbr, full = norm(r[c_abbr]), norm(r[c_full])
        if not abbr or not full:
            continue
        if ok != "yes":
            tally["no" if ok == "no" else "blank"] += 1
            continue
        tally["yes"] += 1
        short = norm(r[c_short])
        dropped = {(LANGS[l], norm(f)) for l, f in _DROPPED.findall(norm(r[c_notes]))}
        forms = []

        def add(kind, lang, text, groups):
            if groups and (kind, tuple(map(tuple, groups))) not in {(f["kind"], tuple(map(tuple, f["words"]))) for f in forms}:
                forms.append({"kind": kind, "lang": lang, "text": text, "words": groups})

        over = norm(r[c_over])
        if over:
            add("override", "hindi", over, [[w] for w in words(over)])
        for lang, i in c_tr.items():
            for f in (norm(x) for x in norm(r[i]).split(" / ")):
                if f and (lang, f) not in dropped:
                    add("translation", lang, f, [[w] for w in words(f)])
        for text in [full] + ([short] if short else []):
            g = deva_groups(text)
            if g:
                add("transliteration", "hindi", " ".join(x[0] for x in g), g)
            add("english", "english", text, [[w] for w in english_words(text)])
        key = (abbr, full.lower())
        if key in seen:
            continue
        seen.add(key)
        entries.append({"abbr": abbr, "full": full, "short": short,
                        "both_ways": norm(r[c_dir]).lower().startswith("both ways"), "forms": forms})

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump({"built": datetime.now().isoformat(timespec="seconds"),
                   "source": os.path.basename(args.sheet), "approved": tally["yes"],
                   "left_out": {"no": tally["no"], "blank": tally["blank"]},
                   "entries": entries}, fh, ensure_ascii=False, separators=(",", ":"))
    os.replace(tmp, args.out)
    print(f"{len(entries)} abbreviations' full forms -> {args.out} "
          f"(Yes {tally['yes']}, left out No {tally['no']} + blank {tally['blank']}; "
          f"both ways {sum(e['both_ways'] for e in entries)}; "
          f"{sum(len(e['forms']) for e in entries)} forms; {time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
