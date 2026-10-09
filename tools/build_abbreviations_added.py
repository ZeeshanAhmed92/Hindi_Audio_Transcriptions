#!/usr/bin/env python
"""Full forms of the approved abbreviations in the languages search added on
2026-10-09 (Bengali, Assamese, Odia, Malayalam) -> search_lists/abbreviations_added.json.

The approved list (abbreviations.json, built by build_abbreviations.py from the
approval sheet's Yes rows) holds each full form in the languages the sheet had
columns for. This adds the same two kinds of form for the new languages, made
the way the sheet made them, and leaves the approved file untouched:
  - the translation (the sheet's "<language> translation" columns);
  - every transliteration of each English word (the sheet's "Full form in Hindi
    script" column, in each new script): ইন্ডিয়া মোবাইল কংগ্রেস, the way the
    regional channels mostly say a full form.
Shared translations are settled as the sheet settled them: when rows with
different meanings got the same translation it is kept only for the row whose
Hindi it clearly sounds like (best >= 0.5, ahead by >= 0.16 -- every kept row on
the sheet's "Shared translations" tab cleared that, every dropped one did not),
kept for all when their Hindi is the same (same meaning), else dropped for all.
Never the abbreviation translated, only its full form.

Needs the transliteration (:5004) and translation (:5008, with `langs`)
services. Resumable: answers are cached in search_lists/.abbreviations_added_cache.json.

  ~/.pyenv/versions/intelli_search/bin/python tools/build_abbreviations_added.py
"""
import collections
import json
import os
import re
import sys
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import phoneme  # noqa: E402

SRC = os.path.join(ROOT, "search_lists", "abbreviations.json")
OUT = os.path.join(ROOT, "search_lists", "abbreviations_added.json")
CACHE = os.path.join(ROOT, "search_lists", ".abbreviations_added_cache.json")
# full forms most said first (the approval sheet's counts), so a long run is
# useful early; the file is rewritten every WRITE_EVERY translations
PRIORITY = os.path.join(ROOT, "search_lists", ".abbreviations_added_priority.json")
WRITE_EVERY = 200
TRANSLIT_URL = os.environ.get("TRANSLIT_SERVICE_URL", "http://127.0.0.1:5004").rstrip("/")
TRANSLATE_URL = os.environ.get("TRANSLATE_SERVICE_URL", "http://127.0.0.1:5008").rstrip("/")
TRANSLIT_TOPK = int(os.environ.get("HSEARCH_TRANSLIT_TOPK", "5"))
LANGS = ["bengali", "assamese", "odia", "malayalam"]
SHARED_KEEP, SHARED_MARGIN = 0.5, 0.16
_TOKEN = re.compile(r"[\wऀ-෿‌‍]+")          # hybrid_search._TOKEN


def norm(s):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(s or ""))).strip()


def words(text):
    return [t.lower() if t.isascii() else t for t in _TOKEN.findall(norm(text))]


# Letters with a nukta are written two ways, and the archive is not consistent:
# Odia ମୁଖ୍ୟମନ୍ତ୍ରୀ is the single ୟ (158 segments) while the translator writes
# ଯ଼, which matches nothing; Bengali য় is mostly the two characters. NFC does not
# settle it (these letters are composition exclusions), so every word carries both.
_NUKTA = {"\u09dc": "\u09a1\u09bc", "\u09dd": "\u09a2\u09bc", "\u09df": "\u09af\u09bc",
          "\u0b5c": "\u0b21\u0b3c", "\u0b5d": "\u0b22\u0b3c", "\u0b5f": "\u0b2f\u0b3c"}


def nukta_variants(w):
    """[w, ...] with every nukta letter in the joined and in the split form."""
    split = w
    for one, two in _NUKTA.items():
        split = split.replace(one, two)
    joined = split
    for one, two in _NUKTA.items():
        joined = joined.replace(two, one)
    return list(dict.fromkeys([w, joined, split]))


def english_words(text):
    """A full form's words without a leading "the" when two or more are left
    (build_abbreviations.english_words)."""
    ws = words(text)
    return ws[1:] if len(ws) > 2 and ws[0] == "the" else ws


class Cache:
    def __init__(self):
        try:
            with open(CACHE, encoding="utf-8") as fh:
                self.d = json.load(fh)
        except (OSError, ValueError):
            self.d = {"translate": {}, "translit": {}}
        self.n = 0
        self.lock = threading.Lock()

    def save(self, force=False):
        with self.lock:
            self.n += 1
            if force or self.n % 25 == 0:
                tmp = CACHE + ".tmp"
                with open(tmp, "w", encoding="utf-8") as fh:
                    json.dump(self.d, fh, ensure_ascii=False)
                os.replace(tmp, CACHE)


def translate(cache, text):
    if text not in cache.d["translate"]:
        r = requests.get(TRANSLATE_URL + "/translate", timeout=300,
                         params={"word": text, "langs": ",".join(LANGS)})
        r.raise_for_status()
        got = {l: [norm(f) for f in (v or []) if norm(f)] for l, v in (r.json() or {}).items()}
        with cache.lock:
            cache.d["translate"][text] = got
        cache.save()
    return cache.d["translate"][text]


def translit(cache, word):
    if word not in cache.d["translit"]:
        # split=0, initialisms=0: one beam per language (0.8 s for the four, not
        # 7) -- split readings carry a space and are left out below anyway
        r = requests.get(TRANSLIT_URL + "/transliterate", timeout=120,
                         params={"word": word, "topk": TRANSLIT_TOPK, "langs": ",".join(LANGS),
                                 "split": "0", "initialisms": "0"})
        r.raise_for_status()
        got = {l: [norm(c) for c in (v or []) if c and " " not in c.strip()] for l, v in (r.json() or {}).items()}
        with cache.lock:
            cache.d["translit"][word] = got
        cache.save()
    return cache.d["translit"][word]


def hindi_of(entry):
    """The row's Hindi: its override when it has one, else its Hindi translation."""
    by_kind = {(f["kind"], f["lang"]): f["text"] for f in entry["forms"]}
    return by_kind.get(("override", "hindi")) or by_kind.get(("translation", "hindi"))


def main():
    t0 = time.time()
    src = json.load(open(SRC, encoding="utf-8"))
    entries = src["entries"]
    cache = Cache()
    fulls = sorted({e["full"] for e in entries})
    wordset = sorted({w for f in fulls for w in english_words(f) if re.fullmatch(r"[a-z]+", w)})
    print(f"{len(entries)} approved entries, {len(fulls)} full forms, {len(wordset)} English words", flush=True)

    # Both services are serial and serve live search: one request at a time each
    # (a live call waits behind at most one), the two side by side.
    def run_translit():
        todo = [w for w in wordset if w not in cache.d["translit"]]
        for i, w in enumerate(todo, 1):
            translit(cache, w)
            if i % 200 == 0:
                print(f"  transliterated {i}/{len(todo)} ({time.time() - t0:.0f} s)", flush=True)

    def run_translate():
        try:
            order = json.load(open(PRIORITY, encoding="utf-8"))
        except (OSError, ValueError):
            order = []
        rank = {f: i for i, f in enumerate(order)}
        todo = sorted((f for f in fulls if f not in cache.d["translate"]), key=lambda f: (rank.get(f, len(rank)), f))
        for i, f in enumerate(todo, 1):
            translate(cache, f)
            if i % WRITE_EVERY == 0:
                print(f"  translated {i}/{len(todo)} ({time.time() - t0:.0f} s)", flush=True)
                write_output(entries, cache, t0)

    with ThreadPoolExecutor(2) as ex:
        for fut in [ex.submit(run_translit), ex.submit(run_translate)]:
            fut.result()
    cache.save(force=True)
    write_output(entries, cache, t0)


def write_output(entries, cache, t0):
    """abbreviations_added.json from what the cache holds now (search reloads it
    when it changes); shared translations settled over every row translated so far."""
    with cache.lock:
        tr_all = dict(cache.d["translate"])
        xl_all = dict(cache.d["translit"])

    # translations per language -> the rows that got each one
    got = collections.defaultdict(list)          # (lang, text) -> [entry index]
    for k, e in enumerate(entries):
        tr = tr_all.get(e["full"]) or {}
        for lang in LANGS:
            text = (tr.get(lang) or [""])[0]
            if text and words(text):
                got[(lang, text)].append(k)
    keep, shared = {}, []
    for (lang, text), ks in got.items():
        meanings = {entries[k]["full"].lower() for k in ks}
        if len(meanings) <= 1:
            for k in ks:
                keep[(k, lang)] = text
            continue
        hindi = {k: hindi_of(entries[k]) for k in ks}
        if len({h for h in hindi.values() if h}) == 1:
            for k in ks:
                keep[(k, lang)] = text
            shared.append({"lang": lang, "text": text, "rows": [entries[k]["abbr"] for k in ks],
                           "done": "Same meaning (same Hindi)"})
            continue
        tph = phoneme.phones(text)
        sc = sorted(((phoneme.score(phoneme.phones(h), tph) if h and tph else 0.0, k) for k, h in hindi.items()),
                    reverse=True)
        best, second = sc[0][0], (sc[1][0] if len(sc) > 1 else 0.0)
        if best >= SHARED_KEEP and best - second >= SHARED_MARGIN:
            keep[(sc[0][1], lang)] = text
            done = f"Kept for {entries[sc[0][1]]['abbr']} only: sounds like its Hindi {hindi[sc[0][1]]} ({best:.2f} vs {second:.2f})"
        else:
            done = f"Dropped for all: no row clearly sounds like it ({best:.2f} vs {second:.2f})"
        shared.append({"lang": lang, "text": text, "rows": [entries[k]["abbr"] for k in ks], "done": done})

    out_entries, n_forms = [], collections.Counter()
    for k, e in enumerate(entries):
        forms = []
        ews = english_words(e["full"])
        for lang in LANGS:
            if (k, lang) in keep:
                text = keep[(k, lang)]
                forms.append({"kind": "translation", "lang": lang, "text": text,
                              "words": [nukta_variants(w) for w in words(text)]})
                n_forms[(lang, "translation")] += 1
            groups = []
            for w in ews:
                cands = (xl_all.get(w) or {}).get(lang) or [] if re.fullmatch(r"[a-z]+", w) else [w]
                if len(ews) == 1:
                    # one word has no neighbour to anchor it: only the top spelling
                    # (Ether's Odia 2nd spelling ଏଥର is "this time", 138 rows)
                    cands = cands[:1]
                if not cands:
                    groups = []
                    break
                groups.append(list(dict.fromkeys(v for c in cands for v in nukta_variants(c))))
            if groups:
                forms.append({"kind": "transliteration", "lang": lang, "text": " ".join(g[0] for g in groups),
                              "words": groups})
                n_forms[(lang, "transliteration")] += 1
        if forms:
            out_entries.append({"abbr": e["abbr"], "full": e["full"], "forms": forms})
    out = {"built": datetime.now().isoformat(timespec="seconds"), "source": os.path.basename(SRC) + " (approved rows)",
           "languages": LANGS, "entries": out_entries, "shared_translations": shared}
    tmp = OUT + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    os.replace(tmp, OUT)
    print(f"{OUT}: {len(out_entries)} entries; forms {dict(n_forms)}; shared translations {len(shared)} "
          f"({sum(1 for s in shared if s['done'].startswith('Dropped'))} dropped for all) in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
