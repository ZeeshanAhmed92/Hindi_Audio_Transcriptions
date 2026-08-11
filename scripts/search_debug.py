#!/usr/bin/env python3
"""What a search term resolves to, spelling by spelling, with hit counts.

Answers the question that is otherwise guesswork when a search comes back
empty: which of a term's transliterated forms does the corpus actually
contain? Every spelling the resolver generates is printed with the number of
segments it matches as a whole word, grouped by script, so a miss is visibly
either "the spelling was never generated" or "it was generated and the corpus
does not use it" — two problems with different fixes.

Read-only: it resolves through the same code the search endpoint uses and
counts through the same FTS index, and writes nothing.

    python scripts/search_debug.py nhai "jyotir aditya scindia"
    python scripts/search_debug.py --min-score 80 --all sorendra
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import dashboard
import db
import search_resolve
import suggest


def hits(variant):
    fts = dashboard._fts_query([variant])
    if not fts:
        return 0
    row = db.query("SELECT COUNT(*) AS n FROM segments "
                   "WHERE tsv @@ to_tsquery('hindi_fts', %s)", [fts], one=True)
    return row["n"] if row else 0


BAND_NAME = {0: "exact", 1: "close", 2: "other"}


def report(term, min_score, show_all):
    print(f"\n=== {term!r}")
    t0 = time.time()
    plan = dashboard._plan_query(term)
    if plan.error:
        print(f"  query error: {plan.error}")
        return
    print(f"  leaves: {[t for t, _v in plan.positive]}"
          f"{'  NOT ' + str([t for t, _v in plan.negative]) if plan.negative else ''}")
    print(f"  translit source: {plan.source}")

    anchor = plan.positive[0][0] if len(plan.positive) == 1 else term
    variants = list(plan.variants)
    joins = dashboard._join_forms(anchor) if anchor.isascii() else []
    if joins:
        print(f"  joined re-spacings: {joins}")
    if anchor.isascii():
        extra = dashboard._acronym_spellings(anchor, min_score)
        if extra:
            print(f"  acronym index: {len(extra)} corpus spelling(s) "
                  f"{extra[:8]}")

    matched = [(v, hits(v)) for v in variants]
    matched = [(v, n) for v, n in matched if n]
    bands = dashboard._variant_bands(anchor, [v for v, _n in matched]) \
        if matched else {}

    print(f"  {len(variants)} spellings generated, {len(matched)} in the corpus"
          f"   ({time.time() - t0:.1f}s)")
    by_lang = {}
    for v, n in matched:
        by_lang.setdefault(suggest.script_lang(v) or "roman", []).append((v, n))
    for lang in sorted(by_lang, key=lambda l: -sum(n for _v, n in by_lang[l])):
        print(f"  {lang}:")
        for v, n in sorted(by_lang[lang], key=lambda x: -x[1]):
            print(f"      {n:6d}  {v}   [{BAND_NAME.get(bands.get(v), '?')}]")

    if show_all:
        missing = [v for v in variants if v not in {m for m, _n in matched}]
        print(f"  --- {len(missing)} generated but absent from the corpus")
        for v in missing:
            print(f"      {v}")

    if not matched:
        print("  TIER 3 (fuzzy fallback):")
        for fanchor, alang in dashboard._fuzzy_anchors(anchor, variants):
            cands, score = search_resolve.fuzzy_variants(fanchor, alang, min_score)
            keep = [(c, hits(c)) for c in cands]
            keep = [(c, n) for c, n in keep if n]
            print(f"      {alang:10s} anchor {fanchor}  score {score:.1f}  "
                  f"{keep or '—'}")
            if keep:
                break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("terms", nargs="+")
    ap.add_argument("--min-score", type=float, default=search_resolve.MIN_SCORE)
    ap.add_argument("--all", action="store_true",
                    help="also list spellings the corpus does not contain")
    ap.add_argument("--no-cache", action="store_true",
                    help="drop the in-process transliteration cache first")
    args = ap.parse_args()

    db.init_dashboard_db()
    if args.no_cache:
        import transliterate
        with transliterate._cache_lock:
            transliterate._cache.clear()
        dashboard._resolve_cache.clear()

    for term in args.terms:
        report(term, args.min_score, args.all)


if __name__ == "__main__":
    main()
