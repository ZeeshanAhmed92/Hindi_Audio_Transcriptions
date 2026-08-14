#!/usr/bin/env python
"""Does TRANSLATE_VARIANTS=1 earn its place? Score it against the corpus.

The question a variant source has to answer is not "are these good
translations" but "does the corpus CONTAIN them" — a perfect translation of a
word no anchor ever said is worth nothing, and a clumsy one that happens to
match the broadcast register is worth a lot. So this scores exactly what
search does: it asks the corpus vocabulary (segments_vocab, via suggest.py)
which spellings actually occur, the same probe and the same cache that a real
search uses.

Reported per term, split by query CLASS, because the two behave completely
differently and an average over both hides it:

  added   variants translation contributed that transliteration did not
  hit     of those, how many the corpus really contains
  reach   segments those hits can reach (min token frequency — an upper
          bound, since it does not check the tokens co-occur)

Precision here is hit/added: the share of new probes that are not wasted.
Compare it against the transliteration baseline printed alongside; a source
that adds reach at much worse precision is buying recall with result-page
noise, which is the trade that settled beam 20 vs 40.

  tools/score_translate_variants.py                 # built-in term list
  tools/score_translate_variants.py --terms a,b,c
  tools/score_translate_variants.py --langs hindi,tamil
"""
import argparse
import os
import sys

os.environ.setdefault("TRANSLATE_VARIANTS", "1")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import suggest       # noqa: E402
import translate     # noqa: E402
import transliterate # noqa: E402

# Two classes, kept apart on purpose.
PROPER = ["modi", "trump", "rajnath", "kanodia", "adani", "reliance"]
CONCEPT = ["prime minister", "supreme court", "interest rate",
           "farmer protest", "home minister", "stock market",
           "petrol price", "unemployment"]

# Languages with enough corpus to mean anything. English is excluded: it is
# transcribed in Latin, so neither variant source applies.
DEFAULT_LANGS = ["hindi", "gujarati", "kannada", "punjabi", "tamil", "marathi"]


def _variants(term, with_translation):
    translate.ENABLED = with_translation
    # Both layers memoise per keyword, and the whole point here is to compute
    # the same term twice under different settings.
    transliterate._cache.clear()
    translate._cache.clear()
    res, _src = transliterate.variants_for(term)
    return res


def _score(variants, vocab):
    """(n_exist, reach) for a list of variants against one language's vocab."""
    hits, reach = 0, 0
    for v in variants:
        toks = v.split()
        counts = [vocab.get(t, 0) for t in toks]
        if all(counts):
            hits += 1
            reach += min(counts)
    return hits, reach


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--terms", help="comma-separated; default: built-in list")
    p.add_argument("--langs", default=",".join(DEFAULT_LANGS))
    args = p.parse_args()

    langs = [l.strip() for l in args.langs.split(",") if l.strip()]
    vocabs = {l: suggest.vocab_for(l) for l in langs}
    for l in langs:
        print(f"  vocab[{l}] = {len(vocabs[l])} terms")

    if args.terms:
        groups = [("given", [t.strip() for t in args.terms.split(",") if t.strip()])]
    else:
        groups = [("proper noun", PROPER), ("concept phrase", CONCEPT)]

    for label, terms in groups:
        tot_added = tot_hit = tot_reach = 0
        base_var = base_hit = base_reach = 0
        print(f"\n=== {label} ===")
        print(f"{'term':18} {'added':>6} {'hit':>5} {'reach':>8}   examples")
        for term in terms:
            base = _variants(term, False)
            full = _variants(term, True)
            t_added = t_hit = t_reach = 0
            shown = []
            for lang in langs:
                b = base.get(lang, [])
                new = [v for v in full.get(lang, []) if v not in set(b)]
                bh, br = _score(b, vocabs[lang])
                base_var += len(b); base_hit += bh; base_reach += br
                h, r = _score(new, vocabs[lang])
                t_added += len(new); t_hit += h; t_reach += r
                if h and len(shown) < 2:
                    shown += [v for v in new
                              if all(vocabs[lang].get(t) for t in v.split())][:1]
            print(f"{term:18} {t_added:6} {t_hit:5} {t_reach:8}   {', '.join(shown)}")
            tot_added += t_added; tot_hit += t_hit; tot_reach += t_reach

        bp = 100.0 * base_hit / base_var if base_var else 0.0
        tp = 100.0 * tot_hit / tot_added if tot_added else 0.0
        print(f"{'TOTAL':18} {tot_added:6} {tot_hit:5} {tot_reach:8}")
        print(f"  translation precision : {tot_hit}/{tot_added} = {tp:.1f}%")
        print(f"  baseline  precision   : {base_hit}/{base_var} = {bp:.1f}%"
              f"   (transliteration, reach {base_reach})")


if __name__ == "__main__":
    main()
