#!/usr/bin/env python
"""Find an entity's misspellings by READING the corpus, not by spelling the query.

The problem this solves: a two-word name where the ASR reliably gets one half
right and mangles the other. "गूगल जेमिनी" is the worked example — गूगल appears
correctly in 1369 segments and as गोगुल in 4, while the Gemini half comes out
as जमीन, जेमीनार, जमुनाई, जेमेनाई, जमुना, जेमीन... Searching जेमिनी finds about
23% of the times Gemini was actually said.

Phonetics cannot close that gap: matcher.phon() only normalises vowel
diacritics, so none of those forms collapse onto the query, and the fuzzy
ratios (0.55-0.77) sit in the band that floods the alert table with junk.

So we go the other way round. The RELIABLE half is the anchor: find every
segment containing it, take the token that follows, and the misspellings fall
out of the frequency table by themselves. No spelling rules, no phonetic
algorithm, no model — the corpus already contains the answer.

Why the anchor is what makes this safe: several of the garbles are ordinary
Hindi words (जमीन = land, जमुना = the Yamuna). On their own they are hopeless
search terms. Immediately after गूगल they are unambiguous, and that is exactly
the context this harvests.

Output goes to name_findings as status='pending', source='anchor', for the
existing Reports approval flow. NOTHING reaches word_bank from here — a human
approves each pair there, as with the LLM findings. Dry run by default.

  tools/anchor_discover.py --anchor गूगल --correct जेमिनी
  tools/anchor_discover.py --anchor गूगल --correct जेमिनी --write
  tools/anchor_discover.py --anchor गूगल --correct जेमिनी --min-count 5 --min-ratio 0.45

Run from the repo root with the dashboard venv, with .env sourced for PG_DSN.
"""
import argparse
import collections
import difflib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import db  # noqa: E402

# Tokens that follow an anchor constantly and are never the entity. Kept short
# and boring on purpose: the similarity threshold does the real work, and this
# only stops the frequency table being dominated by grammar. A word wrongly
# listed here costs recall silently, so do not grow it speculatively.
STOPWORDS = {
    "के", "का", "की", "को", "में", "से", "पर", "पे", "ने", "और", "तो", "भी",
    "है", "हैं", "था", "थी", "कर", "करके", "करने", "वाले", "वाली", "जो", "ये",
    "यह", "वो", "एक", "पूरा", "अपने", "हमारे", "उनके", "इस", "उस", "कि",
}


def harvest(anchor, correct, limit, language):
    """Every token that appears immediately after `anchor`, with its segments.

    Returns {token: [(segment_id, slot_id, channel_slug, air_time, text,
                      word_index, char_start)]}.

    Segments are kept per token, not just counted, because name_findings is an
    audit trail: each row points at the segment the evidence came from, so a
    reviewer can read the sentence before approving the pair.
    """
    rows = db.query(
        """SELECT sg.id AS segment_id, sg.slot_id, sg.text,
                  s.channel_slug, s.air_time, s.language
             FROM segments sg JOIN slots s ON s.id = sg.slot_id
            WHERE sg.text LIKE %s AND s.language = %s
            LIMIT %s""",
        (f"%{anchor}%", language, limit))
    found = collections.defaultdict(list)
    for r in rows:
        toks = r["text"].split()
        for i, t in enumerate(toks):
            if t != anchor or i + 1 >= len(toks):
                continue
            nxt = toks[i + 1]
            # char_start of the following token, for the reviewer's highlight.
            char_start = len(" ".join(toks[:i + 1])) + 1
            found[nxt].append((r["segment_id"], r["slot_id"], r["channel_slug"],
                               r["air_time"], r["text"], i + 1, char_start))
    return found


def score(found, correct, min_count, min_ratio):
    """Split the following-token distribution into candidates and rejects.

    A candidate is a token that is NOT the correct spelling, is not grammar,
    clears `min_count` occurrences, and looks enough like the correct form.
    Similarity is plain difflib on characters — deliberately not phonetic,
    because the whole point is that the phonetic layer already fails here.
    """
    cands, rejects = [], []
    for tok, hits in found.items():
        n = len(hits)
        ratio = difflib.SequenceMatcher(None, correct, tok).ratio()
        if tok == correct:
            continue
        why = None
        if tok in STOPWORDS:
            why = "stopword"
        elif n < min_count:
            why = f"seen {n}x < {min_count}"
        elif ratio < min_ratio:
            why = f"ratio {ratio:.2f} < {min_ratio}"
        (rejects if why else cands).append((tok, n, ratio, why, hits))
    cands.sort(key=lambda c: (-c[1], -c[2]))
    rejects.sort(key=lambda c: -c[1])
    return cands, rejects


def write_findings(cands, anchor, correct, language, entity_type):
    """Insert one pending finding per segment occurrence.

    The unique constraint is (segment_id, wrong_word, correct_word), so a
    re-run is idempotent — ON CONFLICT DO NOTHING means re-harvesting the same
    corpus adds nothing and cannot duplicate a reviewer's queue.

    The pair written is the SINGLE garbled word -> the single correct word, not
    the bigram. The bigram form is what made the existing word_bank pairs
    (e.g. "गोगुल जमुना" -> "गूगल जेमिनी") almost unfireable: they assume both
    halves are wrong, while the corpus has the anchor RIGHT 1369 times out of
    1373. Keying on the half that actually varies is the whole fix.
    """
    now, wrote = db.now_iso(), 0
    con = db.get_con()
    try:
        for tok, n, ratio, _why, hits in cands:
            for (seg_id, slot_id, chan, air, text, widx, cstart) in hits:
                con.execute(
                    """INSERT INTO name_findings
                         (segment_id, slot_id, channel_slug, air_time, language,
                          word_index, char_start, wrong_word, correct_word,
                          entity_type, source, status, original_text, created_at)
                       VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,'anchor','pending',%s,%s)
                       ON CONFLICT (segment_id, wrong_word, correct_word)
                       DO NOTHING""",
                    (seg_id, slot_id, chan, air, language, widx, cstart,
                     tok, correct, entity_type, text, now))
                wrote += 1
            con.commit()
    finally:
        con.close()
    return wrote


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--anchor", required=True,
                   help="the half the ASR gets right, e.g. गूगल")
    p.add_argument("--correct", required=True,
                   help="correct spelling of the half it garbles, e.g. जेमिनी")
    p.add_argument("--language", default="hindi")
    p.add_argument("--entity-type", default="proper_noun")
    p.add_argument("--min-count", type=int, default=3,
                   help="ignore forms seen fewer times (default 3)")
    p.add_argument("--min-ratio", type=float, default=0.45,
                   help="character similarity to --correct (default 0.45)")
    p.add_argument("--limit", type=int, default=200000,
                   help="max segments to scan (default 200k)")
    p.add_argument("--write", action="store_true",
                   help="actually insert into name_findings (default: dry run)")
    a = p.parse_args()

    found = harvest(a.anchor, a.correct, a.limit, a.language)
    cands, rejects = score(found, a.correct, a.min_count, a.min_ratio)
    n_correct = len(found.get(a.correct, []))
    n_garbled = sum(c[1] for c in cands)
    total = n_correct + n_garbled

    print(f"anchor '{a.anchor}' -> {len(found)} distinct following tokens\n")
    print(f"{'CANDIDATE':<14} {'count':>6} {'ratio':>6}")
    print("-" * 30)
    for tok, n, ratio, _why, _hits in cands:
        print(f"{tok:<14} {n:>6} {ratio:>6.2f}")
    if not cands:
        print("(none)")
    print(f"\ncorrect '{a.correct}': {n_correct}   garbled: {n_garbled}")
    if total:
        print(f"searching '{a.correct}' alone finds {100*n_correct/total:.0f}% "
              f"of mentions; +candidates -> 100%")

    print(f"\nrejected (top 12 of {len(rejects)}):")
    for tok, n, ratio, why, _hits in rejects[:12]:
        print(f"  {tok:<14} {n:>5}  {ratio:.2f}  [{why}]")

    if a.write:
        wrote = write_findings(cands, a.anchor, a.correct, a.language,
                               a.entity_type)
        print(f"\nwrote {wrote} pending findings (source=anchor). "
              f"Review at /reports — nothing reaches word_bank until approved.")
    else:
        print("\nDRY RUN — nothing written. Re-run with --write to queue these "
              "for review.")


if __name__ == "__main__":
    main()
