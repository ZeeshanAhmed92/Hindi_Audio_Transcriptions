"""Fuzzy corpus-word suggestions for keywords and search.

The transliteration beam is vowel-faithful to the typed romanization, so it
never proposes alternate conventions the ASR actually wrote (rupai -> रुपई
but the corpus says रुपये/रूपए; hukumat vs hakumat). Instead of making the
operator guess, this module fuzzy-matches a keyword's variants against the
real corpus vocabulary and surfaces near-miss words with segment counts, for
a human to accept as spelling variants or search terms.

Scale note: the vocabulary is READ OUT OF THE FTS INDEX (fts5vocab), not
rebuilt from the transcripts. FTS5 already stores every distinct term with the
number of documents containing it, maintained incrementally as segments are
written — which is exactly {word: segment_count}, for free.

The difference is the whole difference between this working at one channel and
at fifty. Counting the tokens in Python cost 9.3s over 118k segments, 96% of it
tokenising, and it was invalidated by every segment ingest inserted — so with
several channels running it would rebuild continuously, under a lock every
search waits on. Reading the same numbers out of the index takes 0.26s and
grows with the VOCABULARY (sub-linear) rather than the corpus: measured
identical to the old builder, term for term and count for count, over all
75,578 Hindi tokens.

A refresh interval on top bounds it further — the fuzzy tier does not need a
vocabulary that is current to the second, and the phon index derived from it
is O(vocabulary) to rebuild.
"""
import os
import threading
import time

from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

import db
import matcher
from transliterate import SCRIPT_RANGES, _strip_joiners, is_clean_script

# Edge punctuation seen in ASR output; danda/double-danda included.
STRIP_CHARS = "।॥,.!?;:'\"()[]{}<>-–—…‘’“”|/\\%*+=~`@#$^&_ \t"

_lock = threading.Lock()
_vocab = None   # {lang: {word: segment_count}}
_stamp = None   # (COUNT(*), MAX(id)) of segments at build time
_built_at = 0.0  # monotonic time of that build

# Shortest interval between vocabulary refreshes. Ingest changes the stamp on
# every slot, and with fifty channels that is continuous; nothing downstream
# (fuzzy search tiers, "also in transcripts") is worse for a vocabulary a
# minute old, while the phon index derived from it costs O(vocabulary) to
# rebuild each time.
VOCAB_MIN_REFRESH_SEC = float(os.environ.get("VOCAB_MIN_REFRESH_SEC", "60"))


def script_lang(word: str):
    """Language whose script the word starts in, or None (roman/other).

    A script does not identify a language: nine of the transcribable
    languages are written in Devanagari, two in Bengali, two in Perso-Arabic.
    Returning whichever happened to come first in the table would silently
    fuzz a Marathi search against the Hindi vocabulary.

    So the script narrows it to candidates and the CORPUS decides between
    them — the candidate with the most transcribed segments wins. When only
    one language of a script has ever been transcribed (the normal case) that
    is exactly right and costs nothing; when several have, preferring the
    biggest is the best guess available from the term alone, and the caller
    can always pass an explicit language.
    """
    if not word:
        return None
    cp = ord(word[0])
    cands = [lang for lang, (lo, hi) in SCRIPT_RANGES.items() if lo <= cp <= hi]
    if not cands:
        return None
    if len(cands) == 1:
        return cands[0]
    vocab = _get_vocab()
    # Segment counts, not vocabulary size: a language with one long slot would
    # otherwise outrank one with a thousand short ones.
    present = {lang: lang_segments().get(lang, 0) for lang in cands}
    best = max(present, key=lambda l: (present[l], l in vocab))
    return best if present[best] else cands[0]


_seg_counts = None
_seg_stamp = None


def _lang_segment_counts():
    """{language: segment count}, uncached.

    Split out because the vocabulary build needs it to decide which language
    owns a script, and it may NOT reach that through lang_segments(): that
    goes via vocab_stamp() back into _get_vocab(), which is already holding a
    non-reentrant lock. Deadlock, not slowness.
    """
    return {r["language"]: r["n"] for r in db.query(
        "SELECT sl.language AS language, COUNT(*) AS n "
        "FROM segments seg JOIN slots sl ON sl.id = seg.slot_id "
        "GROUP BY sl.language")}


def lang_segments():
    """{language: segment count}, cached on the same stamp as the vocab."""
    global _seg_counts, _seg_stamp
    stamp = vocab_stamp()
    if _seg_counts is None or _seg_stamp != stamp:
        _seg_counts = _lang_segment_counts()
        _seg_stamp = stamp
    return _seg_counts


def _tokens(text: str, lang: str):
    """Spellable corpus words. is_clean_script (not a bare first-codepoint
    range test) because ASR itself emits fragments that open on a combining
    mark — ंड, ाल, ्ट, 141 of them in the Hindi corpus. They rendered as
    dotted circles in the "also in transcripts" chips and were eligible as
    fuzzy anchors; nothing legitimate is dropped with them."""
    out = set()
    for tok in text.split():
        tok = _strip_joiners(tok).strip(STRIP_CHARS)
        if len(tok) >= 2 and is_clean_script(tok, lang):
            out.add(tok)
    return out


def _script_owner():
    """{script range: language} for the languages actually transcribed.

    fts5vocab knows terms, not which language produced them, so the script a
    term is written in has to name its language. Scripts are not unique — nine
    of these languages write Devanagari — so the range goes to whichever of
    them has the most transcribed segments, which is the same call
    script_lang() makes per word, made once per build instead.
    """
    counts = _lang_segment_counts()
    owner = {}
    for lang, rng in SCRIPT_RANGES.items():
        n = counts.get(lang, 0)
        if not n:
            continue
        if counts.get(owner.get(rng), 0) < n:
            owner[rng] = lang
    return owner


def _get_vocab():
    """{language: {word: segment_count}} straight out of the FTS index.

    `doc` in fts5vocab is the number of DOCUMENTS containing the term, and a
    document here is a segment — so it is already the per-segment count the
    old builder produced by deduping tokens within each segment. Verified
    equal on the live archive: all 75,578 Hindi tokens present with identical
    counts, the only difference being 153 fragments opening on a combining
    mark that _tokens rejects and is_clean_script rejects here too.
    """
    global _vocab, _stamp, _built_at
    with _lock:
        fresh_enough = (_vocab is not None
                        and time.monotonic() - _built_at < VOCAB_MIN_REFRESH_SEC)
        if fresh_enough:
            return _vocab
        stamp_row = db.query(
            "SELECT COUNT(*) AS n, COALESCE(MAX(id), 0) AS m FROM segments",
            one=True)
        stamp = (stamp_row["n"], stamp_row["m"])
        if _vocab is not None and _stamp == stamp:
            _built_at = time.monotonic()
            return _vocab

        owner = _script_owner()
        vocab = {lang: {} for lang in SCRIPT_RANGES}
        # segments_vocab is declared in the schema (db.py) — this path stays
        # read-only so a vocabulary refresh never takes a write transaction
        # while ingest is committing slots.
        rows = db.query("SELECT term, doc FROM segments_vocab")
        for r in rows:
            term, doc = r["term"], r["doc"]
            term = _strip_joiners(term)
            if len(term) < 2:
                continue
            cp = ord(term[0])
            for rng, lang in owner.items():
                if rng[0] <= cp <= rng[1]:
                    if is_clean_script(term, lang):
                        vocab[lang][term] = doc
                    break
        _vocab, _stamp, _built_at = vocab, stamp, time.monotonic()
        return _vocab


def vocab_for(language):
    """{word: segment_count} for one language — shared with search_resolve so
    the corpus is scanned and cached once, not once per consumer."""
    return _get_vocab().get(language, {})


def vocab_stamp():
    """Staleness key of the current vocab, for caches derived from it."""
    _get_vocab()
    return _stamp


def _max_dist(n: int) -> int:
    return 1 if n <= 4 else 2 if n <= 8 else 3


# A suggestion is worth showing only when the consumer cannot already reach
# the word — and the two consumers reach differently, so the exclusion test
# has to match the caller or it either floods or starves.
#
#   "matcher" — keyword variants. They feed the alerts pipeline, which really
#               does run matcher's exact/phonetic/fuzzy tiers, so a word
#               matcher already hits (हुकूमती via the open right boundary,
#               ट्रमप via conjunct-drop) would add no alerts.
#   "literal" — search terms. /api/dash/search matches WHOLE WORDS via FTS and
#               never calls matcher, so a corpus word is reachable only when a
#               variant equals it outright. This test used to be
#               startswith/substring, matching search's old prefix query — and
#               when search became whole-word-only the test was left behind,
#               which suppressed exactly the suggestions that now matter most:
#               typing "mahindr" yields the variant महिंद्र, and महिंद्रा
#               (121 segments) was hidden as "already covered" even though
#               whole-word search can no longer reach it from महिंद्र.
COVERAGE = ("matcher", "literal")


def _covers(word, variants, rows, coverage):
    if coverage == "literal":
        return word in set(variants)
    return bool(matcher.match_text(word, rows))


def suggest(variants, language, limit=8, coverage="matcher"):
    """Corpus words fuzzy-close to any variant but NOT already reachable by
    the variant set. Returns [{word, count, distance}] by segment count.

    Anchors skip spaced forms (acronyms like "సి ఎం" fuzz badly against
    single tokens). `coverage` selects how "already reachable" is judged —
    see COVERAGE; it must match how the caller will actually use the
    variants, or suggestions are either redundant or wrongly suppressed."""
    vocab = _get_vocab().get(language, {})
    if not vocab:
        return []
    words = list(vocab)
    anchors = [v for v in dict.fromkeys(variants) if v and " " not in v]
    best = {}
    for a in anchors:
        cutoff = _max_dist(len(a))
        for word, dist, _ in process.extract(
                a, words, scorer=Levenshtein.distance,
                score_cutoff=cutoff, limit=50):
            # ASR misspellings virtually never lose the first consonant —
            # without this guard distance-2 admits छुपे for रुपये.
            if dist > 1 and word[0] != a[0]:
                continue
            if word not in best or dist < best[word]:
                best[word] = dist
    literal = [v for v in dict.fromkeys(variants) if v]
    rows = [(1, "low", v, False) for v in literal]
    out = []
    for word, dist in best.items():
        if _covers(word, literal, rows, coverage):
            continue  # already reachable — adds no new recall
        out.append({"word": word, "count": vocab[word], "distance": dist})
    # Closeness FIRST, frequency only to break ties. Ranking by count first
    # buries the very thing these suggestions exist to surface: a rare ASR
    # misrecognition. Searching GDA, the corpus's सीडीए (distance 1, ONE
    # segment) sat at rank 16 — below common distance-2 noise like जीबी (95
    # segments) — and never reached the UI's 12-chip cap.
    out.sort(key=lambda s: (s["distance"], -s["count"], s["word"]))
    return out[:limit]
