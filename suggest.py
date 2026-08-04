"""Fuzzy corpus-word suggestions for keywords and search.

The transliteration beam is vowel-faithful to the typed romanization, so it
never proposes alternate conventions the ASR actually wrote (rupai -> रुपई
but the corpus says रुपये/रूपए; hukumat vs hakumat). Instead of making the
operator guess, this module fuzzy-matches a keyword's variants against the
real corpus vocabulary and surfaces near-miss words with segment counts, for
a human to accept as spelling variants or search terms.

Scale note: the whole corpus vocabulary is ~22k distinct Hindi tokens (fewer
elsewhere); a full rebuild scans every segment in ~0.15s and rapidfuzz runs
all anchors in tens of milliseconds, so everything stays in memory with a
cheap (COUNT, MAX(id)) staleness stamp — no FTS dependency.
"""
import threading

from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

import db
import matcher
from transliterate import _strip_joiners

# Edge punctuation seen in ASR output; danda/double-danda included.
STRIP_CHARS = "।॥,.!?;:'\"()[]{}<>-–—…‘’“”|/\\%*+=~`@#$^&_ \t"

SCRIPT_RANGES = {
    "hindi":   (0x0900, 0x097F),
    "tamil":   (0x0B80, 0x0BFF),
    "telugu":  (0x0C00, 0x0C7F),
    "kannada": (0x0C80, 0x0CFF),
}

_lock = threading.Lock()
_vocab = None   # {lang: {word: segment_count}}
_stamp = None   # (COUNT(*), MAX(id)) of segments at build time


def script_lang(word: str):
    """Language whose script the word starts in, or None (roman/other)."""
    if not word:
        return None
    cp = ord(word[0])
    for lang, (lo, hi) in SCRIPT_RANGES.items():
        if lo <= cp <= hi:
            return lang
    return None


def _tokens(text: str, lang: str):
    lo, hi = SCRIPT_RANGES[lang]
    out = set()
    for tok in text.split():
        tok = _strip_joiners(tok).strip(STRIP_CHARS)
        if len(tok) >= 2 and lo <= ord(tok[0]) <= hi:
            out.add(tok)
    return out


def _get_vocab():
    global _vocab, _stamp
    stamp_row = db.query(
        "SELECT COUNT(*) AS n, COALESCE(MAX(id), 0) AS m FROM segments", one=True)
    stamp = (stamp_row["n"], stamp_row["m"])
    with _lock:
        if _vocab is not None and _stamp == stamp:
            return _vocab
        vocab = {lang: {} for lang in SCRIPT_RANGES}
        rows = db.query(
            "SELECT sl.language AS language, seg.text AS text "
            "FROM segments seg JOIN slots sl ON sl.id = seg.slot_id")
        for r in rows:
            lang = r["language"]
            if lang not in vocab:
                continue
            # per-segment dedupe so counts are true segment counts
            for tok in _tokens(r["text"] or "", lang):
                vocab[lang][tok] = vocab[lang].get(tok, 0) + 1
        _vocab, _stamp = vocab, stamp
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
#   "literal" — search terms. /api/dash/search matches text literally: an FTS
#               phrase-prefix (`"v"*`) or a LIKE substring. It never calls
#               matcher. Judging this path with matcher hid the single most
#               useful suggestion there is — बाजार (2160 segments) is
#               phon-equal to a typed बाज़ार, so it was dropped as "already
#               covered" while search itself returned nothing at all.
COVERAGE = ("matcher", "literal")


def _covers(word, variants, rows, coverage):
    if coverage == "literal":
        return any(word.startswith(v) or v in word for v in variants)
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
