"""Tiered resolution of a search term to spellings the corpus really contains.

/api/dash/search matches text literally (FTS phrase-prefix, LIKE fallback), so
a term differing from the ASR spelling by one mark finds nothing: the corpus
says बाजार, an operator pasting from a corrected export types बाज़ार, and
the nukta (U+093C) is a *token* character under the FTS tokenizer's
`categories '... Mn Mc'` — which Indic vowel signs require, so it cannot just
be dropped there. `remove_diacritics 2` does not fold it either.

Three tiers, each consulted only when the previous one found no segments:

1. exact     the term as typed — dashboard's existing FTS/LIKE path.
2. phonetic  corpus words whose matcher.phon() equals the term's. Folds nukta,
             candra o/e, i/u length and chandrabindu; a/aa is deliberately
             kept (matcher._PHON_MAP). Deterministic, no threshold — this is
             what rescues बाज़ार -> बाजार.
3. fuzzy     corpus words within MIN_SCORE normalized similarity, scored on
             phon() forms so tier-2 folding compounds with it.

Multi-word terms resolve per token and recombine: each token contributes its
best PER_TOKEN_VARIANTS corpus spellings, and the phrase variants are the top
MAX_PHRASE_VARIANTS combinations ranked by their weakest token (a phrase is
only as trustworthy as its worst-matched word).

Single tokens additionally get a compound-split attempt, because IndicXlit
transliterates a closed-up brand name closed-up ("policybazar" -> पॉलिसीबाजार)
while the ASR always writes the words apart (पॉलिसी बाजार) — no amount of
edit-distance bridges a missing space at these lengths.

Scale: ~22k distinct Hindi tokens, so a rapidfuzz pass over the whole vocab
runs in tens of ms; the phon index rides suggest's vocab cache and its
(COUNT, MAX(id)) staleness stamp.
"""
import bisect
import itertools
import os
import threading
import unicodedata

from rapidfuzz import fuzz, process
from rapidfuzz.distance import Levenshtein

import db
import matcher
import suggest

# Normalized-similarity floor for tier 3, as a percentage. The operator asked
# for "85-90% confidence"; 85 is the default so a one-character slip in a
# 6-8 character Hindi word (the common ASR miss) still resolves.
MIN_SCORE = float(os.environ.get("SEARCH_FUZZY_MIN_SCORE", "85"))

# Per-token candidate spellings kept when recombining a multi-word term, and
# the cap on the resulting phrase combinations.
#
# Six, not three. The cap was set when _recombine ranked the raw cross-product,
# where the extra combinations really were junk — but it now spends the budget
# one word at a time (see there), and at three a two-word name could not even
# afford one alternative for each of its words plus the best reading. Six
# covers every single-word substitution of a two-token term with room left for
# a double. The cost is one FTS phrase probe per variant, against the hundreds
# a roman term already pays.
PER_TOKEN_VARIANTS = 3
MAX_PHRASE_VARIANTS = 6

# Tokens at or below this length get a distance-1 allowance regardless of
# MIN_SCORE: 5 characters with one edit is 80%, so a flat percentage floor
# would exclude every acronym confusion the ASR actually makes. At 7+ a
# single edit scores 85%+ unaided.
SHORT_TOKEN_LEN = 6

_lock = threading.Lock()
_index = {}     # {lang: (stamp, (phon_map, words, phon_words, sorted_words))}
_index_building = set()


def _build_phon_data(language):
    """The index itself. Pure: reads the vocabulary, touches no shared state."""
    vocab = suggest.vocab_for(language)
    words = sorted(vocab, key=lambda w: -vocab[w])
    phon_words = [matcher.phon(w) for w in words]
    phon_map = {}
    for word, pw in zip(words, phon_words):
        phon_map.setdefault(pw, []).append(word)
    return (phon_map, words, phon_words, sorted(vocab))


def _refresh_phon_data(language, stamp):
    try:
        data = _build_phon_data(language)
        with _lock:
            _index[language] = (stamp, data)
    except Exception:
        pass
    finally:
        with _lock:
            _index_building.discard(language)


def _phon_data(language):
    """(phon_map, words, phon_words, sorted_words) for one language.

    phon_map is {phon(word): [word, ...]} best-attested first; words and
    phon_words are positionally-aligned lists for rapidfuzz. sorted_words is
    the same vocabulary in lexicographic order, which turns the prefix scan
    inflected_forms needs into a bisect.

    A STALE index is served while a fresh one builds behind it, and only a
    language that has no index at all waits for one.

    The build costs about a second and a half per language — two million
    phon() calls across the archive's scripts — and the old code threw the
    whole thing away, every language at once, the moment the vocabulary stamp
    moved. That stamp is the segment count, so ingest moves it continuously:
    the next search after each refresh rebuilt indexes that were still almost
    entirely correct, which is where 9 of a cold search's seconds went.

    Serving the stale one is right rather than merely fast. The vocabulary
    only GROWS, so a stale index is never wrong about the words it has — it
    can only be missing the handful ingest added in the last minute, and those
    are reachable by the typed spelling in the meantime.
    """
    stamp = suggest.vocab_stamp()
    with _lock:
        got = _index.get(language)
        if got and got[0] == stamp:
            return got[1]
        if got and language not in _index_building:
            # Stale but usable: refresh behind the caller, answer from what we
            # have. The thread re-reads the vocabulary itself, so it picks up
            # whatever is current when it actually runs.
            _index_building.add(language)
            threading.Thread(target=_refresh_phon_data, args=(language, stamp),
                             daemon=True).start()
        if got:
            return got[1]
    # Nothing at all for this language yet — this one has to wait. Built
    # OUTSIDE the lock so a slow first build cannot block every other search.
    data = _build_phon_data(language)
    with _lock:
        _index.setdefault(language, (stamp, data))
        return _index[language][1]


def _token_phonetic(token, language):
    """Corpus spellings phon-equal to one token (excluding the token itself)."""
    phon_map, _, _, _ = _phon_data(language)
    return [w for w in phon_map.get(matcher.phon(token), []) if w != token]


def _token_fuzzy(token, language, min_score, limit=50, first_letter=True):
    """[(word, score)] for one token, best first, above min_score.

    Scored on phon() forms so a nukta/vowel-length difference costs nothing
    and the budget is spent on real character errors.

    `limit` is the rapidfuzz scan width, and it BINDS long before min_score
    does: the top 50 of a 22k vocabulary are near-identical spellings, so a
    genuine garble at 50-77 never appears no matter how low the threshold
    goes. Measured on जेमिनी: identical results from min_score 85 down to 50.
    The anchored path raises it because a phrase pins the result anyway.

    `first_letter` guards the opening consonant — see admit(). The anchored
    path turns it off: चेमिना for जेमिनी is a real ASR confusion, and there
    the phrase, not the initial, is what keeps it honest.
    """
    vocab = suggest.vocab_for(language)
    if not vocab:
        return []
    _, words, phon_words, _ = _phon_data(language)
    anchor = matcher.phon(token)
    scored = {}
    # The distance-1 waiver below belongs to the ACRONYM class and to nothing
    # else, so it is spelled out here rather than being read off the distance
    # alone: सीडीए for जीडीए is a real ASR confusion because C/G/D/P are
    # near-identical as spoken letter names, and those tokens are short.
    short = len(anchor) <= SHORT_TOKEN_LEN

    def admit(i, score):
        word = words[i]
        # Changing the opening consonant changes the word. The one exception
        # is a short token one edit away — the acronym case above; at full
        # word length a leading edit is not a slip, it is a different name.
        # तरविंद्र -> रविंद्र is distance 1 and 93.3% similar and turns
        # Tarvinder into Ravinder, which is what an unconditional waiver buys.
        if first_letter and word[:1] != token[:1] and not (
                short and Levenshtein.distance(anchor, phon_words[i]) <= 1):
            return
        scored[word] = max(scored.get(word, 0.0), score)

    for _, score, i in process.extract(anchor, phon_words, scorer=fuzz.ratio,
                                       score_cutoff=min_score, limit=limit):
        admit(i, score)
    # Length correction, not a bypass of min_score: one edit in a short token
    # is proportionally far larger than in a long one, so a flat percentage
    # floor silently excludes the entire acronym class (जीडीए vs सीडीए = 80%,
    # under any sane threshold). Above SHORT_TOKEN_LEN a single edit already
    # clears 85% on its own, so the allowance stops mattering there.
    if len(anchor) <= SHORT_TOKEN_LEN:
        for _, _dist, i in process.extract(anchor, phon_words,
                                           scorer=Levenshtein.distance,
                                           score_cutoff=1, limit=50):
            admit(i, fuzz.ratio(anchor, phon_words[i]))
    # Ties on score go to the better-attested word: with ~22k tokens the
    # corpus is full of one-off ASR garbage at the same edit distance.
    return sorted(scored.items(), key=lambda kv: (-kv[1], -vocab[kv[0]], kv[0]))


def _compound_splits(token, language, min_score):
    """['पॉलिसी बाजार'] for a closed-up 'पॉलिसीबाजार', or [].

    Only splits where BOTH halves are real corpus words; ranked by the weaker
    half so a split into one solid and one junk word loses to a clean one.
    """
    if len(token) < 6:
        return []
    out = []
    for i in range(3, len(token) - 2):
        left = _token_best(token[:i], language, min_score)
        if not left:
            continue
        right = _token_best(token[i:], language, min_score)
        if not right:
            continue
        out.append((min(left[1], right[1]), f"{left[0]} {right[0]}"))
    out.sort(key=lambda t: -t[0])
    return [phrase for _, phrase in out[:MAX_PHRASE_VARIANTS]]


def _token_best(token, language, min_score):
    """(word, score) for the single best corpus spelling of a token, or None."""
    exact = suggest.vocab_for(language).get(token)
    if exact:
        return (token, 100.0)
    phonetic = _token_phonetic(token, language)
    if phonetic:
        return (phonetic[0], 100.0)
    fuzzy = _token_fuzzy(token, language, min_score)
    return fuzzy[0] if fuzzy else None


def _recombine(per_token, limit):
    """`limit` phrase spellings, the best reading first.

    ONE WORD AT A TIME, round-robin across the words, before any combination
    that changes two of them. Ranking the raw cross-product by score instead
    spends the entire budget on the token it was already sure of:

        tarvinder singh -> तरवेंद्र सिंह, तरवेंद्र सिँह, तरवेंद्र सिंहा

    three spellings of सिंह and one reading of the name, while तरवंदर सिंह —
    which is how this corpus actually writes it, twice — scored 85.7 against
    सिंह's 100 and came fourth, one place past the cap. Every token gets its
    first alternative before any token gets its second, so the budget buys
    coverage across the words rather than depth on one of them. Two words
    being misspelled at once is also the rarer event, so it is ordered last
    rather than excluded: the cross-product still fills whatever budget the
    single substitutions leave.
    """
    per_token = [cands for cands in per_token if cands]
    if not per_token:
        return []
    out, seen = [], set()

    def add(phrase):
        if phrase and phrase not in seen:
            seen.add(phrase)
            out.append(phrase)

    best = [cands[0] for cands in per_token]
    add(" ".join(word for word, _ in best))
    depth = 1
    while len(out) < limit and any(len(c) > depth for c in per_token):
        for i, cands in enumerate(per_token):
            if len(out) >= limit:
                break
            if len(cands) > depth:
                combo = list(best)
                combo[i] = cands[depth]
                add(" ".join(word for word, _ in combo))
        depth += 1
    if len(out) < limit:
        combos = [(min(s for _, s in c), " ".join(w for w, _ in c))
                  for c in itertools.product(*per_token)]
        combos.sort(key=lambda t: -t[0])
        for _score, phrase in combos:
            if len(out) >= limit:
                break
            add(phrase)
    return out[:limit]


def phonetic_variants(term, language):
    """Corpus spellings phon-equal to `term`, term itself excluded.

    Multi-word terms resolve per token; a token with no phon-equal corpus word
    keeps its own spelling, so only the differing word is rewritten.
    """
    if not language:
        return []
    tokens = term.split()
    if not tokens:
        return []
    if len(tokens) == 1:
        return _token_phonetic(term, language)

    per_token, changed = [], False
    for tok in tokens:
        alts = _token_phonetic(tok, language)[:PER_TOKEN_VARIANTS]
        if alts:
            changed = True
        per_token.append([(w, 100.0) for w in ([tok] + alts)])
    if not changed:
        return []
    return [v for v in _recombine(per_token, MAX_PHRASE_VARIANTS) if v != term]


def fuzzy_variants(term, language, min_score=None):
    """(variants, best_score) — closest corpus spellings above the threshold.

    Last resort: only meaningful once exact and phonetic have both returned no
    segments, since anything they can match scores 100 here and would crowd
    out the genuinely-fuzzy candidates.
    """
    min_score = MIN_SCORE if min_score is None else min_score
    if not language:
        return [], 0.0
    tokens = term.split()
    if not tokens:
        return [], 0.0

    if len(tokens) == 1:
        scored = _token_fuzzy(term, language, min_score)
        variants = [w for w, _ in scored[:PER_TOKEN_VARIANTS]]
        best = scored[0][1] if scored else 0.0
        if not variants:
            # Nothing close as one word — the corpus may write it as two.
            splits = _compound_splits(term, language, min_score)
            return splits, (min_score if splits else 0.0)
        return variants, best

    per_token = []
    for tok in tokens:
        cands = _token_fuzzy(tok, language, min_score)[:PER_TOKEN_VARIANTS]
        if not cands:
            return [], 0.0      # one unresolvable word sinks the phrase
        per_token.append(cands)
    best = min(cands[0][1] for cands in per_token)
    return _recombine(per_token, MAX_PHRASE_VARIANTS), best


# --- anchored phrase resolution -------------------------------------------
# A two-word name where the ASR reliably gets one half right and mangles the
# other is invisible to everything above. "गूगल जेमिनी" is the measured case:
# गूगल is written correctly in 1369 segments and wrongly in 4, while Gemini
# comes out as जमीन, जेमीनार, जमुनाई, जेमेनाई, जमुना, जेमीन and ~18 more.
# Searching the correct spelling finds 29 of 215 mentions — 13%.
#
# None of the three tiers reach the rest, for reasons that compound:
#   * PER_TOKEN_VARIANTS caps each token at its best 3 spellings, and for
#     जेमिनी those are जेमिनी/जमीनी/ज़मीनी — near-identical forms that crowd
#     out every real garble. This is why lowering MIN_SCORE alone changes
#     NOTHING: the cap binds first, measured identical from 85 down to 50.
#   * the garbles score 50-73 on phon() forms, under MIN_SCORE 85.
#
# Loosening either globally is not an option: for a ONE-word query, spellings
# 50% similar are junk (जमीन alone is "land", जमुना is the Yamuna).
#
# The phrase itself is what makes it safe. After the anchor गूगल, those same
# words can only be Gemini. So: pin the token the corpus attests strongly,
# and spend the loose budget on the token that actually varies. Precision
# comes from the anchor, not from the threshold — measured ~95% on the Gemini
# family (1 wrong in 24: जेवन, which is "गूगल जेवन आई" = Google Gen AI).
#
# Off unless SEARCH_ANCHORED=1. Callers put these in the bottom band, beside
# the other "distant spellings", never ahead of what the operator typed.
ANCHORED = os.environ.get("SEARCH_ANCHORED", "0") == "1"
ANCHOR_MIN_SCORE = float(os.environ.get("SEARCH_ANCHOR_MIN_SCORE", "45"))
# Each variant becomes one more FTS phrase probe on the segments table, and
# THAT is the cost of this feature — not the neighbour lookup, which is 83 ms.
# At 25 x 3 seeds a cold "tata motors" ran 75 probes and took 7.3 s. 12 keeps
# the frequent spellings (they rank first) and the cold path near 2 s.
ANCHOR_MAX_VARIANTS = int(os.environ.get("SEARCH_ANCHOR_MAX_VARIANTS", "12"))
# A neighbour seen once is noise that happens to be close; the ASR repeats a
# spelling it genuinely produces. This is what keeps जर्मनी and सेमिनार out.
ANCHOR_MIN_COUNT = int(os.environ.get("SEARCH_ANCHOR_MIN_COUNT", "2"))
# How much better attested the anchor must be than the token it licenses.
# Both halves of a name are often attested; what matters is that one is the
# STABLE one. 10x is the gap between "the ASR knows this word" and "the ASR is
# guessing at this word" (गूगल 1369 vs जेमिनी 29 = 47x).
ANCHOR_RATIO = float(os.environ.get("SEARCH_ANCHOR_RATIO", "10"))
# The anchor itself is not always written correctly: Google is गूगल 1370 times
# but गुगल 65 and गोगुल 4, and "गोगुल जमुना" — both halves wrong — is reachable
# from neither the typed phrase nor the anchored expansion above. So the anchor
# gets a few near spellings of its own, and each harvests its OWN neighbours.
#
# BUILT, MEASURED, AND LEFT OFF (2026-09-08). It does not pay:
#   * the whole both-garbled class is 3 segments of ~220 for this name (1.4%),
#     because the ASR gets Google right 1370 times out of 1374;
#   * गोगुल scores only 66.7 against गूगल, so ranking anchor candidates by
#     similarity puts गुगली ("googly", the cricket delivery) and four other
#     near-identical spellings ahead of it — at SELF_MAX 4, 8 and 12 the
#     target was still not reached, while the junk phrase "गुल लेकिन" was;
#   * every extra anchor spelling multiplies the FTS phrase probes, which is
#     what this feature actually costs.
# Both halves garbled is better served by the offline route, where a human
# confirms the pair: tools/anchor_discover.py -> name_findings -> /reports.
# Set SEARCH_ANCHOR_SELF_MAX=2 to re-enable and re-measure.
ANCHOR_SELF_MAX = int(os.environ.get("SEARCH_ANCHOR_SELF_MAX", "0"))
ANCHOR_SELF_SCORE = float(os.environ.get("SEARCH_ANCHOR_SELF_SCORE", "60"))
# Below this many total neighbours an anchor counts as RARE, and a single
# occurrence beside it is admitted as evidence (see min_count below).
ANCHOR_RARE = int(os.environ.get("SEARCH_ANCHOR_RARE", "20"))
# Wide rapidfuzz scan: गोगुल sits far past the default top-50 of a 22k vocab.
ANCHOR_SCAN = int(os.environ.get("SEARCH_ANCHOR_SCAN", "600"))
# THE ONE-OFF MISSPELLING (2026-09-17). "cochin shipyard" found nothing on
# TimesNowNavbharat, which wrote "कोचिन शिपियाड" once. Three rules above each
# shut it out: neither कोचिन (100 chunks) nor शिपयार्ड is 10x the other, so
# there was no anchor; a neighbour seen once needs a rare anchor; and the
# ASR's "कोचीन शिप यार्ड" (10 chunks) is two words where one was typed.
#
# All three are relaxed ONLY for spellings that read almost the same as the
# word they stand in for — ANCHOR_CLOSE_SCORE, the Close tab's own bar — and
# are long enough for one edit not to make another word (अदानी पार, "across",
# is one edit from पावर and scores 86). Measured on eight company names: the
# loose version added टाटा ट्रस्ट to tata motors and अदानी पोर्ट्स to adani
# power; this one adds only garbles and splits of the name itself
# (कोचिन शिपियाड, मझगाँव डॉक, हिंदुस्तान एरनोटिक्स, अशोक ले लैंड).
#   * a word attested ANCHOR_WEAK_MIN times anchors too, for close spellings;
#   * a neighbour seen once is admitted at close similarity;
#   * two words the ASR split out of one are joined and compared, at
#     ANCHOR_SPLIT_SCORE — a split is the same letters with a space, so near
#     100, and anything looser was "भारत का इलेक्ट्रिक".
ANCHOR_WEAK_MIN = int(os.environ.get("SEARCH_ANCHOR_WEAK_MIN", "20"))
ANCHOR_CLOSE_SCORE = float(os.environ.get("SEARCH_ANCHOR_CLOSE_SCORE", "85"))
ANCHOR_CLOSE_MIN_LEN = int(os.environ.get("SEARCH_ANCHOR_CLOSE_MIN_LEN", "5"))
ANCHOR_SPLIT_SCORE = float(os.environ.get("SEARCH_ANCHOR_SPLIT_SCORE", "95"))
# rapidfuzz scan width for the shaky token. 50 (the default elsewhere) returns
# only near-identical spellings; the real garbles sit past rank 50.
# Grammar that follows any anchor and is never the entity. The similarity
# floor already rejects these; listing them keeps the ranking honest when a
# short function word happens to score near a short name.
STOP_NEXT = {"के", "का", "की", "को", "में", "से", "पर", "पे", "ने", "और",
             "तो", "भी", "है", "हैं", "था", "थी", "कर", "करके", "जो", "ये",
             "यह", "वो", "एक", "कि", "इस", "उस"}


_neigh_cache = {}
_neigh_stamp = None


def _anchor_neighbours(anchor, language, offset, limit=5000, span=1):
    """Words the corpus actually puts next to `anchor` (offset -1 or +1).

    This is the whole trick, and it is why the vocabulary scan above cannot
    do the job. Ranking 22k vocabulary words by similarity to जेमिनी buries
    the real garbles: जमीन lands at rank 33, जेमीनार 55, चेमिना 378, and
    जमुनाई/जमुना/जमाना never surface at all — hundreds of unrelated words
    score higher. Reaching them by breadth would mean hundreds of FTS probes
    per search.

    Ask the corpus instead. Only ~300 distinct words ever follow गूगल, so the
    garbles are competing against 300 candidates rather than 22,000 and rise
    straight to the top. It costs one indexed FTS lookup: 27 ms, against
    6.4 s for the LIKE scan the same question needs without the index.

    span=2 counts the TWO words on that side, as "w1 w2" — how a word the ASR
    split in half (शिप यार्ड) is found.
    """
    global _neigh_cache, _neigh_stamp
    stamp = suggest.vocab_stamp()
    key = (anchor, language, offset, span)
    with _lock:
        if _neigh_stamp != stamp:
            _neigh_cache, _neigh_stamp = {}, stamp
        hit = _neigh_cache.get(key)
    if hit is not None:
        return hit
    rows = db.query(
        """SELECT text FROM segments
            WHERE tsv @@ plainto_tsquery('hindi_fts', %s) LIMIT %s""",
        (anchor, limit))
    counts = {}
    for r in rows:
        toks = r["text"].split()
        for i, w in enumerate(toks):
            if w != anchor:
                continue
            j = i + offset
            lo, hi = (j, j + span) if offset > 0 else (j - span + 1, j + 1)
            if 0 <= lo and hi <= len(toks):
                w = " ".join(toks[lo:hi])
                counts[w] = counts.get(w, 0) + 1
    with _lock:
        _neigh_cache[key] = counts
    return counts


def anchored_variants(term, language, min_score=None):
    """(phrase variants, anchor token) for a multi-word term, or ([], None).

    Keeps the well-attested token fixed and re-spells only the shaky one from
    the words the corpus actually places beside the anchor, so every variant
    returned is pinned by a word the corpus agrees on.
    """
    scored, anchor = anchored_variants_scored(term, language, min_score)
    return [p for p, _close in scored], anchor


def anchored_variants_scored(term, language, min_score=None):
    """([(phrase, close)], anchor token) — anchored_variants, plus whether each
    phrase is a CLOSE spelling of the term.

    Close is judged on the word that was swapped, never on the whole phrase: a
    phrase that keeps the long anchor right reads like the term whatever sits
    beside it — हुई ब्रिक्स ("happened BRICS", 218 chunks) and इन ब्रिक्स read
    85.7% like "i brics" — so close means the swapped word itself reads at
    ANCHOR_CLOSE_SCORE and is ANCHOR_CLOSE_MIN_LEN long (कोचिन शिपियाड), or is
    the typed word split in two (कोचीन शिप यार्ड).
    """
    if not language:
        return [], None
    tokens = term.split()
    if len(tokens) < 2:
        return [], None
    vocab = suggest.vocab_for(language)
    if not vocab:
        return [], None
    counts = [vocab.get(t, 0) for t in tokens]
    ai = max(range(len(tokens)), key=lambda i: counts[i])
    others = [c for i, c in enumerate(counts) if i != ai] or [0]
    # An anchor must be both attested and decisively more attested than what
    # it is vouching for; otherwise this is a loose search wearing a hat.
    dominant = counts[ai] > 0 and counts[ai] >= ANCHOR_RATIO * max(others)
    # A merely well-attested word anchors too, but only for spellings that
    # read almost the same (see ANCHOR_WEAK_MIN).
    weak = [i for i in range(len(tokens))
            if counts[i] >= ANCHOR_WEAK_MIN and not (dominant and i == ai)]
    if not dominant and not weak:
        return [], None

    floor = ANCHOR_MIN_SCORE if min_score is None else min_score
    anchor = tokens[ai] if dominant else tokens[weak[0]]
    # (anchor index, anchor spelling, similarity floor). The typed anchor
    # first, then its own near spellings, so a phrase whose BOTH halves the ASR
    # mangled ("गोगुल जमुना") is still reachable.
    plans = []
    if dominant:
        plans.append((ai, tokens[ai], floor))
    plans.extend((i, tokens[i], ANCHOR_CLOSE_SCORE) for i in weak)
    # EVERY word's own corpus spellings anchor too, not just the dominant
    # word's. A chunk where the ASR mangled BOTH halves is reachable no other
    # way: TimesNowNavbharat wrote Cochin Shipyard as "कोचिंग शिपियार्ड" (17
    # chunks), and कोचिंग is only 80% of कोचिन — under the vocabulary floor —
    # so it surfaces only by asking what stands in front of शिपियार्ड, which
    # is itself a misspelling and so never an anchor before this.
    if ANCHOR_SELF_MAX:
        for i, tok in enumerate(tokens):
            n_self = 0
            for w, _s in _token_fuzzy(tok, language, ANCHOR_SELF_SCORE,
                                      limit=ANCHOR_SCAN, first_letter=False):
                if w == tok:
                    continue
                plans.append((i, w, floor))
                n_self += 1
                if n_self >= ANCHOR_SELF_MAX:
                    break
    out = {}
    for pai, a, plan_floor in plans:
      strict = plan_floor >= ANCHOR_CLOSE_SCORE
      for i, tok in enumerate(tokens):
        if i == pai:
            continue
        neigh = _anchor_neighbours(a, language, i - pai)
        target = matcher.phon(tok)
        long_enough = len(target) >= ANCHOR_CLOSE_MIN_LEN
        if strict and not long_enough:
            continue
        # Scale the evidence bar to the evidence available. A common anchor
        # can afford to demand repetition; a RARE one cannot, and demanding it
        # excludes precisely the case this loop exists for. गोगुल appears 4
        # times and has two neighbours total — यमुना and जमुना, once each — so
        # a flat min-count of 2 silently threw away every both-halves-garbled
        # phrase. A one-off beside a 4-occurrence anchor is not noise; there is
        # nothing else it could be.
        min_count = ANCHOR_MIN_COUNT if sum(neigh.values()) >= ANCHOR_RARE \
            else 1
        # NO opening-consonant guard here, deliberately — user's call
        # 2026-09-08 after seeing both numbers. `_token_fuzzy.admit()` enforces
        # one because it ranks against 22k vocabulary words, where a leading
        # edit really does mean a different word. Here the anchor has already
        # cut the field to ~300 corpus neighbours, so the guard buys little and
        # costs real mentions: it dropped चेमिना (7) and चेमिलाए (5), which are
        # Gemini said with the ASR hearing *ch* for *j*, and took
        # google gemini 204 -> 199 and adani power 298 -> 256.
        scored = []
        for w, n in neigh.items():
            if w == tok or w in STOP_NEXT:
                continue
            sc = fuzz.ratio(target, matcher.phon(w))
            if sc < plan_floor:
                continue
            # A one-off is noise unless it reads almost the same (कोचिन
            # शिपियाड, once, on TimesNowNavbharat).
            if n < min_count and not (long_enough and sc >= ANCHOR_CLOSE_SCORE):
                continue
            scored.append((sc, n, w, long_enough and sc >= ANCHOR_CLOSE_SCORE))
        # The ASR splitting the word in two (कोचीन शिप यार्ड): the two words
        # on that side, joined, must read as the typed word.
        if abs(i - pai) == 1 and long_enough:
            for w, n in _anchor_neighbours(a, language, i - pai, span=2).items():
                w1, w2 = w.split(" ", 1)
                if w1 in STOP_NEXT or w2 in STOP_NEXT or matcher.phon(w1) == target \
                        or matcher.phon(w2) == target:
                    continue
                sc = fuzz.ratio(target, matcher.phon(w1 + w2))
                if sc >= ANCHOR_SPLIT_SCORE:
                    scored.append((sc, n, w, True))
        # Rank by HOW OFTEN the corpus puts the word here, not by how close
        # it looks. Similarity is already satisfied by the floor, and past it
        # frequency is the better evidence: जेमेनाई scores only 62 but the ASR
        # produced it 16 times after गूगल, while जर्मनी (Germany) and सेमिनार
        # score higher and appear once each. Ranking on score promotes the
        # one-off lookalikes and buries the real spellings.
        scored.sort(key=lambda t: (-t[1], -t[0]))
        for _sc, _n, w, close in scored[:ANCHOR_MAX_VARIANTS]:
            phrase = list(tokens)
            phrase[pai] = a          # the anchor spelling this batch came from
            phrase[i] = w
            key = " ".join(phrase)
            out[key] = out.get(key, False) or (close and a == tokens[pai])
    return list(out.items()), anchor


def inflected_forms(term, language):
    """Corpus words that are `term` followed ONLY by combining marks.

    Whole-word search means महिंद्र no longer finds महिंद्रा and सरकार no
    longer finds सरकारों — a real loss, because those are the same word
    wearing a suffix. Plain prefix matching would bring them back, but it also
    brings back everything the whole-word change was made to kill (सिस inside
    सिस्टम, सीज inside सीजन).

    The line between the two is whether the extension opens a NEW SYLLABLE.
    An Indic inflection is matras and anusvaras — Unicode categories Mn/Mc,
    which cannot stand alone:

        सरकार  + ों   -> all combining  -> same word, inflected
        महिंद्र + ा    -> all combining  -> same word
        सिस    + ्टम  -> virama + consonants -> सिस्टम, a different word
        सीज    + न    -> a consonant     -> सीजन, a different word

    So an extension of pure combining marks is admitted and anything that
    starts a new syllable is not. This is a whole-word match against a real
    corpus word either way — never a prefix query against arbitrary text.

    Multi-word terms are handled by the caller, per token.
    """
    if not language or not term:
        return []
    vocab = suggest.vocab_for(language)
    if not vocab:
        return []
    # Bisect, not a scan. This is called once per candidate spelling and a
    # search resolves 150-400 of them, so a full pass over the vocabulary here
    # is a full pass per spelling: measured at 163k Hindi words that was ~0.03 s
    # each and ~0.9 s per search, and it grows with the vocabulary forever. The
    # sorted list rides the same per-generation cache as the phon index.
    _pm, _w, _pw, sorted_words = _phon_data(language)
    out = []
    i = bisect.bisect_right(sorted_words, term)
    while i < len(sorted_words):
        word = sorted_words[i]
        if not word.startswith(term):
            break
        i += 1
        ext = word[len(term):]
        if ext and all(unicodedata.category(ch)[0] == "M" for ch in ext):
            out.append(word)
    # Best-attested first, so a cap upstream keeps the useful ones.
    return sorted(out, key=lambda w: (-vocab[w], w))


def attested(term, language):
    """True when every token of `term` appears in the corpus verbatim.

    Distinguishes a tier-1 hit from a tier-2 one for reporting, without a
    second query: a typed बाज़ार is not attested (the corpus has बाजार), so
    its results came from the phonetic expansion even though both spellings
    are searched together. Roman terms have no corpus form and are reported
    on their transliterations, so they count as attested."""
    if not language:
        return True
    vocab = suggest.vocab_for(language)
    return all(tok in vocab for tok in term.split())


def resolve_native(term, language, min_score=None):
    """Phonetic variants for a native-script term (no corpus scan when the
    term is already attested — the common case, and the hot path)."""
    return phonetic_variants(term, language)


# --------------------------------------------------------------------------
# roman (English-channel) matching
# --------------------------------------------------------------------------
# Everything above indexes Indic vocabulary only, so English transcripts were
# reachable letter for letter and no other way: no phonetic fold, no fuzzy
# neighbour, no anchored phrase. The English ASR misspells names exactly like
# the Indic ones — measured 2026-09-17, English channels write Cochin Shipyard
# as "coaching shipyard" in 57 chunks and "kochi shipyard" in 2, BRICS as
# "bricks" in 1,874, Operation Sindoor as "sindhoor", "sindur", "sindhu" — so
# a roman term missed all of them, and a roman term that was itself typed
# loosely ("coachin shipyard") missed the correct English spelling too.
#
# The same three steps apply, with a phonetic CODE standing in for phon():
# double metaphone folds the consonant classes the way phon() folds matras.
# Candidates go back through the ordinary path — _spelling_hits proves they
# exist, _variant_bands bands them by how they read, spelling_check drops the
# ones that are other words — so this adds a source, not a second pipeline.
ROMAN = os.environ.get("SEARCH_ROMAN", "1") != "0"
# Similarity floor for a single word. Lower than MIN_SCORE because the
# phonetic code has already vouched for the sound: "kochi"/"cochin" is 73.
ROMAN_MIN_SCORE = float(os.environ.get("SEARCH_ROMAN_MIN_SCORE", "60"))
ROMAN_PER_TOKEN = int(os.environ.get("SEARCH_ROMAN_PER_TOKEN", "8"))
ROMAN_PHRASE_PER_TOKEN = int(os.environ.get("SEARCH_ROMAN_PHRASE_PER_TOKEN", "5"))
ROMAN_MAX_VARIANTS = int(os.environ.get("SEARCH_ROMAN_MAX_VARIANTS", "60"))
# Chunks read around a correctly-heard word to see what the transcripts put
# beside it — the roman half of the anchored expansion.
ROMAN_NEIGHBOUR_CHUNKS = int(os.environ.get("SEARCH_ROMAN_NEIGHBOUR_CHUNKS", "2000"))
ROMAN_NEIGHBOUR_SCORE = float(os.environ.get("SEARCH_ROMAN_NEIGHBOUR_SCORE", "75"))
ROMAN_MIN_WORD_CHUNKS = 3

_roman = {"stamp": None, "words": {}, "keys": {}, "building": False}
_roman_lock = threading.Lock()


def _metaphone(word):
    try:
        from metaphone import doublemetaphone
    except ImportError:
        return ()
    try:
        return tuple(k for k in doublemetaphone(word) if k)
    except Exception:
        return ()


def _roman_fold(s):
    return "".join(ch for ch in (s or "").lower() if ch.isalnum())


def _roman_index():
    """({word: chunks}, {phonetic code: [word]}) over the roman words the
    archive holds — 494k of them, ~30 s to build.

    NEVER blocks a search. The first search after a restart (and any search
    while ingest's new vocabulary is being folded in) gets what is in hand,
    which at the very start is nothing, and starts the build behind it;
    `roman_pending` tells the caller not to cache that answer."""
    stamp = suggest.vocab_stamp()
    with _roman_lock:
        if _roman["stamp"] == stamp and _roman["words"]:
            return _roman["words"], _roman["keys"]
        if not _roman["building"]:
            _roman["building"] = True
            threading.Thread(target=_build_roman_index, args=(stamp,),
                             daemon=True).start()
        return _roman["words"], _roman["keys"]


def roman_pending():
    """True while the roman index is still being built — the answer a search
    gives now would be missing its English spellings."""
    if not ROMAN:
        return False
    with _roman_lock:
        return bool(_roman["building"]) or not _roman["words"]


def roman_index_empty():
    """True only while the index has NOTHING to answer with.

    Different from `roman_pending`, and the difference decides whether an
    answer may be CACHED. `roman_pending` is also true throughout a refresh
    over existing content, and on this archive a refresh is close to
    permanent: the index is keyed on the same (COUNT, MAX id) stamp as the
    vocabulary, rebuilding takes ~30 s over 506k words, and ingest moves that
    stamp every few seconds — so "building" is the normal state, not an
    exceptional one. Treating it as "the answer is incomplete, do not store
    it" meant almost nothing was ever cached.

    An index that is merely refreshing still answers with the whole corpus as
    of a few seconds ago, which is what every other search cache already
    accepts. An EMPTY one answers [] and silently drops every English
    spelling — that is the only state worth refusing to cache.
    """
    if not ROMAN:
        return False
    with _roman_lock:
        return not _roman["words"]


def _build_roman_index(stamp):
    try:
        rows = db.query("SELECT term, doc FROM segments_vocab "
                        "WHERE term ~ '^[a-z]{2,}$'")
        words = {r["term"]: r["doc"] for r in rows}
        keys = {}
        for word in words:
            for code in _metaphone(word):
                keys.setdefault(code, []).append(word)
        with _roman_lock:
            _roman.update({"stamp": stamp, "words": words, "keys": keys})
        return words, keys
    finally:
        with _roman_lock:
            _roman["building"] = False


def _roman_token(token, limit):
    """The archive's roman words that SOUND like `token` (same phonetic code)
    or are spelled within MIN_SCORE of it, best first."""
    words, keys = _roman_index()
    if not words:
        return []
    pool = {w for code in _metaphone(token) for w in keys.get(code, ())}
    pool |= {w for w, _s, _i in process.extract(token, list(words), scorer=fuzz.ratio,
                                                limit=15, score_cutoff=MIN_SCORE)}
    scored = [(w, fuzz.ratio(token, w)) for w in pool if w != token]
    scored = [(w, s) for w, s in scored if s >= ROMAN_MIN_SCORE]
    scored.sort(key=lambda ws: (-ws[1], -words.get(ws[0], 0)))
    return scored[:limit]


def _roman_neighbours(tokens):
    """Phrases the transcripts put where the term would be, read off the
    chunks that contain one of its words in the right position.

    This is what reaches "coaching shipyard": no per-word similarity brings
    "coaching" near "cochin" (the sound differs by a whole syllable), but the
    corpus says what stands in front of "shipyard"."""
    import tsquery
    words, _keys = _roman_index()
    want = " ".join(tokens)
    out = {}
    for i, token in enumerate(tokens):
        if words.get(token, 0) < ROMAN_MIN_WORD_CHUNKS:
            continue
        expr = tsquery.phrase(token)
        if not expr:
            continue
        rows = db.query(
            "SELECT text FROM (SELECT text FROM segments "
            "WHERE tsv @@ to_tsquery('hindi_fts', %s) OFFSET 0) x LIMIT %s",
            (expr, ROMAN_NEIGHBOUR_CHUNKS))
        for row in rows:
            said = [_roman_fold(w) for w in (row["text"] or "").lower().split()]
            for j, word in enumerate(said):
                if word != token:
                    continue
                start = j - i
                if start < 0 or start + len(tokens) > len(said):
                    continue
                phrase = " ".join(said[start:start + len(tokens)])
                if phrase == want or not all(said[start:start + len(tokens)]):
                    continue
                score = fuzz.ratio(_roman_fold(want), _roman_fold(phrase))
                if score >= ROMAN_NEIGHBOUR_SCORE:
                    out[phrase] = score
    return sorted(out.items(), key=lambda ps: -ps[1])


def roman_variants(term):
    """Roman spellings of `term` the archive actually holds — the English
    half of what transliteration does for the Indic scripts."""
    if not ROMAN or not term or not term.isascii():
        return []
    tokens = [_roman_fold(t) for t in term.lower().split()]
    tokens = [t for t in tokens if t]
    if not tokens:
        return []
    if len(tokens) == 1:
        return [w for w, _s in _roman_token(tokens[0], ROMAN_PER_TOKEN)]
    per_token = [[w for w, _s in _roman_token(t, ROMAN_PHRASE_PER_TOKEN)] + [t]
                 for t in tokens]
    combos = [[]]
    for options in per_token:
        combos = [c + [w] for c in combos for w in options][:ROMAN_MAX_VARIANTS * 2]
    out = {" ".join(c) for c in combos} - {" ".join(tokens)}
    out |= {p for p, _s in _roman_neighbours(tokens)}
    # Ranked by how they read, since _spelling_hits pays one probe each.
    ranked = sorted(out, key=lambda p: -fuzz.ratio(_roman_fold(" ".join(tokens)),
                                                   _roman_fold(p)))
    return ranked[:ROMAN_MAX_VARIANTS]
