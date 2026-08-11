"""Tiered resolution of a search term to spellings the corpus really contains.

/api/dash/search matches text literally (FTS phrase-prefix, LIKE fallback), so
a term differing from the ASR spelling by one mark finds nothing: the corpus
says बाजार, an operator pasting from a ByT5-corrected export types बाज़ार, and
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
_index = {}     # {lang: (phon_map, words, phon_words)}
_index_stamp = None


def _phon_data(language):
    """(phon_map, words, phon_words, sorted_words) for one language.

    phon_map is {phon(word): [word, ...]} best-attested first; words and
    phon_words are positionally-aligned lists for rapidfuzz. sorted_words is
    the same vocabulary in lexicographic order, which turns the prefix scan
    inflected_forms needs into a bisect.

    All built once per vocab generation — phon() over the vocabulary costs
    around a second, which is fine as a cache fill and far too slow per
    candidate lookup (the compound-split path alone probes it once per split
    position).
    """
    global _index, _index_stamp
    stamp = suggest.vocab_stamp()
    with _lock:
        if _index_stamp != stamp:
            _index, _index_stamp = {}, stamp
        data = _index.get(language)
        if data is None:
            vocab = suggest.vocab_for(language)
            words = sorted(vocab, key=lambda w: -vocab[w])
            phon_words = [matcher.phon(w) for w in words]
            phon_map = {}
            for word, pw in zip(words, phon_words):
                phon_map.setdefault(pw, []).append(word)
            data = (phon_map, words, phon_words, sorted(vocab))
            _index[language] = data
        return data


def _token_phonetic(token, language):
    """Corpus spellings phon-equal to one token (excluding the token itself)."""
    phon_map, _, _, _ = _phon_data(language)
    return [w for w in phon_map.get(matcher.phon(token), []) if w != token]


def _token_fuzzy(token, language, min_score):
    """[(word, score)] for one token, best first, above min_score.

    Scored on phon() forms so a nukta/vowel-length difference costs nothing
    and the budget is spent on real character errors.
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
        if word[:1] != token[:1] and not (
                short and Levenshtein.distance(anchor, phon_words[i]) <= 1):
            return
        scored[word] = max(scored.get(word, 0.0), score)

    for _, score, i in process.extract(anchor, phon_words, scorer=fuzz.ratio,
                                       score_cutoff=min_score, limit=50):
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
