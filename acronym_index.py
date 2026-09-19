"""Corpus words that are initialisms, indexed by what they spell.

Search resolves a roman term by GENERATING the spellings a language might use
and asking the index whether it has them. For ordinary words that works: the
beam proposes a handful of spellings and one of them is the transcript's. For
an initialism it cannot, because the spelling is a cross-product — every
letter has several plausible names in the script, and the number of ways to
write a four-letter acronym runs into the hundreds. Whatever the generator's
cap, the combination on air may sit outside it, and then the exact word an
operator typed returns nothing:

    NHAI      Hindi एनएचएआई   35 segments   generated, found
              Odia  ଏନ୍ଏଚ୍ଏଆଇ  3 segments   N + H + AI, not N + H + A + I

Reading is the direction that is not a cross-product. A word made entirely of
letter names decomposes exactly one way, so this module walks the corpus
vocabulary once per language, keeps the words that decompose, and stores what
each one reads as. A query then LOOKS UP its own letters instead of guessing
how they were written — which finds the Odia spelling above, and every other
combination the generator would have had to enumerate.

The readings are compared with the same fuzzy floor the rest of search uses,
because a broadcast writes what it hears: the Odia transcript spells four
letters with three names, and NHI is what its word says. An inexact reading is
still a different acronym (SBI is not SEBI), so the caller bands them apart.
"""
import threading

import requests
from rapidfuzz import fuzz

import languages
import suggest
import translit_cache
import translit_letters
import transliterate

# Cached with the vocabulary it is built from: an index that outlived an
# ingest would keep saying a word is not in the corpus after it arrived.
_lock = threading.Lock()
_index = {}          # language -> (vocab stamp, {reading: [word, ...]})
_building = set()    # languages whose table is being refreshed right now
_letters = {}        # language -> {letter: [name, ...]} or None

# Letters, not text: a reading is an initialism and its language is irrelevant
# to whether two of them are the same one.
MIN_LETTERS = 2

# A word spelled with any ALTERNATE letter name has to be longer than that.
# The alternates are the short-vowel spellings the ASR uses (जे -> ज, ई -> इ),
# which are one character each, and at two letters an ordinary word falls
# apart into them: इसी is "isi" in 6496 segments and decomposes as E + C, जज
# is "judge" and decomposes as J + J. Three letters is where the decomposition
# stops being a coincidence — बीजेपी has one reading and it is BJP — while the
# two-letter initialisms worth having (टीवी, जेपी) are all spelled with the
# primary names anyway and are unaffected.
MIN_LETTERS_WITH_ALTERNATE = 3


def _service_letters(lang):
    """The letter-name table for one language, from the service, cached in
    SQLite so it survives a restart (deriving one is 26 beam calls)."""
    params = f"v{translit_cache.SCHEMA_VERSION}:letters"
    got = translit_cache.get("letters", lang, lang, params)
    if got is not None:
        return got
    try:
        r = requests.get(f"{transliterate.SERVICE_URL}/letters",
                         params={"lang": lang}, timeout=60)
        r.raise_for_status()
        table = r.json().get("letters") or {}
    except Exception:
        return {}                  # service down: no index, not a wrong one
    if table:
        translit_cache.put("letters", lang, lang, params, table)
    return table


def letter_names(lang):
    """{letter: [name, ...]} — hand-written where there is one, else derived."""
    with _lock:
        if lang in _letters:
            return _letters[lang]
    table = (translit_letters.LETTER_NAMES.get(lang)
             or (_service_letters(lang) if lang in languages.XLIT_CODES else {}))
    with _lock:
        _letters[lang] = table
    return table


def _reader(table):
    """(names by first character, longest first) for the decomposition walk.

    Longest first so एनडी is read as N+D rather than as N and then a dead end,
    and bucketed by first character so a word that is not an initialism — the
    overwhelming majority — is rejected on its first letter instead of against
    every name in the table.

    Each entry carries whether it is the letter's primary spelling, because a
    reading assembled from alternates has to clear a higher bar.
    """
    by_first = {}
    for letter, names in (table or {}).items():
        for i, name in enumerate(names):
            if name:
                by_first.setdefault(name[0], []).append((name, letter, i == 0))
    for names in by_first.values():
        names.sort(key=lambda n: -len(n[0]))
    return by_first


def _read(word, by_first):
    """'एनएचएआई' -> 'NHAI', or None when the word is not spelled out.

    Greedy longest-match, no backtracking: the same walk the service uses to
    read an initialism back, and the same limitation. A word both spellable
    two ways and only valid the shorter way does not occur — letter names in a
    script are not prefixes of one another except by length.
    """
    rest, out, alt = word, [], False
    while rest:
        for name, letter, primary in by_first.get(rest[0], ()):
            if rest.startswith(name):
                out.append(letter)
                alt = alt or not primary
                rest = rest[len(name):]
                break
        else:
            return None
    need = MIN_LETTERS_WITH_ALTERNATE if alt else MIN_LETTERS
    return "".join(out).upper() if len(out) >= need else None


def _build_readings(lang):
    """The walk itself — every vocabulary word read as an initialism."""
    table = letter_names(lang)
    out = {}
    if table:
        by_first = _reader(table)
        for word in suggest.vocab_for(lang):
            if " " in word:
                continue
            read = _read(word, by_first)
            if read:
                out.setdefault(read, []).append(word)
    return out


def _refresh(lang, stamp):
    try:
        out = _build_readings(lang)
        with _lock:
            _index[lang] = (stamp, out)
    except Exception:
        pass
    finally:
        with _lock:
            _building.discard(lang)


def readings(lang):
    """{'NHAI': ['एनएचएआई', ...]} for one language's vocabulary.

    A STALE table is served while a fresh one builds behind it; only a
    language with no table at all waits for one. Reading every word in the
    archive as an initialism is two million walks, and the vocabulary stamp
    that invalidates it is the segment count, which ingest moves continuously
    — so the table was being rebuilt from scratch on a search whose answer it
    would have got right anyway. The vocabulary only grows, so the stale table
    can be missing recent words but is never wrong about the ones it has.
    """
    stamp = suggest.vocab_stamp()
    with _lock:
        got = _index.get(lang)
        if got and got[0] == stamp:
            return got[1]
        if got and lang not in _building:
            _building.add(lang)
            threading.Thread(target=_refresh, args=(lang, stamp),
                             daemon=True).start()
        if got:
            return got[1]
    # Built outside the lock: a first build must not block other languages.
    out = _build_readings(lang)
    with _lock:
        _index.setdefault(lang, (stamp, out))
        return _index[lang][1]


def spellings(acronym, lang, min_score=100):
    """(exact, near) — corpus words that spell this acronym.

    `exact` read back as the acronym itself. `near` read as one close enough
    to be the same name written with a different number of letter names —
    NHAI and NHI on the same word — and are separated because a near reading
    is also how SBI reaches SEBI, which is a different organisation.
    """
    acronym = (acronym or "").upper()
    if len(acronym) < MIN_LETTERS:
        return [], []
    idx = readings(lang)
    exact = list(idx.get(acronym, ()))
    near = []
    if min_score < 100:
        for read, words in idx.items():
            if read != acronym and fuzz.ratio(read, acronym) >= min_score:
                near.extend(words)
    return exact, list(dict.fromkeys(near))
