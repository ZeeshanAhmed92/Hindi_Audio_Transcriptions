"""IndoWordNet synonyms for translated keyword variants.

The third variant source, and the one that fixes what the other two cannot:

    keyword ─┬─ transliterate  how it SOUNDS   प्राइम मिनिस्टर
             ├─ translate      what it MEANS   लाभ
             └─ synonyms       WHAT ELSE IT IS CALLED   मुनाफा, फायदा, नफा

Translation returns ONE word per language and picks a register. Measured on
this corpus that register is consistently the formal one, while broadcasts use
the colloquial: लाभ is there (2,066 segments) but मुनाफा (1,366) and फायदा
(2,602) were unreachable, and "quarterly results" translated to तिमाही परिणाम
which occurs 0 times against तिमाही नतीजे's 34.

IndoWordNet is a curated synset dictionary, not a distributional model, so a
synset is a genuine synonym group — antonyms live in a SEPARATE relation file
and never leak in. That is the difference between this and word embeddings,
where नुकसान ("loss") would sit next to लाभ because they share every context.

SENSE SELECTION, and why it costs nothing here
----------------------------------------------
A word belongs to several synsets and only one is meant. बाढ़ has five: flood,
abundance, a blade's edge, growth. Expanding all of them would put सरप्लस and
धार into a flood search — the same class of junk as the पानी incident.

IndoWordNet's synset ids are SHARED ACROSS LANGUAGES (29,627 ids common to
Hindi and Marathi alone), and translate.py has already produced the same
keyword in 22 of them. So the languages vote: "flood" gives Hindi बाढ़, Marathi
पूर and Gujarati પૂર, all three of which are members of synset 3869 — and of
no other. The right sense is the one several languages agree on, which needs
no model, no threshold and no corpus statistics.

A word whose senses get no agreement is left alone rather than guessed at.
"""
import os
import threading

import languages

DATA_DIR = os.environ.get(
    "IWN_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "Models", "indowordnet", "synsets"))

ENABLED = os.environ.get("SYNONYM_VARIANTS", "1") == "1"

# Pipeline language name -> IndoWordNet file suffix. Four of the pipeline's 22
# have no WordNet at all (Dogri, Maithili, Santali, Sindhi) and simply get no
# synonyms; `oriya` is this dataset's spelling of Odia.
LANG_FILE = {name: name for name in languages.LANGUAGES}
LANG_FILE["odia"] = "oriya"
for _absent in ("dogri", "maithili", "santali", "sindhi"):
    LANG_FILE.pop(_absent, None)

# Most synonyms to take from one synset. The long synsets are the abstract ones
# (अधिकता has 31 members, most of them literary), and every extra spelling is
# another corpus probe; the useful colloquial alternates are near the front.
MAX_PER_SYNSET = int(os.environ.get("SYNONYM_MAX", "12"))

# Languages that must independently agree before an ambiguous word is expanded.
# One language cannot disambiguate itself, and demanding three loses genuine
# senses that only the bigger WordNets carry.
MIN_VOTES = 2

_data = {}
_lock = threading.Lock()


def _load(lang):
    """({synset_id: [lemma, ...]}, {lemma: {synset_id, ...}}) for one language."""
    with _lock:
        if lang in _data:
            return _data[lang]
    ids, byword = {}, {}
    path = os.path.join(DATA_DIR, f"all.{LANG_FILE.get(lang, lang)}")
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 4:
                    continue
                sid = parts[0]
                lemmas = [w.strip() for w in parts[1].split(",") if w.strip()]
                if not lemmas:
                    continue
                ids[sid] = lemmas
                for w in lemmas:
                    byword.setdefault(w, set()).add(sid)
    except OSError:
        ids, byword = {}, {}          # no WordNet for this language: no synonyms
    with _lock:
        _data[lang] = (ids, byword)
    return ids, byword


def available(lang):
    return bool(_load(lang)[0])


def _tokens(form):
    return [t for t in form.split() if t]


def expand(translations):
    """{lang: [synonym, ...]} for a keyword's translations.

    `translations` is translate.variants_for's answer — {lang: [form, ...]} —
    and the vote that picks a sense is taken across its languages, so this
    must be given the WHOLE dict, never one language at a time.

    Multi-word translations are expanded by substitution rather than looked up
    whole: तिमाही परिणाम is in no synset, but परिणाम is, so its synset yields
    तिमाही नतीजे and तिमाही रिजल्ट — which is the form the corpus actually has.
    """
    if not ENABLED or not translations:
        return {}

    # Which synsets does each language's translation touch, and through which
    # token — the token is needed to substitute back into a phrase.
    hits = {}                       # lang -> {sid: token}
    for lang, forms in translations.items():
        _ids, byword = _load(lang)
        if not byword:
            continue
        found = {}
        for form in forms or []:
            for tok in _tokens(form):
                for sid in byword.get(tok, ()):
                    found.setdefault(sid, tok)
        if found:
            hits[lang] = found

    # Cross-lingual vote: how many languages put this synset id in play.
    votes = {}
    for found in hits.values():
        for sid in found:
            votes[sid] = votes.get(sid, 0) + 1
    if not votes:
        return {}

    # The winner is decided PER TOKEN, not once for the whole keyword. A
    # phrase has a content word per position and each needs its own sense:
    # scoring globally let तिमाही's synset outvote परिणाम's, so "quarterly
    # results" expanded the "quarterly" half and left परिणाम — the half that
    # actually had to become नतीजे — untouched.
    chosen = set()
    for lang, found in hits.items():
        _ids, byword = _load(lang)
        per_token = {}
        for sid, tok in found.items():
            per_token.setdefault(tok, []).append(sid)
        for tok, sids in per_token.items():
            best = max(votes[s] for s in sids)
            if best >= MIN_VOTES:
                chosen.update(s for s in sids if votes[s] == best)
            elif len(byword.get(tok, ())) == 1:
                # Unambiguous: one sense, nothing to disambiguate, no vote
                # needed. Anything else is left alone rather than guessed at.
                chosen.update(sids)
    if not chosen:
        return {}

    out = {}
    for lang, found in hits.items():
        ids, _byword = _load(lang)
        forms = translations.get(lang) or []
        got = []
        for sid in chosen & set(found):
            tok = found[sid]
            for syn in ids.get(sid, [])[:MAX_PER_SYNSET]:
                if syn == tok:
                    continue
                # Substitute into every form the token appeared in, so a
                # phrase keeps its other words (तिमाही परिणाम -> तिमाही नतीजा)
                # and a single word is simply replaced.
                for form in forms:
                    toks = _tokens(form)
                    if tok in toks:
                        got.append(" ".join(syn if t == tok else t
                                            for t in toks))
        if got:
            out[lang] = list(dict.fromkeys(got))
    return out
