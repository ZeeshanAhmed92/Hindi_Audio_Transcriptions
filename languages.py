"""The one table of languages the pipeline can transcribe.

Everything else derives from here — the ASR checkpoint paths, the queue's
accepted `language` values, the script ranges search uses to tell what was
typed, and the script name the LLM review prompt states. Before this module
the same facts were written out separately in app.py, dashboard.py,
transliterate.py, llm_correct.py and translit_service/app.py, and adding a
language meant finding all five.

The script of each language is NOT folklore: it was read out of the
checkpoints' own `model_config.yaml`, whose per-language `vocab_path` says
exactly which glyphs that head can emit. Two entries surprise people and are
worth stating because guessing them wrongly is silent:

  sd  (Sindhi)   Devanagari, NOT Perso-Arabic
  mni (Manipuri) Meetei Mayek, NOT Bengali

`xlit` is the IndicXlit code for roman->native search transliteration, which
is not always the ISO code (Konkani is `gom` there). None means IndicXlit has
no model for it: native-script search still works, roman search does not.

translit_service/app.py deliberately does NOT import this module — it runs in
its own venv and importing the repo pulls in torch. Its copy is generated
from this table; see SERVICE_LANGS below.
"""

# name -> (iso code, script, unicode range, indicxlit code or None)
LANGUAGES = {
    "assamese":   ("as",  "Bengali",     (0x0980, 0x09FF), "as"),
    "bengali":    ("bn",  "Bengali",     (0x0980, 0x09FF), "bn"),
    "bodo":       ("brx", "Devanagari",  (0x0900, 0x097F), "brx"),
    "dogri":      ("doi", "Devanagari",  (0x0900, 0x097F), None),
    "gujarati":   ("gu",  "Gujarati",    (0x0A80, 0x0AFF), "gu"),
    "hindi":      ("hi",  "Devanagari",  (0x0900, 0x097F), "hi"),
    "kannada":    ("kn",  "Kannada",     (0x0C80, 0x0CFF), "kn"),
    "kashmiri":   ("ks",  "Arabic",      (0x0600, 0x06FF), "ks"),
    "konkani":    ("kok", "Devanagari",  (0x0900, 0x097F), "gom"),
    "maithili":   ("mai", "Devanagari",  (0x0900, 0x097F), "mai"),
    "malayalam":  ("ml",  "Malayalam",   (0x0D00, 0x0D7F), "ml"),
    "manipuri":   ("mni", "MeeteiMayek", (0xABC0, 0xABFF), "mni"),
    "marathi":    ("mr",  "Devanagari",  (0x0900, 0x097F), "mr"),
    "nepali":     ("ne",  "Devanagari",  (0x0900, 0x097F), "ne"),
    "odia":       ("or",  "Odia",        (0x0B00, 0x0B7F), "or"),
    "punjabi":    ("pa",  "Gurmukhi",    (0x0A00, 0x0A7F), "pa"),
    "sanskrit":   ("sa",  "Devanagari",  (0x0900, 0x097F), "sa"),
    "santali":    ("sat", "OlChiki",     (0x1C50, 0x1C7F), None),
    # xlit deliberately None though IndicXlit HAS an `sd` model: it writes
    # Sindhi in Perso-Arabic (سرڪار) while this checkpoint transcribes it in
    # Devanagari. The two never match, so wiring them together would only
    # produce variants guaranteed to return nothing.
    "sindhi":     ("sd",  "Devanagari",  (0x0900, 0x097F), None),
    "tamil":      ("ta",  "Tamil",       (0x0B80, 0x0BFF), "ta"),
    "telugu":     ("te",  "Telugu",      (0x0C00, 0x0C7F), "te"),
    "urdu":       ("ur",  "Arabic",      (0x0600, 0x06FF), "ur"),
}

# Transcribed by the Parakeet service over HTTP, not by a local checkpoint, so
# it has no entry above — but the queue and the review page must still accept
# it. Kept separate rather than given a fake row, because every consumer of
# LANGUAGES wants "has a .nemo" and would have to special-case it back out.
ENGLISH = "english"

MODEL_TEMPLATE = "./Models/indicconformer_stt_{code}_hybrid_rnnt_large.nemo"

MODEL_PATHS = {name: MODEL_TEMPLATE.format(code=code)
               for name, (code, _s, _r, _x) in LANGUAGES.items()}
LANG_ID_MAP = {name: code for name, (code, _s, _r, _x) in LANGUAGES.items()}
LANGUAGE_SCRIPTS = {name: script for name, (_c, script, _r, _x) in LANGUAGES.items()}
SCRIPT_RANGES = {name: rng for name, (_c, _s, rng, _x) in LANGUAGES.items()}
XLIT_CODES = {name: x for name, (_c, _s, _r, x) in LANGUAGES.items() if x}

# Everything the queue may be asked to transcribe.
ALL = tuple(LANGUAGES) + (ENGLISH,)

# Scripts are NOT unique to a language: nine of these are written in
# Devanagari. Anything that maps a codepoint back to a language has to cope
# with the ambiguity rather than take the first hit — see suggest.script_lang.
LANGS_BY_SCRIPT = {}
for _name, (_c, _script, _r, _x) in LANGUAGES.items():
    LANGS_BY_SCRIPT.setdefault(_script, []).append(_name)

# A language IndicXlit has no model for can still be reached from a roman
# query by BORROWING a sibling that writes the same script. Dogri and Sindhi
# are Devanagari, so Hindi's beam output ("सरकार") is already in the script
# their transcripts use and matches them exactly as well as it matches Hindi.
# Nothing is approximated here: the variants are literally the same strings
# the corpus would contain.
#
# Santali is the one real gap. Ol Chiki is its alone, so there is no sibling
# to borrow from. indic_transliteration CAN render Ol Chiki, but only as a
# mechanical ITRANS mapping that inserts an inherent vowel after every
# consonant (sarkar -> ᱥᱚᱨᱚᱠᱚᱨᱚ), which is not how the ASR spells anything —
# wiring it would add variants that match nothing.
XLIT_PROXY = {}
for _name, (_c, _script, _r, _x) in LANGUAGES.items():
    if _x:
        continue
    _sibs = [s for s in LANGS_BY_SCRIPT[_script] if LANGUAGES[s][3]]
    if _sibs:
        XLIT_PROXY[_name] = "hindi" if "hindi" in _sibs else sorted(_sibs)[0]


def roman_searchable(name):
    """Can a roman query reach this language — directly or via a proxy?"""
    return name in XLIT_CODES or name in XLIT_PROXY


# What translit_service/app.py needs, so its duplicated constants can be
# regenerated instead of hand-edited:
#   python -c "import languages; print(languages.SERVICE_LANGS)"
SERVICE_LANGS = {x: name for name, (_c, _s, _r, x) in LANGUAGES.items() if x}
SERVICE_RANGES = {x: rng for name, (_c, _s, rng, x) in LANGUAGES.items() if x}


def display_name(name):
    """'hindi' -> 'Hindi', 'manipuri' -> 'Manipuri' for the UI."""
    return name.capitalize()
