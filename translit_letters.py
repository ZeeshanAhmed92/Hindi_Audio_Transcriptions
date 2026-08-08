"""English letter names in Indic scripts, for transliterating initialisms.

IndicXlit reads "pm" as a pronounceable word (-> पीम), but Hindi writes the
initialism with letter names (पीएम / पी एम). Tokens typed in ALL CAPS are
treated as acronyms and expanded letter-by-letter into BOTH the joined and
the spaced form, because ASR output uses both spacings.

Each letter maps to a LIST of spellings: broadcasts vary the vowel length
of letter names (Telugu CM appears on air as సీఎం, not సిఎం; MLA as
ఎంఎల్ఏ, not ఎంఎల్ఎ), so the first entry is the primary form and the rest
are observed/plausible alternates. Some acronyms are also spoken as fused
colloquial words (Telugu MLA -> ఎమ్మెల్యే) that letter-spelling can never
produce — those live in FUSED_FORMS.

Shared by translit_service/app.py (primary path) and transliterate.py
(rule-based fallback) — single source of truth for the letter tables.
"""
import itertools

LETTER_NAMES = {
    "hindi": {
        "a": ["ए"], "b": ["बी"], "c": ["सी"], "d": ["डी"], "e": ["ई"],
        "f": ["एफ"], "g": ["जी"], "h": ["एच"], "i": ["आई"], "j": ["जे"],
        "k": ["के"], "l": ["एल"], "m": ["एम"], "n": ["एन"], "o": ["ओ"],
        "p": ["पी"], "q": ["क्यू"], "r": ["आर"], "s": ["एस"], "t": ["टी"],
        "u": ["यू"], "v": ["वी"], "w": ["डब्ल्यू"], "x": ["एक्स"],
        "y": ["वाई"], "z": ["जेड"], "&": ["एंड"],
    },
    "kannada": {
        "a": ["ಎ", "ಏ"], "b": ["ಬಿ"], "c": ["ಸಿ"], "d": ["ಡಿ"], "e": ["ಇ"],
        "f": ["ಎಫ್"], "g": ["ಜಿ"], "h": ["ಎಚ್"], "i": ["ಐ"], "j": ["ಜೆ"],
        "k": ["ಕೆ"], "l": ["ಎಲ್"], "m": ["ಎಂ"], "n": ["ಎನ್"], "o": ["ಓ"],
        "p": ["ಪಿ"], "q": ["ಕ್ಯೂ"], "r": ["ಆರ್"], "s": ["ಎಸ್"], "t": ["ಟಿ"],
        "u": ["ಯು"], "v": ["ವಿ"], "w": ["ಡಬ್ಲ್ಯು"], "x": ["ಎಕ್ಸ್"],
        "y": ["ವೈ"], "z": ["ಝಡ್"], "&": ["ಆಂಡ್"],
    },
    "tamil": {
        "a": ["ஏ"], "b": ["பி"], "c": ["சி"], "d": ["டி"], "e": ["இ"],
        "f": ["எஃப்"], "g": ["ஜி"], "h": ["எச்"], "i": ["ஐ"], "j": ["ஜே"],
        "k": ["கே"], "l": ["எல்"], "m": ["எம்"], "n": ["என்"], "o": ["ஓ"],
        "p": ["பி"], "q": ["க்யூ"], "r": ["ஆர்"], "s": ["எஸ்"], "t": ["டி"],
        "u": ["யூ"], "v": ["வி"], "w": ["டபிள்யூ"], "x": ["எக்ஸ்"],
        "y": ["ஒய்"], "z": ["இசட்"], "&": ["அண்ட்"],
    },
    "telugu": {
        "a": ["ఎ", "ఏ"], "b": ["బి", "బీ"], "c": ["సి", "సీ"],
        "d": ["డి", "డీ"], "e": ["ఇ"], "f": ["ఎఫ్"], "g": ["జి", "జీ"],
        "h": ["హెచ్"], "i": ["ఐ"], "j": ["జె"], "k": ["కె"], "l": ["ఎల్"],
        "m": ["ఎం"], "n": ["ఎన్"], "o": ["ఓ"], "p": ["పి", "పీ"],
        "q": ["క్యూ"], "r": ["ఆర్"], "s": ["ఎస్"], "t": ["టి", "టీ"],
        "u": ["యు"], "v": ["వి", "వీ"], "w": ["డబ్ల్యూ"], "x": ["ఎక్స్"],
        "y": ["వై"], "z": ["జడ్"], "&": ["అండ్"],
    },
}

# Common English words whose conventional broadcast spelling the beam
# systematically misses (it never proposes the ऑ vowel: "of" -> ओएफ instead
# of ऑफ). A curated LANGUAGE resource like LETTER_NAMES — never
# keyword-specific. Forms are ADDED alongside beam output, never replacing
# it. Extend as new systematic misses are measured.
WORD_FORMS = {
    "of":  {"hindi": ["ऑफ"], "kannada": ["ಆಫ್"],
            "tamil": ["ஆஃப்"], "telugu": ["ఆఫ్"]},
    "off": {"hindi": ["ऑफ", "ऑफ़"]},
    "and": {"hindi": ["एंड"], "kannada": ["ಆಂಡ್"],
            "tamil": ["அண்ட்"], "telugu": ["అండ్"]},
    "oil": {"hindi": ["ऑयल"], "kannada": ["ಆಯಿಲ್"],
            "tamil": ["ஆயில்"], "telugu": ["ఆయిల్"]},
    # English number words as broadcasts say them (the beam reads "two" as
    # the pronounceable त्वो) — used when digit tokens are expanded.
    "one": {"hindi": ["वन"]}, "two": {"hindi": ["टू"]},
    "three": {"hindi": ["थ्री"]}, "four": {"hindi": ["फोर"]},
    "five": {"hindi": ["फाइव"]}, "six": {"hindi": ["सिक्स"]},
    "seven": {"hindi": ["सेवन"]}, "eight": {"hindi": ["एट"]},
    "nine": {"hindi": ["नाइन"]}, "ten": {"hindi": ["टेन"]},
    "hundred": {"hindi": ["हंड्रेड"]}, "thousand": {"hindi": ["थाउजेंड"]},
}

# Connective words skipped by the second auto-initialism (RBI convention:
# "Reserve Bank of India" -> RBI, but MOU keeps its "of" -> both are built).
CONNECTIVES = {"of", "and", "the", "for", "&"}

# Colloquial fused pronunciations that letter-spelling can never produce.
# Measured: Telugu broadcasts wrote MLA as ఎమ్మెల్యే in 13 of 14 segments.
FUSED_FORMS = {
    "MLA": {"telugu": ["ఎమ్మెల్యే"]},
    "MLC": {"telugu": ["ఎమ్మెల్సీ"]},
    "MP":  {"telugu": ["ఎంపీ"]},
    "CM":  {"telugu": ["సీఎం"]},
    "PM":  {"telugu": ["పీఎం"]},
}


def is_acronym(token: str) -> bool:
    """A token typed in ALL CAPS (PM, BJP, FIR, GST) is an initialism.
    '&' counts as a letter (S&P, M&M) and is spelled as 'and'."""
    letters = token.replace("&", "")
    return (token.isascii() and letters.isalpha() and letters.isupper()
            and 2 <= len(letters) <= 6)


def initialisms(tokens) -> list:
    """Auto-derived initialisms for a multi-word phrase, because broadcasts
    speak the short form: CNBC said एमओयू 3 times while the keyword read
    "Memorandum of Understanding". Only for >=3 all-alphabetic tokens; both
    abbreviation conventions are produced (MOU keeps its connective, RBI
    drops it). 2-letter results are skipped as collision-prone."""
    if len(tokens) < 3:
        return []
    if not all(t and t.isascii() and t.replace("&", "").isalpha() for t in tokens):
        return []
    out = []
    for sel in (tokens, [t for t in tokens if t.lower() not in CONNECTIVES]):
        ini = "".join(t[0] for t in sel).upper()
        if 3 <= len(ini) <= 6 and ini not in out:
            out.append(ini)
    return out


_ONES_EN = ["zero", "one", "two", "three", "four", "five", "six", "seven",
            "eight", "nine", "ten", "eleven", "twelve", "thirteen",
            "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
            "nineteen"]
_TENS_EN = ["", "", "twenty", "thirty", "forty", "fifty", "sixty",
            "seventy", "eighty", "ninety"]
_HINDI_0_99 = (
    "शून्य एक दो तीन चार पाँच छह सात आठ नौ दस ग्यारह बारह तेरह चौदह पंद्रह "
    "सोलह सत्रह अठारह उन्नीस बीस इक्कीस बाईस तेईस चौबीस पच्चीस छब्बीस "
    "सत्ताईस अट्ठाईस उनतीस तीस इकतीस बत्तीस तैंतीस चौंतीस पैंतीस छत्तीस "
    "सैंतीस अड़तीस उनतालीस चालीस इकतालीस बयालीस तैंतालीस चवालीस पैंतालीस "
    "छियालीस सैंतालीस अड़तालीस उनचास पचास इक्यावन बावन तिरपन चौवन पचपन "
    "छप्पन सत्तावन अट्ठावन उनसठ साठ इकसठ बासठ तिरसठ चौंसठ पैंसठ छियासठ "
    "सड़सठ अड़सठ उनहत्तर सत्तर इकहत्तर बहत्तर तिहत्तर चौहत्तर पचहत्तर "
    "छिहत्तर सतहत्तर अठहत्तर उन्यासी अस्सी इक्यासी बयासी तिरासी चौरासी "
    "पचासी छियासी सतासी अठासी नवासी नब्बे इक्यानवे बानवे तिरानवे चौरानवे "
    "पंचानवे छियानवे सत्तानवे अट्ठानवे निन्यानवे").split()


def _en_words(n: int) -> str:
    if n < 20:
        return _ONES_EN[n]
    if n < 100:
        t, r = divmod(n, 10)
        return _TENS_EN[t] + (" " + _ONES_EN[r] if r else "")
    if n < 1000:
        h, r = divmod(n, 100)
        return _ONES_EN[h] + " hundred" + (" " + _en_words(r) if r else "")
    t, r = divmod(n, 1000)
    return _en_words(t) + " thousand" + (" " + _en_words(r) if r else "")


def _hi_words(n: int) -> str:
    if n < 100:
        return _HINDI_0_99[n]
    if n < 1000:
        h, r = divmod(n, 100)
        return _HINDI_0_99[h] + " सौ" + (" " + _hi_words(r) if r else "")
    t, r = divmod(n, 1000)
    return _hi_words(t) + " हज़ार" + (" " + _hi_words(r) if r else "")


def number_words(token: str):
    """'200' -> {'en': 'two hundred', 'hindi': 'दो सौ'} — ASR writes numbers
    as words, so digit tokens in keywords also need spoken forms. None for
    non-digit or out-of-range tokens."""
    if not (token.isdigit() and len(token) <= 4):
        return None
    n = int(token)
    return {"en": _en_words(n), "hindi": _hi_words(n)}


# How each English letter's NAME is spelled in roman. Not a translation of
# anything — it is how the letter is said aloud — so one table serves every
# language, and a caller with a transliteration engine can turn it into letter
# names for a script this module has no hand-written table for. That is the
# difference between an acronym search working in four languages and in all of
# them; see translit_service._derived_letter_names.
LETTER_SPELLINGS = {
    "a": "ay", "b": "bee", "c": "see", "d": "dee", "e": "ee", "f": "ef",
    "g": "jee", "h": "aitch", "i": "ai", "j": "jay", "k": "kay", "l": "el",
    "m": "em", "n": "en", "o": "oh", "p": "pee", "q": "cue", "r": "aar",
    "s": "es", "t": "tee", "u": "you", "v": "vee", "w": "doubleu",
    "x": "eks", "y": "why", "z": "zed", "&": "and",
}


def has_letter_names(lang: str) -> bool:
    """Is there a hand-written letter table for this language?"""
    return lang in LETTER_NAMES


def acronym_forms(token: str, lang: str, names=None) -> list:
    """['पीएम', 'पी एम', ...] — joined and spaced spellings across letter-name
    alternates (primary combination first), plus any fused colloquial forms.
    Capped so alternate-rich acronyms don't flood the variant list.

    `names` supplies the {letter: [spelling, ...]} table for a language this
    module has none for — derived from LETTER_SPELLINGS by a caller that has a
    transliteration engine. Without it such a language used to raise KeyError,
    which the service logged per language and swallowed, so an acronym search
    silently returned nothing for every language but four.
    """
    table = names or LETTER_NAMES.get(lang)
    if not table:
        return []
    try:
        names = [table[ch] for ch in token.lower()]
    except KeyError:          # a letter the table has no name for
        return []
    joined, spaced = [], []
    for combo in itertools.product(*names):
        if len(joined) < 8:
            joined.append("".join(combo))
        if len(spaced) < 2:
            spaced.append(" ".join(combo))
        if len(joined) >= 8 and len(spaced) >= 2:
            break
    base = list(dict.fromkeys(joined + spaced))[:10]
    fused = FUSED_FORMS.get(token, {}).get(lang, [])
    return list(dict.fromkeys(base + fused))
