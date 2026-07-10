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
        "y": ["वाई"], "z": ["जेड"],
    },
    "kannada": {
        "a": ["ಎ", "ಏ"], "b": ["ಬಿ"], "c": ["ಸಿ"], "d": ["ಡಿ"], "e": ["ಇ"],
        "f": ["ಎಫ್"], "g": ["ಜಿ"], "h": ["ಎಚ್"], "i": ["ಐ"], "j": ["ಜೆ"],
        "k": ["ಕೆ"], "l": ["ಎಲ್"], "m": ["ಎಂ"], "n": ["ಎನ್"], "o": ["ಓ"],
        "p": ["ಪಿ"], "q": ["ಕ್ಯೂ"], "r": ["ಆರ್"], "s": ["ಎಸ್"], "t": ["ಟಿ"],
        "u": ["ಯು"], "v": ["ವಿ"], "w": ["ಡಬ್ಲ್ಯು"], "x": ["ಎಕ್ಸ್"],
        "y": ["ವೈ"], "z": ["ಝಡ್"],
    },
    "tamil": {
        "a": ["ஏ"], "b": ["பி"], "c": ["சி"], "d": ["டி"], "e": ["இ"],
        "f": ["எஃப்"], "g": ["ஜி"], "h": ["எச்"], "i": ["ஐ"], "j": ["ஜே"],
        "k": ["கே"], "l": ["எல்"], "m": ["எம்"], "n": ["என்"], "o": ["ஓ"],
        "p": ["பி"], "q": ["க்யூ"], "r": ["ஆர்"], "s": ["எஸ்"], "t": ["டி"],
        "u": ["யூ"], "v": ["வி"], "w": ["டபிள்யூ"], "x": ["எக்ஸ்"],
        "y": ["ஒய்"], "z": ["இசட்"],
    },
    "telugu": {
        "a": ["ఎ", "ఏ"], "b": ["బి", "బీ"], "c": ["సి", "సీ"],
        "d": ["డి", "డీ"], "e": ["ఇ"], "f": ["ఎఫ్"], "g": ["జి", "జీ"],
        "h": ["హెచ్"], "i": ["ఐ"], "j": ["జె"], "k": ["కె"], "l": ["ఎల్"],
        "m": ["ఎం"], "n": ["ఎన్"], "o": ["ఓ"], "p": ["పి", "పీ"],
        "q": ["క్యూ"], "r": ["ఆర్"], "s": ["ఎస్"], "t": ["టి", "టీ"],
        "u": ["యు"], "v": ["వి", "వీ"], "w": ["డబ్ల్యూ"], "x": ["ఎక్స్"],
        "y": ["వై"], "z": ["జడ్"],
    },
}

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
    """A token typed in ALL CAPS (PM, BJP, FIR, GST) is an initialism."""
    return (token.isascii() and token.isalpha() and token.isupper()
            and 2 <= len(token) <= 6)


def acronym_forms(token: str, lang: str) -> list:
    """['पीएम', 'पी एम', ...] — joined and spaced spellings across letter-name
    alternates (primary combination first), plus any fused colloquial forms.
    Capped so alternate-rich acronyms don't flood the variant list."""
    names = [LETTER_NAMES[lang][ch] for ch in token.lower()]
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
