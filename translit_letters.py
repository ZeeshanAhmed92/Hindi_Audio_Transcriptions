"""English letter names in Indic scripts, for transliterating initialisms.

IndicXlit reads "pm" as a pronounceable word (-> पीम), but Hindi writes the
initialism with letter names (पीएम / पी एम). Tokens typed in ALL CAPS are
treated as acronyms and expanded letter-by-letter into BOTH the joined and
the spaced form, because ASR output uses both spacings.

Shared by translit_service/app.py (primary path) and transliterate.py
(rule-based fallback) — single source of truth for the letter tables.
"""

LETTER_NAMES = {
    "hindi": {
        "a": "ए", "b": "बी", "c": "सी", "d": "डी", "e": "ई", "f": "एफ",
        "g": "जी", "h": "एच", "i": "आई", "j": "जे", "k": "के", "l": "एल",
        "m": "एम", "n": "एन", "o": "ओ", "p": "पी", "q": "क्यू", "r": "आर",
        "s": "एस", "t": "टी", "u": "यू", "v": "वी", "w": "डब्ल्यू",
        "x": "एक्स", "y": "वाई", "z": "जेड",
    },
    "kannada": {
        "a": "ಎ", "b": "ಬಿ", "c": "ಸಿ", "d": "ಡಿ", "e": "ಇ", "f": "ಎಫ್",
        "g": "ಜಿ", "h": "ಎಚ್", "i": "ಐ", "j": "ಜೆ", "k": "ಕೆ", "l": "ಎಲ್",
        "m": "ಎಂ", "n": "ಎನ್", "o": "ಓ", "p": "ಪಿ", "q": "ಕ್ಯೂ", "r": "ಆರ್",
        "s": "ಎಸ್", "t": "ಟಿ", "u": "ಯು", "v": "ವಿ", "w": "ಡಬ್ಲ್ಯು",
        "x": "ಎಕ್ಸ್", "y": "ವೈ", "z": "ಝಡ್",
    },
    "tamil": {
        "a": "ஏ", "b": "பி", "c": "சி", "d": "டி", "e": "இ", "f": "எஃப்",
        "g": "ஜி", "h": "எச்", "i": "ஐ", "j": "ஜே", "k": "கே", "l": "எல்",
        "m": "எம்", "n": "என்", "o": "ஓ", "p": "பி", "q": "க்யூ", "r": "ஆர்",
        "s": "எஸ்", "t": "டி", "u": "யூ", "v": "வி", "w": "டபிள்யூ",
        "x": "எக்ஸ்", "y": "ஒய்", "z": "இசட்",
    },
    "telugu": {
        "a": "ఎ", "b": "బి", "c": "సి", "d": "డి", "e": "ఇ", "f": "ఎఫ్",
        "g": "జి", "h": "హెచ్", "i": "ఐ", "j": "జె", "k": "కె", "l": "ఎల్",
        "m": "ఎం", "n": "ఎన్", "o": "ఓ", "p": "పి", "q": "క్యూ", "r": "ఆర్",
        "s": "ఎస్", "t": "టి", "u": "యు", "v": "వి", "w": "డబ్ల్యూ",
        "x": "ఎక్స్", "y": "వై", "z": "జడ్",
    },
}


def is_acronym(token: str) -> bool:
    """A token typed in ALL CAPS (PM, BJP, FIR, GST) is an initialism."""
    return (token.isascii() and token.isalpha() and token.isupper()
            and 2 <= len(token) <= 6)


def acronym_forms(token: str, lang: str) -> list:
    """['पीएम', 'पी एम'] — joined and spaced, since ASR writes both."""
    names = [LETTER_NAMES[lang][ch] for ch in token.lower()]
    return ["".join(names), " ".join(names)]
