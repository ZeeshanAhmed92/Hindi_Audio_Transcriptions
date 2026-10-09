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
    # The Hindi alternates are the ones the archive itself writes, measured
    # rather than guessed: each was found inside a run of tokens spelling an
    # acronym the corpus also writes closed up, with every OTHER position an
    # exact letter name, so the letter it stands for is read off the acronym
    # and not from a resemblance. All five are the same phenomenon — the ASR
    # drops or shortens the vowel of the letter's name — and all five were
    # unreachable before, most visibly BJP: बी ज पी is 489 segments, twice
    # what the generated बी जे पी reaches.
    #
    #   व  1417 runs across 7 acronyms (NDTV, CTV)     ज  498 across 2 (BJP, CJP)
    #   इ   259 runs across 18 acronyms (BSE, EMI)     पि  88 across 8 (POK)
    #   यु   57 runs across 9 acronyms (NSUI, UBT)
    #
    # इ is also how I is written in ~35 runs (IRGC), and is deliberately NOT
    # added for it: one spelling standing for two letters makes the reverse
    # walk in acronym_index ambiguous, and it would cost more in misread
    # corpus words than the 35 runs are worth.
    "hindi": {
        "a": ["ए"], "b": ["बी"], "c": ["सी"], "d": ["डी"], "e": ["ई", "इ"],
        "f": ["एफ"], "g": ["जी"], "h": ["एच"], "i": ["आई"], "j": ["जे", "ज"],
        "k": ["के"], "l": ["एल"], "m": ["एम"], "n": ["एन"], "o": ["ओ"],
        "p": ["पी", "पि"], "q": ["क्यू"], "r": ["आर"], "s": ["एस"],
        "t": ["टी"], "u": ["यू", "यु"], "v": ["वी", "व"],
        "w": ["डब्ल्यू"], "x": ["एक्स"], "y": ["वाई"], "z": ["जेड"],
        "&": ["एंड"],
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
    # The languages search added on 2026-10-09. Checked against the archive's
    # own spellings of 42 common initialisms: Bengali writes 25 of them joined
    # exactly so (বিজেপি 1,501, সিপিএম 252, এসআইআর 112), Odia 27 (ବିଜେପି 248,
    # ସିବିଆଇ 64, ଏସ୍ଆଇଆର୍ 38 -- with and without the virama), Malayalam writes
    # them spaced (ബി ജെ പി 445, യു ഡി എഫ് 162, എസ് ഐ ആർ 119). Bengali and
    # Assamese share a script, so no spelling here means two letters across the
    # two (Assamese এছ is S, so it is not an H here).
    "bengali": {
        "a": ["এ"], "b": ["বি", "বী"], "c": ["সি", "সী"], "d": ["ডি", "ডী"], "e": ["ই"],
        "f": ["এফ"], "g": ["জি", "জী"], "h": ["এইচ"], "i": ["আই"], "j": ["জে"],
        "k": ["কে"], "l": ["এল"], "m": ["এম"], "n": ["এন"], "o": ["ও"],
        "p": ["পি", "পী"], "q": ["কিউ"], "r": ["আর"], "s": ["এস"], "t": ["টি", "টী"],
        "u": ["ইউ"], "v": ["ভি", "ভী"], "w": ["ডব্লিউ", "ডাব্লিউ"], "x": ["এক্স"],
        "y": ["ওয়াই"], "z": ["জেড"], "&": ["অ্যান্ড"],
    },
    "assamese": {
        "a": ["এ"], "b": ["বি"], "c": ["চি"], "d": ["ডি"], "e": ["ই"],
        "f": ["এফ"], "g": ["জি"], "h": ["এইচ"], "i": ["আই"], "j": ["জে"],
        "k": ["কে"], "l": ["এল"], "m": ["এম"], "n": ["এন"], "o": ["ও"],
        "p": ["পি"], "q": ["কিউ"], "r": ["আৰ"], "s": ["এছ"], "t": ["টি"],
        "u": ["ইউ"], "v": ["ভি"], "w": ["ডব্লিউ"], "x": ["এক্স"],
        "y": ["ৱাই"], "z": ["জেড"], "&": ["এণ্ড"],
    },
    "odia": {
        "a": ["ଏ"], "b": ["ବି"], "c": ["ସି"], "d": ["ଡି"], "e": ["ଇ"],
        "f": ["ଏଫ୍", "ଏଫ"], "g": ["ଜି"], "h": ["ଏଚ୍", "ଏଚ"], "i": ["ଆଇ"], "j": ["ଜେ"],
        "k": ["କେ"], "l": ["ଏଲ୍", "ଏଲ"], "m": ["ଏମ୍", "ଏମ"], "n": ["ଏନ୍", "ଏନ"], "o": ["ଓ"],
        "p": ["ପି"], "q": ["କ୍ୟୁ"], "r": ["ଆର୍", "ଆର"], "s": ["ଏସ୍", "ଏସ"], "t": ["ଟି"],
        "u": ["ୟୁ"], "v": ["ଭି"], "w": ["ଡବ୍ଲ୍ୟୁ"], "x": ["ଏକ୍ସ"],
        "y": ["ୱାଇ"], "z": ["ଜେଡ୍", "ଜେଡ"], "&": ["ଆଣ୍ଡ"],
    },
    "malayalam": {
        "a": ["എ"], "b": ["ബി"], "c": ["സി"], "d": ["ഡി"], "e": ["ഇ"],
        "f": ["എഫ്"], "g": ["ജി"], "h": ["എച്ച്"], "i": ["ഐ"], "j": ["ജെ"],
        "k": ["കെ"], "l": ["എൽ"], "m": ["എം"], "n": ["എൻ"], "o": ["ഒ", "ഓ"],
        "p": ["പി"], "q": ["ക്യൂ"], "r": ["ആർ"], "s": ["എസ്"], "t": ["ടി"],
        "u": ["യു"], "v": ["വി"], "w": ["ഡബ്ല്യു"], "x": ["എക്സ്"],
        "y": ["വൈ"], "z": ["ഇസഡ്", "സെഡ്"], "&": ["ആൻഡ്"],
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


# Caps on generated acronym spellings. Coverage combos (primary, each
# single-letter alternate substitution, all-alternates) are built first, so
# the caps only trim the exhaustive-product fill — for a 6-letter acronym
# with 2 name spellings per letter the 8 coverage combos still fit. The old
# code truncated the raw product at 8 with the LAST letter varying fastest,
# so an acronym of 4+ letters never spelled its FIRST letter's alternate:
# NHI reached Odia ଏନ୍ଏଚ୍ଏଆଇ (3 letters x 2 = exactly 8 combos, all kept)
# while NHAI (16 combos, cut to 8) could not — a search for the exact word
# on air found nothing.
JOINED_CAP = 12
SPACED_CAP = 3
BASE_CAP = 14

# Below this many letters, a CLOSED-UP spelling may not use a SINGLE-CHARACTER
# alternate. Those are the short-vowel spellings (जे -> ज, ई -> इ), and run
# together with one more name they stop being an initialism and start being an
# ordinary word: EC would be written इसी, which is "isi" in 6496 segments, and
# UJ would be यूज, which is "use". At three letters the coincidence does not
# survive — बीजेपी is BJP and nothing else.
#
# Two things are deliberately exempt. The SPACED spelling, because the space is
# what keeps it an initialism: टी व really is how the archive writes TV, in
# 1265 segments, and it is no ordinary word. And any alternate longer than one
# character — a derived table's alternates are whole letter names (Gujarati U
# comes back as both ઉ and યુ), and યુપી is as much an initialism as ઉપી is.
MIN_LETTERS_FOR_JOINED_ALTERNATE = 3


def acronym_forms(token: str, lang: str, names=None) -> list:
    """['पीएम', 'पी एम', ...] — joined and spaced spellings across letter-name
    alternates (primary combination first), plus any fused colloquial forms.
    Capped so alternate-rich acronyms don't flood the variant list, but every
    letter's every alternate is guaranteed to appear in some combination.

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
    primary = tuple(alts[0] for alts in names)
    combos = [primary]
    # One substitution per alternate, LAST position first (keeps the spaced
    # list's historical primary + last-letter-alternate pair), then the
    # all-alternates combination.
    for i in reversed(range(len(names))):
        for alt in names[i][1:]:
            combos.append(primary[:i] + (alt,) + primary[i + 1:])
    combos.append(tuple(alts[1] if len(alts) > 1 else alts[0]
                        for alts in names))
    for combo in itertools.product(*names):
        if len(combos) >= JOINED_CAP:
            break
        combos.append(combo)
    joinable = len(names) >= MIN_LETTERS_FOR_JOINED_ALTERNATE

    def collapses(combo):
        return any(len(c) == 1 and c != alts[0]
                   for c, alts in zip(combo, names))

    joined, spaced = [], []
    for combo in dict.fromkeys(combos):
        if len(joined) < JOINED_CAP and (joinable or not collapses(combo)):
            joined.append("".join(combo))
        if len(spaced) < SPACED_CAP:
            spaced.append(" ".join(combo))
    base = list(dict.fromkeys(joined + spaced))[:BASE_CAP]
    fused = FUSED_FORMS.get(token, {}).get(lang, [])
    return list(dict.fromkeys(base + fused))
