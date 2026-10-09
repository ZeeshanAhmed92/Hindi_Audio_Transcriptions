"""Script-independent phonemes for cross-script search.

Every word in the archive and every token of a query is turned into the SAME
phoneme alphabet, so "fadnavis", फडणवीस, ఫడ్నవీస్ and ಫಡ್ನವೀಸ್ can be compared
directly. Nothing here is shown to anyone: the transcript is returned exactly as
stored, and these strings exist only to decide what matches.

Three outputs per word:

  phones(word)   the full phoneme sequence, for the weighted distance
  key1(phones)   coarse key: aspiration, retroflexion, sibilants, vowel length
                 and schwa folded away. The candidate generator.
  key2(phones)   key1 with voicing folded as well (p/b t/d k/g c/j) -- the
                 ASR confusions the plan names; recall only, always reranked.

HOW THE INDIC SIDE WORKS. The nine Brahmic Unicode blocks share one layout:
offset 0x15 is KA in Devanagari, Bengali, Gurmukhi, Gujarati, Oriya, Tamil,
Telugu, Kannada and Malayalam alike. So one offset table reads all of them, and
the few script quirks (Tamil aytham, Gurmukhi tippi/addak, Telugu TSA/DZA,
Malayalam chillu) are patched per script.

SCHWA IS NOT DECIDED, IT IS PRICED. The inherent vowel is written '@', not 'a'.
Hindi deletes some medial schwas and not others (फडणवीस is phaD-Na-vIs, not
pha-DaN-vIs) and a rule gets it wrong often enough that the earlier soundkey prototype keyed
निर्मला as "nirnla" and never met "nirmala". Here '@' is cheap to insert or
delete in the distance and is dropped from the keys, so both readings meet.
Only the word-final schwa of the north Indian scripts is removed, which is
reliable.

The Latin side reads Indian romanization, not English orthography: "kh" is an
aspirated k, "ph" is फ, a final "e" is sounded (Shinde), and "kn" keeps its k
(Eknath -- the soundkey prototype's English silent-k rule keyed it "inat"). Ambiguous Latin
vowels get a second reading: the "u" of "trump" is a schwa, so readings() gives
both t-r-u-m-p and t-r-@-m-p.
"""
import re
import string
import unicodedata
from functools import lru_cache

# --- phoneme inventory -------------------------------------------------------
# name -> (kind, place, manner, voiced, aspirated). One char per phoneme is
# assigned below so sequences are plain strings (cheap to store and compare).
_C = "C"
_V = "V"
FEATURES = {
    "k": (_C, "vel", "stop", 0, 0), "kh": (_C, "vel", "stop", 0, 1),
    "g": (_C, "vel", "stop", 1, 0), "gh": (_C, "vel", "stop", 1, 1),
    "ng": (_C, "vel", "nas", 1, 0),
    "c": (_C, "pal", "aff", 0, 0), "ch": (_C, "pal", "aff", 0, 1),
    "j": (_C, "pal", "aff", 1, 0), "jh": (_C, "pal", "aff", 1, 1),
    "ny": (_C, "pal", "nas", 1, 0),
    "T": (_C, "ret", "stop", 0, 0), "Th": (_C, "ret", "stop", 0, 1),
    "D": (_C, "ret", "stop", 1, 0), "Dh": (_C, "ret", "stop", 1, 1),
    "N": (_C, "ret", "nas", 1, 0),
    "t": (_C, "den", "stop", 0, 0), "th": (_C, "den", "stop", 0, 1),
    "d": (_C, "den", "stop", 1, 0), "dh": (_C, "den", "stop", 1, 1),
    "n": (_C, "den", "nas", 1, 0),
    "p": (_C, "lab", "stop", 0, 0), "ph": (_C, "lab", "stop", 0, 1),
    "b": (_C, "lab", "stop", 1, 0), "bh": (_C, "lab", "stop", 1, 1),
    "m": (_C, "lab", "nas", 1, 0),
    "f": (_C, "lab", "fric", 0, 0), "v": (_C, "lab", "glide", 1, 0),
    "y": (_C, "pal", "glide", 1, 0),
    "r": (_C, "alv", "rho", 1, 0), "R": (_C, "ret", "flap", 1, 0),
    "Rh": (_C, "ret", "flap", 1, 1), "rr": (_C, "alv", "rho", 1, 0),
    "l": (_C, "alv", "lat", 1, 0), "L": (_C, "ret", "lat", 1, 0),
    "zh": (_C, "ret", "lat", 1, 0),
    "s": (_C, "alv", "fric", 0, 0), "sh": (_C, "pal", "fric", 0, 0),
    "Sh": (_C, "ret", "fric", 0, 0), "z": (_C, "alv", "fric", 1, 0),
    "h": (_C, "glot", "fric", 1, 0),
    "q": (_C, "vel", "stop", 0, 0), "x": (_C, "vel", "fric", 0, 0),
    "M": (_C, "any", "nas", 1, 0),          # anusvara / nasal before a consonant
    # vowels: (kind, height/backness class, length) packed into the same slots
    "@": (_V, "mid", "schwa", 0, 0), "a": (_V, "low", "short", 0, 0),
    "aa": (_V, "low", "long", 0, 0), "i": (_V, "front", "short", 0, 0),
    "ii": (_V, "front", "long", 0, 0), "u": (_V, "back", "short", 0, 0),
    "uu": (_V, "back", "long", 0, 0), "e": (_V, "fmid", "long", 0, 0),
    "ai": (_V, "fmid", "diph", 0, 0), "o": (_V, "bmid", "long", 0, 0),
    "au": (_V, "bmid", "diph", 0, 0),
}
_NAMES = list(FEATURES)
_SYM = (string.ascii_uppercase + string.ascii_lowercase + string.digits)[:len(_NAMES)]
assert len(_SYM) == len(_NAMES), "phoneme inventory outgrew the symbol alphabet"
TO_CHAR = dict(zip(_NAMES, _SYM))
TO_NAME = dict(zip(_SYM, _NAMES))

# --- Brahmic offset table (Devanagari as the reference layout) ---------------
_INDEP = {0x04: "a", 0x05: "a", 0x06: "aa", 0x07: "i", 0x08: "ii", 0x09: "u",
          0x0A: "uu", 0x0B: ("r", "i"), 0x0C: ("l", "i"), 0x0D: "e", 0x0E: "e",
          0x0F: "e", 0x10: "ai", 0x11: "o", 0x12: "o", 0x13: "o", 0x14: "au",
          0x60: ("r", "ii"), 0x61: ("l", "ii")}
_CONS = {0x15: "k", 0x16: "kh", 0x17: "g", 0x18: "gh", 0x19: "ng",
         0x1A: "c", 0x1B: "ch", 0x1C: "j", 0x1D: "jh", 0x1E: "ny",
         0x1F: "T", 0x20: "Th", 0x21: "D", 0x22: "Dh", 0x23: "N",
         0x24: "t", 0x25: "th", 0x26: "d", 0x27: "dh", 0x28: "n", 0x29: "n",
         0x2A: "p", 0x2B: "ph", 0x2C: "b", 0x2D: "bh", 0x2E: "m",
         0x2F: "y", 0x30: "r", 0x31: "rr", 0x32: "l", 0x33: "L", 0x34: "zh",
         0x35: "v", 0x36: "sh", 0x37: "Sh", 0x38: "s", 0x39: "h",
         0x58: "q", 0x59: "x", 0x5A: "g", 0x5B: "z", 0x5C: "R", 0x5D: "Rh",
         0x5E: "f", 0x5F: "y"}
_SIGN = {0x3E: "aa", 0x3F: "i", 0x40: "ii", 0x41: "u", 0x42: "uu",
         0x43: ("r", "i"), 0x44: ("r", "ii"), 0x45: "e", 0x46: "e", 0x47: "e",
         0x48: "ai", 0x49: "o", 0x4A: "o", 0x4B: "o", 0x4C: "au",
         0x62: ("l", "i"), 0x63: ("l", "ii")}
# nukta turns a base consonant into its borrowed-sound form
_NUKTA = {"k": "q", "kh": "x", "g": "g", "j": "z", "D": "R", "Dh": "Rh",
          "ph": "f", "y": "y", "n": "n", "r": "r", "l": "l"}
_BLOCKS = [("devanagari", 0x0900), ("bengali", 0x0980), ("gurmukhi", 0x0A00),
           ("gujarati", 0x0A80), ("oriya", 0x0B00), ("tamil", 0x0B80),
           ("telugu", 0x0C00), ("kannada", 0x0C80), ("malayalam", 0x0D00)]
# Scripts whose languages drop the word-final inherent vowel (Hindi, Marathi,
# Punjabi, Gujarati, Bengali). Dravidian scripts sound it, and write a virama
# when they do not.
_FINAL_SCHWA_SILENT = {"devanagari", "bengali", "gurmukhi", "gujarati", "oriya"}
_MALAYALAM_CHILLU = {0x0D7A: "N", 0x0D7B: "n", 0x0D7C: "rr", 0x0D7D: "l",
                     0x0D7E: "L", 0x0D7F: "k", 0x0D54: "m", 0x0D55: "y",
                     0x0D56: "L"}


def script_of(word):
    for ch in word:
        o = ord(ch)
        for name, base in _BLOCKS:
            if base <= o < base + 0x80:
                return name
        if ch.isascii() and ch.isalpha():
            return "latin"
    return "other"


def _indic(word, script):
    base = dict(_BLOCKS)[script]
    out = []              # list of phoneme names
    pending = False       # last consonant still owes its inherent vowel
    i, n = 0, len(word)
    while i < n:
        o = ord(word[i])
        if not (base <= o < base + 0x80) and o not in _MALAYALAM_CHILLU:
            i += 1        # ZWJ/ZWNJ, punctuation, digits: no sound
            continue
        off = o - base
        if o in _MALAYALAM_CHILLU:
            if pending:
                out.append("@")
            out.append(_MALAYALAM_CHILLU[o])
            pending = False
        elif script == "tamil" and off == 0x03:           # aytham: ஃப = f
            nxt = ord(word[i + 1]) - base if i + 1 < n else None
            if nxt == 0x2A:
                if pending:
                    out.append("@")
                out.append("f")
                pending, i = True, i + 2
                continue
        elif script == "gurmukhi" and off in (0x72, 0x73):  # vowel carriers ੲ ੳ
            if pending:
                out.append("@")
            pending = False
            nxt = ord(word[i + 1]) - base if i + 1 < n else None
            if nxt not in _SIGN:
                out.append("i" if off == 0x72 else "u")
        elif script == "gurmukhi" and off == 0x71:         # addak: gemination
            pass
        elif script == "telugu" and off in (0x58, 0x59):   # TSA / DZA
            if pending:
                out.append("@")
            out.append("c" if off == 0x58 else "z")
            pending = True
        elif off in _CONS:
            if pending:
                out.append("@")
            out.append(_CONS[off])
            pending = True
        elif off == 0x3C:                                  # nukta
            if out and out[-1] in _NUKTA:
                out[-1] = _NUKTA[out[-1]]
        elif off == 0x4D:                                  # virama
            pending = False
        elif off in _SIGN:
            s = _SIGN[off]
            out.extend(s if isinstance(s, tuple) else (s,))
            pending = False
        elif off in _INDEP:
            if pending:
                out.append("@")
            s = _INDEP[off]
            out.extend(s if isinstance(s, tuple) else (s,))
            pending = False
        elif off in (0x01, 0x02) or (script == "gurmukhi" and off == 0x70):
            if pending:                                    # कं: the vowel, then nasal
                out.append("@")
                pending = False
            out.append("M")
        elif off == 0x03:                                  # visarga
            if pending:
                out.append("@")
                pending = False
            out.append("h")
        i += 1
    if pending and script not in _FINAL_SCHWA_SILENT:
        out.append("@")
    return out


# Latin: longest match first. Indian romanization, not English orthography.
_LATIN = [
    ("chh", ["ch"]), ("ksh", ["k", "sh"]), ("tch", ["c"]),
    ("sh", ["sh"]), ("ch", ["c"]), ("kh", ["kh"]), ("gh", ["gh"]),
    ("th", ["th"]), ("dh", ["dh"]), ("ph", ["ph"]), ("bh", ["bh"]),
    ("jh", ["jh"]), ("ck", ["k"]), ("aa", ["aa"]), ("ee", ["ii"]),
    ("oo", ["uu"]), ("ai", ["ai"]), ("ay", ["ai"]), ("au", ["au"]),
    ("ou", ["au"]), ("ei", ["e"]), ("ie", ["ii"]), ("tion", ["sh", "@", "n"]),
    ("a", ["a"]), ("e", ["e"]), ("i", ["i"]), ("o", ["o"]), ("u", ["u"]),
    ("b", ["b"]), ("d", ["d"]), ("f", ["f"]), ("g", ["g"]), ("h", ["h"]),
    ("j", ["j"]), ("k", ["k"]), ("l", ["l"]), ("m", ["m"]), ("n", ["n"]),
    ("p", ["p"]), ("q", ["q"]), ("r", ["r"]), ("s", ["s"]), ("t", ["t"]),
    ("v", ["v"]), ("w", ["v"]), ("x", ["k", "s"]), ("z", ["z"]),
]
_VOWELS = {k for k, f in FEATURES.items() if f[0] == _V}


def _latin(word):
    w = re.sub(r"[^a-z]", "", word.lower())
    out, i = [], 0
    while i < len(w):
        ch = w[i]
        if ch == "y":
            prev_c = bool(out) and out[-1] not in _VOWELS
            nxt_v = i + 1 < len(w) and w[i + 1] in "aeiou"
            out.append("y" if (not out or nxt_v) else ("ii" if prev_c else "y"))
            i += 1
            continue
        if ch == "c" and not w.startswith("ch", i) and not w.startswith("ck", i):
            nxt = w[i + 1] if i + 1 < len(w) else ""
            out.append("s" if nxt in ("e", "i", "y") else "k")
            i += 1
            continue
        for pat, ph in _LATIN:
            if w.startswith(pat, i):
                # doubled consonants are one sound here (gemination is not modelled)
                if not (len(pat) == 1 and ph[0] not in _VOWELS and out and out[-1] == ph[0]):
                    out.extend(ph)
                i += len(pat)
                break
        else:
            i += 1
    return out


def _nasal_before_consonant(ph):
    """n/m/ṇ + consonant and anusvara all become M: नरेंद्र = नरेन्द्र = narendra.

    Not before a DIFFERENT nasal: both are said. Latin "ramnath" has no vowel
    between m and n, so it read as rnt while रामनाथ (schwa between) read rmnt,
    and "janam" missed जन्म. A doubled nasal (samman / सम्मान) is one sound either
    way, so it still folds."""
    nasals = ("n", "m", "N", "ng", "ny")
    out = []
    for k, p in enumerate(ph):
        nxt = ph[k + 1] if k + 1 < len(ph) else None
        if p in nasals and nxt and FEATURES[nxt][0] == _C \
                and nxt not in ("y", "v", "h", "r", "M") \
                and not (nxt in nasals and nxt != p):
            out.append("M")
        else:
            out.append(p)
    # M M (anusvara + nasal consonant) -> one
    return [p for k, p in enumerate(out) if not (p == "M" and k and out[k - 1] == "M")]


@lru_cache(maxsize=200_000)
def phones(word):
    """Phoneme sequence of one word as a string of one-char symbols."""
    word = unicodedata.normalize("NFC", word or "")
    sc = script_of(word)
    if sc == "latin":
        ph = _latin(word)
    elif sc in dict(_BLOCKS):
        ph = _indic(word, sc)
    else:
        ph = []
    return "".join(TO_CHAR[p] for p in _nasal_before_consonant(ph))


def readings(word):
    """Alternative phoneme sequences for an ambiguous LATIN query word.

    English spelling under-specifies Indian vowels: the "u" of "trump" and the
    "a" of "sharma" are schwas. The archive side is deterministic; only the
    query gets alternatives, and the best-scoring one wins at ranking."""
    base = phones(word)
    if script_of(word) != "latin":
        return [base]
    out = [base]
    names = [TO_NAME[c] for c in base]
    alt = [("@" if p in ("u", "a") and 0 < k < len(names) - 1
            and FEATURES[names[k - 1]][0] == _C and FEATURES[names[k + 1]][0] == _C
            else p) for k, p in enumerate(names)]
    s = "".join(TO_CHAR[p] for p in alt)
    if s != base:
        out.append(s)
    return out


# --- keys --------------------------------------------------------------------
_K1 = {"kh": "k", "gh": "g", "ch": "c", "jh": "j", "Th": "t", "T": "t",
       "Dh": "d", "D": "d", "th": "t", "dh": "d", "ph": "f", "f": "f",
       "bh": "b", "N": "n", "ny": "n", "ng": "n", "sh": "s", "Sh": "s",
       "z": "j", "q": "k", "x": "k", "R": "r", "Rh": "r", "rr": "r",
       "L": "l", "zh": "l", "ii": "i", "e": "i", "ai": "i", "uu": "u",
       "o": "u", "au": "u"}
_K1_DROP = {"@", "a", "aa", "M"}
_K2 = {"b": "p", "d": "t", "g": "k", "j": "c", "v": "v"}


def key1(ph):
    out = []
    for c in ph:
        p = TO_NAME[c]
        if p in _K1_DROP:
            continue
        k = _K1.get(p, p)
        if not out or out[-1] != k:
            out.append(k)
    return "".join(out)


def key2(ph):
    k = key1(ph)
    out = []
    for c in k:
        c2 = _K2.get(c, c)
        if not out or out[-1] != c2:
            out.append(c2)
    return "".join(out)


def skeleton(ph):
    """The consonants alone, in order: vowels dropped, voicing, aspiration and
    retroflex/dental folded as in key2 -- but the nasal M kept (as n), which
    key1 drops and which made आंध्र and उत्तर the same t-r. naredco, naretco,
    नरेटको, नरेडको and noretco are all n-r-t-k; vowels differ (o for a) where
    key1/key2 do not reach."""
    out = []
    for c in ph:
        p = TO_NAME[c]
        if FEATURES[p][0] != _C:
            continue
        k = _K1.get(p, p)
        k = "n" if p == "M" else _K2.get(k, k)
        if not out or out[-1] != k:
            out.append(k)
    return "".join(out)


# --- weighted distance ---------------------------------------------------------
def _sub_cost(a, b):
    if a == b:
        return 0.0
    fa, fb = FEATURES[a], FEATURES[b]
    if {a, b} in ({"@", "a"},):
        return 0.0
    if fa[0] != fb[0]:
        return 1.0
    if fa[0] == _V:
        pair = {a, b}
        if pair in ({"a", "aa"}, {"i", "ii"}, {"u", "uu"}):
            return 0.15
        if pair in ({"@", "aa"}, {"e", "ai"}, {"o", "au"}):
            return 0.3
        if pair in ({"i", "e"}, {"ii", "e"}, {"u", "o"}, {"uu", "o"}):
            return 0.35
        if "@" in pair:
            return 0.45
        return 0.6
    pair = {a, b}
    if pair in ({"f", "ph"}, {"r", "rr"}, {"L", "zh"}):
        return 0.1
    if pair <= {"s", "sh", "Sh"}:
        return 0.2
    if pair in ({"j", "z"}, {"q", "k"}, {"x", "kh"}, {"R", "D"}, {"Rh", "Dh"}):
        return 0.2
    if "M" in pair and (fa[2] == "nas" and fb[2] == "nas"):
        return 0.15
    if fa[2] == fb[2] == "nas":
        return 0.3
    same_place = fa[1] == fb[1] or {fa[1], fb[1]} == {"ret", "den"}
    if fa[2] == fb[2] and same_place:
        cost = 0.0
        if fa[1] != fb[1]:
            cost += 0.2                     # retroflex vs dental
        if fa[3] != fb[3]:
            cost += 0.3                     # voicing
        if fa[4] != fb[4]:
            cost += 0.2                     # aspiration
        return min(cost, 0.6)
    if pair in ({"v", "b"}, {"v", "bh"}, {"r", "l"}, {"R", "r"}, {"Rh", "r"},
                {"L", "l"}, {"zh", "l"}, {"r", "zh"}):
        return 0.4
    if pair in ({"c", "s"}, {"ch", "sh"}, {"j", "y"}):
        return 0.5
    if fa[1] == fb[1]:
        return 0.7
    return 0.9


def _indel_cost(p):
    if p == "@":
        return 0.15
    if p == "M":
        return 0.25
    if p in ("a", "h"):
        return 0.35
    if FEATURES[p][0] == _V:
        return 0.5
    if p in ("y", "v"):
        return 0.6
    return 1.0


_SUB = {}
for _a in _NAMES:
    for _b in _NAMES:
        _SUB[TO_CHAR[_a], TO_CHAR[_b]] = _sub_cost(_a, _b)
_INDEL = {TO_CHAR[p]: _indel_cost(p) for p in _NAMES}
_LEN = {TO_CHAR[p]: (0.3 if p == "@" else 0.5 if p == "M" else 1.0) for p in _NAMES}


def learn(costs):
    """Lower substitution costs for pairs the ASR is observed to confuse.
    `costs` maps (char_a, char_b) -> cost; applied symmetrically."""
    for (a, b), c in costs.items():
        if (a, b) in _SUB:
            _SUB[a, b] = _SUB[b, a] = min(_SUB[a, b], c)


def weight(ph):
    """Length of a phoneme string, with schwa and nasal counting less."""
    return sum(_LEN[c] for c in ph) or 1.0


def distance(q, w, prefix=False, suffix_cost=0.08):
    """Weighted edit distance between phoneme strings q (query) and w (word).

    prefix=True scores q against the best PREFIX of w and charges suffix_cost
    per remaining phoneme -- an inflected form (फडणवीसांनी, భూకంపంతో) is the
    same word plus a case ending, not a different word."""
    n, m = len(q), len(w)
    prev = [0.0] * (m + 1)
    for j in range(1, m + 1):
        prev[j] = prev[j - 1] + _INDEL[w[j - 1]]
    for i in range(1, n + 1):
        qi = q[i - 1]
        cur = [prev[0] + _INDEL[qi]] + [0.0] * m
        for j in range(1, m + 1):
            wj = w[j - 1]
            cur[j] = min(prev[j - 1] + _SUB[qi, wj], prev[j] + _INDEL[qi],
                         cur[j - 1] + _INDEL[wj])
        prev = cur
    if not prefix:
        return prev[m]
    start = min(m, max(0, n - 2))          # a word shorter than the query has no suffix
    return min(prev[j] + suffix_cost * (m - j) for j in range(start, m + 1))


def score(q, w, prefix=False):
    """1 - distance / max(length): the plan's normalised edit score, on phonemes."""
    if not q or not w:
        return 0.0
    d = distance(q, w, prefix=prefix)
    denom = max(weight(q), weight(w[:len(q) + 2] if prefix else w))
    return max(0.0, 1.0 - d / denom)


def show(ph):
    """Human-readable phoneme string, for debugging and match reasons."""
    return "-".join(TO_NAME[c] for c in ph)


def align(q, w):
    """The cheapest alignment of q to w as [(q_char|None, w_char|None), ...].
    Used to learn which substitutions the ASR actually makes."""
    n, m = len(q), len(w)
    D = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        D[i][0] = D[i - 1][0] + _INDEL[q[i - 1]]
    for j in range(1, m + 1):
        D[0][j] = D[0][j - 1] + _INDEL[w[j - 1]]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i][j] = min(D[i - 1][j - 1] + _SUB[q[i - 1], w[j - 1]],
                          D[i - 1][j] + _INDEL[q[i - 1]], D[i][j - 1] + _INDEL[w[j - 1]])
    out, i, j = [], n, m
    while i or j:
        if i and j and D[i][j] == D[i - 1][j - 1] + _SUB[q[i - 1], w[j - 1]]:
            out.append((q[i - 1], w[j - 1])); i, j = i - 1, j - 1
        elif i and D[i][j] == D[i - 1][j] + _INDEL[q[i - 1]]:
            out.append((q[i - 1], None)); i -= 1
        else:
            out.append((None, w[j - 1])); j -= 1
    return out[::-1]


def base_sub_cost(a, b):
    return _SUB[a, b]
