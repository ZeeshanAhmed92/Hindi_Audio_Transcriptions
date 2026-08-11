"""Build Postgres `tsquery` strings.

Search used to assemble FTS5 MATCH expressions which a translation layer then
parsed back into tsquery. The parse step is gone: these helpers emit tsquery
directly, and they are the only place that knows its syntax.

Everything here returns a STRING, already parenthesised where it matters, so
callers can nest fragments without worrying about how `&` and `|` re-associate.
An empty string means "matches nothing" and callers drop it — `or_()` skips
empty branches, `and_()` treats one as fatal to the whole conjunction, which is
the same rule the old builder used.

Lexemes are NOT lowercased or unaccented here. to_tsquery('hindi_fts', ...)
applies unaccent and simple to every lexeme it parses, which is exactly the
pair segments.tsv was built with, so the query side and the index side cannot
drift apart.
"""
import re

# The ASCII punctuation fts_norm() blanks on the indexed side (see
# pg_schema.sql). A query term has to be split the same way or it can ask for a
# lexeme the index cannot contain: 'u.p.a' is indexed as u, p, a.
_PUNCT = '!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~'
_SPLIT_RE = re.compile("[" + re.escape(_PUNCT) + r"\s]+")


def lexeme(word: str) -> str:
    """One quoted tsquery lexeme. Doubling the quote is tsquery's escape."""
    return "'" + word.replace("'", "''") + "'"


def phrase(text: str) -> str:
    """A spelling -> one lexeme, or adjacent lexemes joined by <->.

    Multi-word spellings mean the words touch, which is what <-> asks for.
    """
    toks = [t for t in _SPLIT_RE.split(text or "") if t]
    if not toks:
        return ""
    if len(toks) == 1:
        return lexeme(toks[0])
    return "(" + " <-> ".join(lexeme(t) for t in toks) + ")"


def near(tokens, gap: int) -> str:
    """The same words within `gap` intervening tokens, either order.

    Exact for TWO phrases: tsquery's <N> is "exactly N apart, in order", so
    "within gap, either order" is the OR of distances 1..gap+1 both ways. That
    boundary was measured against SQLite's NEAR(a b, 3), which matches up to
    three intervening tokens.

    Three or more phrases fall back to plain conjunction, which WIDENS — it
    asks only that the words share a segment. There is no bounded tsquery form
    of FTS5's N-phrase window rule, and widening is the safe direction for what
    is the bottom-ranked search band. Flagged rather than quietly pretended
    away.
    """
    toks = [t for t in (tokens or []) if t]
    if not toks:
        return ""
    if len(toks) == 1:
        return phrase(toks[0])
    if len(toks) > 2:
        return "(" + " & ".join(phrase(t) for t in toks) + ")"
    a, b = phrase(toks[0]), phrase(toks[1])
    alts = []
    for d in range(1, gap + 2):
        alts.append(f"{a} <{d}> {b}")
        alts.append(f"{b} <{d}> {a}")
    return "(" + " | ".join(alts) + ")"


def or_(parts) -> str:
    """A branch that matches nothing drops out; it must not sink the others."""
    parts = [p for p in parts if p]
    if not parts:
        return ""
    return parts[0] if len(parts) == 1 else "(" + " | ".join(parts) + ")"


def and_(parts) -> str:
    """An unsatisfiable term makes the whole conjunction unsatisfiable."""
    parts = list(parts)
    if not parts or any(not p for p in parts):
        return ""
    return parts[0] if len(parts) == 1 else "(" + " & ".join(parts) + ")"


def not_(positive: str, negative: str) -> str:
    """`positive` excluding `negative`.

    tsquery's `!` is a unary prefix, unlike FTS5's binary infix NOT, so this
    is a plain conjunction with a negated right-hand side.
    """
    if not positive:
        return ""
    if not negative:
        return positive
    return f"({positive} & !({negative}))"


def spellings(variants) -> str:
    """OR of every spelling a term resolved to. The common case."""
    return or_([phrase(v) for v in dict.fromkeys(variants or []) if v])
