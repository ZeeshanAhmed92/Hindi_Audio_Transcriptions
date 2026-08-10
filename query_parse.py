"""Boolean search expressions: and / or / not, parentheses, "quoted phrases".

    Tech Mahindra                     one phrase, exactly as before
    Tech Mahindra or "Tech M"         either
    Tech Mahindra and "CP Gurnani"    both, in the same segment
    reliance not jio                  reliance, minus the segments about jio

Pure text: this module holds no database handle and knows nothing about
transliteration. Leaf expansion is INJECTED into `to_fts`, which is what makes
the grammar testable without a corpus and keeps the search-specific rules in
dashboard.py where the rest of them live.

Three rules do most of the work, and each is answering a real failure:

**Adjacent words glue into ONE phrase.** There is no implicit AND. `Tech
Mahindra` is a two-word phrase, which is what it meant before this module
existed — so every search an operator already relies on returns exactly what it
returned yesterday. An implicit operator would silently rewrite all of them.

**Operators are CASE-INSENSITIVE.** `modi and bjp`, `modi AND bjp` and `Modi
And Bjp` are all the same conjunction, because that is what an operator types
and expects. This overrides an earlier uppercase-only rule, which was chosen to
protect phrases: broadcast Hindi code-switches into English constantly, so the
bare word "and" is in 10% of segments, "not" in 3.3%, "or" in 2.5%. The price
of the change is that those three words can no longer sit inside an unquoted
phrase — `law and order` now asks for both words, not the phrase. QUOTES are
the escape hatch and the only one: `"law and order"` is still literal text.

**Parsing is lenient by default.** The filter bar submits half-typed input on a
350 ms debounce, so `tech AND` and `(modi OR` reach the parser as a matter of
routine rather than as an error. Dangling operators are dropped, brackets and
quotes are auto-closed, and anything still unparseable degrades to a plain
phrase. Callers that WRITE (Alerts' mark-all-read) pass strict=True instead and
get an exception, because guessing at what an operator meant is acceptable when
showing rows and not when updating them.
"""
import re


class QueryError(ValueError):
    """The expression parses but cannot be answered."""


class Leaf:
    __slots__ = ("text",)

    def __init__(self, text):
        self.text = text

    def __repr__(self):
        return f"Leaf({self.text!r})"

    def __eq__(self, o):
        return isinstance(o, Leaf) and o.text == self.text


class Not:
    __slots__ = ("child",)

    def __init__(self, child):
        self.child = child

    def __repr__(self):
        return f"Not({self.child!r})"

    def __eq__(self, o):
        return isinstance(o, Not) and o.child == self.child


class _Group:
    __slots__ = ("kids",)

    def __init__(self, kids):
        self.kids = list(kids)

    def __repr__(self):
        return f"{type(self).__name__}({self.kids!r})"

    def __eq__(self, o):
        return type(o) is type(self) and o.kids == self.kids


class And(_Group):
    pass


class Or(_Group):
    pass


OPERATORS = ("AND", "OR", "NOT")

# One pass, one regex: a bracket, a quoted run, or a bare run of non-space
# non-bracket characters. Deliberately not \w — a bareword is Devanagari,
# Gujarati or Tamil as often as it is roman.
_TOK = re.compile(r'''\s*(?:(?P<lpar>\()|(?P<rpar>\))
                          |"(?P<quoted>[^"]*)"?
                          |(?P<word>[^\s()"]+))''', re.VERBOSE)

# Cheap pre-test: is this worth parsing at all? Case-insensitive, and it must
# stay in lockstep with the operator test in _tokens — if this says no, the
# string never reaches the parser and the operator is searched as a word, which
# is exactly how `nifty and sensex` used to come back as a phrase.
_HAS_OP = re.compile(r'(?:^|[\s(])(?:AND|OR|NOT)(?:[\s()]|$)', re.IGNORECASE)


def is_boolean(q):
    """Does this query use the expression language?

    False means the string goes down the pre-existing single-term path
    untouched, which is what guarantees that every search that worked before
    still returns exactly the same rows.
    """
    q = q or ""
    return bool(_HAS_OP.search(q)) or any(c in q for c in '()"')


def _tokens(q, lenient=True):
    """[('op'|'atom', text)] — operators recognised, everything else literal."""
    out, pos = [], 0
    while pos < len(q):
        m = _TOK.match(q, pos)
        if not m or m.end() == pos:
            break
        pos = m.end()
        if m.group("lpar"):
            out.append(("(", "("))
        elif m.group("rpar"):
            out.append((")", ")"))
        elif m.group("quoted") is not None:
            # A quoted atom is literal text: "AND" searches for the word.
            if not m.group(0).rstrip().endswith('"') and not lenient:
                raise QueryError("unclosed quote")
            out.append(("atom", m.group("quoted")))
        else:
            w = m.group("word")
            # Normalised to upper so the parser's ("op", "AND") comparisons
            # keep working whatever case was typed.
            out.append(("op", w.upper()) if w.upper() in OPERATORS
                       else ("atom", w))
    return out


class _Parser:
    def __init__(self, toks, lenient):
        self.toks, self.i, self.lenient = toks, 0, lenient

    def peek(self):
        return self.toks[self.i] if self.i < len(self.toks) else (None, None)

    def parse(self):
        node = self.or_expr()
        if self.peek()[0] == ")" and not self.lenient:
            raise QueryError("unmatched )")
        while self.peek()[0] == ")":      # lenient: ignore stray closers
            self.i += 1
        # Anything still unread means the grammar did not account for it, and
        # dropping it quietly is how an exclusion goes missing. Strict callers
        # must hear about it.
        if self.i < len(self.toks) and not self.lenient:
            raise QueryError(f"unexpected {self.toks[self.i][1]!r}")
        return node

    def or_expr(self):
        kids = [self.and_expr()]
        while self.peek() == ("op", "OR"):
            self.i += 1
            rhs = self.and_expr()
            if rhs is None and not self.lenient:
                raise QueryError("OR needs something after it")
            kids.append(rhs)
        kids = [k for k in kids if k is not None]
        if not kids:
            return None
        return kids[0] if len(kids) == 1 else Or(kids)

    def and_expr(self):
        """AND and NOT bind at the same level, left to right.

        NOT is INFIX here — `reliance NOT jio` — which is how FTS5 spells it and
        how the operator types it. It is also accepted as a prefix (`a AND NOT
        b`) by not_expr below. Treating it as prefix-only silently discarded
        the exclusion and answered a wider question than was asked.
        """
        first = self.not_expr()
        if first is None and self.peek()[0] == "op" and not self.lenient:
            raise QueryError(f"{self.peek()[1]} needs something before it")
        kids = [first]
        while True:
            p = self.peek()
            if p == ("op", "AND"):
                self.i += 1
                kids.append(self._operand("AND"))
            elif p == ("op", "NOT"):
                self.i += 1
                rhs = self._operand("NOT")
                kids.append(Not(rhs) if rhs is not None else None)
            else:
                break
        kids = [k for k in kids if k is not None]
        if not kids:
            return None
        return kids[0] if len(kids) == 1 else And(kids)

    def _operand(self, op):
        """The right-hand side of a binary operator.

        A missing one — `modi AND`, the shape the filter bar produces on every
        keystroke — is dropped when reading and REFUSED when writing. Strict
        mode existed to make mark-all-read refuse exactly this, and it did not:
        the dangling operand was filtered out silently, so `modi AND` was
        answered as `modi` and a bulk write took the whole of it.
        """
        node = self.not_expr()
        if node is None and not self.lenient:
            raise QueryError(f"{op} needs something after it")
        return node

    def not_expr(self):
        negate = False
        while self.peek() == ("op", "NOT"):
            self.i += 1
            negate = not negate
        node = self.atom()
        if node is None:
            if negate and not self.lenient:
                raise QueryError("NOT needs something after it")
            return None                   # dangling operator; lenient drop
        return Not(node) if negate else node

    def atom(self):
        kind, text = self.peek()
        if kind == "(":
            self.i += 1
            node = self.or_expr()
            if self.peek()[0] == ")":
                self.i += 1
            elif not self.lenient:
                raise QueryError("unclosed (")
            return node
        if kind != "atom":
            return None
        # THE GLUE RULE: consecutive atoms are one phrase, spaces preserved.
        parts = []
        while self.peek()[0] == "atom":
            parts.append(self.toks[self.i][1])
            self.i += 1
        text = " ".join(p for p in parts if p).strip()
        return Leaf(text) if text else None


def parse(q, lenient=True):
    """A query string -> an expression tree. Never returns None for real input.

    In lenient mode an unparseable string falls back to the whole thing as one
    phrase, which is what it would have meant before this module existed.
    """
    q = (q or "").strip()
    if not q:
        return None
    if not is_boolean(q):
        return Leaf(q)
    try:
        node = _Parser(_tokens(q, lenient), lenient).parse()
    except QueryError:
        if not lenient:
            raise
        node = None
    if node is None:
        if not lenient:
            raise QueryError("nothing to search for")
        # Strip the syntax and search for what is left, rather than nothing.
        # A query that is NOTHING but operators — someone searching for the
        # word "and" — is not an expression at all, so it falls back to the
        # literal string instead of to an empty result.
        bare = " ".join(t for k, t in _tokens(q) if k == "atom").strip()
        return Leaf(bare or q)
    return node


def walk_leaves(node, negated=False):
    """(leaf, negated) for every leaf, so callers can treat what a query
    EXCLUDES differently from what it asks for."""
    if node is None:
        return
    if isinstance(node, Leaf):
        yield node, negated
    elif isinstance(node, Not):
        yield from walk_leaves(node.child, not negated)
    else:
        for k in node.kids:
            yield from walk_leaves(k, negated)


def _push_not(node):
    """Collapse double negation. Everything else keeps its shape.

    FTS5's NOT is a binary operator but its RIGHT-HAND SIDE may be any
    expression, so `modi NOT (sarkar OR bjp)` is emitted as written and needs
    no rewriting. De Morgan was worse than unnecessary here: turning
    NOT(a OR b) into AND(NOT a, NOT b) produced an inner AND whose every child
    was a negation, which _emit reads as a positive branch that says nothing
    to find — so the query failed with "a search must say what to find", while
    the equivalent `modi NOT sarkar NOT bjp` worked.
    """
    if isinstance(node, Leaf) or node is None:
        return node
    if isinstance(node, Not):
        inner = _push_not(node.child)
        if isinstance(inner, Not):
            return inner.child                     # NOT NOT x -> x
        return Not(inner)
    return type(node)([_push_not(k) for k in node.kids])


def to_fts(node, expand):
    """An expression tree -> one FTS5 MATCH string.

    `expand(text)` returns the MATCH fragment for one leaf (typically an OR of
    every spelling that leaf resolves to) or None/'' when the leaf matches
    nothing. Every fragment is parenthesised here, so a caller's OR list cannot
    re-associate against a surrounding AND.

    FTS5's NOT is a BINARY infix operator: `a NOT b` is valid, `a AND NOT b`
    and a bare `NOT b` are syntax errors. So each AND is emitted as
    `(positives) NOT (negatives)`, and a branch that is nothing but exclusions
    raises — a search has to say what to find, not only what to leave out, and
    silently dropping the NOT would answer a different question confidently.

    What the right-hand side may CONTAIN is not restricted, though: verified
    against this index, `(a) NOT ((b) OR (c))` and `(a) NOT ((b) AND (c))` are
    both accepted. So a negated group travels to that side whole.
    """
    node = _push_not(node)
    return _emit(node, expand)


def _emit(node, expand):
    if node is None:
        return ""
    if isinstance(node, Leaf):
        frag = expand(node.text)
        return f"({frag})" if frag else ""
    if isinstance(node, Not):
        raise QueryError("a search must say what to find, not only what to "
                         "exclude")
    if isinstance(node, Or):
        parts = [_emit(k, expand) for k in node.kids]
        parts = [p for p in parts if p]     # a branch matching nothing drops
        if not parts:
            return ""
        return parts[0] if len(parts) == 1 else "(" + " OR ".join(parts) + ")"

    pos, neg = [], []
    for k in node.kids:
        if isinstance(k, Not):
            frag = _emit(k.child, expand)
            if frag:
                neg.append(frag)
        else:
            frag = _emit(k, expand)
            if not frag:
                # An unsatisfiable term in an AND makes the whole branch
                # unsatisfiable — unlike OR, where it merely drops out.
                return ""
            pos.append(frag)
    if not pos:
        raise QueryError("a search must say what to find, not only what to "
                         "exclude")
    out = pos[0] if len(pos) == 1 else "(" + " AND ".join(pos) + ")"
    if neg:
        rhs = neg[0] if len(neg) == 1 else "(" + " OR ".join(neg) + ")"
        out = f"({out} NOT {rhs})"
    return out
