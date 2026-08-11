"""SQLite-flavoured SQL -> Postgres SQL.

SQLite the ENGINE is gone (retired 2026-08-11); SQLite the DIALECT is what
this module still absorbs. Roughly 140 call sites across dashboard.py,
ingest.py, matcher.py and friends are written with `?` placeholders and a
handful of SQLite spellings, and rewriting them all natively is a separate,
larger change than swapping the engine was. Until then this closes the gap in
one place instead of 140.

What is translated, and nothing else:

  ?                       -> %s          (psycopg2's placeholder)
  %                       -> %%          (a literal % would eat the next param)
  COLLATE NOCASE          -> dropped     (keywords.keyword is CITEXT)
  LIKE                    -> ILIKE       (SQLite's LIKE folds ASCII case)
  GROUP_CONCAT(DISTINCT x)-> string_agg(DISTINCT x, ',')
  datetime(t, '±' || n || ' seconds')    -> to_char(t::timestamp ± interval)
  strftime('%s', t)       -> EXTRACT(EPOCH FROM t::timestamp)
  WHERE 1                 -> WHERE TRUE  (Postgres has no truthy integer)
  INSERT OR IGNORE        -> INSERT ... ON CONFLICT DO NOTHING
  INSERT OR REPLACE       -> INSERT ... ON CONFLICT (pk) DO UPDATE
  segments_fts MATCH ?    -> segments.tsv @@ to_tsquery('hindi_fts', ?)
  INSERT INTO segments_fts-> dropped     (tsv is a GENERATED column)

Anything outside that list is passed through untouched. This is deliberately
not a general SQLite parser: it handles the constructs this codebase actually
uses, and unknown SQLite-isms are meant to fail loudly on Postgres rather than
be silently half-translated into a query that answers a different question.
"""
import re

# ---------------------------------------------------------------------------
# Tables whose PK is a generated `id`. An INSERT into one of these gets
# RETURNING id appended so db.execute() can report a lastrowid the way sqlite3
# does; psycopg2's cursor.lastrowid is an OID and useless here.
# ---------------------------------------------------------------------------
ID_TABLES = {
    "transcriptions", "keywords", "keyword_variants", "slots", "segments",
    "segment_corrections", "alerts", "name_findings", "translit_cache",
    "word_bank",
}

# Conflict target for INSERT OR REPLACE, which unlike OR IGNORE needs to name
# the columns it is replacing on.
REPLACE_KEYS = {
    "llm_reviewed": ["segment_id"],
    "segments":     ["slot_id", "seg_index"],
    "channel_config": ["slug"],
}

_TS_FMT = "'YYYY-MM-DD HH24:MI:SS'"


class DialectError(Exception):
    """SQL this translator knows it cannot faithfully render."""


# ---------------------------------------------------------------------------
# FTS5 MATCH expression -> tsquery
# ---------------------------------------------------------------------------
# The input is not arbitrary FTS5: it is what _fts_query(), query_parse.to_fts()
# and _near_query() emit, i.e. quoted phrases combined with OR / AND / NOT and
# NEAR(). The grammar below is exactly that, and anything else raises.
#
# Lexemes are NOT lowercased or unaccented here. The assembled string is fed
# through fts_norm() in SQL — the same function the indexed tsvector is built
# with — so the query side and the index side can never drift apart. tsquery
# operators are ASCII punctuation, which fts_norm leaves alone.

_TOKEN_RE = re.compile(r'''
      \s+
    | (?P<lparen>\()
    | (?P<rparen>\))
    | (?P<near>NEAR\s*\()
    | (?P<comma>,)
    | (?P<op>\bOR\b|\bAND\b|\bNOT\b)
    | (?P<num>\d+)
    | "(?P<phrase>[^"]*)"
''', re.VERBOSE)


def _lex(expr):
    out, i = [], 0
    while i < len(expr):
        m = _TOKEN_RE.match(expr, i)
        if not m:
            raise DialectError(f"cannot read FTS expression at {expr[i:i+30]!r}")
        i = m.end()
        for k in ("lparen", "rparen", "near", "comma", "op", "num", "phrase"):
            v = m.group(k)
            if v is not None:
                out.append((k, v))
                break
    return out


# The same ASCII punctuation fts_norm() blanks on the indexed side. A query
# term has to be split the same way or it can ask for a lexeme the index cannot
# contain: 'u.p.a' is indexed as u, p, a.
_PUNCT = '!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~'
_SPLIT_RE = re.compile("[" + re.escape(_PUNCT) + r"\s]+")


def _q(word):
    """One tsquery lexeme. Doubling the quote is the tsquery escape."""
    return "'" + word.replace("'", "''") + "'"


def _phrase(text):
    """A quoted FTS5 phrase -> adjacent tsquery lexemes.

    FTS5 '"a b"' means the tokens touch, which is tsquery's <-> operator.
    Case and diacritics are NOT touched here: the hindi_fts configuration runs
    unaccent and simple over every lexeme of a to_tsquery() argument, which is
    the same pair the indexed tsvector was built with.
    """
    toks = [t for t in _SPLIT_RE.split(text) if t]
    if not toks:
        return ""
    if len(toks) == 1:
        return _q(toks[0])
    return "(" + " <-> ".join(_q(t) for t in toks) + ")"


def _near(toks, gap):
    """NEAR(a b, K) -> the same thing in tsquery, exactly for two phrases.

    Verified against SQLite: NEAR("a" "b", 3) matches up to THREE intervening
    tokens in EITHER order, i.e. positional distances 1..4 both ways. tsquery's
    <N> is "exactly N apart, in order", so the faithful rendering is the OR of
    those eight distances.

    Three or more phrases fall back to plain conjunction. FTS5's window rule
    over N phrases has no bounded tsquery form, and a conjunction WIDENS (it
    asks only that the words share a segment) rather than narrows, so the tier
    that uses NEAR keeps finding what it found before plus some looser hits. It
    is the bottom-ranked band in search, and it is flagged here rather than
    quietly pretended away.
    """
    if len(toks) < 2:
        return _phrase(toks[0]) if toks else ""
    if len(toks) > 2:
        return "(" + " & ".join(_phrase(t) for t in toks) + ")"
    a, b = _phrase(toks[0]), _phrase(toks[1])
    alts = []
    for d in range(1, gap + 2):
        alts.append(f"{a} <{d}> {b}")
        alts.append(f"{b} <{d}> {a}")
    return "(" + " | ".join(alts) + ")"


class _Parser:
    """FTS5 precedence: NOT binds tighter than AND, which binds tighter than OR."""

    def __init__(self, toks):
        self.t, self.i = toks, 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else (None, None)

    def eat(self, kind=None, val=None):
        k, v = self.peek()
        if kind and k != kind:
            raise DialectError(f"expected {kind} in FTS expression, got {v!r}")
        if val and v.upper() != val:
            raise DialectError(f"expected {val} in FTS expression, got {v!r}")
        self.i += 1
        return v

    def parse(self):
        node = self.parse_or()
        if self.i != len(self.t):
            raise DialectError("trailing tokens in FTS expression")
        return node

    def parse_or(self):
        parts = [self.parse_and()]
        while self.peek() == ("op", "OR") or (
                self.peek()[0] == "op" and self.peek()[1].upper() == "OR"):
            self.eat("op")
            parts.append(self.parse_and())
        return parts[0] if len(parts) == 1 else "(" + " | ".join(parts) + ")"

    def parse_and(self):
        parts = [self.parse_not()]
        while True:
            k, v = self.peek()
            if k == "op" and v.upper() == "AND":
                self.eat("op")
                parts.append(self.parse_not())
            # FTS5 also allows implicit AND between adjacent phrases.
            elif k in ("phrase", "near", "lparen"):
                parts.append(self.parse_not())
            else:
                break
        return parts[0] if len(parts) == 1 else "(" + " & ".join(parts) + ")"

    def parse_not(self):
        left = self.parse_atom()
        k, v = self.peek()
        if k == "op" and v.upper() == "NOT":
            self.eat("op")
            right = self.parse_atom()
            return f"({left} & !({right}))"
        return left

    def parse_atom(self):
        k, v = self.peek()
        if k == "lparen":
            self.eat("lparen")
            inner = self.parse_or()
            self.eat("rparen")
            return f"({inner})"
        if k == "near":
            self.eat("near")
            toks = []
            while self.peek()[0] == "phrase":
                toks.append(self.eat("phrase"))
            gap = 3
            if self.peek()[0] == "comma":
                self.eat("comma")
                gap = int(self.eat("num"))
            self.eat("rparen")
            return _near(toks, gap)
        if k == "phrase":
            return _phrase(self.eat("phrase"))
        raise DialectError(f"unexpected {v!r} in FTS expression")


def fts5_to_tsquery(expr: str) -> str:
    """'"मोदी" OR "modi"' -> "'मोदी' | 'modi'". Empty in, empty out."""
    expr = (expr or "").strip()
    if not expr:
        return ""
    return _Parser(_lex(expr)).parse()


# ---------------------------------------------------------------------------
# SQL rewrites
# ---------------------------------------------------------------------------

def _find_call(sql, name):
    """Locate the LAST (innermost-first when applied repeatedly) `name(` call
    and return (start, end, [args]) with parentheses balanced and quotes
    respected. Returns None when there is none left."""
    pat = re.compile(rf"\b{name}\s*\(", re.IGNORECASE)
    best = None
    for m in pat.finditer(sql):
        depth, i, in_str = 1, m.end(), False
        args, start = [], m.end()
        while i < len(sql) and depth:
            c = sql[i]
            if in_str:
                in_str = c != "'"
            elif c == "'":
                in_str = True
            elif c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
                if depth == 0:
                    args.append(sql[start:i])
                    break
            elif c == "," and depth == 1:
                args.append(sql[start:i])
                start = i + 1
            i += 1
        if depth:
            raise DialectError(f"unbalanced {name}() in SQL")
        best = (m.start(), i + 1, args)   # keep the last -> innermost on rerun
    return best


_MOD_RE = re.compile(r"^\s*'([+-])'\s*\|\|\s*(.+?)\s*\|\|\s*'\s*seconds'\s*$",
                     re.DOTALL)


def _rw_datetime(sql):
    """datetime(t, '+' || CAST(n AS INT) || ' seconds') -> to_char(...).

    Kept as TEXT in the same 'YYYY-MM-DD HH:MM:SS' shape SQLite returns,
    because the result is compared against air_time columns that are TEXT and
    is rendered straight into the UI.

    trunc(), not a bare ::int cast: SQLite's CAST(12.5 AS INT) truncates to 12
    while Postgres' 12.5::int rounds to 13, and start_sec is fractional. One
    second of drift is enough to move a segment across an hour boundary.
    """
    for _ in range(10):                       # innermost outward; matcher nests 2
        found = _find_call(sql, "datetime")
        if not found:
            return sql
        start, end, args = found
        if len(args) != 2:
            raise DialectError("datetime() with unexpected arity")
        m = _MOD_RE.match(args[1])
        if not m:
            raise DialectError(f"unsupported datetime modifier: {args[1]!r}")
        sign, n = m.group(1), m.group(2).strip()
        repl = (f"to_char(({args[0].strip()})::timestamp {sign} "
                f"make_interval(secs => trunc(({n})::numeric)::int), {_TS_FMT})")
        sql = sql[:start] + repl + sql[end:]
    raise DialectError("datetime() nesting too deep")


def _rw_strftime(sql):
    """Only the '%s' (epoch) form is used, and only in the search ordering."""
    for _ in range(5):
        found = _find_call(sql, "strftime")
        if not found:
            return sql
        start, end, args = found
        if len(args) != 2 or args[0].strip() not in ("'%s'", '"%s"'):
            raise DialectError(f"unsupported strftime format: {args[0]!r}")
        repl = f"EXTRACT(EPOCH FROM ({args[1].strip()})::timestamp)"
        sql = sql[:start] + repl + sql[end:]
    raise DialectError("strftime() nesting too deep")


_DISTINCT_RE = re.compile(r"^\s*DISTINCT\s+", re.IGNORECASE)


def _rw_group_concat(sql):
    """GROUP_CONCAT(...) -> string_agg(..., ',').

    Parenthesis-aware rather than a regex: the real call site aggregates
    GROUP_CONCAT(DISTINCT COALESCE(pk.keyword, k.keyword)), and a non-greedy
    regex stops at COALESCE's closing paren — which silently produced
    string_agg(DISTINCT COALESCE(pk.keyword, k.keyword, ',')), a one-argument
    call that fails at execution rather than here.

    The ::text cast is what makes it work over keywords.keyword, which is
    CITEXT: string_agg has no citext overload.
    """
    for _ in range(10):
        found = _find_call(sql, "GROUP_CONCAT")
        if not found:
            return sql
        start, end, args = found
        if not args:
            raise DialectError("GROUP_CONCAT() with no argument")
        expr, sep = args[0], (args[1].strip() if len(args) > 1 else "','")
        distinct = bool(_DISTINCT_RE.match(expr))
        expr = _DISTINCT_RE.sub("", expr).strip()
        repl = (f"string_agg({'DISTINCT ' if distinct else ''}"
                f"({expr})::text, {sep})")
        sql = sql[:start] + repl + sql[end:]
    raise DialectError("GROUP_CONCAT() nesting too deep")


_FTS_MATCH_RE = re.compile(r"\bsegments_fts\s+MATCH\s+\?", re.IGNORECASE)
_FTS_FROM_RE = re.compile(r"\bFROM\s+segments_fts\b", re.IGNORECASE)
_LIKE_RE = re.compile(r"\bLIKE\b", re.IGNORECASE)
_NOCASE_RE = re.compile(r"\s+COLLATE\s+NOCASE\b", re.IGNORECASE)
_WHERE1_RE = re.compile(r"\bWHERE\s+1\b(?!\s*=)", re.IGNORECASE)
_INS_IGNORE_RE = re.compile(r"\bINSERT\s+OR\s+IGNORE\s+INTO\b", re.IGNORECASE)
_INS_REPLACE_RE = re.compile(r"\bINSERT\s+OR\s+REPLACE\s+INTO\s+(\w+)\s*\(([^)]*)\)",
                             re.IGNORECASE | re.DOTALL)
_INS_TABLE_RE = re.compile(r"\bINSERT\s+INTO\s+(\w+)", re.IGNORECASE)
_FTS_WRITE_RE = re.compile(r"\bINSERT\s+INTO\s+segments_fts\b", re.IGNORECASE)


def is_fts_write(sql: str) -> bool:
    """True for the FTS5 index bookkeeping that Postgres does not need.

    On SQLite these statements are mandatory and order-sensitive: segments_fts
    is external-content with no triggers, so the OLD text must be handed to a
    'delete' command before the row changes or FTS5 corrupts its postings. On
    Postgres `segments.tsv` is GENERATED, so the same statements are not merely
    unnecessary but meaningless — there is no second table to write.
    """
    return bool(_FTS_WRITE_RE.search(sql or ""))


def _fts_slots(sql):
    """Which placeholder ordinals feed a MATCH.

    Counted on the ORIGINAL text, before any rewrite can add or move a `?`.
    """
    slots, n = set(), 0
    for m in re.finditer(r"\?|\bsegments_fts\s+MATCH\s+\?", sql, re.IGNORECASE):
        if m.group(0).strip().lower().startswith("segments_fts"):
            slots.add(n)
        n += 1
    return slots


def _bind(params, slots):
    params = list(params or ())
    for i in sorted(slots):
        if i < len(params):
            params[i] = fts5_to_tsquery(params[i])
    return tuple(params)


def translate(sql: str, params=()):
    """SQLite SQL + params -> Postgres SQL + params.

    Returns (sql, params). Parameters bound to a MATCH are converted from FTS5
    syntax to tsquery on the way through, which is why params travel with the
    SQL instead of being translated separately: only the statement text says
    which of them is a search expression.
    """
    params = _bind(params, _fts_slots(sql))
    return _rewrite(sql), params


def translate_many(sql: str, seq):
    """translate() for executemany: rewrite the statement ONCE, bind each row.

    The SQL rewrite depends only on the statement, so doing it per row would be
    pure waste on a batch — translit_cache writes hundreds of rows at a time.
    """
    slots = _fts_slots(sql)
    return _rewrite(sql), [_bind(p, slots) for p in seq]


def _rewrite(sql: str) -> str:
    sql = _NOCASE_RE.sub("", sql)
    sql = _rw_datetime(_rw_strftime(sql))
    sql = _rw_group_concat(sql)
    sql = _LIKE_RE.sub("ILIKE", sql)
    sql = _WHERE1_RE.sub("WHERE TRUE", sql)

    # FTS5 -> tsvector. The subqueries read `rowid` from segments_fts, which is
    # the segment id; on Postgres the same rows come from `segments` itself.
    if _FTS_MATCH_RE.search(sql) or _FTS_FROM_RE.search(sql):
        sql = _FTS_MATCH_RE.sub("segments.tsv @@ to_tsquery('hindi_fts', ?)", sql)
        sql = _FTS_FROM_RE.sub("FROM segments", sql)
        sql = re.sub(r"\browid\b", "segments.id", sql)

    m = _INS_REPLACE_RE.search(sql)
    if m:
        table, cols = m.group(1), [c.strip() for c in m.group(2).split(",")]
        keys = REPLACE_KEYS.get(table.lower())
        if not keys:
            raise DialectError(f"INSERT OR REPLACE INTO {table}: no conflict key known")
        sets = ", ".join(f"{c}=EXCLUDED.{c}" for c in cols if c not in keys)
        sql = _INS_REPLACE_RE.sub(f"INSERT INTO {table} ({m.group(2)})", sql, count=1)
        sql = sql.rstrip().rstrip(";")
        sql += (f" ON CONFLICT ({', '.join(keys)}) DO UPDATE SET {sets}"
                if sets else f" ON CONFLICT ({', '.join(keys)}) DO NOTHING")
    elif _INS_IGNORE_RE.search(sql):
        sql = _INS_IGNORE_RE.sub("INSERT INTO", sql)
        sql = sql.rstrip().rstrip(";") + " ON CONFLICT DO NOTHING"

    # psycopg2 reads % as its own; every literal one has to be doubled BEFORE
    # placeholders are written in, or a LIKE pattern would swallow a parameter.
    sql = sql.replace("%", "%%")
    sql = sql.replace("?", "%s")
    return sql


def with_returning_id(sql: str):
    """Append RETURNING id to an INSERT whose table has one, else None.

    db.execute() promises sqlite3's (lastrowid, rowcount) and callers rely on
    it — dashboard.add_keyword reads the new id straight back.
    """
    if not re.match(r"\s*INSERT\b", sql, re.IGNORECASE):
        return None
    if re.search(r"\bRETURNING\b", sql, re.IGNORECASE):
        return None
    m = _INS_TABLE_RE.search(sql)
    if not m or m.group(1).lower() not in ID_TABLES:
        return None
    return sql.rstrip().rstrip(";") + " RETURNING id"
