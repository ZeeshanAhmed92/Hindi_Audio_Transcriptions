"""Durable cache for the transliteration service's answers.

`transliterate.py` and `romanize.py` each keep a per-process dict. That is the
right first layer and the wrong only layer: a dashboard restart threw both away
and every term an operator had ever searched went back to costing a beam search
— ~1.6 s to spell one English term in nine scripts, ~0.2 s per word to read a
native word back. The service caches the reverse direction and nothing at all
for the forward one.

So the answers go in SQLite, next to the transcripts they are about. Two things
follow from that placement and both are deliberate:

  - **Nothing here may raise.** A search must not fail because a cache did.
    Every entry point swallows its exceptions and returns "miss", which puts
    the caller back on exactly the path it took before this module existed.
  - **Nothing here may block a writer for long.** Reads are single-row probes
    through the UNIQUE index; writes are one transaction per cold query, orders
    of magnitude below what ingest is doing to the same file.

The `roman` half is bounded by the corpus VOCABULARY rather than by the corpus
(135k terms today, ~80 bytes each) and converges: once a language's words have
been read once, search stops calling the service at all. Nothing is evicted —
see `stats()` and the purge note in the README.
"""
import json
import threading

import db

# Bump when the SHAPE of a payload changes (not when a threshold moves — that
# belongs in the caller's params string). Old rows become unreachable rather
# than wrong, and can be purged at leisure.
SCHEMA_VERSION = 1

# SQLITE_MAX_VARIABLE_NUMBER is 999 by default; leave room for the fixed params.
_CHUNK = 900

_log_lock = threading.Lock()
_logged = set()


def _warn_once(what, exc):
    """Say a cache is misbehaving once, not once per search."""
    with _log_lock:
        if what in _logged:
            return
        _logged.add(what)
    print(f"[translit_cache] {what} unavailable ({exc}) — "
          f"falling back to per-process caching", flush=True)


def get(kind, key, lang, params):
    """The cached answer, or None if there is no row.

    None means "never asked". A row whose payload is an empty list is a real
    answer — the service replied and had nothing to offer — and must not be
    confused with a miss, or the words a model cannot read are re-queried
    forever, which is the exact cost this module exists to remove.
    """
    got = get_many(kind, [key], lang, params)
    return got.get(key)


def get_many(kind, keys, lang, params):
    """{key: payload} for the keys that are cached. Misses are simply absent."""
    keys = [k for k in dict.fromkeys(keys or []) if k]
    if not keys:
        return {}
    out = {}
    try:
        con = db.get_con()
        try:
            for i in range(0, len(keys), _CHUNK):
                chunk = keys[i:i + _CHUNK]
                rows = con.execute(
                    f"""SELECT ckey, payload FROM translit_cache
                        WHERE kind=%s AND lang=%s AND params=%s
                          AND ckey IN ({','.join(['%s'] * len(chunk))})""",
                    [kind, lang, params] + chunk).fetchall()
                for r in rows:
                    try:
                        out[r["ckey"]] = json.loads(r["payload"])
                    except ValueError:
                        pass        # a corrupt row is a miss, not an error
        finally:
            con.close()
    except Exception as e:
        _warn_once(f"read {kind}", e)
        return {}
    return out


def put(kind, key, lang, params, value):
    put_many(kind, {key: value}, lang, params)


def put_many(kind, items, lang, params):
    """Store answers. One connection, one transaction, whatever the batch size.

    INSERT OR IGNORE rather than REPLACE: two threads racing on the same word
    write identical content, so the race costs nothing and needs no lock.
    """
    if not items:
        return
    now = db.now_iso()
    rows = [(kind, k, lang, params, json.dumps(v, ensure_ascii=False), now)
            for k, v in items.items() if k]
    if not rows:
        return
    try:
        con = db.get_con()
        try:
            con.executemany(
                "INSERT INTO translit_cache "
                "(kind, ckey, lang, params, payload, created_at) "
                "VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING", rows)
            con.commit()
        finally:
            con.close()
    except Exception as e:
        # Includes 'database is locked' after the 15 s busy timeout. A missed
        # write costs the next query its model call; it must not cost this one
        # its results.
        _warn_once(f"write {kind}", e)


def stats():
    """[{kind, params, lang, rows, bytes}] — what is cached, for the README's
    purge instructions and for verifying a config change split the cache."""
    try:
        return db.query(
            """SELECT kind, params, lang, COUNT(*) AS rows,
                      SUM(LENGTH(payload)) AS bytes
               FROM translit_cache GROUP BY kind, params, lang
               ORDER BY kind, params, lang""")
    except Exception as e:
        _warn_once("stats", e)
        return []
