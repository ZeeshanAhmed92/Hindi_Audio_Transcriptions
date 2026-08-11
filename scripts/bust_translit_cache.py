#!/usr/bin/env python3
"""Drop cached transliterations of acronym-shaped terms.

Letter-name spellings are computed inside the translit service and stored
verbatim in translit_cache, so a fix to translit_letters.acronym_forms does
NOT reach a term that has already been searched — unlike transliterate's
_postprocess rules, which re-run on every cache read. After the alternate
coverage fix (NHAI could not reach Odia ଏନ୍ଏଚ୍ଏଆଇ) the affected rows have to
go so the next search re-asks the service.

Only rows whose key can contain a letter-name spelling are deleted: a token
the acronym test accepts, or a phrase the auto-initialism builder fires on.
Everything else — ordinary words, the whole `roman` half — is left alone,
which is the difference between recosting a handful of beam calls and
recosting thousands.

Run from the repo root, translit service restarted FIRST so the next search
repopulates through the fixed generator:
    python scripts/bust_translit_cache.py --dry-run
    python scripts/bust_translit_cache.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import db
import translit_letters


def affected(ckey):
    """Could this key's cached payload contain letter-name spellings?

    The two callers that reach acronym_forms are the ALL-CAPS token test and
    the auto-initialism builder — both applied to the key EXACTLY as it was
    cached (_roman_variant_map stores the lower and upper readings under
    separate keys). Testing t.upper() instead would match every short word in
    the cache and recost hundreds of ordinary beam calls for nothing.
    """
    tokens = (ckey or "").split()
    if not tokens:
        return False
    return (any(translit_letters.is_acronym(t) for t in tokens)
            or bool(translit_letters.initialisms(tokens)))


def main():
    dry = "--dry-run" in sys.argv
    db.init_dashboard_db()
    rows = db.query("SELECT id, ckey, lang FROM translit_cache WHERE kind='xlit'")
    hits = [r for r in rows if affected(r["ckey"])]
    if not hits:
        print(f"nothing to bust ({len(rows)} xlit rows, none acronym-shaped)")
        return

    for key in dict.fromkeys(r["ckey"] for r in hits):
        print(f"  {key}")
    print(f"{len(hits)} of {len(rows)} xlit rows across "
          f"{len(set(r['ckey'] for r in hits))} keys")

    if dry:
        print("dry run — nothing deleted")
        return

    con = db.get_con()
    try:
        con.executemany("DELETE FROM translit_cache WHERE id=%s",
                        [(r["id"],) for r in hits])
        con.commit()
    finally:
        con.close()
    print(f"deleted {len(hits)} rows — next search re-asks the service")


if __name__ == "__main__":
    main()
