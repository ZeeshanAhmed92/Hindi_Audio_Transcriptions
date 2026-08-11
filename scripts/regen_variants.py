#!/usr/bin/env python3
"""One-off migration after the recall-audit fixes: regenerate every
keyword's transliteration variants through the updated pipeline (prefix
pruning, stem guards, anusvara stems, acronym alternates/fused forms),
remove alerts that were produced by now-pruned junk variants, then
re-run retroactive matching to pick up newly covered segments.

Operator-added custom spellings (keyword_variants.custom = 1) are
preserved untouched.

Run from the repo root with the main venv, translit service up:
    python scripts/regen_variants.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import db
import matcher
import transliterate


def main():
    db.init_dashboard_db()
    keywords = db.query("SELECT * FROM keywords ORDER BY id")
    if not keywords:
        print("no keywords to migrate")
        return

    # A cached fallback (or stale) result would defeat the point.
    with transliterate._cache_lock:
        transliterate._cache.clear()

    for kw in keywords:
        kid = kw["id"]
        variants, source = transliterate.variants_for(kw["keyword"])
        if source != "indicxlit":
            print(f"[{kid}] {kw['keyword']}: translit service unavailable — SKIPPED "
                  f"(rule-based output would degrade stored variants)")
            continue

        old = db.query("SELECT language, variant, custom FROM keyword_variants "
                       "WHERE keyword_id=%s", (kid,))
        n_old = len(old)
        custom = [(r["language"], r["variant"]) for r in old if r["custom"]]

        con = db.get_con()
        try:
            con.execute("DELETE FROM keyword_variants WHERE keyword_id=%s AND custom=0", (kid,))
            for lang, vlist in variants.items():
                for v in vlist:
                    con.execute("INSERT INTO keyword_variants "
                                "(keyword_id, language, variant, custom) "
                                "VALUES (%s,%s,%s,0) ON CONFLICT DO NOTHING",
                                (kid, lang, v))
            # Alerts whose matched_variant no longer exists were produced by a
            # pruned junk variant (pre-deploy alerts always stored an exact
            # variant string, never a cross-space span).
            cur = con.execute(
                """DELETE FROM alerts WHERE keyword_id=%s AND matched_variant NOT IN
                     (SELECT variant FROM keyword_variants WHERE keyword_id=%s)""",
                (kid, kid))
            junk_alerts = cur.rowcount
            con.commit()
            n_new = con.execute("SELECT COUNT(*) FROM keyword_variants WHERE keyword_id=%s",
                                (kid,)).fetchone()[0]
        finally:
            con.close()

        matcher.invalidate_cache()
        added = matcher.retro_match(kid)
        print(f"[{kid}] {kw['keyword']}: variants {n_old} -> {n_new} "
              f"({len(custom)} custom kept), junk alerts removed {junk_alerts}, "
              f"new alerts {added}")


if __name__ == "__main__":
    main()
