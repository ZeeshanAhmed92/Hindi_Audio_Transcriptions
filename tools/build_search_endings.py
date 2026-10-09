#!/usr/bin/env python3
"""Productive word endings per script, read from the archive -> search_lists/endings.json.

An ending X counts when many different words s the archive uses (20+ segments)
also occur as s+X (5+ segments): Gujarati ની / માં / ના, Telugu లో / కి / తో,
Marathi च्या / ला / ने, Kannada ಗೆ / ಲ್ಲಿ. hybrid_search uses it to tell a
spelling's case form (पोलिस + ांनी, સોના + ની) from another word that merely
starts with it (सेने + टरी = sanitary). ~10 s; rerun after a large archive change.

  --scripts bengali,oriya,malayalam   recompute only these; every other script's
                                      endings are kept exactly as they are (a
                                      newly searched language without touching
                                      the others' results)
"""
import collections
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import psycopg2  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "search_lists", "endings.json")


def main():
    t = time.time()
    only = None
    if "--scripts" in sys.argv:
        only = set(sys.argv[sys.argv.index("--scripts") + 1].split(","))
    con = psycopg2.connect(os.environ["PG_DSN"])
    cur = con.cursor()
    cur.execute("SELECT v.term, v.script, sv.doc FROM search_vocab v "
                "JOIN segments_vocab sv ON sv.term = v.term WHERE sv.doc >= 3")
    by_script = collections.defaultdict(dict)
    for term, script, doc in cur.fetchall():
        by_script[script][term] = doc
    con.close()
    out = {}
    if only:
        with open(OUT, encoding="utf-8") as fh:
            out = json.load(fh)
    for script, words in by_script.items():
        if only and script not in only:
            continue
        stems = {w for w, d in words.items() if d >= 20 and len(w) >= 3}
        cnt = collections.Counter()
        for w, d in words.items():
            if d < 5:
                continue
            for k in range(1, 5):
                if len(w) - k >= 3 and w[:-k] in stems:
                    cnt[w[-k:]] += 1
        out[script] = {"_n_words": len(words), "endings": dict(cnt.most_common(400))}
    tmp = OUT + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False)
    os.replace(tmp, OUT)
    print(f"{OUT}: {', '.join(f'{s} {v['_n_words']}/{len(v['endings'])}' for s, v in out.items())} ({time.time() - t:.1f} s)")


if __name__ == "__main__":
    main()
