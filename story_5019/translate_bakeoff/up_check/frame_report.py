import collections, json, os, random, statistics as st
B = os.path.expanduser("~/.cache/translate_bakeoff/clips_nov14")
M = {s["id"]: s for s in json.load(open(f"{B}/stories/index/meta.json"))}
R = [json.loads(l) for l in open("frame_test.jsonl")]
X = {(r["run"], r["topic"], r["frame"]): r for r in R}
ids = lambda r, b: {x[0] for x in r["rows"][str(b)]}
FR = ["{}", "all stories on {}", "news about {}", "show me reports on {}", "any updates on {}", "{} news"]
topics = sorted({r["topic"] for r in R}, key=lambda t: [r["topic"] for r in R].index(t))
print("=== Matches per phrasing, as a share of the plain question's Matches (20 topics) ===")
for run in ("off", "clean"):
    print(run)
    for f in FR:
        rec, cnt, worse = [], [], 0
        for t in topics:
            p, q = X.get(("off", t, "{}")), X.get((run, t, f))
            if not p or not q: continue
            P, Q = ids(p, 6), ids(q, 6)
            if not P: continue
            rec.append(len(P & Q) / len(P)); cnt.append(len(Q) / len(P)); worse += len(Q) < 0.8 * len(P)
        if rec: print(f"  {f:24} plain Matches kept: mean {st.mean(rec):.2f} min {min(rec):.2f} | count ratio median {st.median(cnt):.2f} | topics losing >20%: {worse}/{len(rec)}")
print("\n=== per topic, off: Matches plain / all stories on / news about / show me reports on / any updates on / X news ===")
for t in topics:
    print(f"  {t[:44]:44}", " / ".join(str(len(ids(X[('off', t, f)], 6))) if ('off', t, f) in X else "-" for f in FR),
          "| clean 'all stories on':", len(ids(X[('clean', t, 'all stories on {}')], 6)) if ('clean', t, 'all stories on {}') in X else "-")
print("\n=== word net (clean+words), plain question ===")
W4 = []
for t in topics:
    a, b = X.get(("clean", t, "{}")), X.get(("clean+words", t, "{}"))
    if not a or not b: continue
    w = b["cards"].get("words") or {}
    new6 = ids(b, 6) - ids(a, 6); w4 = ids(b, 4); moved = w4 & ids(a, 5); W4 += [(t, s, dict((x[0], x[1]) for x in b["rows"]["4"])[s]) for s in w4]
    print(f"  {t[:44]:44} stories w/ all words {w.get('stories')} | Matches {len(ids(a, 6))}->{len(ids(b, 6))} (+{len(new6)} new by words) | Your words {len(w4)} ({len(moved)} were Lower) | {w.get('secs')} s | groups {w.get('groups')}")
json.dump(W4, open("yourwords_rows.json", "w"))
print("\nYour words rows total:", len(W4))
random.seed(5)
for t, s, rr in random.sample(W4, min(40, len(W4))):
    x = M[s]; print(f"\n[{t}] rr {rr} {x['channel']} {x['start'][11:16]} | {x['text'][:330]}")
