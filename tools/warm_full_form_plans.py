#!/usr/bin/env python
"""Make the plans of the approved full forms ahead of their searches.

With HSEARCH_FULL_FORM_AS_TYPED=1 an abbreviation searched alone (IMC) also
searches each of its full forms as if typed ("india mobile congress"), and a
full form's plan -- its words understood and every spelling and sound-alike the
vocabulary holds for them -- is what makes that search slow: 15-25 s, against
2-5 s with the plan kept (hybrid_search FULL_FORM_PLANS, user 2026-10-12). This
makes the plans every night, so a search finds one ready:

  missing plans first, the most-said abbreviations first among them, then the
  oldest; no new full form is started after --until.

The services' answers (transliteration, translation) are kept between nights
in --answers: the translate service is serial, ~6 s a full form, and the same
words get the same answer, so a night's refresh asks only for new ones.

Cron (scripts/warm_full_form_plans.sh); by hand, from the repo:
  set -a; . ./.env; set +a
  ~/.pyenv/versions/intelli_search/bin/python tools/warm_full_form_plans.py --until 07:00
"""
import argparse
import datetime
import glob
import multiprocessing
import os
import pickle
import re
import signal
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import psycopg2  # noqa: E402

import hybrid_search as hs  # noqa: E402

ANSWERS = os.environ.get("HSEARCH_SERVICE_ANSWERS") or os.path.expanduser("~/.cache/hsearch/service_answers.pkl")
SEARCH_DAYS = int(os.environ.get("HSEARCH_SEARCH_DAYS", "14"))

_E, _F, _DEADLINE = None, None, None


def window():
    """The page's default search window (hsearch_app._floor_filters): the last
    SEARCH_DAYS days, through the recent index when it covers them."""
    frm = (datetime.date.today() - datetime.timedelta(days=SEARCH_DAYS - 1)).strftime("%Y-%m-%d 00:00:00")
    f = {"channels": [], "from": frm, "to": ""}
    con = psycopg2.connect(os.environ["PG_DSN"])
    try:
        cur = con.cursor()
        cur.execute("SELECT pg_get_expr(i.indpred, i.indrelid), obj_description(i.indexrelid, 'pg_class') "
                    "FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid "
                    "WHERE c.relname = 'idx_segments_tsv_recent' AND i.indisvalid")
        row = cur.fetchone() or ("", "")
    finally:
        con.close()
    pred, day = re.search(r"id >= (\d+)", row[0] or ""), re.search(r"from (\d{8})", row[1] or "")
    if pred and day and frm[:10].replace("-", "") >= day.group(1):
        f["min_id"] = int(pred.group(1))
    return f


def full_forms(window_filters):
    """{full form: segments in the window saying a listed form of its
    abbreviation} -- what _abbr_search searches as typed for every abbreviation
    that can be searched alone (one word of 2..ACRONYM_MAX letters): its first
    FULL_FORM_TYPED_MAX distinct full forms. (Ranked by the letters as a word,
    is / in / it / be went first: islamic state, indian navy.)"""
    by_abbr, _ = hs.FullForms(hs.FULL_FORMS_PATH).get()
    fulls, exprs = {}, {}
    for key, entries in by_abbr.items():
        if len(key) != 1 or not (key[0].isascii() and key[0].isalpha() and 2 <= len(key[0]) <= hs.ACRONYM_MAX):
            continue
        exprs[key[0]] = hs._or([e["expr"] for e in entries])
        for full in list(dict.fromkeys(e["full"].lower() for e in entries))[:hs.FULL_FORM_TYPED_MAX]:
            fulls.setdefault(full, set()).add(key[0])
    floor = f" AND s.id >= {int(window_filters['min_id'])}" if window_filters.get("min_id") else ""
    said = {}
    con = psycopg2.connect(os.environ["PG_DSN"])
    try:
        cur = con.cursor()
        cur.execute("SET enable_seqscan = off")
        for a, expr in exprs.items():
            cur.execute("SELECT count(*) FROM segments s WHERE s.tsv @@ to_tsquery('hindi_fts', %s)" + floor, (expr,))
            said[a] = cur.fetchone()[0]
    finally:
        con.close()
    return {full: max(said.get(a, 0) for a in keys) for full, keys in fulls.items()}


def plan_age(full):
    """Seconds since the full form's own plan was made; None = no plan."""
    path, _key = hs.Engine._plan_path(None, full, False, None)
    try:
        return time.time() - os.stat(path).st_mtime
    except OSError:
        return None


def _init(window_filters, deadline, answers):
    global _E, _F, _DEADLINE
    _F, _DEADLINE = window_filters, deadline
    _E = hs.engine()
    _E._svc_cache.update(answers)


def _make(full):
    """(full, seconds, rows, the services' new answers, warnings) -- or None
    after the deadline. A full form whose plan fails comes back with rows -1
    and the error, and the run goes on (2026-10-22: a malformed tsquery for a
    "human ... virus" form stopped every night's run since at least 18 Oct)."""
    if time.time() >= _DEADLINE:
        return None
    before = set(_E._svc_cache)
    t = time.time()
    try:
        res = _E._no_multi_partial(_E._search_typed(full, None, None, _F, "build"), full)
    except Exception as e:
        new = {k: _E._svc_cache[k] for k in set(_E._svc_cache) - before}
        return full, time.time() - t, -1, new, [f"{type(e).__name__}: {' '.join(str(e).split())[:160]}"]
    new = {k: _E._svc_cache[k] for k in set(_E._svc_cache) - before}
    return full, time.time() - t, len(res["results"]), new, res.get("warnings") or []


def save_answers(answers):
    os.makedirs(os.path.dirname(ANSWERS), exist_ok=True)
    tmp = ANSWERS + f".{os.getpid()}.tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(answers, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, ANSWERS)


def sweep():
    """Plans past their age (a full form dropped from the list, code since
    changed) and temp files a killed run left."""
    cut, n = time.time() - hs.FULL_FORM_PLAN_SEC - 86400, 0
    for p in glob.glob(os.path.join(hs.FULL_FORM_PLAN_DIR, "*")):
        try:
            if os.stat(p).st_mtime < cut or (p.endswith(".tmp") and os.stat(p).st_mtime < time.time() - 3600):
                os.remove(p)
                n += 1
        except OSError:
            pass
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--until", default="07:00", help="start no full form after this local time (HH:MM)")
    # 2: the transliteration service is the bottleneck -- 4 workers planned no
    # faster (5.5 a minute) and kept it at 4-7 s a word, live searches included
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="at most this many full forms (0 = all)")
    ap.add_argument("--fresh-hours", type=float, default=12,
                    help="skip full forms whose plan is younger than this")
    a = ap.parse_args()
    # a TERM (kill, cron's end) leaves the pool's with-block, which stops the
    # workers; without it they ran on, orphaned, after the run was killed
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    now = datetime.datetime.now()
    hh, mm = (int(x) for x in a.until.split(":"))
    end = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if end <= now:
        end += datetime.timedelta(days=1)
    deadline = end.timestamp()

    t0 = time.time()
    swept = sweep()
    window_filters = window()
    pop = full_forms(window_filters)
    ages = {f: plan_age(f) for f in pop}
    todo = [f for f in pop if ages[f] is None or ages[f] >= a.fresh_hours * 3600]
    # missing first (most-said abbreviation first), then the oldest
    todo.sort(key=lambda f: (ages[f] is not None, -(ages[f] or 0), -pop[f], f))
    if a.limit:
        todo = todo[:a.limit]
    try:
        with open(ANSWERS, "rb") as fh:
            answers = pickle.load(fh)
    except Exception:
        answers = {}
    print(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {len(pop)} full forms, {len(todo)} to plan "
          f"({sum(1 for f in todo if ages[f] is None)} missing), until {end:%H:%M}, {a.workers} workers, "
          f"{len(answers)} kept answers, {swept} old files removed; first: {', '.join(todo[:5])}", flush=True)
    done = skipped = failed = 0
    secs = []
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(a.workers, initializer=_init, initargs=(window_filters, deadline, answers)) as pool:
        for got in pool.imap_unordered(_make, todo):
            if got is None:
                skipped += 1
                continue
            full, s, rows, new, warns = got
            answers.update(new)
            if rows < 0:
                failed += 1
                print(f"  {full}: FAILED after {s:.1f}s, skipped: {warns[0]}", flush=True)
                continue
            done += 1
            secs.append(s)
            bad = [w for w in warns if any(m in w for m in hs._PLAN_DEGRADED)]
            print(f"  {full}: {s:.1f}s {rows} rows" + (f"  NOT KEPT: {bad[0][:100]}" if bad else ""), flush=True)
            if done % 50 == 0:
                save_answers(answers)
    save_answers(answers)
    left = sum(1 for f in pop if plan_age(f) is None)
    print(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} planned {done} in {time.time() - t0:.0f}s "
          f"(median {sorted(secs)[len(secs) // 2] if secs else 0:.1f}s each), {failed} failed and skipped, {skipped} left for the next run "
          f"(deadline), {left} full forms still without a plan", flush=True)


if __name__ == "__main__":
    main()
