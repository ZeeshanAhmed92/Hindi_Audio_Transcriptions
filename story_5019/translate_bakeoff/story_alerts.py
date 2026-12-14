"""Live story alerts -- the demo of how the Alerts page will work on translated stories (user 2026-11-15: "show translated
stories just like we are getting in search page ... it will be checking the new translated stories and showing them with
tone, no exact and distant ... matching logic will be same as search page, only difference that it will periodically
keep on matching new data"; "just make the architecture like that, we will implement it later on prod data, i just want
to show client how it will work and look").

Runs inside story_engine.py (same stories, same models, same thresholds): story_alerts.init(app, globals()).
  * keywords: their own list (story_alerts.sqlite), so the demo never writes to the production Alerts tables.
  * every STORY_ALERT_CYCLE_S seconds each keyword is matched against the stories it has NOT seen yet -- exactly the
    Search page's scoring: both embedding models' similarity >= CUT, then bge-reranker-v2-m3 on the story passages,
    best similarity first (same CAP / STOP_EMPTY), a story is an alert when its best passage reaches RR_MIN (the
    Search page's "Match" level; no Lower confidence, no exact / close / distant).
  * only NEWS stories alert (not ads, not greetings / programme parts); each alert shows the tone the 12B gave the
    story when it was split -- no model runs for the tone.
  * "new stories": live = stories appended to the index since the last check; demo (STORY_ALERT_REPLAY=1, default) =
    the 14 Nov stories are released by air time, STORY_ALERT_REPLAY_STEP_MIN broadcast minutes per check, as if they
    were arriving now. A keyword added later first catches up on everything already released (as Alerts sweeps
    the archive), then only new stories.
API (CORS open; writes are plain form posts):
  GET  /api/story_alerts/state                     clock, released stories, next check, keywords with counts by tone
  GET  /api/story_alerts?kw=&tone=&status=&sort=&page=&page_size=   alert rows in the Search page's row format
  POST /api/story_alerts/keywords      text=...     add a keyword
  POST /api/story_alerts/keywords/delete  id=...
  POST /api/story_alerts/viewed        kw=..&story=..   (or nothing = all)  mark as viewed
  POST /api/story_alerts/replay        (demo) clear the alerts and release the stories again from the start"""
import bisect, datetime, os, sqlite3, threading, time, traceback
import numpy as np, torch
from flask import jsonify, request

CYCLE = float(os.environ.get("STORY_ALERT_CYCLE_S", "30"))
REPLAY = os.environ.get("STORY_ALERT_REPLAY", "1") == "1"
STEP = datetime.timedelta(minutes=float(os.environ.get("STORY_ALERT_REPLAY_STEP_MIN", "5")))
SEED = [k.strip() for k in os.environ.get("STORY_ALERT_SEED", "Kulgam,Chhath Puja,Yogi Adityanath").split(",") if k.strip()]
E = {}; _db_lock = threading.Lock(); _wake = threading.Event(); _st = {"last_check": None, "next_check": None, "busy": None}


def _con():
    c = sqlite3.connect(E["ALERT_DB"], timeout=30); c.row_factory = sqlite3.Row; return c


def _ts(v): return datetime.datetime.fromisoformat(str(v)[:19])


def init(app, g):
    E.update(g); ST, PST = E["ST"], E["PST"]
    E["ALERT_DB"] = os.environ.get("STORY_ALERT_DB", os.path.join(os.path.dirname(os.path.abspath(__file__)), "story_alerts.sqlite"))
    news = [i for i, s in enumerate(ST) if s["type"] == "news"]
    E["ARR"] = sorted(news, key=lambda i: (ST[i]["start"], ST[i]["id"]))              # arrival order = air time
    E["ARR_T"] = [ST[i]["start"] for i in E["ARR"]]
    pby = {}
    for p, si in enumerate(PST): pby.setdefault(int(si), []).append(p)
    E["PBY"] = pby; E["IDX"] = {s["id"]: i for i, s in enumerate(ST)}
    with _db_lock, _con() as c:
        c.execute("CREATE TABLE IF NOT EXISTS kw (id INTEGER PRIMARY KEY, text TEXT UNIQUE, created_at TEXT, upto INTEGER DEFAULT 0)")
        c.execute("CREATE TABLE IF NOT EXISTS alert (kw INTEGER, story TEXT, rr REAL, sim REAL, found_at TEXT, "
                  "status TEXT DEFAULT 'new', PRIMARY KEY (kw, story))")
        c.execute("CREATE TABLE IF NOT EXISTS state (k TEXT PRIMARY KEY, v TEXT)")
        if not c.execute("SELECT count(*) FROM kw").fetchone()[0]:
            for t in SEED: c.execute("INSERT INTO kw (text, created_at) VALUES (?, ?)", (t, time.strftime("%F %T")))
    _routes(app)
    threading.Thread(target=_loop, daemon=True, name="story-alerts").start()


# ---------------- stories released so far ----------------
def _get(k):
    with _con() as c:
        r = c.execute("SELECT v FROM state WHERE k = ?", (k,)).fetchone(); return r[0] if r else None


def _set(k, v):
    with _db_lock, _con() as c: c.execute("INSERT OR REPLACE INTO state VALUES (?, ?)", (k, v))


def released():
    if not REPLAY: return len(E["ARR"])
    clock = _get("clock")
    return bisect.bisect_right(E["ARR_T"], clock) if clock else 0


def _advance():
    """demo: release the next STEP of broadcast time (skipping hours with no stories)."""
    if not REPLAY or not E["ARR"]: return
    clock, n = _get("clock"), released()
    if n >= len(E["ARR"]): return
    nxt = _ts(clock) + STEP if clock else _ts(E["ARR_T"][0]) + STEP
    nxt = max(nxt, _ts(E["ARR_T"][n]))                                                   # a gap: jump to the next story
    _set("clock", nxt.strftime("%Y-%m-%d %H:%M:%S"))


# ---------------- matching: the Search page's scoring on a set of stories ----------------
def match(text, stories):
    PST, PAS, VEC, SPEC = E["PST"], E["PAS"], E["VEC"], E["cs"].SPEC
    P = np.array([p for si in stories for p in E["PBY"].get(si, [])], dtype=np.int64)
    if not len(P): return {}
    q = E["qvec"](text)
    sim = sum(VEC[k][P] @ q[k] for k in SPEC) / len(SPEC)
    keep = sim >= E["CUT"]; P, sim = P[keep], sim[keep]
    o = np.argsort(-sim); P, sim = P[o][:E["CAP"]], sim[o][:E["CAP"]]
    simof = dict(zip(P.tolist(), sim.tolist()))
    best, matched, pos, since = {}, set(), 0, 0
    while pos < len(P):
        block = []
        while pos < len(P) and len(block) < E["BLOCK"]:
            p = int(P[pos]); pos += 1
            if int(PST[p]) not in matched: block.append(p)
        if not block: break
        block.sort(key=lambda p: len(PAS[p][1]))
        with E["_gpu"], torch.inference_mode():
            ps = E["rr"].predict([(text, PAS[p][1]) for p in block], batch_size=E["SUB"], activation_fn=torch.nn.Sigmoid(),
                                 show_progress_bar=False)
        hit = False
        for p, x in zip(block, map(float, ps)):
            si = int(PST[p])
            if x >= E["RR_LOW"]: hit = True
            if x > best.get(si, (-1, 0))[0]: best[si] = (x, simof[p])
            if x >= E["RR_MIN"]: matched.add(si)
        since = 0 if hit else since + len(block)
        if E["STOP_EMPTY"] and since >= E["STOP_EMPTY"]: break
    return {si: v for si, v in best.items() if v[0] >= E["RR_MIN"]}


def check():
    """one cycle: release new stories (demo), then match every keyword against the stories it has not seen."""
    t0 = time.time(); _advance(); n = released(); found = 0
    with _con() as c: kws = [dict(r) for r in c.execute("SELECT id, text, upto FROM kw ORDER BY id")]
    for k in kws:
        if k["upto"] >= n: continue
        _st["busy"] = k["text"]
        m = match(k["text"], E["ARR"][k["upto"]:n]); now = time.strftime("%F %T")
        with _db_lock, _con() as c:
            for si, (x, sm) in m.items():
                found += c.execute("INSERT OR IGNORE INTO alert (kw, story, rr, sim, found_at) VALUES (?,?,?,?,?)",
                                   (k["id"], E["ST"][si]["id"], round(x, 4), round(sm, 4), now)).rowcount
            c.execute("UPDATE kw SET upto = ? WHERE id = ?", (n, k["id"]))
    _st.update(busy=None, last_check=time.strftime("%F %T"), last_found=found, last_secs=round(time.time() - t0, 1))


def _loop():
    while True:
        try: check()
        except Exception: _st["error"] = traceback.format_exc()[-400:]
        _st["next_check"] = time.time() + CYCLE
        _wake.wait(CYCLE); _wake.clear()


# ---------------- API ----------------
def _kw_rows():
    ST = E["ST"]
    with _con() as c:
        kws = [dict(r) for r in c.execute("SELECT id, text, created_at, upto FROM kw ORDER BY id")]
        al = [dict(r) for r in c.execute("SELECT kw, story, status, found_at FROM alert")]
    out = []
    for k in kws:
        mine = [a for a in al if a["kw"] == k["id"] and a["story"] in E["IDX"]]
        ss = [ST[E["IDX"][a["story"]]] for a in mine]
        tones = {t: sum((s.get("tone") or "neutral") == t for s in ss) for t in ("positive", "negative", "neutral")}
        out.append({"id": k["id"], "text": k["text"], "total": len(mine), "new": sum(a["status"] == "new" for a in mine),
                    "tones": tones, "channels": len({s["channel"] for s in ss}),
                    "last_story": max((s["start"] for s in ss), default=None), "last_found": max((a["found_at"] for a in mine), default=None),
                    "checked": k["upto"]})
    return out


def _routes(app):
    @app.route("/api/story_alerts/state")
    def sa_state():
        n = released(); ARR = E["ARR"]
        return jsonify({"mode": "replay" if REPLAY else "live", "cycle_s": CYCLE, "released": n, "stories": len(ARR),
                        "clock": _get("clock") if REPLAY else (E["ARR_T"][-1] if ARR else None),
                        "first": E["ARR_T"][0] if ARR else None, "last": E["ARR_T"][-1] if ARR else None,
                        "finished": n >= len(ARR), "busy": _st.get("busy"), "last_check": _st.get("last_check"),
                        "last_found": _st.get("last_found"), "last_secs": _st.get("last_secs"), "error": _st.get("error"),
                        "next_check_in": max(0, round((_st.get("next_check") or time.time()) - time.time())),
                        "keywords": _kw_rows(), "coverage": E.get("COVERAGE")})

    @app.route("/api/story_alerts")
    def sa_list():
        ST, a = E["ST"], request.args
        q, args = "SELECT a.kw, a.story, a.rr, a.sim, a.found_at, a.status, k.text FROM alert a JOIN kw k ON k.id = a.kw WHERE 1=1", []
        if a.get("kw"): q += " AND a.kw = ?"; args.append(int(a["kw"]))
        if a.get("status") in ("new", "viewed"): q += " AND a.status = ?"; args.append(a["status"])
        with _con() as c: rs = [dict(r) for r in c.execute(q, args) if r["story"] in E["IDX"]]
        tone_of = lambda r: ST[E["IDX"][r["story"]]].get("tone") or "neutral"
        counts = {t: sum(tone_of(r) == t for r in rs) for t in ("positive", "negative", "neutral")}
        if a.get("tone") in counts: rs = [r for r in rs if tone_of(r) == a["tone"]]
        srt = a.get("sort", "newest")
        key = (lambda r: r["found_at"] + ST[E["IDX"][r["story"]]]["start"]) if srt == "found" else (lambda r: ST[E["IDX"][r["story"]]]["start"])
        rs.sort(key=key, reverse=srt != "oldest")
        page, size = max(1, int(a.get("page", 1))), max(1, min(200, int(a.get("page_size", 50))))
        rows = []
        for r in rs[(page - 1) * size: page * size]:
            x = E["row"](E["IDX"][r["story"]], E["MATCH"], r["rr"], r["sim"], 0)
            x.update(alert_kw=r["text"], kw_id=r["kw"], found_at=r["found_at"], status=r["status"], tone=x.get("tone") or "neutral")
            x.pop("category", None); rows.append(x)
        return jsonify({"total": len(rs), "counts": counts, "page": page, "page_size": size, "rows": rows})

    @app.route("/api/story_alerts/keywords", methods=["POST"])
    def sa_add():
        t = " ".join((request.form.get("text") or "").split())[:120]
        if not t: return jsonify({"error": "keyword required"}), 400
        with _db_lock, _con() as c:
            c.execute("INSERT OR IGNORE INTO kw (text, created_at) VALUES (?, ?)", (t, time.strftime("%F %T")))
            kid = c.execute("SELECT id FROM kw WHERE text = ?", (t,)).fetchone()[0]
        _wake.set(); return jsonify({"id": kid, "text": t})

    @app.route("/api/story_alerts/keywords/delete", methods=["POST"])
    def sa_del():
        kid = int(request.form.get("id") or 0)
        with _db_lock, _con() as c:
            c.execute("DELETE FROM alert WHERE kw = ?", (kid,)); c.execute("DELETE FROM kw WHERE id = ?", (kid,))
        return jsonify({"ok": True})

    @app.route("/api/story_alerts/viewed", methods=["POST"])
    def sa_viewed():
        f = request.form; q, args = "UPDATE alert SET status = 'viewed' WHERE status = 'new'", []
        if f.get("kw"): q += " AND kw = ?"; args.append(int(f["kw"]))
        if f.get("story"): q += " AND story = ?"; args.append(f["story"])
        with _db_lock, _con() as c: n = c.execute(q, args).rowcount
        return jsonify({"viewed": n})

    @app.route("/api/story_alerts/replay", methods=["POST"])
    def sa_replay():
        with _db_lock, _con() as c:
            c.execute("DELETE FROM alert"); c.execute("UPDATE kw SET upto = 0"); c.execute("DELETE FROM state WHERE k = 'clock'")
        _wake.set(); return jsonify({"ok": True, "mode": "replay" if REPLAY else "live"})
