"""5-minute clip pipeline benchmark on 14 Nov 2026 (user 2026-11-15 00:10: "translate some news rich hours for today and
splitting through gemma 12b ... split each hour audio in 5 5 min clips then calculate total time taken for ... sources
transcription, translation, splitting"). Hours 08, 09, 13, 18, 19 of 14 Nov; every channel the recorder still sends us.

A tick = clip k (5 min) of every channel of one hour, handled together, as a live system would get them every 5 minutes.
Each stage runs tick by tick with both GPUs to itself and logs the tick's wall time:
  fetch      hour .wav from the recorder (as ingest does) -> 12 x 300 s clips          (per hour; not a per-tick cost)
  asr        clip k of every channel at once: Indian -> :5007 (6 in flight), English -> :5006 (2), = live layout
  translate  every Indian segment of the tick -> English with Sarvam (one segment per request, 32 in flight)
  split      every clip of the tick with 12B: numbered sentences of the clip + the last 2 segments of the previous clip as
             context (no future context: live cannot see the next clip) -> "a-b news|ad|other", then NEW/SAME second
             pass on every cut, back-to-back ads merged (also across clips)
  tag        tone + category of every news story (after all ticks, as one batch; per-tick cost = total / ticks)
Story time = first segment start .. last segment end; stories that run over a clip edge are joined.
   python clippipe.py fetch <hour> | asr <hour> | translate <ports> | split <ports> | assemble | tag <ports> | report
Output: clips_nov14/ (asr.jsonl, trans.jsonl, split.jsonl, ticks.jsonl, stories/split|tags/<slot>.json)"""
import concurrent.futures as cf, datetime, json, os, re, sys, threading, time, wave
import requests
B = os.path.dirname(os.path.abspath(__file__)); O = f"{B}/clips_nov14"
for d in ("audio", "stories/split", "stories/tags"): os.makedirs(f"{O}/{d}", exist_ok=True)
import storypipe as sp
sp.LOG = open(f"{O}/clippipe.log", "a"); log = sp.log
APP = os.path.expanduser("~/Projects/Hindi_Audio_Transcriptions"); sys.path.insert(0, APP)
HOURS = ["2026-11-14 08", "2026-11-14 09", "2026-11-14 13", "2026-11-14 18", "2026-11-14 19"]
PIECE, CTX = 300, 2
_wl = threading.Lock()


def jl_write(name, rec):
    with _wl:
        with open(f"{O}/{name}", "a") as f: f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def jl_read(name):
    p = f"{O}/{name}"
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def slots(hour=None):
    import psycopg2
    con = psycopg2.connect(host=os.path.expanduser("~/pg_hindi_test"), port=5433, dbname="transcriptions"); cur = con.cursor()
    cur.execute("SELECT s.id, s.channel_slug, s.date, s.basename, s.language, s.air_time, c.name FROM slots s JOIN channel_config c "
                "ON c.slug = s.channel_slug WHERE substr(s.air_time, 1, 13) = ANY(%s) AND s.status = 'done' ORDER BY s.air_time, s.id",
                ([hour] if hour else HOURS,))
    r = [dict(zip(("slot", "channel", "date", "base", "lang", "air", "channel_name"), x)) for x in cur.fetchall()]; con.close()
    for s in r: s["air"] = str(s["air"]); s["hour"] = s["air"][:13]
    return r


# ---------------- fetch + cut ----------------
def fetch(hour):
    os.environ.setdefault("RECORDER_BASE_URL", "http://192.168.39.7:5005")
    import recorder_client as rec
    S = slots(hour); t0 = time.time()
    def one(s):
        d = f"{O}/audio/{s['channel']}"; os.makedirs(d, exist_ok=True); wav = f"{d}/{s['base']}.wav"; t = time.time()
        if not rec.download(f"{s['channel']}/{s['date']}/{s['base']}.wav", wav):
            return {**s, "error": "no wav", "fetch_s": round(time.time() - t, 1)}
        pieces = []
        with wave.open(wav) as w:
            sr, nf, params = w.getframerate(), w.getnframes(), w.getparams()
            for i in range((nf + sr * PIECE - 1) // (sr * PIECE)):
                w.setpos(i * sr * PIECE); fr = w.readframes(sr * PIECE)
                if len(fr) < sr * 2 * 5: continue
                p = f"{d}/{s['base']}_p{i:02d}.wav"
                with wave.open(p, "wb") as o: o.setparams(params); o.writeframes(fr)
                pieces.append({"i": i, "path": p, "sec": round(len(fr) / 2 / sr, 2)})
        os.remove(wav)
        return {**s, "pieces": pieces, "fetch_s": round(time.time() - t, 1)}
    with cf.ThreadPoolExecutor(8) as ex: R = list(ex.map(one, S))
    json.dump(R, open(f"{O}/slots_{hour.replace(' ', '_')}.json", "w"), indent=1)
    w = round(time.time() - t0, 1)
    jl_write("ticks.jsonl", {"stage": "fetch", "hour": hour, "wall_s": w, "slots": len(R), "errors": sum("error" in r for r in R),
                             "pieces": sum(len(r.get("pieces", [])) for r in R)})
    log("fetch", hour, len(R), "slots", w, "s")


# ---------------- ASR, tick by tick ----------------
def asr(hour):
    from languages import LANG_ID_MAP
    S = [s for s in json.load(open(f"{O}/slots_{hour.replace(' ', '_')}.json")) if s.get("pieces")]
    done = {(r["slot"], r["piece"]) for r in jl_read("asr.jsonl") if r["ok"]}
    def one(s, p):
        t = time.time(); err = None; seg = None
        for attempt in range(2):
            try:
                if s["lang"] == "english":
                    r = requests.post("http://127.0.0.1:5006/transcribe", json={"path": p["path"], "chunk_sec": 30, "overlap_sec": 5}, timeout=1800)
                else:
                    r = requests.post("http://127.0.0.1:5007/transcribe", json={"path": p["path"], "lang": LANG_ID_MAP[s["lang"]]}, timeout=1800)
                if r.status_code == 200 and "segments" in r.json(): seg = r.json()["segments"]; break
                err = r.text[-200:]
            except Exception as e:
                err = str(e)[:200]
            time.sleep(3)
        return {"slot": s["slot"], "channel": s["channel"], "lang": s["lang"], "hour": hour, "piece": p["i"], "audio_sec": p["sec"],
                "secs": round(time.time() - t, 2), "ok": seg is not None, "segments": seg, "error": err}
    for k in range(12):
        jobs = [(s, p) for s in S for p in s["pieces"] if p["i"] == k and (s["slot"], k) not in done]
        if not jobs: continue
        ind = [j for j in jobs if j[0]["lang"] != "english"]; eng = [j for j in jobs if j[0]["lang"] == "english"]
        t0 = time.time(); R = []
        with cf.ThreadPoolExecutor(6) as ei, cf.ThreadPoolExecutor(2) as ee:
            fs = [ei.submit(one, *j) for j in ind] + [ee.submit(one, *j) for j in eng]
            for f in cf.as_completed(fs):
                r = f.result(); r["done_s"] = round(time.time() - t0, 1); R.append(r); jl_write("asr.jsonl", r)
        w = round(time.time() - t0, 1)
        jl_write("ticks.jsonl", {"stage": "asr", "hour": hour, "tick": k, "wall_s": w, "clips": len(R), "errors": sum(not r["ok"] for r in R),
                                 "indian_done_s": max((r["done_s"] for r in R if r["lang"] != "english"), default=0),
                                 "english_done_s": max((r["done_s"] for r in R if r["lang"] == "english"), default=0),
                                 "audio_min": round(sum(r["audio_sec"] for r in R) / 60, 1)})
        log("asr", hour, "tick", k, len(R), "clips", w, "s")
    for s in S:                                                    # clips are no longer needed (the recorder keeps the audio)
        for p in s["pieces"]:
            if os.path.exists(p["path"]): os.remove(p["path"])


def clips():
    """(hour, piece) -> list of clip dicts with segments, from asr.jsonl (latest ok record per clip)."""
    meta = {s["slot"]: s for s in slots()}; C = {}
    for r in jl_read("asr.jsonl"):
        if r["ok"] and r["slot"] in meta: C[(r["slot"], r["piece"])] = r
    out = {}
    for (sid, k), r in C.items():
        s = meta[sid]; air = datetime.datetime.fromisoformat(s["air"]); segs = []
        for j, g in enumerate(r["segments"] or []):
            tx = " ".join((g.get("text") or "").split())
            if not tx: continue
            st, en = k * PIECE + float(g["start"]), k * PIECE + float(g["end"])
            segs.append({"seg": sid * 10000 + k * 100 + j, "start": st, "end": en, "text": tx,
                         "air_start": (air + datetime.timedelta(seconds=st)).strftime("%Y-%m-%d %H:%M:%S"),
                         "air_end": (air + datetime.timedelta(seconds=en)).strftime("%Y-%m-%d %H:%M:%S")})
        out.setdefault((s["hour"], k), []).append({**{x: s[x] for x in ("slot", "channel", "channel_name", "lang", "air", "hour")},
                                                   "piece": k, "segs": segs})
    return out


# ---------------- translate, tick by tick ----------------
def translate(ports):
    done = {(r["slot"], r["piece"]) for r in jl_read("trans.jsonl")}; C = clips()
    for (hour, k) in sorted(C):
        todo = [c for c in C[(hour, k)] if (c["slot"], k) not in done]
        if not todo: continue
        jobs = [(c, g) for c in todo if c["lang"] != "english" for g in c["segs"]]
        t0 = time.time(); res = {}
        def one(i_j):
            i, (c, g) = i_j
            en, fin = sp.chat(ports[i % len(ports)], [{"role": "system", "content": "Translate the text below to English."},
                                                      {"role": "user", "content": g["text"]}], 4 * len(g["text"].split()) + 200)
            return g["seg"], en.strip(), fin
        with cf.ThreadPoolExecutor(32) as ex:
            for seg, en, fin in ex.map(one, enumerate(jobs)): res[seg] = (en, fin)
        w = round(time.time() - t0, 1)
        for c in todo:
            jl_write("trans.jsonl", {"slot": c["slot"], "piece": k, "hour": hour,
                                     "segs": [{"seg": g["seg"], "en": g["text"] if c["lang"] == "english" else res[g["seg"]][0],
                                               "finish": "source" if c["lang"] == "english" else res[g["seg"]][1]} for g in c["segs"]]})
        jl_write("ticks.jsonl", {"stage": "translate", "hour": hour, "tick": k, "wall_s": w, "segments": len(jobs),
                                 "clips": len(todo), "words": sum(len(g["text"].split()) for _, g in jobs)})
        log("translate", hour, "tick", k, len(jobs), "segments", w, "s")


# ---------------- split, tick by tick ----------------
def prev_key(hour, k):
    if k > 0: return hour, k - 1
    h = (datetime.datetime.strptime(hour, "%Y-%m-%d %H") - datetime.timedelta(hours=1)).strftime("%Y-%m-%d %H")
    return (h, 11) if h in HOURS else None


def units_of(c, T):
    U = []
    for g in c["segs"]:
        for j, x in enumerate(sp.sentences(T.get(g["seg"], ""))):
            U.append({"seg": g["seg"], "j": j, "t": g["air_start"][11:], "text": x})
    return U


def split_clip(c, ctx_units, prev_last_type, port):
    """ctx_units: the sentences of the last CTX segments of this channel's previous clip (empty if none)."""
    t0 = time.time(); U = c["units"]
    if not U: return {"units": [], "secs": 0, "cuts": 0, "same": 0, "rep": {}}
    allu = ctx_units + U; nctx = len(ctx_units)
    body = "\n".join(f"[{i + 1}] {u['t']} | {u['text']}" for i, u in enumerate(allu))
    out, fin = sp.chat(port, [{"role": "user", "content": sp.HEAD + body}], 3000)
    start, typ, rep = sp.label(len(allu), out)
    for i, u in enumerate(U):
        u["start"], u["type"] = start[nctx + i], typ[nctx + i]
    if nctx and not U[0]["start"]: U[0]["cont"] = True                # continues the previous clip's last story
    if not nctx: U[0]["start"] = True
    cuts = [i for i in range(len(U)) if U[i]["start"] and not U[i].get("cont") and (i > 0 or nctx)]
    same = 0
    for i in cuts:
        before = [x["text"] for x in (allu[max(0, nctx + i - 3): nctx + i])]
        after = [x["text"] for x in U[i:i + 4]]
        a = sp.chat(port, [{"role": "user", "content": sp.VQ.format(before="\n".join(before), after="\n".join(after))}], 5)[0]
        if re.search(r"\bSAME\b", a, re.I):
            U[i]["start"] = False; same += 1
            if i == 0: U[0]["cont"] = True
    for i in range(len(U)):                                           # back-to-back ads are one ad item, also across clips
        pt = U[i - 1]["type"] if i else prev_last_type
        if U[i]["start"] and U[i]["type"] == "ad" and pt == "ad":
            U[i]["start"] = False
            if i == 0: U[0]["cont"] = True
    return {"units": U, "secs": round(time.time() - t0, 1), "cuts": len(cuts), "same": same, "rep": rep, "finish": fin}


def split(ports):
    T = {g["seg"]: g["en"] for r in jl_read("trans.jsonl") for g in r["segs"]}
    done = {(r["slot"], r["piece"]): r for r in jl_read("split.jsonl")}; C = clips()
    for (hour, k) in sorted(C):
        todo = [c for c in C[(hour, k)] if (c["slot"], k) not in done]
        if not todo: continue
        pk = prev_key(hour, k); prev = {}
        if pk:                                                        # the previous clip of the same channel (by channel slug)
            pslot = {c["channel"]: c for c in C.get(pk, [])}
            for c in todo:
                p = pslot.get(c["channel"])
                if p:
                    segs = [g["seg"] for g in p["segs"]][-CTX:]
                    d = done.get((p["slot"], p["piece"]))
                    prev[c["slot"]] = (units_of({"segs": [g for g in p["segs"] if g["seg"] in segs]}, T),
                                       d["units"][-1]["type"] if d and d["units"] else None)
        for c in todo: c["units"] = units_of(c, T)
        t0 = time.time()
        def one(i_c):
            i, c = i_c
            cu, lt = prev.get(c["slot"], ([], None))
            try:
                return c, split_clip(c, [dict(u) for u in cu], lt, ports[i % len(ports)])
            except Exception as e:
                log("split failed", c["slot"], k, repr(e)[:200]); return c, None
        R = []
        with cf.ThreadPoolExecutor(32) as ex:
            for c, r in ex.map(one, enumerate(todo)):
                if r is None: continue
                rec = {"slot": c["slot"], "piece": k, "hour": hour, **r}; done[(c["slot"], k)] = rec; R.append(rec)
                jl_write("split.jsonl", rec)
        w = round(time.time() - t0, 1)
        jl_write("ticks.jsonl", {"stage": "split", "hour": hour, "tick": k, "wall_s": w, "clips": len(R),
                                 "sentences": sum(len(r["units"]) for r in R), "cuts": sum(r["cuts"] for r in R),
                                 "clip_secs_median": sorted(r["secs"] for r in R)[len(R) // 2] if R else 0})
        log("split", hour, "tick", k, len(R), "clips", w, "s")


def assemble():
    """split.jsonl -> stories/split/<slot>.json in the storypipe format (stories joined over clip edges, by slot)."""
    meta = {s["slot"]: s for s in slots()}; C = clips(); SEG = {}
    for cl in C.values():
        for c in cl:
            for g in c["segs"]: SEG[g["seg"]] = g
    by = {}
    for r in jl_read("split.jsonl"): by.setdefault(r["slot"], {})[r["piece"]] = r
    n = 0
    for sid, P in by.items():
        s = meta[sid]; st, cur = [], None
        for k in sorted(P):
            for u in P[k]["units"]:
                if cur is None or (u["start"] and not u.get("cont")):
                    cur = {"sents": [], "type": u["type"]}; st.append(cur)
                cur["sents"].append(u)
        stories = []
        for i, x in enumerate(st):
            c0, c1 = SEG[x["sents"][0]["seg"]], SEG[x["sents"][-1]["seg"]]
            stories.append({"id": f"{sid}_{i + 1:03d}", "type": x["type"], "start": c0["air_start"], "end": c1["air_end"],
                            "start_sec": c0["start"], "end_sec": c1["end"], "segs": sorted({y["seg"] for y in x["sents"]}),
                            "n_sent": len(x["sents"]), "text": " ".join(y["text"] for y in x["sents"])})
        sp.dump(f"{O}/stories/split/{sid}.json", {**{k: s[k] for k in ("slot", "channel", "channel_name", "lang", "air")},
                                                 "stories": stories, "clips": len(P)})
        n += len(stories)
    log("assemble", len(by), "slots", n, "stories")


def tag(ports):
    sp.OUT = f"{O}/stories"; t0 = time.time()
    sp.tag(ports, 32, None)
    w = round(time.time() - t0, 1)
    n = sum(len(json.load(open(f"{O}/stories/tags/{f}"))["tags"]) for f in os.listdir(f"{O}/stories/tags"))
    jl_write("ticks.jsonl", {"stage": "tag", "wall_s": w, "stories": n})


def report():
    R = jl_read("ticks.jsonl"); out = {}
    for st in ("fetch", "asr", "translate", "split", "tag", "index"):
        L = [r for r in R if r["stage"] == st]
        if not L: continue
        w = sorted(r["wall_s"] for r in L)
        out[st] = {"n": len(L), "total_s": round(sum(w)), "median_s": w[len(w) // 2], "max_s": w[-1], "mean_s": round(sum(w) / len(w), 1)}
    print(json.dumps(out, indent=1)); return out


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd in ("fetch", "asr"): {"fetch": fetch, "asr": asr}[cmd](sys.argv[2])
    elif cmd in ("translate", "split", "tag"): {"translate": translate, "split": split, "tag": tag}[cmd]([int(p) for p in sys.argv[2].split(",")])
    else: {"assemble": assemble, "report": report}[cmd]()
