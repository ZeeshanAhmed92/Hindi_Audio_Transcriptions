"""PLAN14 test 2 TEACHER copy of nov28/split28.py (prompts, windows, verify, ad merge unchanged): 31B story cuts for the
28 Nov slot-hours of the languages in TEACH_LANGS / TEACH_HOURS only -> story_bnd/teacher/<slot>.json (training examples for
the boundary model; 14 Nov 31B cuts cover only Hindi/Malayalam/Gujarati). Timing -> story_bnd/timing_teacher.jsonl.
Was: 28 Nov 2026 8-11 PM run (copy of wtpsplit_test/split14.py, prompts and rules unchanged): Gemma 4 31B story split of
EVERY slot-hour (all languages, English included) on its own ASR text cut by SaT (units28.py). Was: PLAN12 phase 2: story split of the 14 Nov clip-run INDIAN slot-hours on regional text = split8.py regional logic
(SaT @0.25 + segment starts, numbered "[n] time | text", 24-segment windows +2/+2, p1 prompt + label() + verify + ad merge)
applied per slot-hour; all windows of all slots share one request pool, then all cut checks share one pool.
   python split28.py <port,port> <parallel> [hours e.g. 20,21,22] [--dry]   -> seg/<slot>.json, timing.jsonl"""
import collections, concurrent.futures as cf, json, os, re, sys, time, requests
B = os.path.expanduser("~/.cache/nov28"); TB = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, B)
PORTS = [int(p) for p in sys.argv[1].split(",")]; NP = int(sys.argv[2]); DRY = "--dry" in sys.argv
HRS = sys.argv[3].split(",") if len(sys.argv) > 3 and not sys.argv[3].startswith("--") else ["20", "21", "22"]
WIN, CTX = 24, 2
D = {}
for f in sorted(os.listdir(f"{B}/units")):
    if f.endswith(".json"):
        v = json.load(open(f"{B}/units/{f}"))
        if v["hour"][-2:] in HRS and v["segs"]: D[v["slot"]] = v
TL = os.environ.get("TEACH_LANGS", "telugu,kannada,tamil,english").split(","); D = {k: v for k, v in D.items() if v["lang"] in TL}
if os.environ.get("SPLIT14_LIMIT"): D = dict(sorted(D.items())[:int(os.environ["SPLIT14_LIMIT"])])     # test only
SO = os.environ.get("SPLIT14_OUT", f"{TB}/teacher"); os.makedirs(SO, exist_ok=True)
LN = collections.defaultdict(lambda: "Indian-language", {x: x.capitalize() for x in ("hindi", "malayalam", "gujarati", "telugu", "kannada", "tamil",
                                                                                     "marathi", "bengali", "punjabi", "odia", "assamese", "english")})


def seg_units(v):
    UC = [[] for _ in v["segs"]]; w, pb, ws = v["words"], v["pb"], v["word_seg"]; cur, w0 = [], 0
    for j in range(len(w)):
        if not cur: w0 = j
        cur.append(w[j])
        if j + 1 == len(w) or ws[j + 1] != ws[j] or pb[j] > 0.25:
            UC[ws[j]].append((" ".join(cur), w0, j + 1)); cur = []
    return UC


def prompts(lang):                                    # split8.py regional text, LANG -> the slot's language
    SRC = f"{lang} speech-recognition transcript"; NOTE = "The speech recognition can have errors, and the sentence cuts are automatic."
    HEAD = (f"Below is the {SRC} of a stretch of an Indian TV news channel, cut into numbered sentences in broadcast "
            f"order. Each line is: [number] time | sentence. {NOTE}\n\n"
            "Divide ALL the sentences into items. An item is a run of consecutive sentences about ONE thing:\n"
            "- news: one news story -- a report, an interview or discussion on one topic, or ONE headline of a headline round-up "
            "(in a round-up every headline is its own item, even when several headlines share the same time);\n"
            "- ad: an advertisement or promotion -- a product, service, brand, offer, price, phone number or app being sold, a "
            "jingle, or the channel promoting its own shows, apps or sister channels (consecutive ads may be one item);\n"
            "- other: anchor greetings, programme opening or closing, music or songs, filler with no news.\n"
            "Start a new item whenever the subject changes. Every sentence must belong to exactly one item; items must not overlap "
            "and must keep the broadcast order.\n\n")
    TAIL = "Output one line per item, in order, and nothing else:\n<first number>-<last number> <news|ad|other>\n\nSentences:\n"
    Q = (f"These are consecutive sentences from the {SRC} of an Indian TV news channel (the speech recognition can have errors).\n\n"
         "BEFORE:\n{before}\n\nAFTER:\n{after}\n\n"
         "Does the first AFTER sentence start a NEW item -- a "
         "different news story, a different headline, an advertisement or promotion, or a programme opening/closing -- or does it "
         "continue the SAME story as the BEFORE sentences (same event, same report, same discussion)? Answer with one word: NEW or SAME.")
    return HEAD, TAIL, Q


LINE = re.compile(r"^\s*\[?(\d+)\]?(?:\s*[-–]\s*\[?(\d+)\]?)?(?:\s*[:.)]?\s*(news|ad|other)\b)?", re.I | re.M)


def chat(prompt, port, mt):
    t = time.time(); err = ""
    for attempt in range(3):
        try:
            r = requests.post(f"http://127.0.0.1:{port}/v1/chat/completions", timeout=3600, json={
                "messages": [{"role": "user", "content": prompt}], "temperature": 0, "top_k": 1, "max_tokens": mt,
                "chat_template_kwargs": {"enable_thinking": False}}).json()
            if "choices" in r:
                ch = r["choices"][0]
                return ch["message"]["content"] or "", ch.get("finish_reason"), r.get("usage", {}), time.time() - t
            err = "error: " + json.dumps(r)[:300]
        except Exception as e:
            err = f"error: {e}"[:300]
        time.sleep(5 * (attempt + 1))
    return "", err, {}, time.time() - t


def label(n, out):                                    # split8.py label(), unchanged
    typ = [None] * n; start = [False] * n; rep = {"gap": 0, "overlap": 0, "bad_line": 0}
    items, rep["no_type"] = [], 0
    for l in out.splitlines():
        m = LINE.match(l) if l.strip() else None
        if not m: rep["bad_line"] += bool(l.strip()); continue
        a, b, k = m.group(1), m.group(2) or m.group(1), (m.group(3) or "").lower()
        if not k: rep["no_type"] += 1; k = "news"
        items.append((int(a), int(b), k))
    for a, b, k in items:
        a, b = max(1, a), min(n, b)
        if a > b: continue
        if typ[a - 1] is not None: rep["overlap"] += 1
        start[a - 1] = True
        for i in range(a - 1, b):
            if typ[i] is None: typ[i] = k
    for i in range(n):
        if typ[i] is None:
            rep["gap"] += 1; typ[i] = typ[i - 1] if i else "news"
            if i == 0: start[i] = True
    start[0] = True
    return start, typ, rep


SL = {}
for sid, v in sorted(D.items()):
    if os.path.exists(f"{SO}/{sid}.json") and not DRY: continue
    UC = seg_units(v); G = v["segs"]
    def units(ix, G=G, UC=UC):
        return [{"ci": i, "seg": G[i]["seg"], "j": j, "t": G[i]["air_start"][11:], "text": s, "w0": a, "w1": b}
                for i in ix for j, (s, a, b) in enumerate(UC[i])]
    W = []
    for i in range(0, len(G), WIN):
        up, uc, uo = units(range(max(0, i - CTX), i)), units(range(i, min(len(G), i + WIN))), units(range(i + WIN, min(len(G), i + WIN + CTX)))
        W.append((up + uc + uo, len(up), len(uo)))
    SL[sid] = {"v": v, "W": W, "P": prompts(LN[v["lang"]])}
if DRY:
    n = sum(len(x["W"]) for x in SL.values())
    ch = sum(len(s["P"][0] + s["P"][1]) + sum(len(u["text"]) + 16 for u in us) for s in SL.values() for us, _, _ in s["W"])
    print(f"hours {HRS} slots {len(SL)} windows {n} prompt chars {ch}"); sys.exit()
print(f"{time.strftime('%T')} hours {HRS} slots to do {len(SL)}", flush=True)
jobs = [(sid, k) for sid in SL for k in range(len(SL[sid]["W"]))]


def do(n_job):
    n, (sid, k) = n_job; us, _, _ = SL[sid]["W"][k]; HEAD, TAIL, _ = SL[sid]["P"]
    if not us: return sid, k, "", "empty", {}, 0
    body = "\n".join(f"[{i + 1}] {u['t']} | {u['text']}" for i, u in enumerate(us))
    return (sid, k) + chat(HEAD + TAIL + body, PORTS[n % len(PORTS)], 3000)


t0 = time.time(); RES = {}
with cf.ThreadPoolExecutor(NP) as ex:
    for n, r in enumerate(ex.map(do, enumerate(jobs))):
        RES[(r[0], r[1])] = r[2:]
        if n % 200 == 0: print(f"{time.strftime('%T')} split {n}/{len(jobs)} {time.time() - t0:.0f} s", flush=True)
t_split = time.time() - t0
U, RAW = {}, {}
for sid, s in SL.items():
    allu, raw = [], []
    for k, (us, npre, npost) in enumerate(s["W"]):
        out, fin, use, secs = RES[(sid, k)]
        start, typ, rep = label(len(us), out) if us else ([], [], {})
        for i in range(npre, len(us) - npost):
            u = dict(us[i]); u.update(start=start[i], type=typ[i], win=k)
            if i == npre and npre and not start[i]: u["cont"] = True
            allu.append(u)
        raw.append({"win": k, "out": out, "finish": fin, "usage": use, "secs": round(secs, 1), "repairs": rep, "sentences": len(us)})
    U[sid], RAW[sid] = allu, raw
cjobs = [(sid, i) for sid in SL for i, u in enumerate(U[sid]) if i and u["start"] and not u.get("cont")]


def job(n_job):
    n, (sid, i) = n_job; UU = U[sid]; Q = SL[sid]["P"][2]; lo = i - 1
    while lo > 0 and i - lo < 4: lo -= 1
    hi = i
    while hi + 1 < len(UU) and hi - i < 3: hi += 1
    a, fin, use, s = chat(Q.format(before="\n".join(UU[j]["text"] for j in range(lo, i)), after="\n".join(UU[j]["text"] for j in range(i, hi + 1))),
                          PORTS[n % len(PORTS)], 5)
    return sid, i, "SAME" if re.search(r"\bSAME\b", a, re.I) else "NEW", a, fin, use


t1 = time.time(); VR = {sid: [] for sid in SL}
with cf.ThreadPoolExecutor(NP * 2) as ex:
    for n, (sid, i, v, a, fin, use) in enumerate(ex.map(job, enumerate(cjobs))):
        VR[sid].append({"i": i, "v": v, "a": a, "finish": fin, "usage": use})
        if v == "SAME": U[sid][i]["start"] = False; U[sid][i]["merged"] = True
        if n % 1000 == 0: print(f"{time.strftime('%T')} verify {n}/{len(cjobs)} {time.time() - t1:.0f} s", flush=True)
t_ver = time.time() - t1
tot = {"stories": 0, "units": 0}
for sid, s in SL.items():
    UU = U[sid]
    for i in range(1, len(UU)):
        if UU[i]["start"] and UU[i]["type"] == "ad" and UU[i - 1]["type"] == "ad": UU[i]["start"] = False; UU[i]["ad_merged"] = True
    st = [i for i, u in enumerate(UU) if i == 0 or (u["start"] and not u.get("cont"))]
    raw, vraw = RAW[sid], VR[sid]
    tok = {k: sum(x["usage"].get(k, 0) for x in raw) + sum((x["usage"] or {}).get(k, 0) for x in vraw) for k in ("prompt_tokens", "completion_tokens")}
    R = {"slot": sid, **{k: s["v"][k] for k in ("channel", "channel_name", "lang", "air", "hour")}, "units": UU, "story_starts": st,
         "tokens": tok, "errors": sum(str(x["finish"]).startswith("error") for x in raw + vraw),
         "finish": sorted({str(x["finish"]) for x in raw}), "repairs": {k: sum(x["repairs"].get(k, 0) for x in raw) for k in ("gap", "overlap", "bad_line", "no_type")},
         "cuts_checked": len(vraw), "same": sum(x["v"] == "SAME" for x in vraw), "raw": raw, "verify": vraw}
    tmp = f"{SO}/{sid}.json.tmp"; json.dump(R, open(tmp, "w"), ensure_ascii=False); os.replace(tmp, f"{SO}/{sid}.json")
    tot["stories"] += len(st); tot["units"] += len(UU)
with open(f"{TB}/timing_teacher.jsonl", "a") as f:
    f.write(json.dumps({"stage": "split", "hours": HRS, "wall_s": round(t_split + t_ver, 1), "slots": len(SL), "windows": len(jobs), "cuts_checked": len(cjobs),
                        "split_s": round(t_split, 1), "verify_s": round(t_ver, 1), "parallel": NP, **tot,
                        "prompt_tokens": sum(sum(x["usage"].get("prompt_tokens", 0) for x in RAW[sid]) + sum((x["usage"] or {}).get("prompt_tokens", 0) for x in VR[sid]) for sid in SL),
                        "errors": sum(1 for sid in SL for x in RAW[sid] + VR[sid] if str(x['finish']).startswith('error'))}) + "\n")
print(f"{time.strftime('%T')} done slots {len(SL)} stories {tot['stories']} units {tot['units']} split {t_split:.0f} s verify {t_ver:.0f} s "
      f"cuts {len(cjobs)} errors {sum(1 for sid in SL for x in RAW[sid] + VR[sid] if str(x['finish']).startswith('error'))}", flush=True)
