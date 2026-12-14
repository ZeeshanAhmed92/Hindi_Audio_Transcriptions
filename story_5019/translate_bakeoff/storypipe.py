"""Story pipeline for 31 Oct 2026 20:00-24:00 + 1 Nov 2026 17:00-20:00, all channels (user 2026-11-14: "go with sarvam
translation, and go with gemma 4 12B plain + second pass for 31 oct and nov 1 data, check how much time ... make it live
on 5019"; "tag news as positive, negative or neutral"; category tag for the routing test).

Stages (each resumable: one output file per slot = one channel-hour, written when that slot is complete):
  translate  Indian-language DB chunks -> English with Sarvam-Translate (its own prompt, one 25-s chunk per request,
             greedy); English channels pass through untouched.                          -> stories/trans/<slot>.json
  split      12B first pass (numbered sentences -> "a-b news|ad|other", 10-min windows + 2 chunks of context), the
             NEW/SAME second pass on every cut (+ back-to-back ads merged), then a tag for every news story:
             tone positive|negative|neutral (no category since 2026-11-15).                            -> stories/split/<slot>.json
Story time = first chunk start .. last chunk end (stories inside one chunk share its times); text = all its sentences.
   python storypipe.py translate <port,port> [workers] [slot ids...]
   python storypipe.py split     <port,port> [workers] [slot ids...]
   python storypipe.py tag       <port,port> [workers] [slot ids...]   (tone of every news story)
   python storypipe.py status"""
import concurrent.futures as cf, datetime, json, os, re, sys, threading, time
import psycopg2, requests
B = os.path.dirname(os.path.abspath(__file__)); OUT = f"{B}/stories"
os.makedirs(f"{OUT}/trans", exist_ok=True); os.makedirs(f"{OUT}/split", exist_ok=True)
WHERE = ("((s.air_time >= '2026-10-31 20:00' AND s.air_time < '2026-11-01 00:00') OR "
         "(s.air_time >= '2026-11-01 17:00' AND s.air_time < '2026-11-01 20:00')) AND s.status = 'done'")
WIN, CTX = 24, 2
TONES = ("positive", "negative", "neutral")
CATS = ["politics", "government & policy", "crime & law", "business & economy", "international", "sports", "entertainment",
        "health", "science & technology", "weather & disaster", "religion & culture", "society", "education", "other"]
LOG = open(f"{B}/logs/storypipe.log", "a"); _ll = threading.Lock()
def log(*a):
    with _ll:
        LOG.write(time.strftime("%F %T ") + " ".join(map(str, a)) + "\n"); LOG.flush()


def db_slots(only=None):
    con = psycopg2.connect(host=os.path.expanduser("~/pg_hindi_test"), port=5433, dbname="transcriptions"); cur = con.cursor()
    cur.execute(f"""SELECT s.id, s.channel_slug, c.name, c.language, s.air_time FROM slots s JOIN channel_config c ON c.slug = s.channel_slug
                    WHERE {WHERE} ORDER BY s.air_time, s.id""")
    sl = [dict(zip(("slot", "channel", "channel_name", "lang", "air"), r)) for r in cur.fetchall()]
    if only: sl = [s for s in sl if s["slot"] in only]
    ids = [s["slot"] for s in sl]
    cur.execute("SELECT slot_id, id, start_sec, end_sec, text FROM segments WHERE slot_id = ANY(%s) ORDER BY slot_id, start_sec", (ids,))
    ch = {}
    for sid, seg, st, en, tx in cur.fetchall():
        if (tx or "").strip(): ch.setdefault(sid, []).append({"seg": seg, "start": float(st), "end": float(en), "text": " ".join(tx.split())})
    for s in sl:
        air = datetime.datetime.fromisoformat(str(s["air"])); s["air"] = str(s["air"])
        s["chunks"] = ch.get(s["slot"], [])
        for c in s["chunks"]:
            c["air_start"] = (air + datetime.timedelta(seconds=c["start"])).strftime("%Y-%m-%d %H:%M:%S")
            c["air_end"] = (air + datetime.timedelta(seconds=c["end"])).strftime("%Y-%m-%d %H:%M:%S")
    con.close(); return sl


def chat(port, messages, max_tokens, timeout=1800):
    for attempt in range(4):
        try:
            r = requests.post(f"http://127.0.0.1:{port}/v1/chat/completions", timeout=timeout, json={
                "messages": messages, "temperature": 0, "top_k": 1, "max_tokens": max_tokens,
                "chat_template_kwargs": {"enable_thinking": False}}).json()
            if "choices" in r:
                ch = r["choices"][0]; return ch["message"]["content"] or "", ch.get("finish_reason")
            err = json.dumps(r)[:200]
        except Exception as e:
            err = str(e)[:200]
        time.sleep(5 * (attempt + 1))
    log("chat failed", port, err); return "", "error"


def dump(path, obj):
    tmp = path + ".tmp"; json.dump(obj, open(tmp, "w"), ensure_ascii=False); os.replace(tmp, path)


# ---------------- translate ----------------
def translate(ports, workers, only):
    sl = [s for s in db_slots(only) if not os.path.exists(f"{OUT}/trans/{s['slot']}.json")]
    todo = {s["slot"]: s for s in sl}; left = {s["slot"]: len(s["chunks"]) for s in sl}; res = {s["slot"]: {} for s in sl}
    lock = threading.Lock(); t0 = time.time(); done_chunks = [0]
    for s in list(sl):                                   # English channels: nothing to translate
        if s["lang"] == "english" or not s["chunks"]:
            dump(f"{OUT}/trans/{s['slot']}.json", {**{k: s[k] for k in ("slot", "channel", "channel_name", "lang", "air")},
                 "chunks": [{**c, "en": c["text"], "mode": "source"} for c in s["chunks"]]}); todo.pop(s["slot"])
    log("translate start", len(todo), "slots", sum(left[k] for k in todo), "chunks")
    def one(k_sc):
        k, (sid, c) = k_sc
        en, fin = chat(ports[k % len(ports)], [{"role": "system", "content": "Translate the text below to English."},
                                               {"role": "user", "content": c["text"]}], 4 * len(c["text"].split()) + 200)
        return sid, c["seg"], en.strip(), fin
    jobs = [(sid, c) for sid, s in todo.items() for c in s["chunks"]]
    with cf.ThreadPoolExecutor(workers) as ex:
        for sid, seg, en, fin in ex.map(one, enumerate(jobs)):
            with lock:
                res[sid][seg] = (en, fin); left[sid] -= 1; done_chunks[0] += 1
                if left[sid] == 0:
                    s = todo[sid]
                    dump(f"{OUT}/trans/{sid}.json", {**{k: s[k] for k in ("slot", "channel", "channel_name", "lang", "air")},
                         "chunks": [{**c, "en": res[sid][c["seg"]][0], "finish": res[sid][c["seg"]][1], "mode": "chunk"} for c in s["chunks"]]})
                    res.pop(sid)
                if done_chunks[0] % 500 == 0:
                    el = time.time() - t0; log(f"translate {done_chunks[0]}/{len(jobs)} chunks, {done_chunks[0] / el:.2f}/s, "
                                               f"ETA {(len(jobs) - done_chunks[0]) / max(1e-9, done_chunks[0] / el) / 3600:.2f} h")
    log("translate done", len(jobs), "chunks in", round(time.time() - t0), "s")


# ---------------- split + second pass + tags ----------------
HEAD = ("Below is the English translation of a stretch of an Indian TV news channel, cut into numbered sentences in broadcast "
        "order. Each line is: [number] time | sentence. The translation and the speech recognition before it can have errors.\n\n"
        "Divide ALL the sentences into items. An item is a run of consecutive sentences about ONE thing:\n"
        "- news: one news story -- a report, an interview or discussion on one topic, or ONE headline of a headline round-up "
        "(in a round-up every headline is its own item, even when several headlines share the same time);\n"
        "- ad: an advertisement or promotion -- a product, service, brand, offer, price, phone number or app being sold, a "
        "jingle, or the channel promoting its own shows, apps or sister channels (consecutive ads may be one item);\n"
        "- other: anchor greetings, programme opening or closing, music or songs, filler with no news.\n"
        "Start a new item whenever the subject changes. Every sentence must belong to exactly one item; items must not overlap "
        "and must keep the broadcast order.\n\n"
        "Output one line per item, in order, and nothing else:\n<first number>-<last number> <news|ad|other>\n\nSentences:\n")
LINE = re.compile(r"^\s*\[?(\d+)\]?(?:\s*[-–]\s*\[?(\d+)\]?)?(?:\s*[:.)]?\s*(news|ad|other)\b)?", re.I)
VQ = ("These are consecutive sentences from the English translation of an Indian TV news channel (the speech recognition and "
      "translation can have errors).\n\nBEFORE:\n{before}\n\nAFTER:\n{after}\n\nDoes the first AFTER sentence start a NEW item -- a "
      "different news story, a different headline, an advertisement or promotion, or a programme opening/closing -- or does it "
      "continue the SAME story as the BEFORE sentences (same event, same report, same discussion)? Answer with one word: NEW or SAME.")
TQ = ("Below is one news story from an Indian TV news channel (English translation; the speech recognition and translation can "
      "have errors).\n\nSTORY:\n{text}\n\nWhat is the tone of this news? positive (achievement, development, relief, success, "
      "celebration, help or good news for people), negative (crime, violence, accident, disaster, death, conflict, attack or "
      "allegation, scandal, loss, hardship), or neutral (factual or procedural update, announcement, schedule, statement without a "
      "clear good or bad turn, mixed).\nAnswer with one word: positive, negative or neutral.")   # no category (user 2026-11-15)


def sentences(text):
    t = " ".join((text or "").replace("**", "").split())
    parts = [p.strip() for p in re.split(r"(?<=[.!?।])[\"”’']?\s+(?=[\"“‘'A-Z0-9(])", t) if p.strip()]
    return parts or ([t] if t else [])


def label(n, out):
    typ = [None] * n; start = [False] * n; rep = {"gap": 0, "overlap": 0, "bad_line": 0, "no_type": 0}
    for l in out.splitlines():
        m = LINE.match(l) if l.strip() else None
        if not m:
            rep["bad_line"] += bool(l.strip()); continue
        a, b, k = int(m.group(1)), int(m.group(2) or m.group(1)), (m.group(3) or "").lower()
        if not k: rep["no_type"] += 1; k = "news"
        a, b = max(1, a), min(n, b)
        if a > b: continue
        if typ[a - 1] is not None: rep["overlap"] += 1
        start[a - 1] = True
        for i in range(a - 1, b):
            if typ[i] is None: typ[i] = k
    for i in range(n):
        if typ[i] is None:
            rep["gap"] += 1; typ[i] = typ[i - 1] if i else "news"; start[i] = start[i] or i == 0
    if n: start[0] = True
    return start, typ, rep


def split_slot(s, port):
    t0 = time.time(); tr = s["chunks"]; U = []
    for c in tr:
        for j, x in enumerate(sentences(c.get("en", ""))):
            U.append({"seg": c["seg"], "j": j, "t": c["air_start"][11:], "text": x})
    pos = {}                                                 # chunk index -> first unit index
    for i, u in enumerate(U): pos.setdefault(u["seg"], i)
    segs = [c["seg"] for c in tr]; reps = {"gap": 0, "overlap": 0, "bad_line": 0, "no_type": 0}; finishes = set()
    for w in range(0, len(segs), WIN):
        core = set(segs[w:w + WIN]); win = set(segs[max(0, w - CTX):w + WIN + CTX])
        idx = [i for i, u in enumerate(U) if u["seg"] in win]
        if not idx: continue
        body = "\n".join(f"[{k + 1}] {U[i]['t']} | {U[i]['text']}" for k, i in enumerate(idx))
        out, fin = chat(port, [{"role": "user", "content": HEAD + body}], 3000); finishes.add(fin)
        start, typ, rep = label(len(idx), out)
        for k2, v in rep.items(): reps[k2] += v
        first_core = True
        for k, i in enumerate(idx):
            if U[i]["seg"] in core:
                U[i]["start"], U[i]["type"] = start[k], typ[k]
                if first_core and k > 0 and not start[k]: U[i]["cont"] = True
                first_core = False
    for u in U: u.setdefault("start", False); u.setdefault("type", "news")
    if U: U[0]["start"] = True
    t1 = time.time()
    cuts = [i for i in range(1, len(U)) if U[i]["start"] and not U[i].get("cont")]
    same = 0
    for i in cuts:
        a = chat(port, [{"role": "user", "content": VQ.format(before="\n".join(U[j]["text"] for j in range(max(0, i - 3), i)),
                                                             after="\n".join(U[j]["text"] for j in range(i, min(len(U), i + 4))))}], 5)[0]
        if re.search(r"\bSAME\b", a, re.I):
            U[i]["start"] = False; same += 1
    for i in range(1, len(U)):
        if U[i]["start"] and U[i]["type"] == "ad" and U[i - 1]["type"] == "ad": U[i]["start"] = False
    t2 = time.time()
    CH = {c["seg"]: c for c in tr}; st, cur = [], None
    for u in U:
        if cur is None or (u["start"] and not u.get("cont")):
            cur = {"sents": [], "type": u["type"]}; st.append(cur)
        cur["sents"].append(u)
    stories = []
    for k, x in enumerate(st):
        c0, c1 = CH[x["sents"][0]["seg"]], CH[x["sents"][-1]["seg"]]
        stories.append({"id": f"{s['slot']}_{k + 1:03d}", "type": x["type"], "start": c0["air_start"], "end": c1["air_end"],
                        "start_sec": c0["start"], "end_sec": c1["end"], "segs": sorted({y["seg"] for y in x["sents"]}),
                        "n_sent": len(x["sents"]), "text": " ".join(y["text"] for y in x["sents"])})
    t3 = time.time()
    dump(f"{OUT}/split/{s['slot']}.json", {**{k: s[k] for k in ("slot", "channel", "channel_name", "lang", "air")},
         "stories": stories, "sentences": len(U), "repairs": reps, "finishes": sorted(map(str, finishes)), "cuts": len(cuts),
         "same": same, "secs": {"split": round(t1 - t0, 1), "second_pass": round(t2 - t1, 1)}})
    return len(stories), t3 - t0


def split(ports, workers, only):
    sl = [json.load(open(f"{OUT}/trans/{f}")) for f in sorted(os.listdir(f"{OUT}/trans")) if f.endswith(".json")]
    if only: sl = [s for s in sl if s["slot"] in only]
    sl = [s for s in sl if not os.path.exists(f"{OUT}/split/{s['slot']}.json")]
    log("split start", len(sl), "slots"); t0 = time.time(); n = [0]
    def one(k_s):
        k, s = k_s
        try:
            return s["slot"], split_slot(s, ports[k % len(ports)])
        except Exception as e:
            log("split failed", s["slot"], repr(e)[:200]); return s["slot"], (0, 0)
    with cf.ThreadPoolExecutor(workers) as ex:
        for sid, (ns, secs) in ex.map(one, enumerate(sl)):
            n[0] += 1
            el = time.time() - t0
            log(f"split {n[0]}/{len(sl)} slot {sid}: {ns} stories in {secs:.0f} s; ETA {(len(sl) - n[0]) * el / n[0] / 3600:.2f} h")
    log("split done", len(sl), "slots in", round(time.time() - t0), "s")


def tag_story(x, port):
    words = x["text"].split(); txt = " ".join(words[:400]) + (" ..." if len(words) > 400 else "")
    a = chat(port, [{"role": "user", "content": TQ.format(text=txt)}], 4)[0].strip().lower().replace("*", "")
    return {"tone": next((t for t in TONES if t in a), None), "raw": a[:40]}


def tag(ports, workers, only):
    os.makedirs(f"{OUT}/tags", exist_ok=True)
    fs = sorted(f for f in os.listdir(f"{OUT}/split") if f.endswith(".json") and not os.path.exists(f"{OUT}/tags/{f}"))
    if only: fs = [f for f in fs if int(f[:-5]) in only]
    log("tag start", len(fs), "slots"); t0 = time.time(); n = [0]
    def one(k_f):
        k, f = k_f; d = json.load(open(f"{OUT}/split/{f}")); t = time.time(); out = {}
        for x in d["stories"]:
            if x["type"] == "news":
                out[x["id"]] = {"tone": x["tone"]} if x.get("tone") else tag_story(x, ports[k % len(ports)])
        dump(f"{OUT}/tags/{f}", {"slot": d["slot"], "tags": out, "secs": round(time.time() - t, 1)})
        return f, len(out), time.time() - t
    with cf.ThreadPoolExecutor(workers) as ex:
        for f, nt, secs in ex.map(one, enumerate(fs)):
            n[0] += 1; el = time.time() - t0
            log(f"tag {n[0]}/{len(fs)} slot {f[:-5]}: {nt} stories in {secs:.0f} s; ETA {(len(fs) - n[0]) * el / n[0] / 3600:.2f} h")
    log("tag done", len(fs), "slots in", round(time.time() - t0), "s")


def status():
    sl = db_slots(); t = set(f[:-5] for f in os.listdir(f"{OUT}/trans") if f.endswith(".json"))
    s = set(f[:-5] for f in os.listdir(f"{OUT}/split") if f.endswith(".json"))
    print(f"slots {len(sl)} | translated {len(t)} | split {len(s)}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "status": status(); sys.exit()
    ports = [int(p) for p in sys.argv[2].split(",")]; workers = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    only = {int(x) for x in sys.argv[4:]} or None
    {"translate": translate, "split": split, "tag": tag}[cmd](ports, workers, only)
