"""Story splitting on the Sarvam English translation (user 2026-11-14: "carry sarvam translation, then split through LLM,
check model prompting"; "i dont want to include ads in search but tag intelligently that its ad or not").

Each DB chunk's English is cut into sentences; a window of chunks is shown to the LLM as numbered sentences
("[n] hh:mm:ss | sentence") and the LLM answers ONLY with ranges and a type per item ("12-15 news"): it never rewrites
text, so nothing can be dropped -- code checks that every sentence is in exactly one item and repairs gaps/overlaps
(counted). A story = consecutive sentences; its time = first chunk's start .. last chunk's end (several stories inside
one 25-s chunk all carry that chunk's times); its text = the full translated sentences. Type ad = commercial ads and
channel self-promotion (kept out of search, but tagged); other = greetings, programme open/close, songs, filler.

   python split.py <set: sample|aajtak> <trans tag> <model tag> <port[,port]> <prompt: p1|p2> [window chunks] [context] [parallel]
   -> seg_<set>_<model>_<prompt>.json"""
import json, os, re, sys, time, requests, concurrent.futures as cf
B = os.path.dirname(os.path.abspath(__file__))
SET, TR, MODEL, PORTS, PROMPT = sys.argv[1], sys.argv[2], sys.argv[3], [int(p) for p in sys.argv[4].split(",")], sys.argv[5]
WIN = int(sys.argv[6]) if len(sys.argv) > 6 else 24
CTX = int(sys.argv[7]) if len(sys.argv) > 7 else 2
NP = int(sys.argv[8]) if len(sys.argv) > 8 else 2
runs = json.load(open(f"{B}/{'sample' if SET == 'sample' else 'aajtak_0900'}.json"))
EN = {(o["run"], o["seg"]): o["en"] for o in map(json.loads, open(f"{B}/out_{TR}.jsonl"))}

HEAD = ("Below is the English translation of a stretch of an Indian TV news channel, cut into numbered sentences in broadcast "
        "order. Each line is: [number] time | sentence. The translation and the speech recognition before it can have errors.\n\n"
        "Divide ALL the sentences into items. An item is a run of consecutive sentences about ONE thing:\n"
        "- news: one news story -- a report, an interview or discussion on one topic, or ONE headline of a headline round-up "
        "(in a round-up every headline is its own item, even when several headlines share the same time);\n"
        "- ad: an advertisement or promotion -- a product, service, brand, offer, price, phone number or app being sold, a "
        "jingle, or the channel promoting its own shows, apps or sister channels (consecutive ads may be one item);\n"
        "- other: anchor greetings, programme opening or closing, music or songs, filler with no news.\n"
        "Start a new item whenever the subject changes. Every sentence must belong to exactly one item; items must not overlap "
        "and must keep the broadcast order.\n\n")
TAIL = {"p1": "Output one line per item, in order, and nothing else:\n<first number>-<last number> <news|ad|other>\n\nSentences:\n",
        "p2": ("Output one line per item, in order, and nothing else:\n<first number>-<last number> <news|ad|other> | <what it is "
               "about, at most 6 words>\n\nSentences:\n")}
# "12-15 news", "[12]-[15] ad | ...", also a single sentence "24 other | ..." and a range without a type ("1-1 Trump ...",
# taken as news) -- 12B answered in those forms (76 lines the first parser dropped, 2026-11-14)
LINE = re.compile(r"^\s*\[?(\d+)\]?(?:\s*[-–]\s*\[?(\d+)\]?)?(?:\s*[:.)]?\s*(news|ad|other)\b)?", re.I | re.M)


def sentences(text):
    t = " ".join((text or "").replace("**", "").split())
    parts = [p.strip() for p in re.split(r"(?<=[.!?।])[\"”’']?\s+(?=[\"“‘'A-Z0-9(])", t) if p.strip()]
    return parts or ([t] if t else [])


def units(chunks):
    """sentences of a list of (run, chunk) in order: dicts with chunk ref, sentence text"""
    out = []
    for run, c in chunks:
        for j, s in enumerate(sentences(EN.get((run, c["seg"]), ""))):
            out.append({"run": run, "seg": c["seg"], "j": j, "t": c["air_start"][11:], "text": s})
    return out


def ask(prompt, port):
    t = time.time()
    r = requests.post(f"http://127.0.0.1:{port}/v1/chat/completions", timeout=3600, json={
        "messages": [{"role": "user", "content": prompt}], "temperature": 0, "top_k": 1, "max_tokens": 3000,
        "chat_template_kwargs": {"enable_thinking": False}}).json()
    if "choices" not in r:
        return "", "error: " + json.dumps(r)[:300], {}, time.time() - t
    ch = r["choices"][0]
    return ch["message"]["content"] or "", ch.get("finish_reason"), r.get("usage", {}), time.time() - t


def label(us, out):
    """per-sentence (start flag, type) from the model's ranges; gaps join the item before, overlaps are cut; counts repairs"""
    n = len(us); typ = [None] * n; start = [False] * n; rep = {"gap": 0, "overlap": 0, "bad_line": 0}
    items, rep["no_type"] = [], 0
    for l in out.splitlines():
        m = LINE.match(l) if l.strip() else None
        if not m:
            rep["bad_line"] += bool(l.strip()); continue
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


def windows():
    """(core units, context-before count, context-after count) per window; sample runs = one window each"""
    if SET == "sample":
        for r in runs:
            yield r, units([(r["run"], c) for c in r["chunks"]]), 0, 0
        return
    ch = [(r["run"], c) for r in runs for c in r["chunks"]]
    for i in range(0, len(ch), WIN):
        pre, core, post = ch[max(0, i - CTX):i], ch[i:i + WIN], ch[i + WIN:i + WIN + CTX]
        up, uc, uo = units(pre), units(core), units(post)
        yield {"run": core[0][0], "channel_name": runs[0]["channel_name"], "lang": runs[0]["lang"], "slot": runs[0]["slot"]}, up + uc + uo, len(up), len(uo)


REUSE = os.environ.get("REUSE") == "1" and os.path.exists(f"{B}/seg_{SET}_{MODEL}_{PROMPT}.json")
OLD = json.load(open(f"{B}/seg_{SET}_{MODEL}_{PROMPT}.json"))["raw"] if REUSE else None   # same windows, same order


def do(arg):
    k, (r, us, npre, npost) = arg
    if not us:
        return r, us, npre, npost, "", "empty", {}, 0
    if OLD:
        o = OLD[k]; return r, us, npre, npost, o["out"], o["finish"], o["usage"], o["secs"]
    body = "\n".join(f"[{i + 1}] {u['t']} | {u['text']}" for i, u in enumerate(us))
    out, fin, use, secs = ask(HEAD + TAIL[PROMPT] + body, PORTS[k % len(PORTS)])
    return r, us, npre, npost, out, fin, use, secs


t0 = time.time(); allu, raw = [], []
with cf.ThreadPoolExecutor(NP) as ex:
    for r, us, npre, npost, out, fin, use, secs in ex.map(do, enumerate(windows())):
        start, typ, rep = label(us, out) if us else ([], [], {})
        core = range(npre, len(us) - npost)
        for i in core:
            u = dict(us[i]); u.update(start=start[i], type=typ[i], win=r["run"])
            if i == npre and npre and not start[i]:
                u["cont"] = True                 # continues the item that began in the context before the window
            allu.append(u)
        raw.append({"win": r["run"], "out": out, "finish": fin, "usage": use, "secs": round(secs, 1), "repairs": rep,
                    "sentences": len(us), "context": [npre, npost]})
# stories: cut at start flags; per sample run the first sentence always starts a story
CH = {(r["run"], c["seg"]): (r, c) for r in runs for c in r["chunks"]}
stories, cur, prev_run = [], None, None
for u in allu:
    new_run = u["run"] != prev_run and SET == "sample"
    if cur is None or new_run or (u["start"] and not u.get("cont")):
        cur = {"sents": [], "type": u["type"]}; stories.append(cur)
    cur["sents"].append(u); prev_run = u["run"]
out_st = []
for k, s in enumerate(stories):
    r0, c0 = CH[(s["sents"][0]["run"], s["sents"][0]["seg"])]; r1, c1 = CH[(s["sents"][-1]["run"], s["sents"][-1]["seg"])]
    out_st.append({"id": k + 1, "channel": r0["channel_name"], "lang": r0["lang"], "type": s["type"],
                   "start": c0["air_start"], "end": c1["air_end"], "segs": sorted({x["seg"] for x in s["sents"]}),
                   "n_sent": len(s["sents"]), "text": " ".join(x["text"] for x in s["sents"]), "run": r0["run"]})
res = {"set": SET, "trans": TR, "model": MODEL, "prompt": PROMPT, "win": WIN, "ctx": CTX, "secs": round(time.time() - t0, 1),
       "sentences": len(allu), "stories": out_st, "units": allu, "raw": raw}
json.dump(res, open(f"{B}/seg_{SET}_{MODEL}_{PROMPT}.json", "w"), ensure_ascii=False, indent=1)
rp = {k: sum(x["repairs"].get(k, 0) for x in raw) for k in ("gap", "overlap", "bad_line", "no_type")}
print(f"{SET} {MODEL} {PROMPT}: {len(allu)} sentences -> {len(out_st)} items "
      f"({sum(s['type'] == 'news' for s in out_st)} news, {sum(s['type'] == 'ad' for s in out_st)} ad, {sum(s['type'] == 'other' for s in out_st)} other) "
      f"in {res['secs']} s; repairs {rp}; finish {sorted({x['finish'] for x in raw})}", flush=True)
