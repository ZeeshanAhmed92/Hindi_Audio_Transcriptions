"""PLAN13 (user 2026-11-29: "try another light model like gemma-4-12B first, then qwen 3.5 9b, gpt oss 20b, then i will decide"):
= split12.py UNCHANGED except the output folder seg13/ and SPLIT_EXTRA (JSON merged into every request, e.g. gpt-oss reasoning
effort / token limit). Was: PLAN12 phase 1 = split8.py UNCHANGED except the output name (seg12/<lang>_<mode>_<SPLIT_TAG>.json) -- model = whatever
serves the ports.  PLAN8 doc: Gemma 4 12B story split (14 Nov "p1v": split.py prompt p1 + verify.py pass, logic copied unchanged) on one gold
hour, input english (Sarvam sentences) or regional (wtpsplit sat-12l-sm sentences + chunk starts).
   python split8.py <lang> <english|regional> <port,port> [parallel] [--dry]   -> seg8/<lang>_<mode>.json"""
import concurrent.futures as cf, datetime, json, os, re, sys, time, requests
B = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, B)
from sents import sentences
LANG, MODE, PORTS = sys.argv[1], sys.argv[2], [int(p) for p in sys.argv[3].split(",")]
NP = int(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4].isdigit() else 3; DRY = "--dry" in sys.argv
WIN, CTX = 24, 2
AIR = {"Hindi": "2026-10-01 09:00:00", "English": "2026-10-03 09:00:00", "Gujarati": "2026-10-03 09:00:00",
       "Telugu": "2026-09-21 09:00:00", "Marathi": "2026-09-21 09:00:00", "Punjabi": "2026-09-21 09:00:00",
       "Kannada": "2026-09-21 09:00:00", "Tamil": "2026-08-08 12:00:00", "Bengali": "2026-08-08 12:00:00",
       "Odia": "2026-08-08 12:00:00"}
H = json.load(open(f"{B}/hours.json"))[LANG]; CH = H["chunks"]
a0 = datetime.datetime.fromisoformat(AIR[LANG]); clock = lambda s: (a0 + datetime.timedelta(seconds=s)).strftime("%H:%M:%S")
# ---- units per chunk
UC = [[] for _ in CH]
if MODE == "english":
    T = {r["seg"]: r["en"] for r in map(json.loads, open(f"{B}/trans.jsonl")) if r["lang"] == LANG}
    for i, c in enumerate(CH): UC[i] = sentences(T[c["seg"]])
else:
    P = json.load(open(f"{B}/probs_sat-12l-sm_regional.json"))[LANG]; w, pb, wc = P["words"], P["pb"], P["word_chunk"]
    cur = []
    for j in range(len(w)):
        cur.append(w[j])
        if j + 1 == len(w) or wc[j + 1] != wc[j] or pb[j] > 0.25:
            UC[wc[j]].append(" ".join(cur)); cur = []
def units(ix): return [{"ci": i, "seg": CH[i]["seg"], "j": j, "t": clock(CH[i]["start"]), "text": s} for i in ix for j, s in enumerate(UC[i])]
# ---- prompts: split.py / verify.py text; regional = "English translation" -> "<Language> speech-recognition transcript"
SRC = "English translation" if MODE == "english" else f"{'English' if LANG == 'English' else LANG} speech-recognition transcript"
NOTE = "The translation and the speech recognition before it can have errors." if MODE == "english" else \
       "The speech recognition can have errors, and the sentence cuts are automatic."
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
VSRC = "the English translation" if MODE == "english" else f"the {SRC}"
VERR = "(the speech recognition and translation can have errors)" if MODE == "english" else "(the speech recognition can have errors)"
Q = (f"These are consecutive sentences from {VSRC} of an Indian TV news channel {VERR}.\n\nBEFORE:\n{{before}}\n\nAFTER:\n{{after}}\n\n"
     "Does the first AFTER sentence start a NEW item -- a "
     "different news story, a different headline, an advertisement or promotion, or a programme opening/closing -- or does it "
     "continue the SAME story as the BEFORE sentences (same event, same report, same discussion)? Answer with one word: NEW or SAME.")
LINE = re.compile(r"^\s*\[?(\d+)\]?(?:\s*[-–]\s*\[?(\d+)\]?)?(?:\s*[:.)]?\s*(news|ad|other)\b)?", re.I | re.M)
EXTRA = json.loads(os.environ.get("SPLIT_EXTRA") or "{}")


def chat(prompt, port, mt):
    t = time.time()
    try:
        r = requests.post(f"http://127.0.0.1:{port}/v1/chat/completions", timeout=3600, json={
            "messages": [{"role": "user", "content": prompt}], "temperature": 0, "top_k": 1, "max_tokens": mt,
            "chat_template_kwargs": {"enable_thinking": False}, **EXTRA}).json()
    except Exception as e:
        return "", f"error: {e}"[:300], {}, time.time() - t
    if "choices" not in r: return "", "error: " + json.dumps(r)[:300], {}, time.time() - t
    ch = r["choices"][0]
    return ch["message"]["content"] or "", ch.get("finish_reason"), r.get("usage", {}), time.time() - t
def label(us, out):                                    # split.py label(), unchanged
    n = len(us); typ = [None] * n; start = [False] * n; rep = {"gap": 0, "overlap": 0, "bad_line": 0}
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
WINS = []
for i in range(0, len(CH), WIN):
    up, uc, uo = units(range(max(0, i - CTX), i)), units(range(i, min(len(CH), i + WIN))), units(range(i + WIN, min(len(CH), i + WIN + CTX)))
    WINS.append((up + uc + uo, len(up), len(uo)))
if DRY:
    n = sum(len(x) for x in UC); body = sum(len(HEAD + TAIL) + sum(len(u["text"]) + 16 for u in us) for us, _, _ in WINS)
    print(f"{LANG:9} {MODE:8} units {n:4} windows {len(WINS):2} prompt chars {body:7}  first: {WINS[0][0][0]['t']} | {WINS[0][0][0]['text'][:70]}")
    sys.exit()
salt = sum(map(ord, LANG + MODE))
def do(k):
    us, npre, npost = WINS[k]
    if not us: return k, "", "empty", {}, 0
    body = "\n".join(f"[{i + 1}] {u['t']} | {u['text']}" for i, u in enumerate(us))
    return (k,) + chat(HEAD + TAIL + body, PORTS[(k + salt) % len(PORTS)], 3000)
t0 = time.time(); allu, raw = [], []
with cf.ThreadPoolExecutor(NP) as ex:
    res = sorted(ex.map(do, range(len(WINS))))
for k, out, fin, use, secs in res:
    us, npre, npost = WINS[k]
    start, typ, rep = label(us, out) if us else ([], [], {})
    for i in range(npre, len(us) - npost):
        u = dict(us[i]); u.update(start=start[i], type=typ[i], win=k)
        if i == npre and npre and not start[i]: u["cont"] = True
        allu.append(u)
    raw.append({"win": k, "out": out, "finish": fin, "usage": use, "secs": round(secs, 1), "repairs": rep, "sentences": len(us)})
t_split = time.time() - t0
# ---- verify pass (verify.py, unchanged logic: 4 sentences before, the cut + 3 after)
U = allu; cut = [i for i, u in enumerate(U) if i and u["start"] and not u.get("cont")]
def job(k_i):
    k, i = k_i; lo = i - 1
    while lo > 0 and i - lo < 4: lo -= 1
    hi = i
    while hi + 1 < len(U) and hi - i < 3: hi += 1
    a, fin, use, s = chat(Q.format(before="\n".join(U[j]["text"] for j in range(lo, i)), after="\n".join(U[j]["text"] for j in range(i, hi + 1))),
                          PORTS[(k + salt) % len(PORTS)], 5)
    return i, "SAME" if re.search(r"\bSAME\b", a, re.I) else "NEW", a, fin, use
t1 = time.time(); same, vraw = set(), []
with cf.ThreadPoolExecutor(NP * 4) as ex:
    for i, v, a, fin, use in ex.map(job, enumerate(cut)):
        vraw.append({"i": i, "v": v, "a": a, "finish": fin, "usage": use})
        if v == "SAME": same.add(i)
for i in same:
    U[i]["start"] = False; U[i]["merged"] = True
for i in range(1, len(U)):
    if U[i]["start"] and U[i]["type"] == "ad" and U[i - 1]["type"] == "ad": U[i]["start"] = False; U[i]["ad_merged"] = True
t_ver = time.time() - t1
starts = [u["ci"] for i, u in enumerate(U) if i == 0 or (u["start"] and not u.get("cont"))]
typ = [u["type"] for i, u in enumerate(U) if i == 0 or (u["start"] and not u.get("cont"))]
TAG = os.environ["SPLIT_TAG"]; os.makedirs(f"{B}/seg13", exist_ok=True)
tok = {k: sum(x["usage"].get(k, 0) for x in raw) + sum((x["usage"] or {}).get(k, 0) for x in vraw) for k in ("prompt_tokens", "completion_tokens")}
R = {"lang": LANG, "mode": MODE, "units": len(U), "windows": len(WINS), "split_s": round(t_split, 1), "verify_s": round(t_ver, 1),
     "cuts_checked": len(cut), "same": len(same), "story_start_chunks": starts, "story_types": typ, "tokens": tok,
     "errors": sum(str(x["finish"]).startswith("error") for x in raw) + sum(str(x["finish"]).startswith("error") for x in vraw),
     "finish": sorted({str(x["finish"]) for x in raw}), "repairs": {k: sum(x["repairs"].get(k, 0) for x in raw) for k in ("gap", "overlap", "bad_line", "no_type")},
     "raw": raw, "verify": vraw, "u": [{k: u[k] for k in ("ci", "j", "text", "start", "type")} for u in U]}
json.dump(R, open(f"{B}/seg13/{LANG}_{MODE}_{TAG}.json", "w"), ensure_ascii=False)
print(f"{LANG:9} {MODE:8} units {len(U):4} stories {len(starts):4} (ad {typ.count('ad')}, other {typ.count('other')}) split {t_split:5.0f} s "
      f"verify {t_ver:4.0f} s ({len(cut)} cuts, {len(same)} SAME) tokens {tok} errors {R['errors']} finish {R['finish']} repairs {R['repairs']}", flush=True)
