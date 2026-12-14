"""PLAN11: Gemma 4 12B on whole 5-minute clips. Arms: quote-regional (A), quote-english (B), num5-regional (C, control =
PLAN8 regional prompt on 5-min clips).
   python split11.py <lang> <arm> <port,port> [parallel] [--dry | --mock]   -> seg11/<lang>_<arm>.json
--mock answers from the gold starts (no server) to check quote matching + scoring end to end."""
import collections, concurrent.futures as cf, datetime, difflib, json, os, re, sys, time, unicodedata
import requests
B = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, B)
from sents import sentences
LANG, ARM, PORTS = sys.argv[1], sys.argv[2], [int(p) for p in sys.argv[3].split(",")]
NP = int(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4].isdigit() else 3
DRY, MOCK = "--dry" in sys.argv, "--mock" in sys.argv
ROUTE = {"quote-english": ["quote2-regional", "quote2-english"]}          # addendum 11b
if ARM in ROUTE and not os.environ.get("SPLIT11_CHILD"):
    import subprocess
    for a in ROUTE[ARM]:
        subprocess.run([sys.executable, os.path.abspath(__file__), LANG, a] + sys.argv[3:], env=dict(os.environ, SPLIT11_CHILD="1"))
    sys.exit()
assert ARM in ("quote-regional", "quote-english", "num5-regional", "quote2-regional", "quote2-english")
V2 = ARM.startswith("quote2")
CLIP, CTX, QW, VW, QMIN = 300, 2, 8, 50, 0.6
AIR = {"Hindi": "2026-10-01 09:00:00", "English": "2026-10-03 09:00:00", "Gujarati": "2026-10-03 09:00:00",
       "Telugu": "2026-09-21 09:00:00", "Marathi": "2026-09-21 09:00:00", "Punjabi": "2026-09-21 09:00:00",
       "Kannada": "2026-09-21 09:00:00", "Tamil": "2026-08-08 12:00:00", "Bengali": "2026-08-08 12:00:00",
       "Odia": "2026-08-08 12:00:00"}
HH = json.load(open(f"{B}/hours.json"))[LANG]; CH = HH["chunks"]
a0 = datetime.datetime.fromisoformat(AIR[LANG]); clock = lambda s: (a0 + datetime.timedelta(seconds=s)).strftime("%H:%M:%S")
ENG = ARM in ("quote-english", "quote2-english")
clips = collections.defaultdict(list)
for i, c in enumerate(CH): clips[int(c["start"] // CLIP)].append(i)
CLIPS = [clips[k] for k in sorted(clips)]
# ---------------- shared prompt text (PLAN8 / split.py)
SRC = "English translation" if ENG else f"{'English' if LANG == 'English' else LANG} speech-recognition transcript"
ITEMS = ("- news: one news story -- a report, an interview or discussion on one topic, or ONE headline of a headline round-up "
         "(in a round-up every headline is its own item, even when several headlines share the same time);\n"
         "- ad: an advertisement or promotion -- a product, service, brand, offer, price, phone number or app being sold, a "
         "jingle, or the channel promoting its own shows, apps or sister channels (consecutive ads may be one item);\n"
         "- other: anchor greetings, programme opening or closing, music or songs, filler with no news.\n")
VSRC = "the English translation" if ENG else f"the {SRC}"
VERR = "(the speech recognition and translation can have errors)" if ENG else "(the speech recognition can have errors)"
def chat(prompt, port, mt):
    t = time.time()
    try:
        r = requests.post(f"http://127.0.0.1:{port}/v1/chat/completions", timeout=3600, json={
            "messages": [{"role": "user", "content": prompt}], "temperature": 0, "top_k": 1, "max_tokens": mt,
            "chat_template_kwargs": {"enable_thinking": False}}).json()
    except Exception as e:
        return "", f"error: {e}"[:300], {}, time.time() - t
    if "choices" not in r: return "", "error: " + json.dumps(r)[:300], {}, time.time() - t
    ch = r["choices"][0]
    return ch["message"]["content"] or "", ch.get("finish_reason"), r.get("usage", {}), time.time() - t
salt = sum(map(ord, LANG + ARM))
def _p(c): return unicodedata.category(c)[0] in "PS"
def norm(w):
    a, b = 0, len(w)
    while a < b and _p(w[a]): a += 1
    while b > a and _p(w[b - 1]): b -= 1
    return w[a:b].lower()

if ARM == "num5-regional":
    # ================= C: PLAN8 regional, unchanged except windows = 5-minute clips (+2 chunks before)
    NOTE = "The speech recognition can have errors, and the sentence cuts are automatic."
    HEAD = (f"Below is the {SRC} of a stretch of an Indian TV news channel, cut into numbered sentences in broadcast "
            f"order. Each line is: [number] time | sentence. {NOTE}\n\n"
            "Divide ALL the sentences into items. An item is a run of consecutive sentences about ONE thing:\n" + ITEMS +
            "Start a new item whenever the subject changes. Every sentence must belong to exactly one item; items must not overlap "
            "and must keep the broadcast order.\n\n")
    TAIL = "Output one line per item, in order, and nothing else:\n<first number>-<last number> <news|ad|other>\n\nSentences:\n"
    Q = (f"These are consecutive sentences from {VSRC} of an Indian TV news channel {VERR}.\n\nBEFORE:\n{{before}}\n\nAFTER:\n{{after}}\n\n"
         "Does the first AFTER sentence start a NEW item -- a "
         "different news story, a different headline, an advertisement or promotion, or a programme opening/closing -- or does it "
         "continue the SAME story as the BEFORE sentences (same event, same report, same discussion)? Answer with one word: NEW or SAME.")
    LINE = re.compile(r"^\s*\[?(\d+)\]?(?:\s*[-–]\s*\[?(\d+)\]?)?(?:\s*[:.)]?\s*(news|ad|other)\b)?", re.I | re.M)
    P = json.load(open(f"{B}/probs_sat-12l-sm_regional.json"))[LANG]; w, pb, wc = P["words"], P["pb"], P["word_chunk"]
    UC = [[] for _ in CH]; cur = []
    for j in range(len(w)):
        cur.append(w[j])
        if j + 1 == len(w) or wc[j + 1] != wc[j] or pb[j] > 0.25: UC[wc[j]].append(" ".join(cur)); cur = []
    def units(ix): return [{"ci": i, "j": j, "t": clock(CH[i]["start"]), "text": s} for i in ix for j, s in enumerate(UC[i])]
    def label(us, out):                                # split.py label(), unchanged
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
    for ix in CLIPS:
        up = units(range(max(0, ix[0] - CTX), ix[0])); uc = units(ix); WINS.append((up + uc, len(up)))
    def prompt(k):
        us, _ = WINS[k]; return HEAD + TAIL + "\n".join(f"[{i + 1}] {u['t']} | {u['text']}" for i, u in enumerate(us))
else:
    # ================= A / B: plain paragraph, quotes
    T = {r["seg"]: " ".join(r["en"].replace("**", "").split()) for r in map(json.loads, open(f"{B}/trans.jsonl")) if r["lang"] == LANG}
    WORDS, WCH = [], []                                # words of the hour (regional DB words or English) + chunk of each
    for i, c in enumerate(CH):
        for x in (T[c["seg"]] if ENG else c["text"]).split(): WORDS.append(x); WCH.append(i)
    NW = [norm(x) for x in WORDS]
    first = {}
    for j, i in enumerate(WCH): first.setdefault(i, j)
    CLIPS = [ix for ix in CLIPS if any(i in first for i in ix)]          # clips with words
    st = [min(first[i] for i in ix if i in first) for ix in CLIPS]
    CW = [(st[k], st[k + 1] if k + 1 < len(st) else len(WORDS)) for k in range(len(st))]   # clip word ranges
    NOTE = ("The translation and the speech recognition before it can have errors." if ENG else
            "The speech recognition can have errors.")
    HEAD = (f"Below is the {SRC} of about five minutes of an Indian TV news channel, in broadcast order, as one running text "
            f"(TEXT). {NOTE} EARLIER is the text just before it, for context only.\n\n"
            "Divide ALL of the TEXT into items. An item is a run of consecutive text about ONE thing:\n" + ITEMS +
            "Start a new item whenever the subject changes. Items must not overlap and must keep the broadcast order.\n\n"
            f"Output one line per item of the TEXT, in order, and nothing else:\n<news|ad|other> | <the first {QW} words of the "
            "item, copied exactly from the TEXT>\nIf the TEXT begins in the middle of the item that runs at the end of EARLIER, "
            f"write the first line as:\ncontinued <news|ad|other> | <the first {QW} words of the TEXT>\n\n")
    if V2:
        HEAD = (f"Below is the {SRC} of about five minutes of an Indian TV news channel, in broadcast order, as one running text "
                f"(TEXT). {NOTE} EARLIER is the text just before it, for context only.\n\n"
                "Find where each item of the TEXT begins. An item is a run of consecutive text about ONE thing:\n" + ITEMS +
                "A report, an interview or a discussion on one topic is ONE item, however long it is: do NOT cut it into pieces. "
                "Only a headline round-up has many short items. Start a new item only when the subject changes.\n\n"
                f"Output one line for each place where an item begins, in order, and nothing else. Each line is the type word "
                f"(news, ad or other), a bar, and the first {QW} words of the item copied exactly from the TEXT, for example:\n"
                f"news | <first {QW} words>\nIf the TEXT begins in the middle of the item that runs at the end of EARLIER, "
                f"write the first line as:\ncontinued news | <the first {QW} words of the TEXT>\n(or continued ad / continued other)\n\n")
    Q = (f"This is consecutive text from {VSRC} of an Indian TV news channel {VERR}.\n\nBEFORE:\n{{before}}\n\nAFTER:\n{{after}}\n\n"
         "Does the AFTER text start a NEW item -- a "
         "different news story, a different headline, an advertisement or promotion, or a programme opening/closing -- or does it "
         "continue the SAME story as the BEFORE text (same event, same report, same discussion)? Answer with one word: NEW or SAME.")
    QL = re.compile(r"^\s*[-*\d.)\s]*(continued\s+)?\**\s*[<\[(]?(news|ad|other)[>\])]?\**\s*[|:\-–]\s*(.+)$", re.I)
    def prompt(k):
        a, b = CW[k]
        ctx_ix = [i for i in range(max(0, CLIPS[k][0] - CTX), CLIPS[k][0])]
        earlier = " ".join(T[CH[i]["seg"]] if ENG else CH[i]["text"] for i in ctx_ix)
        return HEAD + (f"EARLIER:\n{earlier}\n\n" if earlier else "EARLIER:\n(none: this is the start)\n\n") + "TEXT:\n" + " ".join(WORDS[a:b])
    def find(quote, a, b, prev):
        q = [norm(x) for x in quote.split()][:QW]; q = [x for x in q if x]
        if not q: return None, 0.0
        qs = " ".join(q); L = len(q); best, cand = 0.0, []
        for i in range(a, b):
            if not NW[i]: continue
            r = difflib.SequenceMatcher(None, qs, " ".join(NW[i:min(b, i + L)]), autojunk=False).ratio()
            cand.append((r, i)); best = max(best, r)
        if best < QMIN: return None, best
        top = [i for r, i in cand if r >= best - 0.02]
        after = [i for i in top if i >= prev]
        return (after[0] if after else top[0]), best
    WINS = CW

if DRY:
    s = [len(prompt(k)) for k in range(len(WINS))]
    print(f"{LANG:9} {ARM:15} clips {len(WINS):2} prompt chars total {sum(s):7} max {max(s):6}")
    if LANG == "Hindi": print(prompt(1)[-1500:])
    sys.exit()

# ---------------- mock answers from gold (pipeline check, no server)
GOLDW = [g["word"] for g in HH["gold"]]; GOLDC = [HH["word_chunk"][x] for x in GOLDW]
def mock(k):
    if ARM == "num5-regional":
        us, npre = WINS[k]; gc = set(GOLDC); out, prev = [], None
        for i, u in enumerate(us):
            if i >= npre and (u["j"] == 0 and u["ci"] in gc): out.append(i + 1)
        lines = [f"{a}-{(out[n + 1] - 1) if n + 1 < len(out) else len(us)} news" for n, a in enumerate(out)]
        if not out or out[0] != npre + 1: lines.insert(0, f"1-{(out[0] - 1) if out else len(us)} news")
        return "\n".join(lines)
    a, b = CW[k]
    if ENG: pos = sorted({first[c] for c in GOLDC if a <= first.get(c, -1) < b})
    else: pos = [x for x in GOLDW if a <= x < b]
    lines = [("continued news" if a not in pos and k else "news") + " | " + " ".join(WORDS[a:a + QW])]
    lines += [f"news | {' '.join(WORDS[x:x + QW])}" for x in pos if x != a]
    return "\n".join(lines)

def do(k):
    if MOCK: return (k, mock(k), "stop", {}, 0.0)
    return (k,) + chat(prompt(k), PORTS[(k + salt) % len(PORTS)], 3000 if ARM == "num5-regional" else (1200 if V2 else 2000))
t0 = time.time()
with cf.ThreadPoolExecutor(NP) as ex: res = sorted(ex.map(do, range(len(WINS))))
t_split = time.time() - t0; raw = []
# U = list of candidate story starts: {"pos": word or unit index, "ci", "type", "cont"}
if ARM == "num5-regional":
    allu = []
    for k, out, fin, use, secs in res:
        us, npre = WINS[k]; start, typ, rep = label(us, out)
        for i in range(npre, len(us)):
            u = dict(us[i]); u.update(start=start[i], type=typ[i], win=k)
            if i == npre and npre and not start[i]: u["cont"] = True
            allu.append(u)
        raw.append({"win": k, "out": out, "finish": fin, "usage": use, "secs": round(secs, 1), "repairs": rep})
    U = allu
    cuts = [i for i, u in enumerate(U) if i and u["start"] and not u.get("cont")]
    def ctx_of(i):
        lo = i - 1
        while lo > 0 and i - lo < 4: lo -= 1
        hi = i
        while hi + 1 < len(U) and hi - i < 3: hi += 1
        return "\n".join(U[j]["text"] for j in range(lo, i)), "\n".join(U[j]["text"] for j in range(i, hi + 1))
    qstat = {}
else:
    S = []; qstat = {"lines": 0, "found": 0, "not_found": 0, "bad_line": 0, "cont": 0}; nf_examples = []
    for k, out, fin, use, secs in res:
        a, b = CW[k]; prev = a; items = []
        for li, l in enumerate(x for x in out.splitlines() if x.strip()):
            m = QL.match(l.strip())
            if not m: qstat["bad_line"] += 1; continue
            qstat["lines"] += 1; cont, typ, quote = bool(m.group(1)), m.group(2).lower(), m.group(3).strip().strip('"“”')
            pos, sc = find(quote, a, b, prev)
            if pos is None:
                qstat["not_found"] += 1
                if len(nf_examples) < 12: nf_examples.append({"clip": k, "quote": quote, "best": round(sc, 2)})
                continue
            qstat["found"] += 1; prev = pos
            items.append({"pos": pos, "type": typ, "cont": cont and li == 0 and pos - a <= 2, "q": round(sc, 2)})
            qstat["cont"] += items[-1]["cont"]
        items.sort(key=lambda x: x["pos"]); seen = set(); items = [x for x in items if not (x["pos"] in seen or seen.add(x["pos"]))]
        if k == 0 and (not items or items[0]["pos"] != a): items.insert(0, {"pos": a, "type": items[0]["type"] if items else "news", "cont": False})
        if k and items and items[0]["pos"] - a <= 2 and not items[0]["cont"]: items[0]["pos"] = a
        if k and (not items or items[0]["pos"] != a):      # clip opens inside the previous item
            items.insert(0, {"pos": a, "type": S[-1]["type"] if S else "news", "cont": True})
        S += items
        raw.append({"win": k, "out": out, "finish": fin, "usage": use, "secs": round(secs, 1), "items": len(items)})
    U = [dict(x, ci=WCH[x["pos"]], start=True) for x in S]
    cuts = [i for i, u in enumerate(U) if i and not u.get("cont")]
    def ctx_of(i):
        p = U[i]["pos"]; return " ".join(WORDS[max(0, p - VW):p]), " ".join(WORDS[p:p + VW])
    qstat["not_found_examples"] = nf_examples
first_pass = [u["ci"] for i, u in enumerate(U) if i == 0 or (u["start"] and not u.get("cont"))]
# ---------------- verify
def job(k_i):
    k, i = k_i; bef, aft = ctx_of(i)
    if MOCK: return i, "NEW", "NEW", "stop", {}
    a, fin, use, s = chat(Q.format(before=bef, after=aft), PORTS[(k + salt) % len(PORTS)], 5)
    return i, "SAME" if re.search(r"\bSAME\b", a, re.I) else "NEW", a, fin, use
t1 = time.time(); same, vraw = set(), []
with cf.ThreadPoolExecutor(NP * 4) as ex:
    for i, v, a, fin, use in ex.map(job, enumerate(cuts)):
        vraw.append({"i": i, "v": v, "a": a, "finish": fin, "usage": use})
        if v == "SAME": same.add(i)
for i in same: U[i]["start"] = False; U[i]["merged"] = True
live = [i for i, u in enumerate(U) if i == 0 or (u["start"] and not u.get("cont"))]
for n in range(1, len(live)):                         # back-to-back ads merged
    i, j = live[n - 1], live[n]
    if U[j]["type"] == "ad" and U[i]["type"] == "ad": U[j]["start"] = False; U[j]["ad_merged"] = True
t_ver = time.time() - t1
starts = [u["ci"] for i, u in enumerate(U) if i == 0 or (u["start"] and not u.get("cont"))]
typ = [u["type"] for i, u in enumerate(U) if i == 0 or (u["start"] and not u.get("cont"))]
start_words = [u["pos"] for i, u in enumerate(U) if "pos" in u and (i == 0 or (u["start"] and not u.get("cont")))]
tok = {k: sum((x["usage"] or {}).get(k, 0) for x in raw) + sum((x["usage"] or {}).get(k, 0) for x in vraw) for k in ("prompt_tokens", "completion_tokens")}
R = {"lang": LANG, "arm": ARM, "mock": MOCK, "clips": len(WINS), "split_s": round(t_split, 1), "verify_s": round(t_ver, 1),
     "cuts_checked": len(cuts), "same": len(same), "story_start_chunks": starts, "first_pass_chunks": first_pass,
     "story_types": typ, "start_words": start_words, "tokens": tok, "quotes": qstat,
     "errors": sum(str(x["finish"]).startswith("error") for x in raw) + sum(str(x["finish"]).startswith("error") for x in vraw),
     "finish": sorted({str(x["finish"]) for x in raw}), "raw": raw, "verify": vraw}
os.makedirs(f"{B}/seg11", exist_ok=True)
json.dump(R, open(f"{B}/seg11/{LANG}_{ARM}{'_mock' if MOCK else ''}.json", "w"), ensure_ascii=False)
print(f"{LANG:9} {ARM:15} clips {len(WINS):2} stories {len(starts):4} (first pass {len(first_pass)}; ad {typ.count('ad')}, other "
      f"{typ.count('other')}) split {t_split:5.0f} s verify {t_ver:4.0f} s ({len(cuts)} cuts, {len(same)} SAME) tokens {tok} "
      f"errors {R['errors']} finish {R['finish']} quotes {({k: v for k, v in qstat.items() if k != 'not_found_examples'})}", flush=True)
