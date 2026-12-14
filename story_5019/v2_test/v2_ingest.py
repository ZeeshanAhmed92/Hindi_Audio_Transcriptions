"""v2 ingest for the 14 Nov stories (user 2026-11-24: developer spec "Part A", "do all now"). Reads the live story files
(clips_nov14/stories/split + tags + ctx, asr.jsonl, trans.jsonl), never changes them, writes ~/.cache/v2_test/ingest/.

  teaser    every 'other' item -> Gemma 12B: is it a headline / teaser / preview of a news story? NEWS -> becomes news
  resplit   every news item with > LONG (20) sentences -> the same split prompt (storypipe.HEAD) on its own sentences,
            then the same NEW/SAME second pass (storypipe.VQ) on each new cut -> parts (ids <story id>.<k>)
  ctx       every news story (incl. teasers and parts) -> one 12B call with the ORIGINAL ASR text + the English (spec A2)
            and the 6-line answer of spec A3: Tone, Category, Summary, Themes, Entities, Context (natural sentence)
  assemble  -> ingest/stories_v2.json (one list, ads kept but marked), the input of v2_index.py
  sample <port> <story id> ...   prints prompts and answers, writes nothing

  python v2_ingest.py <step> <port,port,...> [workers]
Clip carry-over (spec A1.1) is already live: every clip is split with the last 2 segments of the previous clip in front,
and stories that run over a clip edge are joined (clippipe.py) -- nothing new here."""
import collections, concurrent.futures as cf, datetime, json, os, re, sys, threading, time
sys.path.insert(0, "/home/mediaplanet/.cache/translate_bakeoff"); import storypipe as sp
B = "/home/mediaplanet/.cache/translate_bakeoff/clips_nov14"; S = f"{B}/stories"
O = "/home/mediaplanet/.cache/v2_test/ingest"; os.makedirs(O, exist_ok=True)
LONG = 20
MIN_PART = 3
sp.LOG = open(f"{O}/ingest.log", "a"); log = sp.log
CATS = ["politics", "government & policy", "crime & law", "business & economy", "international", "sports", "entertainment",
        "health", "science & technology", "weather & disaster", "religion & culture", "society", "education", "other"]

TEASER = ("Below is one short item from an Indian TV news channel (English translation; the speech recognition and translation "
          "can have errors).\n\nITEM:\n{text}\n\nIs this item NEWS -- a news headline, a teaser or preview of a news story "
          "(for example an anchor announcing what is coming up, or one line summing up a story), or a short news report -- or "
          "OTHER -- greetings, a programme opening or closing, a break announcement, music, or filler that names no news "
          "event? Answer with one word: NEWS or OTHER.")

# fixed instructions FIRST, the story after: llama-server reuses the shared prefix across stories (prompt cache)
CTX2 = ("You will get one news story from an Indian TV news channel: the original speech recognition (ASR) text and its English "
        "translation (both can have errors). After it come the end of the story just before it and the start of the story "
        "just after it on the same channel, and stories on other channels at about the same time that may or may not be the "
        "same news.\n\n"
        "Use the original ASR text to catch translation errors (for example negated or flipped verbs, or wrong homophones), "
        "and use OTHER CHANNELS, SAME TIME to correct likely ASR misspellings of proper names only when the real name is "
        "certain.\n\nAnswer in exactly six lines:\n"
        "Tone: positive, negative, or neutral\n"
        "Category: one of " + ", ".join(CATS) + "\n"
        "Summary: 2 clear, natural English sentences stating what happened, who did what, and why. Fix broken translation "
        "grammar/idioms using the original ASR without inventing facts.\n"
        "Themes: 3-6 comma-separated broader issues, concepts, or implied topics a researcher might search for even if those "
        "exact words are not spoken (e.g., youth unemployment, voter deletion row, food inflation, infrastructure collapse).\n"
        "Entities: comma-separated normalized people, parties, places (with state/country), and events/tournaments. Fix "
        "obvious ASR name errors if surrounding text or other channels make the real name certain (otherwise write both).\n"
        "Context: 1 short natural English sentence linking this story to the wider event or ongoing controversy it belongs to "
        "(omit unknown parts; never write dashes or pipe syntax).\n\n"
        "STORY ({channel}, {time}):\n{asr}English translation: {text}\n\nJUST BEFORE IT, SAME CHANNEL:\n{before}\n\n"
        "JUST AFTER IT, SAME CHANNEL:\n{after}\n\nOTHER CHANNELS, SAME TIME:\n{others}\n\nNow answer in exactly six lines.")
STORY_W, ASR_W, NB_W, TW_W, TW_N, TWIN = 300, 220, 45, 45, 3, 0.72


def jdump(p, x): tmp = p + ".tmp"; json.dump(x, open(tmp, "w"), ensure_ascii=False); os.replace(tmp, p)
def jload(p, d=None):
    try: return json.load(open(p))
    except Exception: return d


def load():
    """stories in broadcast order (all slots), per-segment English sentences, ASR text and air times"""
    EN, ASR, SEGT = {}, {}, {}
    for l in open(f"{B}/trans.jsonl"):
        d = json.loads(l)
        for s in d["segs"]: EN[s["seg"]] = s.get("en", "") or ""
    air = {}
    for f in os.listdir(f"{S}/split"):
        if f.endswith(".json"): d = json.load(open(f"{S}/split/{f}")); air[int(d["slot"])] = d["air"]
    for l in open(f"{B}/asr.jsonl"):
        d = json.loads(l); sl, pc = int(d["slot"]), int(d["piece"])
        a0 = datetime.datetime.fromisoformat(air[sl]) if sl in air else None
        for j, s in enumerate(d.get("segments") or []):
            g = sl * 10000 + pc * 100 + j; ASR[g] = s.get("text") or ""
            if a0: SEGT[g] = (a0 + datetime.timedelta(seconds=pc * 300 + float(s["start"])), a0 + datetime.timedelta(seconds=pc * 300 + float(s["end"])), pc * 300 + float(s["start"]), pc * 300 + float(s["end"]))
    stories = []
    for f in sorted(os.listdir(f"{S}/split")):
        if not f.endswith(".json"): continue
        d = json.load(open(f"{S}/split/{f}"))
        tags = (jload(f"{S}/tags/{f}", {}) or {}).get("tags", {})
        ctx = (jload(f"{S}/ctx/{f}", {}) or {}).get("ctx", {})
        for x in d["stories"]:
            t = tags.get(x["id"]) or {}
            stories.append({**x, "slot": d["slot"], "channel": d["channel"], "channel_name": d["channel_name"], "lang": d["lang"],
                            "tone": t.get("tone"), "category": t.get("category"),
                            "context_v1": (ctx.get(x["id"]) or {}).get("context") or ""})
    return stories, EN, ASR, SEGT


def sents_of(x, EN):
    """the story's sentences with the segment each comes from (story text = its segments' sentences, maybe a sub-run)"""
    want = sp.sentences(x["text"]); out, k = [], 0
    pool = [(g, s) for g in x["segs"] for s in sp.sentences(EN.get(g, ""))]
    for g, s in pool:
        if k < len(want) and s == want[k]: out.append((g, s)); k += 1
    if k < len(want):                                   # fall back: spread the sentences over the segments in order
        out = [(x["segs"][min(len(x["segs"]) - 1, i * len(x["segs"]) // max(1, len(want)))], s) for i, s in enumerate(want)]
    return out


def asr_of(x, ASR):
    t = " ".join(ASR.get(g, "") for g in x["segs"]).split()
    return " ".join(t[:ASR_W]) + (" ..." if len(t) > ASR_W else "")


def pool_run(fn, items, ports, workers, out_path, key):
    done = jload(out_path, {}) or {}; todo = [x for x in items if key(x) not in done]; lock = threading.Lock(); t0 = time.time(); n = [0]
    log(f"{fn.__name__}: {len(todo)} to do, {len(done)} done")
    def one(ix):
        i, x = ix; r = fn(x, ports[i % len(ports)])
        with lock:
            done[key(x)] = r; n[0] += 1
            if n[0] % 50 == 0 or n[0] == len(todo):
                jdump(out_path, done); el = time.time() - t0
                log(f"{fn.__name__} {n[0]}/{len(todo)} {n[0] / el:.2f}/s ETA {(len(todo) - n[0]) / max(n[0] / el, 1e-9) / 60:.0f} min")
    with cf.ThreadPoolExecutor(workers) as ex: list(ex.map(one, enumerate(todo)))
    jdump(out_path, done); return done


def teaser_one(x, port):
    a = sp.chat(port, [{"role": "user", "content": TEASER.format(text=" ".join(x["text"].split()[:200]))}], 4)[0]
    return "news" if re.search(r"\bNEWS\b", a, re.I) else "other"


def resplit_one(x, port):
    """the live split prompt + second pass on one long news item -> list of parts [(first sentence index, type)]"""
    SS = x["_sents"]; segt = x["_segt"]
    body = "\n".join(f"[{i + 1}] {segt.get(g, ('', ''))[0].strftime('%H:%M:%S') if g in segt else '00:00:00'} | {s}" for i, (g, s) in enumerate(SS))
    out, _ = sp.chat(port, [{"role": "user", "content": sp.HEAD + body}], 1500)
    start, typ, rep = sp.label(len(SS), out)
    for i in range(1, len(SS)):
        if not start[i]: continue
        before = [s for _, s in SS[max(0, i - 3): i]]; after = [s for _, s in SS[i:i + 4]]
        a = sp.chat(port, [{"role": "user", "content": sp.VQ.format(before="\n".join(before), after="\n".join(after))}], 5)[0]
        if re.search(r"\bSAME\b", a, re.I): start[i] = False
    parts = [[i, typ[i]] for i in range(len(SS)) if start[i]]
    return {"parts": parts, "rep": rep}


def ctx_prompt(x, nb, twins, ASR):
    w = x["text"].split(); text = " ".join(w[:STORY_W]) + (" ..." if len(w) > STORY_W else "")
    asr = "" if x["lang"] == "english" else f"Original ASR ({x['lang']}): {asr_of(x, ASR)}\n"
    p, n = nb.get(x["id"], (None, None))
    before = ("... " + " ".join(p["text"].split()[-NB_W:])) if p else "(none)"
    after = (" ".join(n["text"].split()[:NB_W]) + " ...") if n else "(none)"
    oth = "\n".join(f"- {y['channel_name']} ({y['start'][11:16]}): " + " ".join(y["text"].split()[:TW_W]) + " ..." for y in twins.get(x["id"], [])) or "(none)"
    return CTX2.format(channel=x["channel_name"], time=x["start"], asr=asr, text=text, before=before, after=after, others=oth)


def parse_ctx(a):
    out = {"raw": a.strip()[:1200]}
    for line in a.splitlines():
        line = line.strip().strip("*").strip(); low = line.lower()
        for k in ("tone", "category", "summary", "themes", "entities", "context"):
            if low.startswith(k + ":"):
                v = line.split(":", 1)[1].strip().strip("*").strip()
                if k == "tone": v = next((t for t in ("positive", "negative", "neutral") if t in v.lower()), None)
                if k == "category": v = next((c for c in CATS if c in v.lower()), None)
                out[k] = v
    return out


def build_v2(stories, EN, SEGT, teasers, resplits):
    """apply teaser + resplit results -> story list v2 (ids kept unless split)"""
    out = []
    for x in stories:
        x = dict(x); x["v2_from"] = "same"
        if x["type"] == "other" and teasers.get(x["id"]) == "news": x["type"] = "news"; x["v2_from"] = "teaser"
        r = resplits.get(x["id"])
        if x["type"] == "news" and r and len(r["parts"]) > 1:
            SS = sents_of(x, EN)
            # a part keeps the story's type unless the split calls it an ad; parts under MIN_PART sentences join the one
            # before (2026-11-24 dry run: E4B cut one long match discussion into 16 'other' pieces)
            P = []
            for a, ty in r["parts"]:
                ty = "ad" if ty == "ad" else x["type"]
                if P and a - P[-1][0] < MIN_PART: continue        # the part before is too short: it runs on
                P.append([a, ty])
            if P and len(SS) - P[-1][0] < MIN_PART and len(P) > 1: P.pop()
            r = {"parts": P}
            if len(P) < 2: out.append(x); continue
            bounds = [p[0] for p in P] + [len(SS)]
            for k, (a, b) in enumerate(zip(bounds, bounds[1:])):
                run = SS[a:b]; segs = sorted({g for g, _ in run}, key=x["segs"].index) if run else x["segs"][:1]
                t0, t1 = SEGT.get(segs[0]), SEGT.get(segs[-1])
                out.append({**x, "id": f"{x['id']}.{k + 1}", "type": r["parts"][k][1], "text": " ".join(s for _, s in run),
                            "segs": segs, "n_sent": len(run), "v2_from": "split",
                            "start": t0[0].strftime("%Y-%m-%d %H:%M:%S") if t0 else x["start"], "end": t1[1].strftime("%Y-%m-%d %H:%M:%S") if t1 else x["end"],
                            "start_sec": round(t0[2], 2) if t0 else x["start_sec"], "end_sec": round(t1[3], 2) if t1 else x["end_sec"]})
        else:
            out.append(x)
    return out


def neighbours_twins(st2):
    """same-channel neighbours (ads skipped) and other-channel stories -60..+5 min with similar text (story vectors of the
    live index where the story is unchanged; split / teaser stories reuse their parent's vector)"""
    import numpy as np
    sys.path.insert(0, "/home/mediaplanet/.cache/five_min_cards/sentq"); import cardsearch as cs
    D = f"{S}/index_ctx"; meta = json.load(open(f"{D}/meta.json")); pas = json.load(open(f"{D}/passages.json")); V = np.load(f"{D}/vecs.npz")
    pst = np.array([p[0] for p in pas]); idx = {m["id"]: i for i, m in enumerate(meta)}
    sv = {}
    for k in cs.SPEC:
        acc = np.zeros((len(meta), V[k].shape[1]), np.float32); np.add.at(acc, pst, V[k])
        sv[k] = acc / np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-12)
    news = [x for x in st2 if x["type"] == "news" and x["text"].strip()]
    vi = np.array([idx.get(x["id"].split(".")[0], 0) for x in news])
    t = np.array([datetime.datetime.fromisoformat(x["start"]).timestamp() / 60 for x in news]); ch = np.array([x["channel"] for x in news])
    twins = {}
    for b0 in range(0, len(news), 512):
        sim = sum(sv[k][vi[b0:b0 + 512]] @ sv[k][vi].T for k in cs.SPEC) / len(cs.SPEC)
        for r in range(sim.shape[0]):
            a = b0 + r; d = t - t[a]; ok = (ch != ch[a]) & (d >= -60) & (d <= 5) & (sim[r] >= TWIN) & (vi != vi[a])
            js = np.where(ok)[0]; js = js[np.argsort(-sim[r][js])][:TW_N]; twins[news[a]["id"]] = [news[j] for j in js]
    nb, by = {}, collections.defaultdict(list)
    for x in st2: by[x["slot"]].append(x)
    for L in by.values():
        L = [x for x in L if x["type"] != "ad" and x["text"].strip()]
        for p, x in enumerate(L): nb[x["id"]] = (L[p - 1] if p else None, L[p + 1] if p + 1 < len(L) else None)
    return nb, twins


def main():
    step = sys.argv[1]
    if step == "sample":
        port = sys.argv[2]; ids = sys.argv[3:]
        stories, EN, ASR, SEGT = load(); by = {x["id"]: x for x in stories}
        nb, twins = neighbours_twins(stories)
        for i in ids:
            x = by[i]
            if x["type"] == "other": print("TEASER", i, teaser_one(x, port))
            elif len(sp.sentences(x["text"])) > LONG:
                x["_sents"], x["_segt"] = sents_of(x, EN), SEGT; print("RESPLIT", i, resplit_one(x, port))
            p = ctx_prompt(x, nb, twins, ASR); t = time.time(); a = sp.chat(port, [{"role": "user", "content": p}], 300)[0]
            print(f"\n=== {i} {x['channel_name']} ({len(p.split())} words in prompt, {time.time() - t:.1f} s)\n{a}\n-> {parse_ctx(a)}")
        return
    ports = sys.argv[2].split(","); workers = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    stories, EN, ASR, SEGT = load()
    if step == "teaser":
        pool_run(teaser_one, [x for x in stories if x["type"] == "other" and x["text"].strip()], ports, workers, f"{O}/teaser.json", lambda x: x["id"])
    elif step == "resplit":
        L = [x for x in stories if x["type"] == "news" and len(sp.sentences(x["text"])) > LONG]
        for x in L: x["_sents"], x["_segt"] = sents_of(x, EN), SEGT
        pool_run(resplit_one, L, ports, workers, f"{O}/resplit.json", lambda x: x["id"])
    elif step == "ctx":
        st2 = build_v2(stories, EN, SEGT, jload(f"{O}/teaser.json", {}), jload(f"{O}/resplit.json", {}))
        nb, twins = neighbours_twins(st2)
        def ctx_one(x, port):
            a = sp.chat(port, [{"role": "user", "content": ctx_prompt(x, nb, twins, ASR)}], 300)[0]; return parse_ctx(a)
        ctx_one.__name__ = "ctx"
        pool_run(ctx_one, [x for x in st2 if x["type"] == "news" and x["text"].strip()], ports, workers, f"{O}/ctx2.json", lambda x: x["id"])
    elif step == "assemble":
        st2 = build_v2(stories, EN, SEGT, jload(f"{O}/teaser.json", {}), jload(f"{O}/resplit.json", {}))
        C = jload(f"{O}/ctx2.json", {})
        for x in st2:
            c = C.get(x["id"]) or {}
            x["asr_text"] = " ".join(ASR.get(g, "") for g in x["segs"])
            for k in ("summary", "themes", "entities"): x[k] = c.get(k) or ""
            x["context"] = c.get("context") or ""
            x["tone"] = c.get("tone") or x.get("tone"); x["category"] = c.get("category") or x.get("category")
        jdump(f"{O}/stories_v2.json", st2)
        c = collections.Counter(x["v2_from"] for x in st2)
        log(f"assemble: {len(st2)} stories ({dict(c)}), news {sum(x['type'] == 'news' for x in st2)}, with summary {sum(bool(x['summary']) for x in st2)}")


if __name__ == "__main__":
    main()
