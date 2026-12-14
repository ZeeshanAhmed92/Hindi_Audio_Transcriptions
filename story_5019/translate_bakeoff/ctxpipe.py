"""Context line for every news story of the 14 Nov clip stories (user 2026-11-16: "first make backup of current stories
then go ahead with your recommended changes ... if we dont have confidence on context lines then i will replace with
current stories ... calculate the time"). Backup: clips_nov14/stories_backup_2026-11-16_before_context.
One Gemma 4 12B call per news story = the production tag call (tone + category) PLUS a context line
"Place | Event | Names" written from: the story, the end of the story just before it and the start of the one just after
it on the same channel, and up to 4 stories on OTHER channels that started 60 min before .. 5 min after it with story-vector
cosine >= TWIN (what a live pipeline would already have). The stories themselves are NOT changed.
   python ctxpipe.py run <port,port> [workers]       -> clips_nov14/stories/ctx/<slot>.json (resumable) + ctx_timing.json
   python ctxpipe.py sample <port> <story id> ...    (prints the prompt size and the answer, writes nothing)"""
import concurrent.futures as cf, datetime, json, os, re, sys, threading, time
import numpy as np, requests
B = os.path.dirname(os.path.abspath(__file__)); S = f"{B}/clips_nov14/stories"; IX = f"{S}/index"; OUT = f"{S}/ctx"
sys.path.insert(0, "/home/mediaplanet/.cache/five_min_cards/sentq"); import cardsearch as cs
TWIN, TWIN_N, NB_W, TW_W, STORY_W = 0.72, 4, 60, 60, 350
CATS = ["politics", "government & policy", "crime & law", "business & economy", "international", "sports", "entertainment",
        "health", "science & technology", "weather & disaster", "religion & culture", "society", "education", "other"]
CQ = ("Below is one news story from an Indian TV news channel (English translation; the speech recognition and translation can "
      "have errors). After it come the end of the story just before it and the start of the story just after it on the same "
      "channel, and stories on other channels at about the same time that may or may not be the same news.\n\n"
      "STORY ({channel}, {time}):\n{text}\n\nJUST BEFORE IT, SAME CHANNEL:\n{before}\n\nJUST AFTER IT, SAME CHANNEL:\n{after}\n\n"
      "OTHER CHANNELS, SAME TIME:\n{others}\n\n"
      "Answer in exactly three lines:\n"
      "Tone: positive (achievement, development, relief, success, celebration, help or good news for people), negative (crime, "
      "violence, accident, disaster, death, conflict, attack or allegation, scandal, loss, hardship) or neutral (factual or "
      "procedural update, announcement, schedule, statement without a clear good or bad turn, mixed)\n"
      "Category: one of " + ", ".join(CATS) + "\n"
      "Context: Place: <city or district, state or country the STORY is about> | Event: <the wider event or issue it is part "
      "of, for example an election, a court case, a disaster, a festival, a war, a tournament> | Names: <main parties, "
      "organisations and people>\n\n"
      "The Context line is for search: it must name what the STORY is about even where the story itself leaves it unsaid. Use "
      "the STORY first. Use the other text only when it is clearly the same news or the same programme segment. Use general "
      "knowledge only for plain facts such as the state a party, leader or city belongs to. Write - for any part you are not "
      "sure of; never guess. At most 35 words.")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load():
    """news stories in broadcast order per slot, neighbours, and same-time stories on other channels"""
    meta = json.load(open(f"{IX}/meta.json", encoding="utf-8")); pas = json.load(open(f"{IX}/passages.json", encoding="utf-8"))
    V = np.load(f"{IX}/vecs.npz"); pst = np.array([p[0] for p in pas])
    news = [i for i, m in enumerate(meta) if m["type"] == "news" and m["text"].strip()]
    sv = {}
    for k in cs.SPEC:
        acc = np.zeros((len(meta), V[k].shape[1]), np.float32); np.add.at(acc, pst, V[k])
        sv[k] = acc[news] / np.maximum(np.linalg.norm(acc[news], axis=1, keepdims=True), 1e-12)
    t = np.array([datetime.datetime.fromisoformat(meta[i]["start"]).timestamp() / 60 for i in news])
    ch = np.array([meta[i]["channel"] for i in news]); twins = {}
    for b0 in range(0, len(news), 512):
        sim = sum(sv[k][b0:b0 + 512] @ sv[k].T for k in cs.SPEC) / len(cs.SPEC)
        for r in range(sim.shape[0]):
            a = b0 + r; d = t - t[a]
            ok = (ch != ch[a]) & (d >= -60) & (d <= 5) & (sim[r] >= TWIN)
            js = np.where(ok)[0]; js = js[np.argsort(-sim[r][js])][:TWIN_N]
            twins[news[a]] = [(news[j], round(float(sim[r][j]), 3)) for j in js]
    by_slot = {}
    for i, m in enumerate(meta): by_slot.setdefault(m["slot"], []).append(i)
    nb = {}
    for sl, L in by_slot.items():
        L = [i for i in L if meta[i]["type"] != "ad" and meta[i]["text"].strip()]
        for p, i in enumerate(L):
            nb[i] = (L[p - 1] if p > 0 else None, L[p + 1] if p + 1 < len(L) else None)
    return meta, news, twins, nb


def prompt(meta, i, twins, nb):
    m = meta[i]; w = m["text"].split()
    text = " ".join(w[:STORY_W]) + (" ..." if len(w) > STORY_W else "")
    p, n = nb.get(i, (None, None))
    before = ("... " + " ".join(meta[p]["text"].split()[-NB_W:])) if p is not None else "(none)"
    after = (" ".join(meta[n]["text"].split()[:NB_W]) + " ...") if n is not None else "(none)"
    oth = "\n".join(f"- {meta[j]['channel_name']} ({meta[j]['start'][11:16]}): " + " ".join(meta[j]["text"].split()[:TW_W]) + " ..."
                    for j, _ in twins.get(i, [])) or "(none)"
    return CQ.format(channel=m["channel_name"], time=m["start"], text=text, before=before, after=after, others=oth)


def ask(port, content):
    for attempt in range(4):
        try:
            r = requests.post(f"http://127.0.0.1:{port}/v1/chat/completions", timeout=1800, json={
                "messages": [{"role": "user", "content": content}], "temperature": 0, "top_k": 1, "max_tokens": 100,
                "chat_template_kwargs": {"enable_thinking": False}}).json()
            if "choices" in r:
                u = r.get("usage", {}); return r["choices"][0]["message"]["content"] or "", u.get("prompt_tokens", 0), u.get("completion_tokens", 0)
        except Exception as e:
            err = str(e)[:200]
        time.sleep(5 * (attempt + 1))
    return "", 0, 0


def parse(a):
    out = {"raw": a.strip()[:400]}
    for line in a.splitlines():
        line = line.strip().strip("*").strip()
        low = line.lower()
        if low.startswith("tone:"): out["tone"] = next((x for x in ("positive", "negative", "neutral") if x in low), None)
        elif low.startswith("category:"): out["category"] = next((c for c in CATS if c in low), None)
        elif low.startswith("context:"):
            parts = {}
            for seg in line.split(":", 1)[1].split("|"):
                if ":" in seg:
                    k, v = seg.split(":", 1); parts[k.strip().lower()] = v.strip().strip(".").strip()
            out["parts"] = parts
            keep = [parts.get(k, "") for k in ("place", "event", "names")]
            out["context"] = " · ".join(v for v in keep if v and v not in ("-", "—", "none", "unknown", "n/a"))
    return out


def run(ports, workers):
    os.makedirs(OUT, exist_ok=True)
    meta, news, twins, nb = load()
    done = set()
    for f in os.listdir(OUT):
        if f.endswith(".json"): done |= set(json.load(open(f"{OUT}/{f}"))["ctx"])
    by_slot = {}
    for i in news:
        if meta[i]["id"] not in done: by_slot.setdefault(meta[i]["slot"], []).append(i)
    todo = sum(len(v) for v in by_slot.values())
    log(f"{len(news)} news stories, {todo} to do in {len(by_slot)} slots; with a same-time twin: "
        f"{sum(1 for i in news if twins.get(i))}; workers {workers} on {ports}")
    lock = threading.Lock(); stats = {"n": 0, "pt": 0, "ct": 0}; t0 = time.time(); k = [0]

    def one(i):
        with lock: k[0] += 1; port = ports[k[0] % len(ports)]
        a, pt, ct = ask(port, prompt(meta, i, twins, nb))
        r = parse(a); r["twins"] = [[meta[j]["id"], s] for j, s in twins.get(i, [])]
        with lock:
            stats["n"] += 1; stats["pt"] += pt; stats["ct"] += ct
            if stats["n"] % 250 == 0:
                el = time.time() - t0
                log(f"{stats['n']}/{todo} {stats['n'] / el:.2f} stories/s, prompt {stats['pt'] / stats['n']:.0f} tok, "
                    f"answer {stats['ct'] / stats['n']:.0f} tok, ETA {(todo - stats['n']) / (stats['n'] / el) / 60:.0f} min")
        return i, r

    with cf.ThreadPoolExecutor(workers) as ex:
        for sl, L in by_slot.items():
            res = dict(ex.map(one, L))
            old = json.load(open(f"{OUT}/{sl}.json"))["ctx"] if os.path.exists(f"{OUT}/{sl}.json") else {}
            old.update({meta[i]["id"]: r for i, r in res.items()})
            tmp = f"{OUT}/{sl}.json.tmp"; json.dump({"slot": sl, "ctx": old}, open(tmp, "w"), ensure_ascii=False); os.replace(tmp, f"{OUT}/{sl}.json")
    wall = time.time() - t0
    tim = {"stories": stats["n"], "wall_s": round(wall, 1), "stories_per_s": round(stats["n"] / max(wall, 1e-9), 3),
           "prompt_tok_mean": round(stats["pt"] / max(1, stats["n"])), "answer_tok_mean": round(stats["ct"] / max(1, stats["n"])),
           "workers": workers, "ports": ports}
    json.dump(tim, open(f"{S}/ctx_timing.json", "w")); log("done", tim)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run([int(p) for p in sys.argv[2].split(",")], int(sys.argv[3]) if len(sys.argv) > 3 else 32)
    elif sys.argv[1] == "sample":
        port = int(sys.argv[2]); meta, news, twins, nb = load(); idx = {m["id"]: i for i, m in enumerate(meta)}
        for sid in sys.argv[3:]:
            i = idx[sid]; p = prompt(meta, i, twins, nb); t = time.time(); a, pt, ct = ask(port, p)
            print(f"\n=== {sid} {meta[i]['channel_name']} | twins {len(twins.get(i, []))} | prompt {pt} tok, answer {ct} tok, "
                  f"{time.time() - t:.1f} s\nSTORY: {meta[i]['text'][:160]}\nANSWER:\n{a.strip()}\nPARSED: {parse(a).get('context')}")
