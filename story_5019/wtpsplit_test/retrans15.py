"""Re-translate the looped English (user 2026-11-28 "fix the repeat loop"). Units = 14 Nov chunks whose Sarvam English
hit the length limit or holds a translator loop (loops15: a phrase back to back 4+ times beyond the source) AND is used
in a live story, plus 31B re-translated edge pieces with a loop. Same model (Sarvam-Translate Q8_0), same prompt, greedy,
same token limit; only llama.cpp's DRY sampler is added (it penalises repeating a sequence already written), then
a stronger DRY + repeat penalty for what still loops. A unit that loops after both keeps its old English with the
repeats removed (the phrase once). Every output is checked by the same rule.
   python retrans15.py units            -> list
   python retrans15.py run <port>       -> s15/retrans.json"""
import json, os, sys, time, collections, re, requests
import concurrent.futures as cf
W = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, W)
from loops15 import run as reps, TOK
from align15 import align, seg_data
BK = os.path.expanduser("~/.cache/translate_bakeoff"); C = f"{BK}/clips_nov14"; LIVE = f"{BK}/clips_nov14/stories/index_ctx_31b_ctx"


def looped(en, src, finish=None):
    k = reps(en, 30)[0]; ks = reps(src, 30)[0]
    return (finish == "length" or (k >= 4 and k > 2 * ks + 1) or len(en.split()) > 4 * len(src.split()) + 40)


def accept(en, src, fin):
    """a new translation is kept when it ends by itself, has no loop and is not much longer than the source (<= 2.2x its
    words for a source of 10+ words: longer = the translator repeated itself or added a note about the text)."""
    n = len(src.split())
    return bool(en) and fin == "stop" and not looped(en, src, fin) and (n < 10 or len(en.split()) <= 2.2 * n)


def collapse(en):
    """remove back-to-back repeats of one phrase (keep it once), longest runs first, until no 4+ run is left."""
    for _ in range(50):
        k, n, i = reps(en, 30)
        if k < 4: break
        spans = [(m.start(), m.end()) for m in TOK.finditer(en)]
        a, b = spans[i + n - 1][1], spans[i + k * n - 1][1]       # keep the first copy, drop the k-1 after it
        en = (en[:a] + en[b:]).strip()
    return " ".join(en.split())


def units():
    meta = json.load(open(f"{LIVE}/meta.json")); EN, TM = seg_data()
    SRC, FIN = {}, {}
    for l in open(f"{C}/asr.jsonl"):
        d = json.loads(l)
        if d.get("ok"):
            for i, g in enumerate(d["segments"]): SRC[d["slot"] * 10000 + d["piece"] * 100 + i] = " ".join(g["text"].split())
    for l in open(f"{C}/trans.jsonl"):
        for g in json.loads(l)["segs"]: FIN[g["seg"]] = g.get("finish")
    U, used = {}, collections.defaultdict(list)
    for m in meta:
        for g, a, b, how in align(m, EN):
            used[g].append((m["id"], how, m["text"][a:b]))
    for g, L in used.items():
        if FIN.get(g) in (None, "source"): continue
        if any(how != "rest" for _, how, _ in L) and looped(EN.get(g, ""), SRC.get(g, ""), FIN.get(g)):
            U[f"chunk:{g}"] = {"seg": g, "src": SRC.get(g, ""), "old": EN.get(g, ""), "finish": FIN.get(g), "stories": [s for s, h, _ in L if h != "rest"]}
    SEGD = {int(f[:-5]): json.load(open(f"{W}/s14/seg/{f}")) for f in os.listdir(f"{W}/s14/seg") if f.endswith(".json")}
    for m in meta:                                            # 31B edge pieces (re-translated alone, text = the "rest" part)
        if m["slot"] not in SEGD: continue
        P = align(m, EN)
        for g, a, b, how in (P[0], P[-1]) if P else ():
            if how != "rest": continue
            r = SEGD[m["slot"]]; st = r["story_starts"] + [len(r["units"])]; k = int(m["id"].split("_")[1]) - 1
            src = " ".join(u["text"] for u in r["units"][st[k]:st[k + 1]] if u["seg"] == g)
            old = " ".join(m["text"][a:b].split())
            if src and looped(old, src) and reps(old, 30)[0] >= 4:
                U[f"piece:{m['id']}:{g}"] = {"seg": g, "src": src, "old": old, "finish": None, "stories": [m["id"]]}
    return U


TRIES = [{"dry_multiplier": 0.8, "dry_base": 1.75, "dry_allowed_length": 2},
         {"dry_multiplier": 1.5, "dry_base": 1.75, "dry_allowed_length": 2, "repeat_penalty": 1.15}]


def translate(port, src, extra):
    body = {"messages": [{"role": "system", "content": "Translate the text below to English."}, {"role": "user", "content": src}],
            "temperature": 0, "top_k": 1, "max_tokens": 4 * len(src.split()) + 200, "chat_template_kwargs": {"enable_thinking": False}, **extra}
    for attempt in range(4):
        try:
            r = requests.post(f"http://127.0.0.1:{port}/v1/chat/completions", json=body, timeout=900).json()
            if "choices" in r: return (r["choices"][0]["message"]["content"] or "").strip(), r["choices"][0].get("finish_reason")
        except Exception:
            pass
        time.sleep(3 * (attempt + 1))
    return "", "error"


if __name__ == "__main__":
    U = units()
    if sys.argv[1] == "units":
        c = collections.Counter(k.split(":")[0] for k in U); print(len(U), dict(c), "stories", len({s for u in U.values() for s in u["stories"]}))
        for k, u in list(U.items())[:3]: print(k, u["finish"], len(u["src"].split()), "src words ->", len(u["old"].split()), "old words")
        sys.exit()
    port = int(sys.argv[2]); t0 = time.time()
    only = set(sys.argv[3:])                                  # re-run only these units, keep the others' results
    out = json.load(open(f"{W}/s15/retrans.json")) if only else {}
    if only: U = {k: v for k, v in U.items() if k in only}

    def one(kv):
        k, u = kv; tried, ok = [], []
        for i, extra in enumerate(TRIES):
            en, fin = translate(port, u["src"], extra); en = " ".join(en.replace("**", "").split())
            tried.append({"try": i + 1, "finish": fin, "words": len(en.split()), "reps": reps(en, 30)[0]})
            if accept(en, u["src"], fin): return k, {**u, "new": en, "how": f"retranslated (try {i + 1})", "tries": tried}
            if en and fin == "stop" and not looped(en, u["src"], fin): ok.append((len(en.split()), i + 1, en))
        if ok:                                                # every try long but none loops: the shortest one
            n, i, en = min(ok); return k, {**u, "new": en, "how": f"retranslated (try {i}, long)", "tries": tried}
        return k, {**u, "new": collapse(u["old"]), "how": "repeats removed", "tries": tried}
    with cf.ThreadPoolExecutor(4) as ex:
        for n, (k, r) in enumerate(ex.map(one, U.items())):
            out[k] = r
            if n % 10 == 0: print(f"{time.strftime('%T')} {n + 1}/{len(U)} {time.time() - t0:.0f} s", flush=True)
    json.dump(out, open(f"{W}/s15/retrans.json", "w"), ensure_ascii=False, indent=1)
    print("done", dict(collections.Counter(r["how"] for r in out.values())), f"{time.time() - t0:.0f} s")
