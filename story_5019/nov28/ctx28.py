"""28 Nov run (copy of wtpsplit_test/ctx31.py, prompt / parser / twin rule unchanged): tone + category + context line for
EVERY news story of the 28 Nov 8-11 PM stories, by Gemma 4 31B; neighbours, twins and story vectors from stories/index_plain.
Was: Tone + category + context line for the 31B stories by Gemma 4 31B (user 2026-11-27: "do these all using gemma 31B,
utilize both gpus, stop production"). Same prompt, inputs and parser as the 12B lines (translate_bakeoff/ctxpipe.py,
unchanged): the story (<= 350 words), end of the story before / start of the story after on the same channel, up to 4
other-channel stories -60..+5 min with story cosine >= .72. Only the NEWS stories of the 81 slot-hours split by 31B;
neighbours and twins come from ALL stories of the live mix (index_ctx_31b). Story vectors for twins = the PLAIN passage
vectors (no context line), as the 12B run used: 31B slots from s14/stories/index, other slots from clips_nov14/stories/index.
   python ctx28.py run <port> <workers>  -> stories/ctx/<slot>.json (resumable) + stories/tags/<slot>.json
   python ctx28.py dry                   -> counts and prompt sizes, no model"""
import concurrent.futures as cf, datetime, json, os, sys, threading, time
import numpy as np
W = os.path.dirname(os.path.abspath(__file__)); BK = os.path.expanduser("~/.cache/translate_bakeoff")
sys.path.insert(0, BK); import ctxpipe as cp
MIX = PLAIN_OLD = PLAIN_31 = f"{W}/stories/index_plain"
OUT, TAGS = f"{W}/stories/ctx", f"{W}/stories/tags"
SEG = {int(f[:-5]) for f in os.listdir(f"{W}/stories/split") if f.endswith(".json")}


def story_vecs(d):
    meta = json.load(open(f"{d}/meta.json", encoding="utf-8")); pas = json.load(open(f"{d}/passages.json", encoding="utf-8"))
    V = {k: v for k, v in np.load(f"{d}/vecs.npz").items()}; pst = np.array([p[0] for p in pas]); out = {}
    for k in cp.cs.SPEC:
        acc = np.zeros((len(meta), V[k].shape[1]), np.float32); np.add.at(acc, pst, V[k]); out[k] = acc
    return {m["id"]: i for i, m in enumerate(meta)}, out


def load():
    meta = json.load(open(f"{MIX}/meta.json", encoding="utf-8"))
    news = [i for i, m in enumerate(meta) if m["type"] == "news" and m["text"].strip()]
    io, vo = story_vecs(PLAIN_OLD); i3, v3 = story_vecs(PLAIN_31); sv = {}
    for k in cp.cs.SPEC:
        a = np.stack([(v3[k][i3[meta[i]["id"]]] if meta[i]["slot"] in SEG else vo[k][io[meta[i]["id"]]]) for i in news])
        sv[k] = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    t = np.array([datetime.datetime.fromisoformat(meta[i]["start"]).timestamp() / 60 for i in news])
    ch = np.array([meta[i]["channel"] for i in news]); twins = {}
    for b0 in range(0, len(news), 512):                                   # = ctxpipe.load()
        sim = sum(sv[k][b0:b0 + 512] @ sv[k].T for k in cp.cs.SPEC) / len(cp.cs.SPEC)
        for r in range(sim.shape[0]):
            a = b0 + r; d = t - t[a]
            ok = (ch != ch[a]) & (d >= -60) & (d <= 5) & (sim[r] >= cp.TWIN)
            js = np.where(ok)[0]; js = js[np.argsort(-sim[r][js])][:cp.TWIN_N]
            twins[news[a]] = [(news[j], round(float(sim[r][j]), 3)) for j in js]
    by_slot = {}
    for i, m in enumerate(meta): by_slot.setdefault(m["slot"], []).append(i)
    nb = {}
    for sl, L in by_slot.items():
        L = [i for i in L if meta[i]["type"] != "ad" and meta[i]["text"].strip()]
        for p, i in enumerate(L): nb[i] = (L[p - 1] if p > 0 else None, L[p + 1] if p + 1 < len(L) else None)
    return meta, [i for i in news if meta[i]["slot"] in SEG], twins, nb


def write_tags(sl, ctx, secs):
    tags = {sid: {"tone": r.get("tone"), "category": r.get("category"), "raw": r.get("raw", "")[:200]} for sid, r in ctx.items()}
    tmp = f"{TAGS}/{sl}.json.tmp"; json.dump({"slot": sl, "tags": tags, "secs": secs, "model": "gemma-4-31B q4_0 (ctx28.py)"}, open(tmp, "w"), ensure_ascii=False)
    os.replace(tmp, f"{TAGS}/{sl}.json")


def run(port, workers):
    os.makedirs(OUT, exist_ok=True); os.makedirs(TAGS, exist_ok=True)
    meta, todo_all, twins, nb = load(); done = set()
    for f in os.listdir(OUT):
        if f.endswith(".json"): done |= set(json.load(open(f"{OUT}/{f}"))["ctx"])
    by_slot = {}
    for i in todo_all:
        if meta[i]["id"] not in done: by_slot.setdefault(meta[i]["slot"], []).append(i)
    todo = sum(len(v) for v in by_slot.values())
    cp.log(f"{len(todo_all)} news stories, {todo} to do in {len(by_slot)} slots; with a twin {sum(1 for i in todo_all if twins.get(i))}; workers {workers} on :{port}")
    lock = threading.Lock(); st = {"n": 0, "pt": 0, "ct": 0, "empty": 0}; t0 = time.time()

    def one(i):
        a, pt, ct = cp.ask(port, cp.prompt(meta, i, twins, nb))
        r = cp.parse(a); r["twins"] = [[meta[j]["id"], s] for j, s in twins.get(i, [])]
        with lock:
            st["n"] += 1; st["pt"] += pt; st["ct"] += ct; st["empty"] += not a.strip()
            if st["n"] % 100 == 0:
                el = time.time() - t0
                cp.log(f"{st['n']}/{todo} {st['n'] / el:.2f} stories/s, prompt {st['pt'] / st['n']:.0f} tok, answer {st['ct'] / st['n']:.0f} tok, "
                       f"empty {st['empty']}, ETA {(todo - st['n']) / (st['n'] / el) / 60:.0f} min")
        return i, r

    with cf.ThreadPoolExecutor(workers) as ex:
        futs = {sl: [ex.submit(one, i) for i in L] for sl, L in by_slot.items()}     # all slots in flight, saved per slot
        for sl, fs in futs.items():
            res = dict(f.result() for f in fs)
            old = json.load(open(f"{OUT}/{sl}.json"))["ctx"] if os.path.exists(f"{OUT}/{sl}.json") else {}
            old.update({meta[i]["id"]: r for i, r in res.items()})
            tmp = f"{OUT}/{sl}.json.tmp"; json.dump({"slot": sl, "ctx": old}, open(tmp, "w"), ensure_ascii=False); os.replace(tmp, f"{OUT}/{sl}.json")
            write_tags(sl, old, round(time.time() - t0, 1))
    wall = time.time() - t0
    tim = {"stories": st["n"], "wall_s": round(wall, 1), "stories_per_s": round(st["n"] / max(wall, 1e-9), 3), "empty": st["empty"],
           "prompt_tok_mean": round(st["pt"] / max(1, st["n"])), "answer_tok_mean": round(st["ct"] / max(1, st["n"])), "workers": workers, "port": port}
    with open(f"{W}/timing.jsonl", "a") as f: f.write(json.dumps({"stage": "context", **tim}) + "\n")
    cp.log("done", tim)


if __name__ == "__main__":
    if sys.argv[1] == "run": run(int(sys.argv[2]), int(sys.argv[3]))
    else:
        meta, todo, twins, nb = load(); P = [cp.prompt(meta, i, twins, nb) for i in todo]
        print(f"31B news stories {len(todo)} in {len({meta[i]['slot'] for i in todo})} slots; with a twin {sum(1 for i in todo if twins.get(i))}; "
              f"prompt chars mean {sum(map(len, P)) / len(P):.0f} max {max(map(len, P))}")
        print(P[len(P) // 2][:1800])
