"""Context line for every 'other' story (studio talk, debate, interview, anchor links) of the 14 Nov clip stories
(user 2026-11-21 "do it", after the :5019 recall check found U19 studio discussions missed because 'other' stories never
got a context line). Same sources as ctxpipe.py (the story, the end of the part just before it and the start of the one
just after it on the same channel, up to 4 parts on OTHER channels -60..+5 min with story cosine >= TWIN), a prompt worded
for programme parts that are not news reports, and one general rule for the known risk (16 Nov: "Let's start with the
headlines." got the next story's UP elections line): a part with no subject of its own gets "-". Context only (no tone /
category). Writes clips_nov14/stories/ctx_other/<slot>.json (resumable); stories/ctx (news lines) is NOT touched.
   python ctxpipe_other.py run <port,port> [workers]
   python ctxpipe_other.py sample <port> <story id> ..."""
import concurrent.futures as cf, datetime, json, os, sys, threading, time
import numpy as np
from ctxpipe import S, IX, TWIN, TWIN_N, NB_W, TW_W, STORY_W, ask, parse, log, cs
OUT = f"{S}/ctx_other"
CQ = ("Below is one part of an Indian TV news channel's programme that is NOT a news report: studio talk, a debate, an "
      "interview or discussion with a guest or reporter, or the anchor's greeting, link, break or sign-off (English "
      "translation; the speech recognition and translation can have errors). After it come the end of the part just before "
      "it and the start of the part just after it on the same channel, and parts on other channels at about the same time "
      "that may or may not be on the same subject.\n\n"
      "PART ({channel}, {time}):\n{text}\n\nJUST BEFORE IT, SAME CHANNEL:\n{before}\n\nJUST AFTER IT, SAME CHANNEL:\n{after}\n\n"
      "OTHER CHANNELS, SAME TIME:\n{others}\n\n"
      "Answer in exactly one line:\n"
      "Context: Place: <city or district, state or country the PART talks about> | Event: <the news event or issue the PART "
      "talks about, for example an election, a court case, a disaster, a festival, a war, a tournament> | Names: <main "
      "parties, organisations and people it talks about>\n\n"
      "The Context line is for search: it must name what the PART talks about even where the part itself leaves it unsaid. "
      "Use the PART first. Use the other text only when it is clearly the same discussion or the same programme segment. "
      "If the PART has no subject of its own (a greeting, a welcome, a break, a sign-off, a promo, a link to the next item), "
      "write - for all three; never give it the subject of the part before or after it. Use general knowledge only for "
      "plain facts such as the state a party, leader or city belongs to. Write - for any part you are not sure of; never "
      "guess. At most 35 words.")


def load():
    """'other' stories (targets) in broadcast order, neighbours, same-time news/other stories on other channels"""
    meta = json.load(open(f"{IX}/meta.json", encoding="utf-8")); pas = json.load(open(f"{IX}/passages.json", encoding="utf-8"))
    V = np.load(f"{IX}/vecs.npz"); pst = np.array([p[0] for p in pas])
    pool = [i for i, m in enumerate(meta) if m["type"] in ("news", "other") and m["text"].strip()]
    tgt = [p for p, i in enumerate(pool) if meta[i]["type"] == "other"]
    sv = {}
    for k in cs.SPEC:
        acc = np.zeros((len(meta), V[k].shape[1]), np.float32); np.add.at(acc, pst, V[k])
        sv[k] = acc[pool] / np.maximum(np.linalg.norm(acc[pool], axis=1, keepdims=True), 1e-12)
    t = np.array([datetime.datetime.fromisoformat(meta[i]["start"]).timestamp() / 60 for i in pool])
    ch = np.array([meta[i]["channel"] for i in pool]); twins = {}
    for b0 in range(0, len(tgt), 512):
        rows = tgt[b0:b0 + 512]
        sim = sum(sv[k][rows] @ sv[k].T for k in cs.SPEC) / len(cs.SPEC)
        for r, a in enumerate(rows):
            d = t - t[a]
            ok = (ch != ch[a]) & (d >= -60) & (d <= 5) & (sim[r] >= TWIN)
            js = np.where(ok)[0]; js = js[np.argsort(-sim[r][js])][:TWIN_N]
            twins[pool[a]] = [(pool[j], round(float(sim[r][j]), 3)) for j in js]
    by_slot = {}
    for i, m in enumerate(meta): by_slot.setdefault(m["slot"], []).append(i)
    nb = {}
    for sl, L in by_slot.items():
        L = [i for i in L if meta[i]["type"] != "ad" and meta[i]["text"].strip()]
        for p, i in enumerate(L):
            nb[i] = (L[p - 1] if p > 0 else None, L[p + 1] if p + 1 < len(L) else None)
    return meta, [pool[p] for p in tgt], twins, nb


def prompt(meta, i, twins, nb):
    m = meta[i]; w = m["text"].split()
    text = " ".join(w[:STORY_W]) + (" ..." if len(w) > STORY_W else "")
    p, n = nb.get(i, (None, None))
    before = ("... " + " ".join(meta[p]["text"].split()[-NB_W:])) if p is not None else "(none)"
    after = (" ".join(meta[n]["text"].split()[:NB_W]) + " ...") if n is not None else "(none)"
    oth = "\n".join(f"- {meta[j]['channel_name']} ({meta[j]['start'][11:16]}): " + " ".join(meta[j]["text"].split()[:TW_W]) + " ..."
                    for j, _ in twins.get(i, [])) or "(none)"
    return CQ.format(channel=m["channel_name"], time=m["start"], text=text, before=before, after=after, others=oth)


def run(ports, workers):
    os.makedirs(OUT, exist_ok=True)
    meta, tgt, twins, nb = load()
    done = set()
    for f in os.listdir(OUT):
        if f.endswith(".json"): done |= set(json.load(open(f"{OUT}/{f}"))["ctx"])
    by_slot = {}
    for i in tgt:
        if meta[i]["id"] not in done: by_slot.setdefault(meta[i]["slot"], []).append(i)
    todo = sum(len(v) for v in by_slot.values())
    log(f"{len(tgt)} other stories, {todo} to do in {len(by_slot)} slots; with a same-time twin: "
        f"{sum(1 for i in tgt if twins.get(i))}; workers {workers} on {ports}")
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
    json.dump(tim, open(f"{S}/ctx_other_timing.json", "w")); log("done", tim)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run([int(p) for p in sys.argv[2].split(",")], int(sys.argv[3]) if len(sys.argv) > 3 else 32)
    elif sys.argv[1] == "sample":
        port = int(sys.argv[2]); meta, tgt, twins, nb = load(); idx = {m["id"]: i for i, m in enumerate(meta)}
        for sid in sys.argv[3:]:
            i = idx[sid]; p = prompt(meta, i, twins, nb); t = time.time(); a, pt, ct = ask(port, p)
            print(f"\n=== {sid} {meta[i]['channel_name']} | twins {len(twins.get(i, []))} | prompt {pt} tok, answer {ct} tok, "
                  f"{time.time() - t:.1f} s\nSTORY: {meta[i]['text'][:160]}\nANSWER:\n{a.strip()}\nPARSED: {parse(a).get('context')}")
