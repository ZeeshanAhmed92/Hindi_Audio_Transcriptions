"""28 Nov run, after the 31B split (split28.py): English text of every story + its parts with their own times.
A story's part = its text from one 30-s ASR segment (a segment cut by a story start gives two parts). Indian channels:
each part's regional text -> Sarvam-Translate (the 14 Nov prompt and settings, one part per request); English channels:
the ASR text itself. Translation loops (user 2026-11-28 "fix the repeat loop") are fixed as part of the run, by the
retrans15 rule: an answer that hits the token limit, repeats a phrase 4+ times back to back beyond the source, or is
longer than 2.2x the source (10+ words) is translated again with llama.cpp's DRY sampler (0.8, then 1.5 + repeat
penalty 1.15); still bad -> the shortest answer that stops by itself, else the phrase repeats removed.
Part time: the segment's time; a part that starts or ends inside a segment gets the time of its words' position in it.
   python english28.py <port,port> [--dry]   -> stories/split/<slot>.json (stories with "parts": [[seg, start_sec, end_sec, en]])"""
import concurrent.futures as cf, datetime, json, os, re, sys, time, collections, requests
D = os.path.dirname(os.path.abspath(__file__)); PORTS = [int(p) for p in sys.argv[1].split(",")]; DRY = "--dry" in sys.argv
O = f"{D}/stories/split"; os.makedirs(O, exist_ok=True)
TOK = re.compile(r"[^\s.,!?;:\"'“”‘’()\[\]{}<>|।॥…—–-]+")
norm = lambda x: " ".join((x or "").replace("**", "").split())


def reps(text, nmax=30):
    t = [x.lower() for x in TOK.findall(text or "")]; best = (1, 0, 0)
    for n in range(1, nmax + 1):
        i = 0
        while i + 2 * n <= len(t):
            k = 1
            while t[i + k * n:i + (k + 1) * n] == t[i:i + n]: k += 1
            if k > best[0]: best = (k, n, i)
            i += max(1, (k - 1) * n) if k > 1 else 1
    return best


def looped(en, src, fin=None):
    k = reps(en)[0]; ks = reps(src)[0]
    return fin == "length" or (k >= 4 and k > 2 * ks + 1) or len(en.split()) > 4 * len(src.split()) + 40


def accept(en, src, fin):
    n = len(src.split())
    return bool(en) and fin == "stop" and not looped(en, src, fin) and (n < 10 or len(en.split()) <= 2.2 * n)


def collapse(en):
    for _ in range(50):
        k, n, i = reps(en)
        if k < 4: break
        sp = [(m.start(), m.end()) for m in TOK.finditer(en)]
        en = (en[:sp[i + n - 1][1]] + en[sp[i + k * n - 1][1]:]).strip()
    return " ".join(en.split())


TRIES = [{}, {"dry_multiplier": 0.8, "dry_base": 1.75, "dry_allowed_length": 2},
         {"dry_multiplier": 1.5, "dry_base": 1.75, "dry_allowed_length": 2, "repeat_penalty": 1.15}]


def call(port, src, extra):
    body = {"messages": [{"role": "system", "content": "Translate the text below to English."}, {"role": "user", "content": src}],
            "temperature": 0, "top_k": 1, "max_tokens": 4 * len(src.split()) + 200, "chat_template_kwargs": {"enable_thinking": False}, **extra}
    for attempt in range(4):
        try:
            r = requests.post(f"http://127.0.0.1:{port}/v1/chat/completions", json=body, timeout=900).json()
            if "choices" in r: return norm(r["choices"][0]["message"]["content"]), r["choices"][0].get("finish_reason")
        except Exception:
            pass
        time.sleep(5 * (attempt + 1))
    return "", "error"


def translate(i_src):
    i, src = i_src; port = PORTS[i % len(PORTS)]; ok, first = [], None
    for t, extra in enumerate(TRIES):
        en, fin = call(port, src, extra)
        if first is None: first = (en, fin)
        if accept(en, src, fin): return en, f"try {t + 1}" if t else "plain", fin
        if en and fin == "stop" and not looped(en, src, fin): ok.append((len(en.split()), t + 1, en))
    if ok: n, t, en = min(ok); return en, f"try {t} long", "stop"
    return collapse(first[0]), "repeats removed", first[1]


U = {int(f[:-5]): json.load(open(f"{D}/units/{f}")) for f in os.listdir(f"{D}/units") if f.endswith(".json")}
S = {int(f[:-5]): json.load(open(f"{D}/seg/{f}")) for f in os.listdir(f"{D}/seg") if f.endswith(".json")}
stories, jobs = {}, {}
for sid, r in S.items():
    v = U[sid]; G = v["segs"]; cw0 = {}
    for j, ci in enumerate(v["word_seg"]): cw0.setdefault(ci, j)
    nw = collections.Counter(v["word_seg"])
    UU = r["units"]; st = r["story_starts"] + [len(UU)]; L = []
    for a, b in zip(st, st[1:]):
        us = UU[a:b]; parts = []                      # [ci, seg, regional, w0, w1]
        for u in us:
            if parts and parts[-1][0] == u["ci"]: parts[-1][2].append(u["text"]); parts[-1][4] = u["w1"]
            else: parts.append([u["ci"], u["seg"], [u["text"]], u["w0"], u["w1"]])
        P = []
        for ci, seg, txt, w0, w1 in parts:
            g = G[ci]; f0 = (w0 - cw0[ci]) / max(1, nw[ci]); f1 = (w1 - cw0[ci]) / max(1, nw[ci]); dur = g["end"] - g["start"]
            P.append({"ci": ci, "seg": seg, "src": " ".join(txt), "s": round(g["start"] + f0 * dur, 2), "e": round(g["start"] + f1 * dur, 2),
                      "whole": w0 == cw0[ci] and w1 == cw0[ci] + nw[ci]})
            if v["lang"] != "english": jobs[(sid, len(L), len(P) - 1)] = P[-1]["src"]
        L.append((us, P))
    stories[sid] = L
print(f"{len(S)} slots, {sum(len(x) for x in stories.values())} stories, {len(jobs)} parts to translate "
      f"({sum(len(t.split()) for t in jobs.values())} words, {sum(1 for (s, k, j) in jobs if not stories[s][k][1][j]['whole'])} cut by a story edge)", flush=True)
if DRY: sys.exit()
t0 = time.time(); TR = {}; how = collections.Counter(); fins = collections.Counter()
with cf.ThreadPoolExecutor(16 * len(PORTS)) as ex:
    for n, (k, (en, h, fin)) in enumerate(zip(jobs, ex.map(translate, enumerate(jobs.values())))):
        TR[k] = en; how[h] += 1; fins[fin] += 1
        if n % 2000 == 0: print(f"{time.strftime('%T')} parts {n}/{len(jobs)} {time.time() - t0:.0f} s", flush=True)
t_tr = time.time() - t0
n_st = 0
for sid, L in stories.items():
    r = S[sid]; v = U[sid]; air = datetime.datetime.fromisoformat(v["air"]); out = []
    at = lambda x: (air + datetime.timedelta(seconds=x)).strftime("%Y-%m-%d %H:%M:%S")
    for i, (us, P) in enumerate(L):
        parts = []
        for j, p in enumerate(P):
            en = norm(TR[(sid, i, j)] if v["lang"] != "english" else p["src"])
            if en: parts.append([p["seg"], p["s"], p["e"], en])
        s0 = P[0]["s"] if P else 0.0; s1 = P[-1]["e"] if P else 0.0
        out.append({"id": f"{sid}_{i + 1:03d}", "type": us[0]["type"], "start": at(s0), "end": at(s1), "start_sec": s0, "end_sec": s1,
                    "segs": sorted({p["seg"] for p in P}), "n_sent": len(us), "text": " ".join(p[3] for p in parts),
                    "regional": " ".join(p["src"] for p in P) if v["lang"] != "english" else "", "pieces": sum(not p["whole"] for p in P), "parts": parts})
    n_st += len(out)
    json.dump({**{k: v[k] for k in ("slot", "channel", "channel_name", "lang", "air")}, "stories": out}, open(f"{O}/{sid}.json", "w"), ensure_ascii=False)
rec = {"stage": "translate", "wall_s": round(t_tr, 1), "parts": len(jobs), "words": sum(len(t.split()) for t in jobs.values()), "how": dict(how),
       "finish": dict(fins), "stories": n_st, "slots": len(S)}
with open(f"{D}/timing.jsonl", "a") as f: f.write(json.dumps(rec) + "\n")
print(f"{time.strftime('%T')} done {json.dumps(rec)}", flush=True)
