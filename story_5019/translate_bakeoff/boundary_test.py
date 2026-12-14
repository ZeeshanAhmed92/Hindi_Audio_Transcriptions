"""Chunk-edge translation test (user 2026-11-15 "ok test this"): a sentence that runs over a 25-s chunk edge is cut in
two, and Sarvam translates each half alone (e.g. India TV 14 Nov 13:17: "...हापुड़ | जाकर आ चुके हैं" -> "Hapur..." |
"He has already arrived in Meerut"). Ways, all Sarvam-Translate with its own prompt, greedy:
  alone    the chunk alone (what the pipeline does now)
  ctx15    3 paragraphs: last 15 words of the previous chunk | the chunk | first 15 words of the next chunk; keep paragraph 2
  ctxfull  3 paragraphs: the whole previous chunk | the chunk | the whole next chunk; keep paragraph 2
  pair     (yardstick only) chunk k and k+1 joined into ONE paragraph: no edge inside
When a context request does not come back with one paragraph per input paragraph, that chunk uses "alone" (counted).
Data: the frozen bake-off sample (24 five-minute runs, 300 DB chunks, 9 languages) + 6 clips of 14 Nov (India TV
13:15 clip with the Hapur edge + 5 random Indian clips, seed 1115).
   python boundary_test.py <port,port> [workers]      -> boundary_out.jsonl (resumable), then python boundary_test.py report"""
import concurrent.futures as cf, json, os, random, re, sys, time, threading
import requests
B = os.path.dirname(os.path.abspath(__file__)); OUT = f"{B}/boundary_out.jsonl"; K = 15
_l = threading.Lock()


def runs():
    R = [{"run": r["run"], "lang": r["lang"], "channel": r["channel"], "chunks": [{"seg": c["seg"], "text": c["text"]} for c in r["chunks"]]}
         for r in json.load(open(f"{B}/sample.json"))]
    A = [json.loads(l) for l in open(f"{B}/clips_nov14/asr.jsonl")]
    A = [a for a in A if a["ok"] and a["lang"] != "english" and len(a["segments"] or []) >= 8]
    pick = [a for a in A if a["channel"] == "IndiaTvYT" and a["hour"] == "2026-11-14 13" and a["piece"] == 3]
    random.seed(1115); pick += random.sample([a for a in A if a not in pick], 5)
    for a in pick:
        segs = [g for g in a["segments"] if (g.get("text") or "").strip()]
        R.append({"run": f"{a['channel']}_{a['hour'][-2:]}_p{a['piece']:02d}", "lang": a["lang"], "channel": a["channel"],
                  "chunks": [{"seg": a["slot"] * 10000 + a["piece"] * 100 + j, "text": " ".join(g["text"].split())} for j, g in enumerate(segs)]})
    return R


def ask(port, text):
    t = time.time()
    for attempt in range(4):
        try:
            r = requests.post(f"http://127.0.0.1:{port}/v1/chat/completions", timeout=900, json={
                "messages": [{"role": "system", "content": "Translate the text below to English."}, {"role": "user", "content": text}],
                "temperature": 0, "top_k": 1, "max_tokens": 6 * len(text.split()) + 300}).json()
            if "choices" in r:
                return {"out": r["choices"][0]["message"]["content"] or "", "finish": r["choices"][0].get("finish_reason"),
                        "in_tok": r["usage"]["prompt_tokens"], "out_tok": r["usage"]["completion_tokens"], "secs": round(time.time() - t, 2)}
        except Exception:
            pass
        time.sleep(5)
    return {"out": "", "finish": "error", "in_tok": 0, "out_tok": 0, "secs": round(time.time() - t, 2)}


def paras(t):
    return [p.strip() for p in re.split(r"\n\s*\n", (t or "").replace("**", "").strip()) if p.strip()]


def jobs(R):
    J = []
    for r in R:
        ch = r["chunks"]
        for i, c in enumerate(ch):
            prev, nxt = (ch[i - 1]["text"] if i else ""), (ch[i + 1]["text"] if i + 1 < len(ch) else "")
            J.append((r["run"], c["seg"], "alone", c["text"], None))
            for way, p, n in (("ctx15", " ".join(prev.split()[-K:]), " ".join(nxt.split()[:K])), ("ctxfull", prev, nxt)):
                parts = [x for x in (p, c["text"], n) if x]
                J.append((r["run"], c["seg"], way, "\n\n".join(parts), {"n": len(parts), "mid": 1 if p else 0}))
            if nxt: J.append((r["run"], c["seg"], "pair", c["text"] + " " + nxt, None))
    return J


def run(ports, workers):
    R = runs(); done = set()
    if os.path.exists(OUT):
        for l in open(OUT): x = json.loads(l); done.add((x["seg"], x["way"]))
    J = [j for j in jobs(R) if (j[1], j[2]) not in done]
    print(len(R), "runs,", sum(len(r["chunks"]) for r in R), "chunks,", len(J), "requests to do", flush=True); t0 = time.time()
    def one(j):
        run_, seg, way, text, cx = j; a = ask(ports[hash((seg, way)) % len(ports)], text)
        if cx:
            ps = paras(a["out"]); a["paragraphs"] = len(ps); a["ok"] = len(ps) == cx["n"]
            a["en"] = ps[cx["mid"]] if a["ok"] else None
        else:
            a["en"] = " ".join(paras(a["out"])) or a["out"]
        return {"run": run_, "seg": seg, "way": way, **a}
    n = 0
    with cf.ThreadPoolExecutor(workers) as ex:
        for x in ex.map(one, J):
            with _l:
                open(OUT, "a").write(json.dumps(x, ensure_ascii=False) + "\n"); n += 1
            if n % 100 == 0: print(n, "/", len(J), round(time.time() - t0), "s", flush=True)
    print("done", n, "requests in", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "report":
        import boundary_report; boundary_report.main()
    else:
        run([int(p) for p in sys.argv[1].split(",")], int(sys.argv[2]) if len(sys.argv) > 2 else 3)
