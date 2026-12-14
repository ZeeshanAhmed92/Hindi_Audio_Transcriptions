"""PLAN13 context-step check: the same 300 14 Nov news stories (seed 13) and the SAME prompts Gemma 4 31B answered in
window 13 (ctx31.load + ctxpipe.prompt: story, neighbours, twins) -> stories/s with W workers, how many answers parse
(tone / category / context line), tone agreement with the 31B answers. CTX_EXTRA = JSON merged into each request.
   python ctxspeed13.py <port,port> <workers> <tag>   -> s13_ctx_<tag>.json"""
import concurrent.futures as cf, json, os, random, sys, time, requests
W = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, W)
import ctx31; cp = ctx31.cp
PORTS, NW, TAG = [int(p) for p in sys.argv[1].split(",")], int(sys.argv[2]), sys.argv[3]; EXTRA = json.loads(os.environ.get("CTX_EXTRA") or "{}")
meta, todo, twins, nb = ctx31.load()
pick = random.Random(13).sample(todo, 300)
R31 = {}
for f in os.listdir(f"{W}/s14/live31b/ctx31"): R31.update(json.load(open(f"{W}/s14/live31b/ctx31/{f}"))["ctx"])


def ask(k_i):
    k, i = k_i
    body = {"messages": [{"role": "user", "content": cp.prompt(meta, i, twins, nb)}], "temperature": 0, "top_k": 1, "max_tokens": 100,
            "chat_template_kwargs": {"enable_thinking": False}, **EXTRA}
    t = time.time()
    try:
        r = requests.post(f"http://127.0.0.1:{PORTS[k % len(PORTS)]}/v1/chat/completions", json=body, timeout=900).json()
        ch = r["choices"][0]; u = r.get("usage", {})
        return i, ch["message"]["content"] or "", ch.get("finish_reason"), u.get("prompt_tokens", 0), u.get("completion_tokens", 0), time.time() - t
    except Exception as e:
        return i, "", f"error {e}"[:100], 0, 0, time.time() - t


t0 = time.time()
with cf.ThreadPoolExecutor(NW) as ex: RES = list(ex.map(ask, enumerate(pick)))
wall = time.time() - t0
P = {i: cp.parse(a) for i, a, *_ in RES}
same = [P[i].get("tone") == R31.get(meta[i]["id"], {}).get("tone") for i in pick if P[i].get("tone") and R31.get(meta[i]["id"], {}).get("tone")]
out = {"tag": TAG, "stories": len(pick), "wall_s": round(wall, 1), "stories_per_s": round(len(pick) / wall, 3), "workers": NW,
       "tone": sum(bool(P[i].get("tone")) for i in pick), "category": sum(bool(P[i].get("category")) for i in pick),
       "context": sum(bool(P[i].get("context")) for i in pick), "tone_same_as_31b": f"{sum(same)}/{len(same)}",
       "prompt_tok_mean": round(sum(r[3] for r in RES) / len(RES)), "answer_tok_mean": round(sum(r[4] for r in RES) / len(RES)),
       "finish": dict(__import__("collections").Counter(str(r[2]) for r in RES)),
       "answers": {meta[i]["id"]: {"model": P[i], "31b": R31.get(meta[i]["id"], {}).get("raw", "")} for i in pick}}
json.dump(out, open(f"{W}/s13_ctx_{TAG}.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "answers"}), flush=True)
