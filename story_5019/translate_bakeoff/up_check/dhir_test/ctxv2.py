"""Run one context prompt over prepared.json (copied 2026-11-23 from devplan_test for the Dhir-5B test; unchanged otherwise).
   python ctxv2.py <old|v2> <port,port> [workers] [limit]  -> out_<variant>.jsonl, timing_<variant>.json
old = the live prompt (ctxpipe.CQ, 3 text lines, max 100 tokens); v2 = v2prompt HEAD+TAIL with schema-forced JSON."""
import concurrent.futures as cf, json, os, sys, threading, time
import requests
D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, D)
import v2prompt as v2


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def ask(port, content, max_tokens, schema=None):
    body = {"messages": [{"role": "user", "content": content}], "temperature": 0, "top_k": 1, "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False}}
    if schema is not None: body["json_schema"] = schema
    err = ""
    for attempt in range(4):
        try:
            t = time.time(); r = requests.post(f"http://127.0.0.1:{port}/v1/chat/completions", json=body, timeout=1800)
            j = r.json()
            if "choices" in j:
                ch = j["choices"][0]
                return {"text": ch["message"]["content"] or "", "finish": ch.get("finish_reason"), "usage": j.get("usage", {}),
                        "timings": {k: j.get("timings", {}).get(k) for k in ("cache_n", "prompt_n", "predicted_n", "prompt_ms", "predicted_ms")},
                        "secs": round(time.time() - t, 2)}
            err = json.dumps(j)[:300]
            if r.status_code == 400: break
        except Exception as e:
            err = str(e)[:300]
        time.sleep(5 * (attempt + 1))
    return {"text": "", "error": err}


def main():
    var, ports = sys.argv[1], [int(p) for p in sys.argv[2].split(",")]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 32; limit = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    rows = json.load(open(f"{D}/prepared.json")); rows = rows[:limit] if limit else rows
    key, mt, schema = ("old_prompt", 100, None) if var == "old" else ("v2_prompt", 400, v2.SCHEMA)
    if var == "v2":                                    # probe the schema once; fall back if this server cannot read it
        for name, sc in (("A", v2.SCHEMA), ("B", v2.SCHEMA_B), ("none", None)):
            r = ask(ports[0], rows[0][key], mt, sc)
            if "error" not in r:
                schema = sc; log(f"schema {name} ok: {r['text'][:300]}"); break
            log(f"schema {name} FAILED: {r['error']}")
    out = open(f"{D}/out_{var}.jsonl", "w"); lock = threading.Lock(); k = [0]; st = {"n": 0, "err": 0}; t0 = time.time()

    def one(row):
        with lock: k[0] += 1; port = ports[k[0] % len(ports)]
        r = ask(port, row[key], mt, schema); r["id"] = row["id"]
        with lock:
            out.write(json.dumps(r, ensure_ascii=False) + "\n"); st["n"] += 1; st["err"] += "error" in r
            if st["n"] % 100 == 0: log(f"{st['n']}/{len(rows)} {st['n'] / (time.time() - t0):.2f} stories/s, errors {st['err']}")
        return r

    with cf.ThreadPoolExecutor(workers) as ex:
        R = list(ex.map(one, rows))
    wall = time.time() - t0; out.close(); ok = [r for r in R if "error" not in r]
    m = lambda f: round(sum(f(r) or 0 for r in ok) / max(1, len(ok)), 1)
    tim = {"variant": var, "stories": len(R), "errors": len(R) - len(ok), "wall_s": round(wall, 1),
           "stories_per_s": round(len(R) / wall, 3), "workers": workers, "ports": ports,
           "schema": "none" if schema is None else ("A" if schema is v2.SCHEMA else "B"),
           "prompt_tok": m(lambda r: r["usage"].get("prompt_tokens")), "answer_tok": m(lambda r: r["usage"].get("completion_tokens")),
           "prompt_processed": m(lambda r: r["timings"]["prompt_n"]), "prompt_cached": m(lambda r: r["timings"]["cache_n"]),
           "secs_per_request": m(lambda r: r["secs"]), "finish_length": sum(r.get("finish") == "length" for r in ok)}
    json.dump(tim, open(f"{D}/timing_{var}.json", "w"), indent=1); log("done", tim)


if __name__ == "__main__":
    main()
