"""Stage B: Gemma 4 12B (yes/no, the judge_test.py prompt; on "UP elections" it agreed with my labels 34/37 yes, 0/49
traps) labels the union of each model's top POOL per question from wide_rank.json -> wide_judge.json, then the report.
   POOL=20 python judge_wide.py <port[,port]> [parallel]        (report only: python judge_wide.py report)"""
import concurrent.futures as cf, json, os, statistics as stt, sys, time, requests
D = os.path.expanduser("~/.cache/translate_bakeoff/clips_nov14/stories/index")
ST = json.load(open(f"{D}/meta.json"))
W = json.load(open("wide_rank.json"))
MODELS = list(next(iter(W.values()))["rank"])
SHORT = {"BAAI/bge-reranker-v2-m3": "bge-m3 (now)", "mixedbread-ai/mxbai-rerank-base-v1": "mxbai base (EN)",
         "mixedbread-ai/mxbai-rerank-large-v1": "mxbai large (EN)"}
SYS = "You check whether a TV news story matches a search. Reply with one word: yes or no."
OUT = "wide_judge.json"
J = json.load(open(OUT)) if os.path.exists(OUT) else {}


def ask(port, q, si):
    s = ST[si]; words = s["text"].split(); text = " ".join(words[:300]) + (" ..." if len(words) > 300 else "")
    u = (f"Search: {q}\n\nStory ({s['channel_name']}, {s['start']}):\n{text}\n\n"
         "Does this story match the search? It matches when it is about what the search asks for, also when it does not "
         "use the same words but is clearly about it (for example the parties, leaders, places or events of that subject). "
         "Reply yes or no.")
    r = requests.post(f"http://127.0.0.1:{port}/v1/chat/completions", json={"messages": [{"role": "system", "content": SYS},
                      {"role": "user", "content": u}], "max_tokens": 2, "temperature": 0}, timeout=900).json()
    return q, si, r["choices"][0]["message"]["content"].strip().lower()


if sys.argv[1] != "report":
    ports = [int(p) for p in sys.argv[1].split(",")]; NP = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    POOL = int(os.environ.get("POOL", "10"))
    todo = [(q, si) for q, v in W.items() for si in sorted({r[0] for m in MODELS for r in v["rank"][m][:POOL]})
            if str(si) not in J.get(q, {})]
    todo = [(ports[k % len(ports)], q, si) for k, (q, si) in enumerate(todo)]
    print(len(todo), "to judge", flush=True); t0 = time.time(); n = 0
    with cf.ThreadPoolExecutor(NP) as ex:
        for q, si, a in ex.map(lambda x: ask(*x), todo):
            J.setdefault(q, {})[str(si)] = a; n += 1
            if n % 50 == 0:
                json.dump(J, open(OUT, "w")); print(f"{n}/{len(todo)} {n / (time.time() - t0):.2f}/s", flush=True)
    json.dump(J, open(OUT, "w")); print(f"judged {n} in {time.time() - t0:.0f} s")

yes = lambda q, si: J.get(q, {}).get(str(si), "").startswith("yes")
print("\n=== 30 English questions, 14 Nov stories; judge = Gemma 4 12B on the union of top 10s ===")
agg = {m: {"p10": [], "rec20": [], "ctx10": 0, "yes10": 0, "secs": []} for m in MODELS}
rows = []
for q, v in W.items():
    pool_yes = {int(si) for si, a in J.get(q, {}).items() if a.startswith("yes")}
    words = set(v["words_stories"]); line = [f"{q[:38]:38} yes in pool {len(pool_yes):2}"]
    for m in MODELS:
        top10 = [r[0] for r in v["rank"][m][:10]]; top20 = {r[0] for r in v["rank"][m][:20]}
        p10 = sum(yes(q, si) for si in top10) / max(1, len(top10)); a = agg[m]
        a["p10"].append(p10); a["secs"].append(v["secs"][m])
        if pool_yes: a["rec20"].append(len(pool_yes & top20) / len(pool_yes))
        c = sum(yes(q, si) and si not in words for si in top10); a["ctx10"] += c; a["yes10"] += sum(yes(q, si) for si in top10)
        line.append(f"{SHORT[m]} P@10 {p10:.1f} ctx {c}")
    rows.append(" | ".join(line))
for m in MODELS:
    a = agg[m]
    print(f"  {SHORT[m]:18} P@10 mean {stt.mean(a['p10']):.3f} | judged-relevant in its top 20: {stt.mean(a['rec20']):.3f}"
          f" | relevant top-10 rows without the question's words: {a['ctx10']} of {a['yes10']}"
          f" | rerank time per question (1,500 passages) median {stt.median(a['secs']):.1f} s")
import random
for i, mi in enumerate(MODELS[1:], 1):
    d = [x - y for x, y in zip(agg[mi]["p10"], agg[MODELS[0]]["p10"])]
    random.seed(1); bs = sorted(stt.mean(random.choices(d, k=len(d))) for _ in range(5000))
    print(f"  {SHORT[mi]} - bge-m3 P@10: {stt.mean(d):+.3f} (95% {bs[125]:+.3f} .. {bs[4875]:+.3f}); better on "
          f"{sum(x > 0 for x in d)}, worse on {sum(x < 0 for x in d)}, same {sum(x == 0 for x in d)} of {len(d)}")
print("\nper question:"); print("\n".join(rows))
