"""LLM translators through llama-server (/v1/chat/completions, greedy). Document mode: one 5-minute run = its DB chunks
as paragraphs separated by a blank line, in one request (Sarvam and bodhan are document translators that keep the
layout). If the paragraphs do not come back one-for-one, that run is redone chunk by chunk and flagged.
Each model gets its own documented prompt: Sarvam = system "Translate the text below to English." + user text;
bodhan = single user turn "Translate the following text into English:\n\n<text>"; Gemma 4 E4B (general LLM) = user
turn with the instruction to translate every paragraph completely.
   python run_llm.py <tag> <port[,port]> <style sarvam|bodhan|gemma> [parallel]   -> out_<tag>.jsonl + raw_<tag>.jsonl"""
import json, os, sys, time, requests, concurrent.futures as cf
B = os.path.dirname(os.path.abspath(__file__)); TAG, STYLE = sys.argv[1], sys.argv[3]
PORTS = [int(x) for x in sys.argv[2].split(",")]          # one llama-server per GPU: runs are dealt out in turn
NP = int(sys.argv[4]) if len(sys.argv) > 4 else 4
GEMMA = ("Translate the following text into English. It is a TV news transcript; each paragraph is a separate 25-second "
         "piece. Translate every paragraph completely, keep the same number of paragraphs in the same order, separated by "
         "a blank line. Do not summarise, explain or leave anything out. Output only the translation.\n\n")
def messages(text):
    if STYLE == "sarvam":
        return [{"role": "system", "content": "Translate the text below to English."}, {"role": "user", "content": text}]
    if STYLE == "bodhan":
        return [{"role": "user", "content": "Translate the following text into English:\n\n" + text}]
    return [{"role": "user", "content": GEMMA + text}]
def ask(text, port):
    t = time.time()
    r = requests.post(f"http://127.0.0.1:{port}/v1/chat/completions", timeout=1800, json={
        "messages": messages(text), "temperature": 0, "top_k": 1, "chat_template_kwargs": {"enable_thinking": False}, "max_tokens": min(6000, 4 * len(text.split()) + 200)}).json()
    ch = r["choices"][0]
    return ch["message"]["content"].strip(), ch.get("finish_reason"), r.get("usage", {}), time.time() - t
def paras(s): return [p.strip() for p in s.replace("\r", "").split("\n\n") if p.strip()]
def do_run(ir):
    i, r = ir; port = PORTS[i % len(PORTS)]
    ch = r["chunks"]; doc = "\n\n".join(c["text"] for c in ch)
    en, fin, use, secs = ask(doc, port); raw = [{"run": r["run"], "mode": "document", "out": en, "finish": fin, "usage": use, "secs": round(secs, 1)}]
    ps = paras(en)
    if len(ps) == len(ch) and fin == "stop":
        return [{"run": r["run"], "seg": c["seg"], "en": p, "mode": "document"} for c, p in zip(ch, ps)], raw
    note = f"document mode gave {len(ps)} paragraphs for {len(ch)} chunks (finish {fin}); redone chunk by chunk"
    rows = []
    for c in ch:
        e, f2, u2, s2 = ask(c["text"], port); raw.append({"run": r["run"], "seg": c["seg"], "mode": "chunk", "out": e, "finish": f2, "usage": u2, "secs": round(s2, 1)})
        rows.append({"run": r["run"], "seg": c["seg"], "en": " ".join(paras(e)) or e, "mode": "chunk", "note": note})
    return rows, raw
runs = json.load(open(os.environ.get("SAMPLE", f"{B}/sample.json"))); t0 = time.time()
with open(f"{B}/out_{TAG}.jsonl", "w") as out, open(f"{B}/raw_{TAG}.jsonl", "w") as rawf, cf.ThreadPoolExecutor(NP) as ex:
    for rows, raw in ex.map(do_run, enumerate(runs)):
        for x in rows: out.write(json.dumps(x, ensure_ascii=False) + "\n")
        for x in raw: rawf.write(json.dumps(x, ensure_ascii=False) + "\n")
        out.flush(); rawf.flush()
print(f"{TAG}: {len(runs)} runs in {time.time() - t0:.0f} s", flush=True)
