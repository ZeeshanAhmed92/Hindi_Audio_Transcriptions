"""PLAN7 English text: Sarvam per chunk with the live pipeline's prompt (clippipe.translate), greedy, 4 in flight.
Hindi = existing out_sarvam_aajtak.jsonl (same prompt); English hour = source text. Resumable.
   python translate.py [port]  -> trans.jsonl (lang, seg, en, finish)"""
import concurrent.futures as cf, json, os, sys, time, requests
B = os.path.dirname(os.path.abspath(__file__)); PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 11470
H = json.load(open(f"{B}/hours.json")); OUT = f"{B}/trans.jsonl"
done = set()
if os.path.exists(OUT):
    for l in open(OUT): r = json.loads(l); done.add((r["lang"], r["seg"]))
f = open(OUT, "a")
def w(r): f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
hi = {r["seg"]: r["en"] for r in map(json.loads, open(os.path.expanduser("~/.cache/translate_bakeoff/out_sarvam_aajtak.jsonl")))}
for c in H["Hindi"]["chunks"]:
    if ("Hindi", c["seg"]) not in done: w({"lang": "Hindi", "seg": c["seg"], "en": hi[c["seg"]], "finish": "existing"})
for c in H["English"]["chunks"]:
    if ("English", c["seg"]) not in done: w({"lang": "English", "seg": c["seg"], "en": c["text"], "finish": "source"})
def one(job):
    lang, c = job
    if not c["text"].strip(): return lang, c["seg"], "", "empty", 0.0
    t = time.time()
    r = requests.post(f"http://127.0.0.1:{PORT}/v1/chat/completions", timeout=600, json={
        "messages": [{"role": "system", "content": "Translate the text below to English."}, {"role": "user", "content": c["text"]}],
        "temperature": 0, "top_k": 1, "max_tokens": 4 * len(c["text"].split()) + 200}).json()
    ch = r["choices"][0]
    return lang, c["seg"], ch["message"]["content"].strip(), ch.get("finish_reason"), time.time() - t
jobs = [(l, c) for l, h in H.items() if l not in ("Hindi", "English") for c in h["chunks"] if (l, c["seg"]) not in done]
print(len(jobs), "chunks to translate", flush=True); t0 = time.time(); n = 0
with cf.ThreadPoolExecutor(4) as ex:
    for lang, seg, en, fin, s in ex.map(one, jobs):
        w({"lang": lang, "seg": seg, "en": en, "finish": fin, "secs": round(s, 1)}); n += 1
        if n % 100 == 0: print(n, "done", round(time.time() - t0), "s", flush=True)
print("all done", n, round(time.time() - t0), "s", flush=True)
