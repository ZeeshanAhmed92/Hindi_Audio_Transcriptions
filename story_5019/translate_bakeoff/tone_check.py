"""Chunk tone for the Alerts page (user 2026-11-15: "neutral, positive and negative tagging only on alerts page ... the
matched chunks should be categorized between these three"; no story categories). One 25-s database chunk in its own
language -> positive | negative | neutral, no translation. Model check before wiring it in: Gemma 4 E4B vs 12B on 400
chunks (bake-off sample: 300 chunks, 9 languages + 100 random 14 Nov chunks, seed 1115).
   python tone_check.py <port> <tag> [workers]   -> tone_check_<tag>.jsonl
   python tone_check.py compare"""
import concurrent.futures as cf, json, os, random, re, sys, time
import requests
B = os.path.dirname(os.path.abspath(__file__))
TONES = ("positive", "negative", "neutral")
PROMPT = ("Below is a short piece (about 25 seconds) of an Indian TV news broadcast in {lang}, written down by speech "
          "recognition (it can have errors).\n\nTEXT:\n{text}\n\nWhat is the tone of the news in it?\n"
          "positive: achievement, development, relief, success, celebration, help or good news for people;\n"
          "negative: crime, violence, accident, disaster, death, conflict, attack or allegation, scandal, loss, hardship;\n"
          "neutral: factual or procedural update, announcement, schedule, statement without a clear good or bad turn, mixed, "
          "or no news at all (greetings, ads, music).\nAnswer with one word: positive, negative or neutral.")


def tone_of(port, text, lang):
    t = time.time()
    for attempt in range(3):
        try:
            r = requests.post(f"http://127.0.0.1:{port}/v1/chat/completions", timeout=300, json={
                "messages": [{"role": "user", "content": PROMPT.format(lang=lang.capitalize(), text=text)}],
                "temperature": 0, "top_k": 1, "max_tokens": 4, "chat_template_kwargs": {"enable_thinking": False}}).json()
            a = (r["choices"][0]["message"]["content"] or "").lower()
            return next((x for x in TONES if x in a), None), a[:20], round(time.time() - t, 2)
        except Exception:
            time.sleep(2)
    return None, "error", round(time.time() - t, 2)


def chunks():
    C = [{"seg": c["seg"], "lang": r["lang"], "text": c["text"]} for r in json.load(open(f"{B}/sample.json")) for c in r["chunks"]]
    import psycopg2
    con = psycopg2.connect(host=os.path.expanduser("~/pg_hindi_test"), port=5433, dbname="transcriptions"); cur = con.cursor()
    cur.execute("SELECT g.id, s.language, g.text FROM segments g JOIN slots s ON s.id = g.slot_id WHERE substr(s.air_time, 1, 10) = "
                "'2026-11-14' AND length(g.text) > 40 ORDER BY g.id")
    R = cur.fetchall(); random.seed(1115)
    C += [{"seg": a, "lang": b, "text": " ".join(c.split())} for a, b, c in random.sample(R, 100)]
    return C


if __name__ == "__main__":
    if sys.argv[1] == "compare":
        A = {json.loads(l)["seg"]: json.loads(l) for l in open(f"{B}/tone_check_e4b.jsonl")}
        Z = {json.loads(l)["seg"]: json.loads(l) for l in open(f"{B}/tone_check_12b.jsonl")}
        import collections
        both = [s for s in A if s in Z]; agree = sum(A[s]["tone"] == Z[s]["tone"] for s in both)
        print("chunks", len(both), "agree", agree, f"{agree / len(both):.0%}")
        print("E4B", collections.Counter(A[s]["tone"] for s in both), "| 12B", collections.Counter(Z[s]["tone"] for s in both))
        print("12B -> E4B", sorted(collections.Counter((Z[s]["tone"], A[s]["tone"]) for s in both).items(), key=str))
        by = collections.defaultdict(lambda: [0, 0])
        for s in both: by[A[s]["lang"]][0] += 1; by[A[s]["lang"]][1] += A[s]["tone"] == Z[s]["tone"]
        print({k: f"{v[1]}/{v[0]}" for k, v in sorted(by.items())})
        for k, M in (("E4B", A), ("12B", Z)):
            v = sorted(M[s]["secs"] for s in both); print(k, "secs median", v[len(v) // 2], "unparsed", sum(M[s]["tone"] is None for s in both))
        sys.exit()
    port, tag = int(sys.argv[1]), sys.argv[2]; W = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    C = chunks(); out = open(f"{B}/tone_check_{tag}.jsonl", "w"); t0 = time.time()
    with cf.ThreadPoolExecutor(W) as ex:
        for c, (tone, raw, secs) in zip(C, ex.map(lambda c: tone_of(port, c["text"], c["lang"]), C)):
            out.write(json.dumps({**c, "tone": tone, "raw": raw, "secs": secs}, ensure_ascii=False) + "\n")
    print(tag, len(C), "chunks in", round(time.time() - t0), "s")
