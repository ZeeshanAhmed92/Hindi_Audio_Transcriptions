"""Cards v6 (user 2026-11-02: "remove limitation in prompt like one short english sentence ... also separate stories",
then "try more detailed prompt ... dhee-qwen first then other models in recommendations": Gemma 4 E4B, Qwen3-4B;
recommendations: separate headlines inside a line, keep numbers / discounts / dates / names / places, 5-8 keywords,
source lines + evidence for traceability, ads apart).
   python cards_v6.py <windows json> <tag> <ports> <workers> [--ids ids.txt] [--limit N]
Prompt = v4 with
  - a step-by-step way to separate stories: a 30-second line of a round-up holds several headlines, each its own item,
    items starting in the same line share "at" (v4: 0.8-1.7% of entries shared a line, 11-12% mixed two stories);
    one worked example; a final check that no sentence is left out;
  - "about" 3-4 sentences at most (5 for a long story; user: "i dont want to lengthy summary it will take model time ...
    no keywords should be missed") keeping every name, place, number, amount, discount, price, percentage and date;
  - "lines" (every [mm:ss] line the story uses) and "evidence" (its first words copied from the transcript);
  - 5-8 keywords; no 15-item cap; names_as_said also takes products and schemes.
Passes as v4 (cards_v4.run_pass / bad / halves): 1 all at 6144 tokens, 2 retry at 8192 + hint, 3 halves at 6144."""
import json, os, sys, time
import cards_v4 as v4

D = os.path.dirname(os.path.abspath(__file__))
CARD_V6 = """You index Indian TV news transcripts for search. The transcript comes from speech recognition: names and words may be misspelled or garbled, and it may be in any Indian language or English.

Five minutes of a broadcast ({lang}, {channel}). Each line starts with its time [mm:ss] in the hour and holds about 30 seconds of speech.
[JUST BEFORE] {before}
[THESE 5 MINUTES]
{lines}

Write search cards for THESE 5 MINUTES: one item per news story, in order.

How to separate the stories:
1. Read all the lines first. Use JUST BEFORE only to know which story the first lines belong to.
2. A new story starts wherever the broadcast moves to a different event: a different incident, announcement, place or person's action, or the next headline.
3. Headlines round-ups, news summaries, tickers and "top news" segments read many short stories one after another, often one or two sentences each: every headline is its own story. One 30-second line can hold two to four of them; items that start in the same line share the same "at".
4. A story can also run over several lines (a report, an interview, a debate about one event): keep all those lines in one item.
5. Never put two different stories in one item, and never drop a story because it is short.
6. Before answering, check that every sentence of THESE 5 MINUTES belongs to exactly one item (news or advertisement).
Example: the line "[12:30] heavy rain floods Chennai roads and schools are shut Sensex rises 400 points on bank stocks Virat Kohli hits a century in Perth" gives three items, all with "at":"12:30": the Chennai rain, the Sensex rise and Kohli's century.

Advertisements, promos, songs and music: an item with only "at", "lines" and "ad": true, covering only those lines. News that follows an advertisement is a new item.

For each news item give, in this order:
- "at": the time of the line where the story starts
- "lines": the times of every line that tells this story, e.g. ["12:30","13:00"]
- "evidence": the first 8 to 15 words of the story, copied exactly as written in the transcript
- "names_as_said": every name of a person, organisation, place, product or scheme in the story, exactly as written
- "people", "organisations", "places": the names of people, organisations and places in their standard English spelling
- "about": a compact English summary of what the transcript reports about this story, in 3 to 4 sentences at most (5 only for a long story; one sentence is enough for a one-line headline). Keep every key detail: who, what, where, when, and every number, amount, price, discount, percentage and date. Add nothing the transcript does not say.
- "keywords": 5 to 8 meaningful English search words for this story: the event, the topic, products and terms someone would search for
Write "about" and "keywords" in English even when the transcript is in another language.
Return compact JSON on one line: {{"items":[{{"at":"mm:ss","lines":[],"evidence":"","names_as_said":[],"people":[],"organisations":[],"places":[],"about":"","keywords":[]}},{{"at":"mm:ss","lines":[],"ad":true}}]}}"""
RETRY_HINT = ("\nYour previous answer was invalid, cut off or listed no news. Answer again with every news story of THESE "
              "lines as its own item.")
v4.CARD_V4 = CARD_V6                       # v4.ask formats this prompt
v4.RETRY_HINT = RETRY_HINT


def main():
    a = sys.argv
    W = json.load(open(a[1])); tag = a[2]; ports = [int(p) for p in a[3].split(",")]; workers = int(a[4])
    if "--ids" in a:
        keep = set(open(a[a.index("--ids") + 1]).read().split())
        W = [w for w in W if w["id"] in keep]
    if "--limit" in a:
        W = W[:int(a[a.index("--limit") + 1])]
    W.sort(key=lambda w: (w["win"], w["slot"]))
    byid = {w["id"]: w for w in W}
    out = open(f"{D}/cards_{tag}.jsonl", "w"); t0 = time.time()
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)
    summ = {"tag": tag, "windows": len(W), "passes": []}

    def single(passno, max_tokens, hint):
        def job(w, port):
            r = v4.ask(w, port, max_tokens, hint)
            if r is None:
                return None
            return {"id": w["id"], "slot": w["slot"], "win": w["win"], "lang": w["lang"], "port": port, "pass": passno, **r,
                    "end": time.time(), "since_start_s": round(time.time() - t0, 1)}
        return job

    def split_job(w, port):
        items, parts = [], []
        for h in v4.halves(w):
            r = v4.ask(h, port, 6144, RETRY_HINT)
            if r is None:
                return None
            parts.append(r)
            if r["card"].get("error") or r.get("finish") == "length":
                return {"id": w["id"], "slot": w["slot"], "win": w["win"], "lang": w["lang"], "port": port, "pass": 3,
                        "card": {"error": "half failed: " + str(r["card"].get("error") or r.get("finish"))},
                        "secs": sum(p["secs"] for p in parts), "end": time.time()}
            items += [x for x in r["card"].get("items", []) if isinstance(x, dict)]
        return {"id": w["id"], "slot": w["slot"], "win": w["win"], "lang": w["lang"], "port": port, "pass": 3,
                "card": {"items": items}, "split": True, "secs": round(sum(p["secs"] for p in parts), 2),
                "out_tokens": sum(p.get("out_tokens") or 0 for p in parts), "finish": "stop", "end": time.time(),
                "since_start_s": round(time.time() - t0, 1)}

    todo = W; final = {}
    for passno, job, name in ((1, single(1, 6144, ""), "all windows"), (2, single(2, 8192, RETRY_HINT), "retry"),
                              (3, split_job, "split in halves")):
        if not todo:
            break
        t = time.time(); log(f"pass {passno} ({name}): {len(todo)} windows")
        got = v4.run_pass(todo, ports, workers, job, out, log)
        for i, r in got.items():
            if not v4.bad(r, byid[i]) or i not in final:
                final[i] = r
        reasons = {i: v4.bad(final[i], byid[i]) for i in got}
        todo = [byid[i] for i, why in reasons.items() if why]
        ok = sum(1 for why in reasons.values() if not why)
        p = {"pass": passno, "windows": len(got), "ok": ok, "secs": round(time.time() - t),
             "cards_per_s": round(len(got) / max(1, time.time() - t), 3),
             "still_bad": dict(sorted({why: sum(1 for x in reasons.values() if x == why) for why in set(reasons.values()) if why}.items())),
             "out_tokens_mean": round(sum(r.get("out_tokens") or 0 for r in got.values()) / max(1, len(got)))}
        summ["passes"].append(p); log(json.dumps(p))
    left = {i: v4.bad(final[i], byid[i]) for i in byid if i not in final or v4.bad(final[i], byid[i])} if final else {}
    left.update({i: "never answered" for i in byid if i not in final})
    its = [x for r in final.values() if not r["card"].get("error") for x in r["card"].get("items", []) if isinstance(x, dict)]
    summ.update({"seconds": round(time.time() - t0), "left_without_good_card": left,
                 "items": len(its), "news_items": sum(1 for x in its if not x.get("ad")),
                 "items_per_window": round(len(its) / max(1, len(final)), 2)})
    json.dump(summ, open(f"{D}/summary_{tag}.json", "w"), indent=1); log("done " + json.dumps(summ)[:600])


if __name__ == "__main__":
    main()
