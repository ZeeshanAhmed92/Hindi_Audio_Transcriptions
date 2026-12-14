"""One search card per 5-minute window of a source (instead of one per ~25 s chunk).
   python cards5.py build <air_hour like '2026-10-31 21'>     -> windows_<hour>.json from the stored hour transcripts
   python cards5.py run <windows json> <tag> <ports e.g. 11441,11442> <workers> <minutes> [--qwen] [--sources N]
Run feeds windows in TICK order (window 0 of every source, then window 1, ...) as fast as the servers take them, through
/v1/chat/completions with JSON forced; worker i uses ports[i % len]. Writes cards_<tag>.jsonl + summary_<tag>.json."""
import concurrent.futures as cf, json, os, sys, time, urllib.request

D = os.path.dirname(os.path.abspath(__file__))
WIN = 300
CARD5 = """You index Indian TV news transcripts for search. The transcript comes from speech recognition: names and \
words may be misspelled or garbled, and it may be in any Indian language or English.

Five minutes of a broadcast ({lang}, {channel}). Each line starts with its time [mm:ss] in the hour.
[JUST BEFORE] {before}
[THESE 5 MINUTES]
{lines}

Write search cards for THESE 5 MINUTES: one item per news story, in order. A story usually runs over several \
lines: put all lines about the same story in one item. A headlines round-up holds several short stories: give each its \
own item. Use JUST BEFORE only to know which story the first lines belong to. At most 10 items. For each item give:
- "at": the time of its first line
- "about": one short English sentence saying what is reported (nothing the transcript does not say)
- "people", "organisations", "places": the names in their standard English spelling
- "names_as_said": the same names exactly as written in the transcript (names only, no other words)
- "keywords": 3 to 6 English search words for the event or topic
An advertisement, promo, song or music is an item with only "at" and "ad": true.
Return compact JSON on one line: {{"items":[{{"at":"mm:ss","about":"","people":[],"organisations":[],"places":[],\
"names_as_said":[],"keywords":[]}},{{"at":"mm:ss","ad":true}}]}}"""


CARD5_V3 = """You index Indian TV news transcripts for search. The transcript comes from speech recognition: names and \
words may be misspelled or garbled, and it may be in any Indian language or English.

Five minutes of a broadcast ({lang}, {channel}). Each line starts with its time [mm:ss] in the hour.
[JUST BEFORE] {before}
[THESE 5 MINUTES]
{lines}

Write search cards for THESE 5 MINUTES: one item per news story, in order. A story usually runs over several \
lines: put all lines about the same story in one item. A headlines round-up holds several short stories: give each its \
own item. Use JUST BEFORE only to know which story the first lines belong to. At most 10 items.
Advertisements, promos, songs and music: an item with only "at" and "ad": true, covering only those lines. News that \
follows an advertisement is a new item.
For each news item give, in this order:
- "at": the time of its first line
- "names_as_said": every name of a person, organisation or place in its lines, exactly as written (names only)
- "people", "organisations", "places": each of those names in its standard English spelling (every name in \
names_as_said must appear in one of these three lists)
- "about": one short English sentence saying what is reported (nothing the transcript does not say)
- "keywords": 3 to 6 English search words for the event or topic
Return compact JSON on one line: {{"items":[{{"at":"mm:ss","names_as_said":[],"people":[],"organisations":[],\
"places":[],"about":"","keywords":[]}},{{"at":"mm:ss","ad":true}}]}}"""


def mmss(s):
    return f"{int(s) // 60:02d}:{int(s) % 60:02d}"


def build(hour):
    import psycopg2
    con = psycopg2.connect(host=os.path.expanduser("~/pg_hindi_test"), port=5433, dbname="transcriptions")
    cur = con.cursor()
    cur.execute("select s.id, s.channel_slug, s.language, g.start_sec, g.text from slots s join segments g on g.slot_id = s.id "
                "where s.air_time like %s and s.status = 'done' order by s.id, g.start_sec", (hour + "%",))
    by = {}
    for sid, slug, lang, st, text in cur.fetchall():
        by.setdefault((sid, slug, lang), []).append((st, " ".join(text.split())))
    W = []
    for (sid, slug, lang), segs in by.items():
        groups = {}
        for st, t in segs:
            if t:
                groups.setdefault(int(st // WIN), []).append(f"[{mmss(st)}] {t}")
        for w in sorted(groups):
            prev = groups.get(w - 1, [])
            W.append({"id": f"{sid}_{w:02d}", "slot": sid, "channel": slug, "lang": lang, "win": w,
                      "lines": "\n".join(groups[w]), "before": " ".join(prev[-2:]) or "(start)"})
    out = f"{D}/windows_{hour.replace(' ', '_')}.json"
    json.dump(W, open(out, "w"), ensure_ascii=False)
    print(out, len(W), "windows from", len(by), "slots")


def run(path, tag, ports, workers, minutes, qwen, nsrc):
    W = json.load(open(path))
    if nsrc:                                   # keep the first N sources (by slot id) for an "N sources" run
        keep = sorted({w["slot"] for w in W})[:nsrc]; W = [w for w in W if w["slot"] in keep]
    W.sort(key=lambda w: (w["win"], w["slot"]))
    if "--skip" in sys.argv:                   # windows that already have a good card in these earlier runs
        done = set()
        for t in sys.argv[sys.argv.index("--skip") + 1].split(","):
            for l in open(f"{D}/cards_{t}.jsonl"):
                r = json.loads(l)
                if not r["card"].get("error"):
                    done.add(r["id"])
        W = [w for w in W if w["id"] not in done]
    n_src = len({w["slot"] for w in W})

    def one(w, port):
        p = (CARD5_V3 if V3 else CARD5).format(lang=w["lang"].title(), channel=w["channel"], before=w["before"], lines=w["lines"])
        body = {"messages": [{"role": "user", "content": p}], "temperature": 0, "max_tokens": 2048,
                "response_format": {"type": "json_object"}}
        if qwen:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        t = time.time()
        try:
            d = json.load(urllib.request.urlopen(urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                {"Content-Type": "application/json"}), timeout=1800))
            raw = d["choices"][0]["message"].get("content") or ""
            try:
                card = json.loads(raw)
            except Exception:
                card = {"error": "bad json", "raw": raw[:3000]}
            u = d.get("usage", {})
            return {"id": w["id"], "slot": w["slot"], "win": w["win"], "lang": w["lang"], "port": port, "card": card,
                    "secs": round(time.time() - t, 2), "end": time.time(), "in_tokens": u.get("prompt_tokens"),
                    "out_tokens": u.get("completion_tokens"), "finish": d["choices"][0].get("finish_reason")}
        except Exception as e:
            return {"id": w["id"], "slot": w["slot"], "win": w["win"], "lang": w["lang"], "port": port,
                    "card": {"error": str(e)[:300]}, "secs": round(time.time() - t, 2), "end": time.time()}

    out = open(f"{D}/cards_{tag}.jsonl", "w"); R = []; t0 = time.time(); stop_at = t0 + minutes * 60
    with cf.ThreadPoolExecutor(workers) as ex:
        it = iter(W); futs = {}; free = list(range(workers))
        while True:
            while time.time() < stop_at and free:
                w = next(it, None)
                if w is None:
                    break
                k = free.pop(); futs[ex.submit(one, w, ports[k % len(ports)])] = k
            if not futs:
                break
            fin, _ = cf.wait(list(futs), return_when=cf.FIRST_COMPLETED)
            for fu in fin:
                free.append(futs.pop(fu)); r = fu.result(); r["since_start_s"] = round(r["end"] - t0, 1); R.append(r)
                out.write(json.dumps(r, ensure_ascii=False) + "\n"); out.flush()
    el = time.time() - t0
    ok = [r for r in R if not r["card"].get("error")]
    ticks = {}
    for r in R:
        ticks.setdefault(r["win"], []).append(r)
    tick_done = {k: max(x["since_start_s"] for x in v) for k, v in sorted(ticks.items())
                 if len(v) == sum(1 for w in W if w["win"] == k)}
    warm = [r for r in R if r["since_start_s"] >= 60]
    span = (max(r["since_start_s"] for r in warm) - 60) if warm else 0
    cps = len(warm) / span if span > 0 else 0
    per_hour = len([w for w in W])          # windows in one broadcast hour of these sources
    summ = {"tag": tag, "ports": ports, "workers": workers, "sources": n_src, "cards": len(R), "seconds": round(el),
            "cards_per_s_after_1min": round(cps, 3), "hour_windows": per_hour,
            "projected_min_per_broadcast_hour": round(per_hour / cps / 60, 1) if cps else None,
            "projected_min_per_hour_80_sources": round(per_hour * 80 / n_src / cps / 60, 1) if cps else None,
            "tick_done_s": tick_done,
            "bad_json": sum(r["card"].get("error") == "bad json" for r in R),
            "errors": sum(bool(r["card"].get("error")) and r["card"].get("error") != "bad json" for r in R),
            "truncated": sum(r.get("finish") == "length" for r in R),
            "items_mean": round(sum(len(r["card"].get("items", [])) for r in ok) / max(len(ok), 1), 2),
            "in_tokens_mean": round(sum(r.get("in_tokens") or 0 for r in ok) / max(len(ok), 1)),
            "out_tokens_mean": round(sum(r.get("out_tokens") or 0 for r in ok) / max(len(ok), 1)),
            "card_secs_median": sorted(r["secs"] for r in R)[len(R) // 2] if R else None}
    json.dump(summ, open(f"{D}/summary_{tag}.json", "w"), indent=1); print(json.dumps(summ), flush=True)


V3 = "--v3" in sys.argv

if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(sys.argv[2])
    else:
        a = sys.argv
        nsrc = int(a[a.index("--sources") + 1]) if "--sources" in a else 0
        run(a[2], a[3], [int(p) for p in a[4].split(",")], int(a[5]), float(a[6]), "--qwen" in a, nsrc)
