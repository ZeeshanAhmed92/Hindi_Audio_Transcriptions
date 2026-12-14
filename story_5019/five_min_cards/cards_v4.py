"""Cards v4 (user 2026-11-02: "every headline its own entry, apply retry, no card should be empty").
   python cards_v4.py <windows json> <tag> <ports e.g. 11441,11442> <workers> [--limit N]
Prompt = v3 (cards5.py) + a headlines round-up gives EVERY headline its own item (even a one-line mention), up to 15
items. Passes, all written to cards_<tag>.jsonl (the indexer keeps the last good record of a window):
  1. every window, max_tokens 3072
  2. windows whose card failed (error, bad JSON, cut off at the token limit, no item at all, or ads only while the window
     has speech): again with max_tokens 4096 and a reminder to list every story
  3. still failing: the window split into two halves by lines, each carded on its own, items merged (shorter input and
     output, so it fits)
A port that refuses connections is rested for a minute and its windows go back to the queue, so a dead server cannot
drain the run (the 2026-11-01 18:11 failure). summary_<tag>.json counts every pass and any window left without a card."""
import concurrent.futures as cf, json, os, sys, time, urllib.request
from cards5 import CARD5_V3

D = os.path.dirname(os.path.abspath(__file__))
CARD_V4 = CARD5_V3.replace(
    " A headlines round-up holds several short stories: give each its own item.", "").replace(
    "At most 10 items.",
    "A headlines round-up or news summary lists several short stories: EVERY headline is its own item, even a one-line "
    "mention; never put two different stories in one item. At most 15 items.")
assert "EVERY headline" in CARD_V4
RETRY_HINT = ("\nYour previous answer was invalid, cut off or listed no news. Answer again with every news story of THESE "
              "lines as its own item, compact.")


def speech_words(lines):
    return sum(len(l.split(" ", 1)[1].split()) for l in lines.split("\n") if " " in l)


def bad(r, w):
    c = r["card"]
    if c.get("error") or r.get("finish") == "length":
        return "failed"
    its = [x for x in c.get("items", []) if isinstance(x, dict)]
    if not its:
        return "no items"
    if not any(not x.get("ad") and (x.get("about") or "").strip() for x in its) and speech_words(w["lines"]) >= 60:
        return "ads only"
    return None


def ask(w, port, max_tokens, hint=""):
    p = CARD_V4.format(lang=w["lang"].title(), channel=w["channel"], before=w["before"], lines=w["lines"]) + hint
    body = {"messages": [{"role": "user", "content": p}], "temperature": 0, "max_tokens": max_tokens,
            "response_format": {"type": "json_object"}}
    t = time.time()
    try:
        d = json.load(urllib.request.urlopen(urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
            {"Content-Type": "application/json"}), timeout=1800))
    except urllib.error.URLError as e:
        if isinstance(getattr(e, "reason", None), ConnectionRefusedError) or "refused" in str(e).lower():
            return None                                            # dead port: the caller requeues
        return {"card": {"error": str(e)[:300]}, "secs": round(time.time() - t, 2)}
    except Exception as e:
        return {"card": {"error": str(e)[:300]}, "secs": round(time.time() - t, 2)}
    raw = d["choices"][0]["message"].get("content") or ""
    try:
        card = json.loads(raw)
        if not isinstance(card, dict):
            card = {"error": "bad json", "raw": raw[:3000]}
    except Exception:
        card = {"error": "bad json", "raw": raw[:3000]}
    u = d.get("usage", {})
    return {"card": card, "secs": round(time.time() - t, 2), "in_tokens": u.get("prompt_tokens"),
            "out_tokens": u.get("completion_tokens"), "finish": d["choices"][0].get("finish_reason")}


def halves(w):
    ls = w["lines"].split("\n"); k = max(1, len(ls) // 2)
    a = dict(w, lines="\n".join(ls[:k])); b = dict(w, lines="\n".join(ls[k:]), before=" ".join(ls[max(0, k - 2):k]))
    return [a, b] if ls[k:] else [a]


def run_pass(windows, ports, workers, job, out, log):
    """job(w, port) -> record or None (port refused). Returns {id: record}."""
    rest = {p: 0.0 for p in ports}; got = {}; queue = list(windows); n = 0
    with cf.ThreadPoolExecutor(workers) as ex:
        futs = {}
        while queue or futs:
            while queue and len(futs) < workers:
                live = [p for p in ports if rest[p] <= time.time()]
                if not live:
                    time.sleep(5); break
                w = queue.pop(0); port = live[n % len(live)]; n += 1
                futs[ex.submit(job, w, port)] = (w, port)
            if not futs:
                continue
            fin, _ = cf.wait(list(futs), timeout=30, return_when=cf.FIRST_COMPLETED)
            for fu in fin:
                w, port = futs.pop(fu); r = fu.result()
                if r is None:
                    rest[port] = time.time() + 60; queue.append(w)
                    log(f"port {port} refused; resting it 60 s, window {w['id']} requeued")
                    if all(t > time.time() for t in rest.values()) and len(queue) > workers * 4:
                        time.sleep(30)
                    continue
                got[w["id"]] = r; out.write(json.dumps(r, ensure_ascii=False) + "\n"); out.flush()
    return got


def main():
    a = sys.argv
    W = json.load(open(a[1])); tag = a[2]; ports = [int(p) for p in a[3].split(",")]; workers = int(a[4])
    if "--limit" in a:
        W = W[:int(a[a.index("--limit") + 1])]
    W.sort(key=lambda w: (w["win"], w["slot"]))
    byid = {w["id"]: w for w in W}
    out = open(f"{D}/cards_{tag}.jsonl", "w"); t0 = time.time()
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)
    summ = {"tag": tag, "windows": len(W), "passes": []}

    def single(passno, max_tokens, hint):
        def job(w, port):
            r = ask(w, port, max_tokens, hint)
            if r is None:
                return None
            return {"id": w["id"], "slot": w["slot"], "win": w["win"], "lang": w["lang"], "port": port, "pass": passno, **r,
                    "end": time.time(), "since_start_s": round(time.time() - t0, 1)}
        return job

    def split_job(w, port):
        items, parts = [], []
        for h in halves(w):
            r = ask(h, port, 4096, RETRY_HINT)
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
    for passno, job, name in ((1, single(1, 3072, ""), "all windows"), (2, single(2, 4096, RETRY_HINT), "retry"),
                              (3, split_job, "split in halves")):
        if not todo:
            break
        t = time.time(); log(f"pass {passno} ({name}): {len(todo)} windows")
        got = run_pass(todo, ports, workers, job, out, log)
        for i, r in got.items():
            if not bad(r, byid[i]) or i not in final:
                final[i] = r
        reasons = {i: bad(final[i], byid[i]) for i in got}
        todo = [byid[i] for i, why in reasons.items() if why]
        ok = sum(1 for why in reasons.values() if not why)
        p = {"pass": passno, "windows": len(got), "ok": ok, "secs": round(time.time() - t),
             "cards_per_s": round(len(got) / max(1, time.time() - t), 3),
             "still_bad": dict(sorted({why: sum(1 for x in reasons.values() if x == why) for why in set(reasons.values()) if why}.items())),
             "out_tokens_mean": round(sum(r.get("out_tokens") or 0 for r in got.values()) / max(1, len(got)))}
        summ["passes"].append(p); log(json.dumps(p))
    left = {i: bad(final[i], byid[i]) for i in byid if i not in final or bad(final[i], byid[i])} if final else {}
    left.update({i: "never answered" for i in byid if i not in final})
    its = [x for r in final.values() if not r["card"].get("error") for x in r["card"].get("items", []) if isinstance(x, dict)]
    summ.update({"seconds": round(time.time() - t0), "left_without_good_card": left,
                 "ads_only_quiet_windows": sum(1 for i, r in final.items() if not bad(r, byid[i]) and not any(
                     not x.get("ad") for x in r["card"].get("items", []) if isinstance(x, dict))),
                 "items": len(its), "news_items": sum(1 for x in its if not x.get("ad")),
                 "items_per_window": round(len(its) / max(1, len(final)), 2)})
    json.dump(summ, open(f"{D}/summary_{tag}.json", "w"), indent=1); log("done " + json.dumps(summ)[:600])


if __name__ == "__main__":
    main()
