"""Second pass on a split (as in the 2-3 Oct test, where it lifted Gemma 4 26B from 0.83 to 0.88): every cut the first pass
made is shown to the LLM with the sentences around it, and it answers NEW (a different story / headline / ad / programme
part starts here) or SAME (the same story goes on). SAME cuts are removed; back-to-back ad items become one ad item.
   python verify.py seg_<set>_<model>_<prompt>.json <port[,port]> [parallel]  -> seg_<set>_<model>_<prompt>v.json"""
import json, os, sys, re, time, requests, concurrent.futures as cf
SRC = sys.argv[1]; PORTS = [int(p) for p in sys.argv[2].split(",")]; NP = int(sys.argv[3]) if len(sys.argv) > 3 else 2
R = json.load(open(SRC)); U = R["units"]
Q = ("These are consecutive sentences from the English translation of an Indian TV news channel (the speech recognition and "
     "translation can have errors).\n\nBEFORE:\n{before}\n\nAFTER:\n{after}\n\nDoes the first AFTER sentence start a NEW item -- a "
     "different news story, a different headline, an advertisement or promotion, or a programme opening/closing -- or does it "
     "continue the SAME story as the BEFORE sentences (same event, same report, same discussion)? Answer with one word: NEW or SAME.")


def ask(prompt, port):
    r = requests.post(f"http://127.0.0.1:{port}/v1/chat/completions", timeout=600, json={
        "messages": [{"role": "user", "content": prompt}], "temperature": 0, "top_k": 1, "max_tokens": 5,
        "chat_template_kwargs": {"enable_thinking": False}}).json()
    return (r.get("choices") or [{}])[0].get("message", {}).get("content", "") or ""


# cuts = starts of stories, except where a sample run begins (a run start is always a story start)
cut = []
for i, u in enumerate(U):
    if i == 0 or (R["set"] == "sample" and U[i - 1]["run"] != u["run"]):
        continue
    if u["start"] and not u.get("cont"):
        cut.append(i)
def job(k_i):
    k, i = k_i; lo = i - 1
    while lo > 0 and i - lo < 4 and not (R["set"] == "sample" and U[lo - 1]["run"] != U[i]["run"]): lo -= 1
    hi = i
    while hi + 1 < len(U) and hi - i < 3 and not (R["set"] == "sample" and U[hi + 1]["run"] != U[i]["run"]): hi += 1
    a = ask(Q.format(before="\n".join(U[j]["text"] for j in range(lo, i)), after="\n".join(U[j]["text"] for j in range(i, hi + 1))),
            PORTS[k % len(PORTS)])
    return i, "SAME" if re.search(r"\bSAME\b", a, re.I) else "NEW", a
t0 = time.time(); same = set()
with cf.ThreadPoolExecutor(NP) as ex:
    for i, v, a in ex.map(job, enumerate(cut)):
        if v == "SAME": same.add(i)
for i in same:
    U[i]["start"] = False; U[i]["merged"] = True
    U[i]["type"] = U[i - 1]["type"] if U[i - 1]["type"] == U[i]["type"] else U[i]["type"]
# back-to-back ad items -> one item
for i in range(1, len(U)):
    if U[i]["start"] and U[i]["type"] == "ad" and U[i - 1]["type"] == "ad" and not (R["set"] == "sample" and U[i - 1]["run"] != U[i]["run"]):
        U[i]["start"] = False; U[i]["ad_merged"] = True
# rebuild stories exactly as split.py does
sys.argv = [sys.argv[0]]
B = os.path.dirname(os.path.abspath(SRC))
runs = json.load(open(f"{B}/{'sample' if R['set'] == 'sample' else 'aajtak_0900'}.json"))
CH = {(r["run"], c["seg"]): (r, c) for r in runs for c in r["chunks"]}
stories, cur, prev = [], None, None
for u in U:
    if cur is None or (u["run"] != prev and R["set"] == "sample") or (u["start"] and not u.get("cont")):
        cur = {"sents": [], "type": u["type"]}; stories.append(cur)
    cur["sents"].append(u); prev = u["run"]
out = []
for k, s in enumerate(stories):
    r0, c0 = CH[(s["sents"][0]["run"], s["sents"][0]["seg"])]; r1, c1 = CH[(s["sents"][-1]["run"], s["sents"][-1]["seg"])]
    out.append({"id": k + 1, "channel": r0["channel_name"], "lang": r0["lang"], "type": s["type"], "start": c0["air_start"],
                "end": c1["air_end"], "segs": sorted({x["seg"] for x in s["sents"]}), "n_sent": len(s["sents"]),
                "text": " ".join(x["text"] for x in s["sents"]), "run": r0["run"]})
R.update(stories=out, units=U, prompt=R["prompt"] + "v", verify={"cuts": len(cut), "same": len(same), "secs": round(time.time() - t0, 1)})
R["secs"] = round(R["secs"] + time.time() - t0, 1)
dst = SRC.replace(".json", "v.json"); json.dump(R, open(dst, "w"), ensure_ascii=False, indent=1)
print(f"{dst}: {len(cut)} cuts checked, {len(same)} judged SAME, {len(out)} items, {time.time() - t0:.0f} s", flush=True)
