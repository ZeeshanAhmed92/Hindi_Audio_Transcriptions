"""LLM as a yes/no judge at search time (user 2026-11-15: "if we use LLM at the time of search ... only matching of query
with stories, no generation"): query "UP elections" vs labelled 14 Nov stories; compares with the reranker's verdict;
measures stories/second.   python judge_test.py <port> <tag> [parallel]"""
import concurrent.futures as cf, json, os, sys, time, requests
PORT, TAG = int(sys.argv[1]), sys.argv[2]; NP = int(sys.argv[3]) if len(sys.argv) > 3 else 8
D = os.path.expanduser("~/.cache/translate_bakeoff/clips_nov14/stories/index")
M = {s["id"]: s for s in json.load(open(f"{D}/meta.json"))}
Q = "UP elections"
Y = "Y"; N = "N"; U = "?"
LAB = {
 # explicit matches
 **{s: Y for s in "357966065_012 357966746_040 357966200_055 356759271_041 357823758_063 356759569_016 357824590_005 357824454_061 356759569_010 356657343_098 357823955_008 357823856_078 357823758_003 357823758_017".split()},
 "357965586_001": U,
 # same news, context only (twins) and others
 "357203420_058": Y, "357203054_031": Y, "357824087_095": Y, "357203700_064": Y, "356657465_055": Y, "356656957_153": Y,
 "357965586_039": Y, "356656957_021": Y, "356656982_001": Y, "356759469_046": Y, "357203700_043": Y, "356759669_008": Y,
 "356760069_037": Y, "357203532_054": Y, "356759719_072": Y, "357965486_020": Y, "357203476_049": Y, "357203532_008": Y,
 "357965586_030": Y, "357203420_002": Y, "357823364_013": Y, "357966065_024": Y, "357203420_030": Y,
 "357823364_026": U, "357824454_014": U, "357824454_026": U, "357824021_009": U, "357824021_035": U, "357824590_024": U,
 "357823364_031": U, "357824590_021": U, "357966746_053": U,
 # not about UP elections
 **{s: N for s in """357965963_111 357823922_092 357203980_088 356759669_011 356657223_130 356657223_064 356759469_008
   356656982_039 357965963_058 357203054_005 356656621_010 357824454_031 356656621_047 356657391_023 357824320_019
   357203364_039 356759719_078 357966606_023 357966472_040 357824420_107 357203560_023 356657367_058 356656885_012
   357202970_077 356656957_058 357203420_027 356759768_081 357202970_058 357965963_136 356657367_079 356759144_118
   356759419_068 357966711_077 357966711_037 357966641_003 356656645_090 356657343_038 356759519_018 357965452_005
   356656621_005 357965895_023 357203588_073 356759196_009 357203980_034 357823430_020 356759719_032 357203812_041
   357967903_038 357823529_038""".split()},
}
CONTEXT = {"357203054_031", "357824087_095", "356657465_055", "356656957_153", "356656957_021", "357203700_043", "356759669_008",
           "356760069_037", "357203532_054", "356759719_072", "357203476_049", "357203532_008", "357823364_013", "357203420_030",
           "356759469_046", "357965586_039"}          # labelled Y but the story does not say "UP elections" / "Uttar Pradesh ... election"
SYS = "You check whether a TV news story matches a search. Reply with one word: yes or no."


def ask(sid):
    s = M[sid]; words = s["text"].split(); text = " ".join(words[:300]) + (" ..." if len(words) > 300 else "")
    u = (f"Search: {Q}\n\nStory ({s['channel_name']}, {s['start']}):\n{text}\n\n"
         "Does this story match the search? It matches when it is about what the search asks for, also when it does not "
         "use the same words but is clearly about it (for example the parties, leaders, places or events of that subject). "
         "Reply yes or no.")
    t = time.time()
    r = requests.post(f"http://127.0.0.1:{PORT}/v1/chat/completions", json={"messages": [{"role": "system", "content": SYS},
                      {"role": "user", "content": u}], "max_tokens": 2, "temperature": 0}, timeout=600).json()
    a = r["choices"][0]["message"]["content"].strip().lower()
    return sid, a, r.get("usage", {}).get("prompt_tokens"), time.time() - t


rr = {}
for b in (6, 5, 4):
    for x in json.load(open(f"ue_b{b}.json"))["rows"]: rr[x["story_id"]] = x["rr"]
ids = sorted(LAB); t0 = time.time()
with cf.ThreadPoolExecutor(NP) as ex: R = list(ex.map(ask, ids))
wall = time.time() - t0
out = {sid: {"llm": a, "tok": tok, "lab": LAB[sid], "rr": rr.get(sid)} for sid, a, tok, _ in R}
json.dump({"tag": TAG, "wall": wall, "n": len(ids), "rows": out}, open(f"judge_{TAG}.json", "w"), indent=0)


def score(name, yes):
    tp = sum(yes(s) and LAB[s] == Y for s in ids); fp = sum(yes(s) and LAB[s] == N for s in ids)
    py = sum(LAB[s] == Y for s in ids); ctx = sum(yes(s) for s in CONTEXT)
    print(f"  {name:28} finds {tp}/{py} relevant (context-only {ctx}/{len(CONTEXT)}) | wrong yes {fp}/{sum(LAB[s] == N for s in ids)}")


print(f"{TAG}: {len(ids)} stories in {wall:.1f} s = {len(ids) / wall:.1f} stories/s, prompt tokens median "
      f"{sorted(o['tok'] or 0 for o in out.values())[len(out) // 2]}")
score("LLM yes", lambda s: out[s]["llm"].startswith("yes"))
score("reranker Match (>=0.10)", lambda s: (rr.get(s) or 0) >= 0.10)
score("reranker Match+Lower (>=.04)", lambda s: (rr.get(s) or 0) >= 0.04)
for s in ids:
    o = out[s]
    if (o["llm"].startswith("yes")) != (LAB[s] == Y) and LAB[s] != U:
        print(f"    LLM {o['llm']:4} label {LAB[s]} rr {o['rr']} | {M[s]['text'][:140]}")
