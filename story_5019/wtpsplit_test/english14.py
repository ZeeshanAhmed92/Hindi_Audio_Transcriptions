"""PLAN12 phase 3: English text of every NEW story. A segment wholly inside one story -> its 14 Nov Sarvam English
(clips_nov14/trans.jsonl, unchanged); a segment cut by a story start -> each piece's regional text -> Sarvam (clippipe.
translate prompt + max_tokens). Writes s14/stories/split/<slot>.json in the storypipe format (English channels: the old
14 Nov stories copied unchanged, only for the hours that were split).
   python english14.py <port,port> [--dry]"""
import concurrent.futures as cf, json, os, shutil, sys, time, requests
B = os.path.dirname(os.path.abspath(__file__)); C = os.path.expanduser("~/.cache/translate_bakeoff/clips_nov14")
PORTS = [int(p) for p in sys.argv[1].split(",")]; DRY = "--dry" in sys.argv
O = os.environ.get("E14_OUT", f"{B}/s14/stories/split"); os.makedirs(O, exist_ok=True); SG = os.environ.get("E14_SEG", f"{B}/s14/seg")
D = json.load(open(f"{B}/s14/units14.json")); SEG = {g["seg"]: g for v in D.values() for g in v["segs"]}
T = {}
for l in open(f"{C}/trans.jsonl"):
    for g in json.loads(l)["segs"]: T[g["seg"]] = g["en"]
S = {}
for f in sorted(os.listdir(SG)):
    if f.endswith(".json"): r = json.load(open(f"{SG}/{f}")); S[r["slot"]] = r
HRS = sorted({r["hour"] for r in S.values()})
stories, jobs = {}, {}
for sid, r in S.items():
    U = r["units"]; st = r["story_starts"] + [len(U)]; seg_n = {}
    for u in U: seg_n[u["seg"]] = seg_n.get(u["seg"], 0) + 1
    L = []
    for a, b in zip(st, st[1:]):
        us = U[a:b]; parts = []                       # [(seg, full?, regional piece)]
        for u in us:
            if parts and parts[-1][0] == u["seg"]: parts[-1][2].append(u["text"])
            else: parts.append([u["seg"], None, [u["text"]]])
        for p in parts:
            p[1] = sum(1 for u in us if u["seg"] == p[0]) == seg_n[p[0]]
            p[2] = " ".join(p[2])
            if not p[1]: jobs[(sid, a, p[0])] = p[2]
        L.append((a, us, parts))
    stories[sid] = L
print(f"{len(S)} slots, {sum(len(x) for x in stories.values())} stories, {len(jobs)} pieces to translate "
      f"({sum(len(t.split()) for t in jobs.values())} words), hours {HRS}", flush=True)
if DRY: sys.exit()


def one(i_kv):
    i, (k, text) = i_kv; t = time.time()
    for attempt in range(4):
        try:
            r = requests.post(f"http://127.0.0.1:{PORTS[i % len(PORTS)]}/v1/chat/completions", timeout=900, json={
                "messages": [{"role": "system", "content": "Translate the text below to English."}, {"role": "user", "content": text}],
                "temperature": 0, "top_k": 1, "max_tokens": 4 * len(text.split()) + 200, "chat_template_kwargs": {"enable_thinking": False}}).json()
            if "choices" in r: return k, (r["choices"][0]["message"]["content"] or "").strip(), r["choices"][0].get("finish_reason")
        except Exception:
            pass
        time.sleep(5 * (attempt + 1))
    return k, "", "error"


t0 = time.time(); TR = {}
with cf.ThreadPoolExecutor(32) as ex:
    for n, (k, en, fin) in enumerate(ex.map(one, enumerate(jobs.items()))):
        TR[k] = (en, fin)
        if n % 1000 == 0: print(f"{time.strftime('%T')} pieces {n}/{len(jobs)} {time.time() - t0:.0f} s", flush=True)
t_tr = time.time() - t0
fins = {}
for f in TR.values(): fins[f[1]] = fins.get(f[1], 0) + 1
n_st = 0
for sid, L in stories.items():
    r = S[sid]; out = []
    for i, (a, us, parts) in enumerate(L):
        en = [T.get(seg, "") if full else TR[(sid, a, seg)][0] for seg, full, _ in parts]
        g0, g1 = SEG[parts[0][0]], SEG[parts[-1][0]]
        out.append({"id": f"{sid}_{i + 1:03d}", "type": us[0]["type"], "start": g0["air_start"], "end": g1["air_end"],
                    "start_sec": g0["start"], "end_sec": g1["end"], "segs": sorted({p[0] for p in parts}), "n_sent": len(us),
                    "text": " ".join(" ".join(x.replace("**", "").split()) for x in en if x.strip()),
                    "regional": " ".join(p[2] for p in parts), "pieces": sum(not p[1] for p in parts)})
    n_st += len(out)
    json.dump({**{k: r[k] for k in ("slot", "channel", "channel_name", "lang", "air")}, "stories": out}, open(f"{O}/{sid}.json", "w"), ensure_ascii=False)
ne = 0
for f in os.listdir(f"{C}/stories/split"):                   # English channels: the old stories, unchanged
    d = json.load(open(f"{C}/stories/split/{f}"))
    if d["lang"] == "english" and d["air"][:13].replace(" ", " ") in {h for h in HRS}:
        shutil.copy(f"{C}/stories/split/{f}", f"{O}/{f}"); ne += 1
json.dump({"pieces": len(jobs), "translate_s": round(t_tr, 1), "finish": fins, "stories_indian": n_st, "english_slots": ne},
          open(f"{O}/../english14_timing.json", "w"))
print(f"{time.strftime('%T')} done: {n_st} Indian stories, pieces {len(jobs)} in {t_tr:.0f} s finish {fins}; English slots copied {ne}", flush=True)
