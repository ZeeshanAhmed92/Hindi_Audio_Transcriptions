"""Developer-plan test (user 2026-11-21 "ok free gpus and proceed"), CPU part done BEFORE the GPU window.
Test 1 = context prompt v2 (developer's JSON fields + his rule wording, schema-forced JSON, fixed instructions FIRST so
llama.cpp can reuse the cached prefix) vs the live context prompt (ctxpipe.CQ) on the same 14 Nov news stories.
Test 2 = NEW/SAME cut check: one request per cut (live) vs one request per clip (developer's batching), same first pass.
   python prep.py   -> prepared.json (1,000 random news stories + the 5 known wrong-line stories), ticks.json, frozen.json"""
import hashlib, json, os, random, sys
D = os.path.dirname(os.path.abspath(__file__)); B = "/home/mediaplanet/.cache/translate_bakeoff"; S = f"{B}/clips_nov14/stories"
sys.path.insert(0, B); sys.path.insert(0, D)
import ctxpipe as cp
import v2prompt as v2

meta, news, twins, nb = cp.load()
known = list(json.load(open(f"{B}/up_check/recall_check_nov20/wrong_ctx_inputs.json")))
idx = {m["id"]: i for i, m in enumerate(meta)}
ids = sorted(meta[i]["id"] for i in news)
rng = random.Random("devplan-2026-11-21"); rng.shuffle(ids)
pick = ids[:1000]; READ = pick[:60]                       # reading sample fixed now, before any output
pick += [k for k in known if k not in pick]
cur = {}
for f in os.listdir(f"{S}/ctx"):
    if f.endswith(".json"): cur.update(json.load(open(f"{S}/ctx/{f}"))["ctx"])

rows = []
for sid in pick:
    i = idx[sid]; m = meta[i]; w = m["text"].split()
    story = " ".join(w[:cp.STORY_W]) + (" ..." if len(w) > cp.STORY_W else "")
    p, n = nb.get(i, (None, None))
    before = ("... " + " ".join(meta[p]["text"].split()[-cp.NB_W:])) if p is not None else "(none)"
    after = (" ".join(meta[n]["text"].split()[:cp.NB_W]) + " ...") if n is not None else "(none)"
    tw = [{"id": meta[j]["id"], "channel": meta[j]["channel_name"], "time": meta[j]["start"][11:16], "sim": s,
           "text": " ".join(meta[j]["text"].split()[:cp.TW_W])} for j, s in twins.get(i, [])]
    others = "\n".join(f"- {t['channel']} ({t['time']}): {t['text']} ..." for t in tw) or "(none)"
    c = cur.get(sid, {})
    rows.append({"id": sid, "known": sid in known, "read": sid in READ, "words": len(w), "channel": m["channel_name"],
                 "start": m["start"], "old_prompt": cp.prompt(meta, i, twins, nb),
                 "v2_prompt": v2.HEAD + v2.TAIL.format(channel=m["channel_name"], time=m["start"], text=story, before=before,
                                                       after=after, others=others),
                 "src": {"story": story, "before": before, "after": after, "twins": [t["text"] for t in tw]},
                 "cur": {"context": c.get("context", ""), "parts": c.get("parts", {}), "tone": c.get("tone"),
                         "category": c.get("category")}})
json.dump(rows, open(f"{D}/prepared.json", "w"), ensure_ascii=False)

# ---- test 2: two typical 14 Nov ticks (median cut count of hour 09 and hour 19), clips + previous-clip context ----
import clippipe as cpp
T = {g["seg"]: g["en"] for r in cpp.jl_read("trans.jsonl") for g in r["segs"]}
done = {(r["slot"], r["piece"]): r for r in cpp.jl_read("split.jsonl")}; C = cpp.clips(); TICKS = [("2026-11-14 09", 5), ("2026-11-14 19", 8)]
ticks = []
for hour, k in TICKS:
    pk = cpp.prev_key(hour, k); pslot = {c["channel"]: c for c in C.get(pk, [])} if pk else {}
    for c in C[(hour, k)]:
        ctxu, lt = [], None
        p = pslot.get(c["channel"])
        if p:
            segs = [g["seg"] for g in p["segs"]][-cpp.CTX:]; d = done.get((p["slot"], p["piece"]))
            ctxu = cpp.units_of({"segs": [g for g in p["segs"] if g["seg"] in segs]}, T)
            lt = d["units"][-1]["type"] if d and d["units"] else None
        ticks.append({"hour": hour, "tick": k, "slot": c["slot"], "channel": c["channel_name"], "units": cpp.units_of(c, T),
                      "ctx_units": ctxu, "prev_last_type": lt})
json.dump(ticks, open(f"{D}/ticks.json", "w"), ensure_ascii=False)

h = hashlib.sha256(json.dumps([pick, READ, v2.HEAD, v2.TAIL, v2.SCHEMA, v2.VB, [t["slot"] for t in ticks]]).encode()).hexdigest()
json.dump({"sha256": h, "stories": len(rows), "known": known, "read": READ, "ticks": TICKS, "clips": len(ticks)},
          open(f"{D}/frozen.json", "w"), indent=1)
print(f"{len(rows)} stories ({sum(r['known'] for r in rows)} known, {len(READ)} to read), {len(ticks)} clips; "
      f"with a twin {sum(1 for r in rows if r['src']['twins'])}; sha {h[:12]}")
