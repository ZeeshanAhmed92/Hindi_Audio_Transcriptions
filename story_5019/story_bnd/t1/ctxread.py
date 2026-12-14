"""PLAN14 test 1: blind reading sheet. 60 of the 300 ctxspeed13 stories (random.Random(14).shuffle, first 60); per story the
prompt's data (story, just before, just after, other channels) and the 4 answers (31B, 26B-A4B, Qwen3.5-9B, 12B-it) in a
random order A-D. Key -> read14_key.json (not opened until all 60 are labelled).   python ctxread.py"""
import json, os, random, sys
W = os.path.expanduser("~/.cache/wtpsplit_test"); T = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, W)
import ctx31; cp = ctx31.cp
meta, todo, twins, nb = ctx31.load(); idx = {m["id"]: i for i, m in enumerate(meta)}
A = {t: json.load(open(f"{W}/s13_ctx_{t}.json"))["answers"] for t in ("26b", "qwen9b", "12b")}
ids = sorted(A["26b"]); random.Random(14).shuffle(ids); ids = ids[:60]
key, out = {}, []
for n, sid in enumerate(ids, 1):
    i = idx[sid]; m = meta[i]; w = m["text"].split()
    ans = {"31b": A["26b"][sid]["31b"], **{t: A[t][sid]["model"]["raw"] for t in A}}
    tags = list(ans); random.Random(1400 + n).shuffle(tags); key[n] = {"id": sid, **{"ABCD"[k]: t for k, t in enumerate(tags)}}
    p, q = nb.get(i, (None, None))
    out.append(f"=== {n}  {m['channel_name']} {m['start']}  ({len(w)} words)\nSTORY: " + " ".join(w[:cp.STORY_W]) + (" ..." if len(w) > cp.STORY_W else "")
               + "\nBEFORE: " + (("... " + " ".join(meta[p]["text"].split()[-cp.NB_W:])) if p is not None else "(none)")
               + "\nAFTER: " + ((" ".join(meta[q]["text"].split()[:cp.NB_W]) + " ...") if q is not None else "(none)")
               + "\nOTHERS:\n" + ("\n".join(f"- {meta[j]['channel_name']} ({meta[j]['start'][11:16]}): " + " ".join(meta[j]["text"].split()[:cp.TW_W]) + " ..."
                                          for j, _ in twins.get(i, [])) or "(none)")
               + "\n" + "\n".join(f"[{'ABCD'[k]}] " + " | ".join(l.strip() for l in ans[t].strip().splitlines() if l.strip()) for k, t in enumerate(tags)) + "\n")
open(f"{T}/read14.txt", "w").write("\n".join(out)); json.dump(key, open(f"{T}/read14_key.json", "w"), indent=1)
print(len(out), "stories;", sum(len(x) for x in out), "chars")
