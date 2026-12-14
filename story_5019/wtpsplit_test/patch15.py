"""Put the re-translations (s15/retrans.json) into the live stories -> s15/live (a copy of s14/live31b: split/ patched,
tags/ ctx/ ctx31/ copied unchanged). A chunk wholly in a story: its English replaced. A 12B chunk whose sentences two
stories share: the new sentences are divided at the place that best matches the old division. A 31B edge piece: its
part replaced. Writes s15/patched.json (old / new text per story).
   python patch15.py"""
import json, os, shutil, sys, difflib, collections
W = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, W)
from align15 import align, seg_data, norm
from sents import sentences
from loops15 import run as reps
SRC, DST = f"{W}/s14/live31b", f"{W}/s15/live"
R = json.load(open(f"{W}/s15/retrans.json"))
if os.path.exists(DST): shutil.rmtree(DST)
os.makedirs(DST)
for d in ("tags", "ctx", "ctx31"): shutil.copytree(f"{SRC}/{d}", f"{DST}/{d}")
os.makedirs(f"{DST}/split")
EN, TM = seg_data()
CH = {u["seg"]: u for k, u in R.items() if k.startswith("chunk:")}
PC = {(k.split(":")[1], u["seg"]): u for k, u in R.items() if k.startswith("piece:")}
holders = collections.defaultdict(list)                     # chunk -> [(story id, old sentence range)]
SPLIT = {}
for f in sorted(os.listdir(f"{SRC}/split")):
    SPLIT[f] = json.load(open(f"{SRC}/split/{f}"))
for f, d in SPLIT.items():
    for s in d["stories"]:
        for g, a, b, how in align(s, EN):
            if g in CH and how != "rest": holders[g].append((s["id"], a, b, how))
# 12B chunks shared by two stories: old sentence counts per story -> cut point in the new sentences
cut_text = {}
for g, L in holders.items():
    if len(L) < 2: continue
    old_s = [norm(x) for x in sentences(EN[g])]; new_s = [norm(x) for x in sentences(CH[g]["new"])]
    first = [x for x in old_s if x and x in next(s for f, d in SPLIT.items() for s in d["stories"] if s["id"] == L[0][0])["text"]]
    k = len(first); target = " ".join(old_s[:k])
    best = max(range(1, len(new_s)), key=lambda c: difflib.SequenceMatcher(None, " ".join(new_s[:c]), target).ratio()) if len(new_s) > 1 else 1
    cut_text[(L[0][0], g)] = " ".join(new_s[:best]); cut_text[(L[1][0], g)] = " ".join(new_s[best:])
    print(f"shared chunk {g}: old {k}+{len(old_s) - k} sentences -> new {best}+{len(new_s) - best}\n  {L[0][0]} gets: {cut_text[(L[0][0], g)][:300]}\n  {L[1][0]} gets: {cut_text[(L[1][0], g)][:300]}")
out, n = {}, collections.Counter()
for f, d in SPLIT.items():
    for s in d["stories"]:
        P = align(s, EN); t = s["text"]; pieces = []; changed = False
        for g, a, b, how in P:
            sl = t[a:b]; lead = sl[:len(sl) - len(sl.lstrip())]; trail = sl[len(sl.rstrip()):]
            rep = None
            if how != "rest" and g in CH: rep = cut_text.get((s["id"], g), CH[g]["new"])
            elif (s["id"], g) in PC: rep = PC[(s["id"], g)]["new"]
            if rep is not None and rep != sl.strip():
                pieces.append(lead + rep + trail); changed = True; n[how] += 1
            else: pieces.append(sl)
        if changed:
            new = "".join(pieces)
            out[s["id"]] = {"old": t, "new": new, "old_words": len(t.split()), "new_words": len(new.split()), "old_run": reps(t, 30)[0], "new_run": reps(new, 30)[0]}
            s["text"] = new
    json.dump(d, open(f"{DST}/split/{f}", "w"), ensure_ascii=False)
json.dump(out, open(f"{W}/s15/patched.json", "w"), ensure_ascii=False, indent=1)
print(f"stories patched {len(out)}, parts replaced {dict(n)}; words {sum(v['old_words'] for v in out.values())} -> {sum(v['new_words'] for v in out.values())}; "
      f"stories with a 4+ run left {sum(v['new_run'] >= 4 for v in out.values())} (was {sum(v['old_run'] >= 4 for v in out.values())})")
