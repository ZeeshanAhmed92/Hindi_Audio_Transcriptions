"""PLAN12 scoring. python match12.py read    -> s14/read12.txt (blind unique rows) + s14/read12_key.json (hidden sides)
                 python match12.py score   -> R2 / R3 / verdict (needs s14/labels12.txt: "<code> g|b|j" per line)
Same row = same slot and time overlap >= 50% of the shorter story (English-channel stories are identical -> same id).
Hours: only the slot-hours that phase 2 split (both sides cut to them)."""
import collections, json, os, random, re, sys, zlib
B = os.path.dirname(os.path.abspath(__file__))
OLD, NEW = json.load(open(f"{B}/s14/search_old.json")), json.load(open(f"{B}/s14/search_new.json"))
HRS = {json.load(open(f"{B}/s14/seg/{f}"))["hour"] for f in os.listdir(f"{B}/s14/seg") if f.endswith(".json")}
MO = {m["id"]: m for m in json.load(open(os.path.expanduser("~/.cache/translate_bakeoff/clips_nov14/stories/index/meta.json")))}
MN = {m["id"]: m for m in json.load(open(f"{B}/s14/stories/index/meta.json"))}
KEYS = json.load(open(f"{B}/s14/keys12.json")); CAPN = 15


def hour(r): return r["air_time"][:13]
def ov(a, b):
    if a["slot_id"] != b["slot_id"]: return 0.0
    o = min(a["end_sec"], b["end_sec"]) - max(a["start_sec"], b["start_sec"])
    return max(0.0, o) / max(1e-6, min(a["end_sec"] - a["start_sec"], b["end_sec"] - b["start_sec"]))


def pair(ro, rn):
    ro = [r for r in ro if hour(r) in HRS]; rn = [r for r in rn if hour(r) in HRS]
    used, shared = set(), []
    for i, a in enumerate(ro):
        best = max(((ov(a, b), j) for j, b in enumerate(rn) if j not in used and (a["language"] != "english" or a["story_id"] == b["story_id"])),
                   default=(0, None))
        if best[0] >= 0.5: used.add(best[1]); shared.append((i, best[1]))
    so = {i for i, _ in shared}
    return ro, rn, [r for i, r in enumerate(ro) if i not in so], [r for j, r in enumerate(rn) if j not in used], len(shared)


def text_of(r, side):
    m = (MO if side == "old" else MN).get(r["story_id"]) or {}
    t = " ".join((m.get("text") or r["text"] or "").split()); w = t.split()
    return " ".join(w[:160]) + (f" ... [{len(w)} words]" if len(w) > 160 else "")


if sys.argv[1] == "read":
    rnd = random.Random(12); lines, key, stats = [], {}, {}
    for qi, q in enumerate(OLD):
        ro, rn, uo, un, sh = pair(OLD[q]["rows"], NEW[q]["rows"])
        so = rnd.sample(uo, CAPN) if len(uo) > CAPN else uo; sn = rnd.sample(un, CAPN) if len(un) > CAPN else un
        items = [("old", r) for r in so] + [("new", r) for r in sn]; rnd.shuffle(items)
        stats[q] = {"old": len(ro), "new": len(rn), "shared": sh, "uniq_old": len(uo), "uniq_new": len(un), "read_old": len(so), "read_new": len(sn)}
        lines.append(f"\n######## Q: {q}   (rows old {len(ro)} new {len(rn)} shared {sh}; unique to read {len(items)})")
        for n, (side, r) in enumerate(items, 1):
            code = f"{qi + 1:03d}-{n:02d}"; key[code] = {"q": q, "side": side, "id": r["story_id"]}
            lines.append(f"[{code}] {r['channel_name']} {r['air_time'][11:19]}-{r['end_time'][11:19]} {r['language']} {r['tag'].split(' ·')[0]} | {text_of(r, side)}")
    open(f"{B}/s14/read12.txt", "w").write("\n".join(lines) + "\n")
    json.dump({"key": key, "stats": stats}, open(f"{B}/s14/read12_key.json", "w"), indent=0)
    print("rows to read:", len(key)); [print(f"{q[:32]:32} {s}") for q, s in stats.items()]
else:
    K = json.load(open(f"{B}/s14/read12_key.json")); key, stats = K["key"], K["stats"]
    LAB = dict(re.findall(r"^\[?(\d{3}-\d{2})\]?\s+([gbj])\b", open(f"{B}/s14/labels12.txt").read(), re.M))
    miss = [c for c in key if c not in LAB]
    if miss: print("UNLABELLED:", len(miss), miss[:10])
    cnt = collections.defaultdict(collections.Counter)
    for c, v in key.items():
        if c in LAB: cnt[(v["q"], v["side"])][LAB[c]] += 1
    tot = {s: collections.Counter() for s in ("old", "new")}; print(f"{'question':32} side  rows uniq read  good border junk (scaled)")
    for q, s in stats.items():
        for side in ("old", "new"):
            c = cnt[(q, side)]; f = s[f"uniq_{side}"] / max(1, s[f"read_{side}"])
            sc = {k: c[k] * f for k in "gbj"}
            if q in json.load(open(f"{B}/s14/questions8.json"))["questions"]: tot[side].update(sc)
            print(f"{q[:32]:32} {side:4} {s[side]:5} {s[f'uniq_{side}']:4} {s[f'read_{side}']:4}  {sc['g']:5.1f} {sc['b']:5.1f} {sc['j']:5.1f}")
    dg, dj = tot["new"]["g"] - tot["old"]["g"], tot["new"]["j"] - tot["old"]["j"]
    r2 = "BETTER" if dg - dj >= 10 else "WORSE" if dg - dj <= -10 else "SAME"
    print(f"\nS8 unique rows (scaled): old good {tot['old']['g']:.1f} border {tot['old']['b']:.1f} junk {tot['old']['j']:.1f} | "
          f"new good {tot['new']['g']:.1f} border {tot['new']['b']:.1f} junk {tot['new']['j']:.1f}")
    print(f"R2: dGood {dg:+.1f} dJunk {dj:+.1f} -> (dGood - dJunk) {dg - dj:+.1f} -> {r2}")
    r3 = True
    for q, items in KEYS.items():
        items = [x for x in items if x["hour"] in HRS]; rec = {}
        for side, D in (("old", OLD), ("new", NEW)):
            rows = [r for r in D[q]["rows"] if hour(r) in HRS]
            rec[side] = sum(any(ov({"slot_id": x["slot"], "start_sec": x["start_sec"], "end_sec": x["end_sec"]}, r) > 0 for r in rows) for x in items)
        ro, rn = rec["old"] / max(1, len(items)), rec["new"] / max(1, len(items)); ok = rn >= ro - 0.03; r3 &= ok
        print(f"R3 {q:30} items {len(items):3}  old found {rec['old']:3} ({ro:.1%})  new found {rec['new']:3} ({rn:.1%})  {'ok' if ok else 'LOST > 3 points'}")
    v = "BETTER" if r2 == "BETTER" and r3 else "SAME" if r2 == "SAME" and r3 else "WORSE"
    print(f"VERDICT: search with regional-split stories {v}")
