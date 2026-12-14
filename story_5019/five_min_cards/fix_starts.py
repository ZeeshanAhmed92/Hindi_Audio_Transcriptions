"""Story times from the database SEGMENTS (user 2026-11-03 21:15: "i want chunks timing in 5019 same as in 5003"):
  - a story whose first words ("starts") were found in the chunk's re-cut 30 s lines: the segment holding that moment;
  - not found (18% of entries; E4B wrote "starts" in English for an Indian-language chunk 100% of the time it did that):
    bge-reranker-v2-m3 reads the card's English summary with every segment between the previous and the next placed
    story of the chunk, and the best-scoring segment is the story's place (it reads every language; no word matching);
  - each entry's time = that segment's start, as the live search shows it; end = the next story's start segment.
  --check N: the reranker placement on N entries whose start WAS found, scored against the found segment (how often
             it picks that segment, the next one, or within 30 s) -- before trusting it for the 18%.
Vectors and entry texts do not change: items_<out>.json gets "seg" / "start" / "end" / "placed" ("words", "reranker",
"chunk start"), item_vecs and ads are copied.
   python fix_starts.py <prefix in> <prefix out> [--check N]      (reranker on CUDA_VISIBLE_DEVICES, fp16)"""
import bisect, json, os, random, shutil, sys, time
import numpy as np, torch

C = "/home/mediaplanet/.cache/five_min_cards"; S = f"{C}/sentq"
sys.path.insert(0, S); sys.path.insert(0, "/home/mediaplanet/Projects/Hindi_Audio_Transcriptions")
import cardsearch as cs  # noqa: E402
import psycopg2  # noqa: E402
from sentence_transformers import CrossEncoder  # noqa: E402

PIN, POUT = sys.argv[1], sys.argv[2]
CHECK = int(sys.argv[sys.argv.index("--check") + 1]) if "--check" in sys.argv else 0
TAGS = ("v13_31oct", "v13_276", "v13_1nov")
I = json.load(open(f"{S}/items{PIN}.json"))
W = {w["id"]: w for w in json.load(open(f"{C}/windows_v4_7h.json"))}
cards = {}
for t in TAGS:
    for l in open(f"{C}/cards_{t}.jsonl"):
        r = json.loads(l)
        if not r["card"].get("error"):
            cards[r["id"]] = r
F = [x for wid, r in cards.items() for x in r["card"].get("items", []) if isinstance(x, dict) and not x.get("ad")]
assert len(F) == len(I) and all(cs.doc(f) == i["doc"] for f, i in zip(F, I)), "index and cards differ"

con = psycopg2.connect(host=os.path.expanduser("~/pg_hindi_test"), port=5433, dbname="transcriptions")
cur = con.cursor()
cur.execute("SELECT slot_id, id, start_sec, end_sec, text FROM segments WHERE slot_id = ANY(%s) ORDER BY slot_id, start_sec",
            (sorted({i["slot"] for i in I}),))
SEG = {}
for sid, seg, st, en, tx in cur.fetchall():
    SEG.setdefault(sid, []).append((float(st), float(en), seg, tx or ""))
con.close()
print(f"{len(I)} entries, {sum(map(len, SEG.values()))} segments in {len(SEG)} slots", flush=True)


def seg_at(slot, t):
    """index of the segment the moment t (seconds into the hour) falls in: the last one starting at or before t + 1"""
    ss = SEG.get(slot) or []
    k = bisect.bisect_right([s[0] for s in ss], t + 1) - 1
    return max(0, k)


def in_window(slot, lo, hi):
    return [k for k, s in enumerate(SEG.get(slot) or []) if lo - 2 <= s[0] < hi]


rr = CrossEncoder("BAAI/bge-reranker-v2-m3", device="cuda", max_length=256); rr.model.half()


def place(jobs):
    """jobs: (entry index, slot, candidate segment indexes) -> {entry index: best segment index}"""
    pairs, idx = [], []
    for n, slot, ks in jobs:
        for k in ks:
            pairs.append((F[n].get("about") or I[n]["doc"], SEG[slot][k][3])); idx.append((n, k))
    out = {}
    if pairs:
        p = rr.predict(pairs, batch_size=128, activation_fn=torch.nn.Sigmoid(), show_progress_bar=False)
        for (n, k), x in zip(idx, p):
            if n not in out or x > out[n][1]:
                out[n] = (k, float(x))
    return {n: k for n, (k, _) in out.items()}


# entries per chunk, in card order; found = the first words were located in the chunk's lines
byw = {}
for i in I:
    byw.setdefault(i["wid"], []).append(i["n"])
found = {}
import multiprocessing  # noqa: E402
order = list(byw.items())
with multiprocessing.get_context("fork").Pool(12) as pool:         # difflib over every word position: CPU-bound
    ST = pool.map(cs._win_starts, [(W[wid]["lines"], [F[n] for n in ns]) for wid, ns in order], chunksize=8)
for (wid, ns), ts in zip(order, ST):
    for n, t in zip(ns, ts):
        found[n] = None if t is None else seg_at(I[n]["slot"], t)
nf = sum(v is None for v in found.values())
print(f"first words found for {len(found) - nf} entries, not found for {nf} ({nf / len(found):.1%})", flush=True)


def bounds(wid, ns, j, placed):
    """candidate segments for entry ns[j]: after the previous placed story, before the next placed one, inside the chunk"""
    w = W[wid]; lo, hi = w["win"] * 300, w["win"] * 300 + 300; slot = w["slot"]
    prev = max([SEG[slot][placed[m]][0] for m in ns[:j] if placed.get(m) is not None] or [lo - 2])
    nxt = min([SEG[slot][placed[m]][0] for m in ns[j + 1:] if placed.get(m) is not None] or [hi])
    ks = [k for k in in_window(slot, lo, hi) if prev <= SEG[slot][k][0] <= nxt] or in_window(slot, lo, hi)
    return ks


if CHECK:
    random.seed(11)
    test = random.sample([n for n, v in found.items() if v is not None], CHECK)
    jobs = []
    for n in test:
        wid = I[n]["wid"]; ns = byw[wid]; j = ns.index(n)
        others = {m: found[m] for m in ns if m != n}            # place it as if its own first words were missing
        jobs.append((n, I[n]["slot"], bounds(wid, ns, j, others)))
    t = time.time(); got = place(jobs)
    same = sum(got[n] == found[n] for n in test); nexto = sum(abs(got[n] - found[n]) == 1 for n in test)
    near = sum(abs(SEG[I[n]["slot"]][got[n]][0] - SEG[I[n]["slot"]][found[n]][0]) <= 30 for n in test)
    cands = np.mean([len(j[2]) for j in jobs])
    print(f"CHECK on {CHECK} entries whose start was found ({cands:.1f} candidate segments each, {time.time() - t:.0f} s): "
          f"same segment {same / CHECK:.0%}, the neighbouring segment {nexto / CHECK:.0%}, within 30 s {near / CHECK:.0%}")
    sys.exit(0)

# placement: found entries first, then the rest chunk by chunk in the reranker (one batch for all)
placed = {n: found[n] for n in found}
jobs = []
for wid, ns in byw.items():
    for j, n in enumerate(ns):
        if found[n] is None:
            jobs.append((n, I[n]["slot"], bounds(wid, ns, j, placed)))
t = time.time(); got = place(jobs); print(f"placed {len(got)} entries by the reranker in {time.time() - t:.0f} s", flush=True)
for n, k in got.items():
    placed[n] = k
how = {}
for n in placed:
    how[n] = "words" if found[n] is not None else "reranker" if n in got else "chunk start"
for wid, ns in byw.items():
    slot = I[ns[0]]["slot"]; w = W[wid]
    for j, n in enumerate(ns):
        k = placed[n] if placed[n] is not None else seg_at(slot, w["win"] * 300)
        st = SEG[slot][k][0]
        later = [SEG[slot][placed[m]][0] for m in ns[j + 1:] if placed[m] is not None and SEG[slot][placed[m]][0] > st]
        old_end = I[n]["end"]                                   # the next item's start (ads included), line time
        end = min(later + [SEG[slot][seg_at(slot, old_end)][0] if old_end > st else w["win"] * 300 + 300])
        I[n].update(start=int(st), end=int(max(end, st + 1)), seg=SEG[slot][k][2], placed=how[n])
json.dump(I, open(f"{S}/items{POUT}.json", "w"), ensure_ascii=False)
shutil.copy(f"{S}/item_vecs{PIN}.npz", f"{S}/item_vecs{POUT}.npz")
if os.path.exists(f"{S}/ads{PIN}.json"):
    shutil.copy(f"{S}/ads{PIN}.json", f"{S}/ads{POUT}.json")
c = {k: sum(v == k for v in how.values()) for k in ("words", "reranker", "chunk start")}
print("placed by:", c, "->", f"{S}/items{POUT}.json")
