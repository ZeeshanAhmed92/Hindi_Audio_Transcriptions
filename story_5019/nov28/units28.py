"""28 Nov 2026 8-11 PM run (user 2026-11-29: "do same for 28 November ... 5 min clips with 5 sec overlap for next clips,
so that words which are cut at boundary can be retrieved"). Per slot-hour: the clip ASR records (pipe28.py asr) -> segments
in broadcast order with slot times (clip offset + segment time) -> at every clip join the repeated 5 s is removed ->
SaT-12l-sm newline probability after every word (= sat14.py, the 14 Nov 31B run).

Clip join: clip k starts 5 s before its nominal start, so the audio of the last 5 s of clip k-1 is decoded twice. The end
of clip k-1's last segment and the start of clip k's first segment are aligned with difflib matching blocks (the guards
of utils._overlap_char_cutoff: blocks >= 5 chars, anchored within 25 chars of the clip start, reaching within 30 chars
of the previous end, >= 10 chars matched). Unlike the in-clip merge (which keeps the previous text and trims the new
one), the join keeps the PREVIOUS clip up to where the repeat starts and the NEXT clip from there: the next clip has the
edge word whole, the previous clip has it cut. No alignment -> both kept (a little duplicate, nothing lost).
   ~/venvs/wtpsplit/bin/python units28.py <hour 20|21|22> [threads]   -> units/<slot>.json, edges_<hour>.json"""
import datetime, difflib, json, os, sys, time
D = os.path.dirname(os.path.abspath(__file__)); DAY = "2026-11-28"


def merge_edge(prev, curr, max_chars=200, min_block=5, max_gap=25, prev_end_gap=30, min_match=30, max_tail=160, density=0.6):
    """-> (a, b, matched): keep prev[:a] + curr[b:]; (len(prev), 0, 0) when no overlap is found. The cut is the first
    whole word of curr inside a matching block (same characters in both texts there), so prev keeps every word before
    it whole and curr gives that word and the rest (curr's first word can itself be cut by the clip start)."""
    pt = prev[-max_chars:]; off = len(prev) - len(pt); ch = curr[:max_chars]
    if not pt or not ch: return len(prev), 0, 0
    blocks, matched, curr_end, prev_end = [], 0, 0, 0
    for i, j, n in difflib.SequenceMatcher(None, pt, ch, autojunk=False).get_matching_blocks():
        if n < min_block: continue
        if not blocks:
            if j > max_gap: break
        elif j - curr_end > max_gap: break
        blocks.append((i, j, n)); curr_end, prev_end = j + n, i + n; matched += n
    if not blocks or matched < min_match or len(pt) - prev_end > prev_end_gap: return len(prev), 0, 0
    # a real repeat is the same ~5 s decoded twice: it sits at the very end of prev (<= max_tail chars) and most of the
    # aligned stretch matches on both sides (>= density); a stock phrase ("you are watching ...") matched far back in prev
    # with a gap of new text after it is not the repeat (11-29 test on the 14 Nov joins, which have no repeat at all)
    i0, j0 = blocks[0][0], blocks[0][1]
    if len(pt) - i0 > max_tail or matched < density * (prev_end - i0) or matched < density * (curr_end - j0): return len(prev), 0, 0
    for i, j, n in blocks:
        for d in range(n):
            q = j + d
            if q > 0 and ch[q - 1] == " " and ch[q] != " ": return off + i + d, q, matched
    return len(prev), 0, 0


def segments(s, recs):
    """slot -> segments with slot times; clip joins merged. recs: piece -> asr record."""
    air = datetime.datetime.fromisoformat(s["air"]); out, edges = [], []
    off = {p["i"]: p["offset"] for p in s["pieces"]}
    for k in sorted(recs):
        G = []
        for j, g in enumerate(recs[k]["segments"] or []):
            tx = " ".join((g.get("text") or "").split())
            if tx: G.append({"seg": s["slot"] * 10000 + k * 100 + j, "start": off[k] + float(g["start"]), "end": off[k] + float(g["end"]), "text": tx})
        if out and G and k - 1 in recs and off[k] < k * 300:           # a join with a 5-s repeat
            p, c = out[-1], G[0]; a, b, m = merge_edge(p["text"], c["text"])
            e = {"slot": s["slot"], "piece": k, "matched": m, "prev_cut": len(p["text"]) - a, "next_cut": b,
                 "prev_end": p["text"][-120:], "next_start": c["text"][:120]}
            if m:
                p["text"], c["text"] = p["text"][:a].rstrip(), c["text"][b:].lstrip()
                e["joined"] = (p["text"][-80:] + " ‖ " + c["text"][:80]).strip()
            edges.append(e)
            out = [x for x in out if x["text"]]; G = [x for x in G if x["text"]]
        out += G
    for g in out:
        g["air_start"] = (air + datetime.timedelta(seconds=g["start"])).strftime("%Y-%m-%d %H:%M:%S")
        g["air_end"] = (air + datetime.timedelta(seconds=g["end"])).strftime("%Y-%m-%d %H:%M:%S")
    return out, edges


if __name__ == "__main__":
    hour = sys.argv[1]; th = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    import numpy as np, torch
    torch.set_num_threads(th)
    from wtpsplit import SaT
    os.makedirs(f"{D}/units", exist_ok=True); t0 = time.time()
    S = {s["slot"]: s for s in json.load(open(f"{D}/slots_{DAY}_{hour}.json")) if s.get("pieces")}
    A = {}
    for l in open(f"{D}/asr.jsonl"):
        try: r = json.loads(l)
        except ValueError: continue                            # a line the next hour's ASR is still writing
        if r["ok"] and r["slot"] in S: A.setdefault(r["slot"], {})[r["piece"]] = r
    sat = SaT("sat-12l-sm"); EDGES = []; n_w = 0
    for sid, s in sorted(S.items()):
        if os.path.exists(f"{D}/units/{sid}.json"): continue
        segs, edges = segments(s, A.get(sid, {})); EDGES += edges
        words, ws = [], []
        for i, g in enumerate(segs):
            for w in g["text"].split(): words.append(w); ws.append(i)
        text = " ".join(words); starts, p = [], 0
        for w in words: starts.append(p); p += len(w) + 1
        pr = np.asarray(sat.predict_proba(text), float) if text else np.zeros(0)
        ends = starts[1:] + [len(text)]
        v = {**{x: s[x] for x in ("slot", "channel", "channel_name", "lang", "air")}, "hour": s["air"][:13], "segs": segs,
             "pieces": len(A.get(sid, {})), "words": words, "word_seg": ws,
             "pb": [round(float(pr[a:b].max()), 5) if b > a else 0.0 for a, b in zip(starts, ends)]}
        tmp = f"{D}/units/{sid}.json.tmp"; json.dump(v, open(tmp, "w"), ensure_ascii=False); os.replace(tmp, f"{D}/units/{sid}.json")
        n_w += len(words)
    json.dump(EDGES, open(f"{D}/edges_{hour}.json", "w"), ensure_ascii=False, indent=0)
    w = round(time.time() - t0, 1)
    rec = {"stage": "sat", "hour": f"{DAY} {hour}", "wall_s": w, "slots": len(S), "words": n_w, "threads": th, "edges": len(EDGES),
           "edges_joined": sum(1 for e in EDGES if e["matched"]), "chars_cut_prev": sum(e["prev_cut"] for e in EDGES if e["matched"]),
           "chars_cut_next": sum(e["next_cut"] for e in EDGES if e["matched"])}
    with open(f"{D}/timing.jsonl", "a") as f: f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)
