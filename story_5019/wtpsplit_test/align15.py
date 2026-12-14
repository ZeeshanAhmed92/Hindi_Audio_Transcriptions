"""Story text -> its parts, one per 30-s chunk, with the chunk's air time (user 2026-11-28: "instead of separate stories
text and time" -> show the part of a long story that says the words, with its own time). A story's text was written as
" ".join of its chunks' English (31B split: whole chunks + re-translated edge pieces; 12B split: whole sentences of the
chunks, the first / last chunk partly). Each chunk's English (clips_nov14/trans.jsonl) is found in the text in order
(whole, else its run of sentences); text no chunk explains (a re-translated edge piece) goes to the chunk(s) missing
there. The parts always join back to the exact story text.
   python align15.py <index dir>      -> report only"""
import json, os, re, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sents import sentences
BK = os.path.expanduser("~/.cache/translate_bakeoff"); C = f"{BK}/clips_nov14"
norm = lambda x: " ".join((x or "").replace("**", "").split())


def seg_data(slots=None, en_override=None):
    """-> EN {seg: normalized English}, TM {seg: (start_sec, end_sec) in the slot}"""
    EN, TM = {}, {}
    for l in open(f"{C}/trans.jsonl"):
        d = json.loads(l)
        if slots is None or d["slot"] in slots:
            for g in d["segs"]: EN[g["seg"]] = norm(g["en"])
    for l in open(f"{C}/asr.jsonl"):
        d = json.loads(l)
        if (slots is None or d["slot"] in slots) and d.get("ok"):
            for i, g in enumerate(d["segments"]): TM[d["slot"] * 10000 + d["piece"] * 100 + i] = (d["piece"] * 300 + float(g["start"]), d["piece"] * 300 + float(g["end"]))
    if en_override: EN.update(en_override)
    return EN, TM


def _sent_run(text, ss, cur):
    """longest run of consecutive sentences of one chunk found back to back in text at/after cur -> (a, b) or None."""
    best = None
    for i, x in enumerate(ss):
        if not x: continue
        a = text.find(x, cur)
        if a < 0: continue
        b = a + len(x); j = i + 1
        while j < len(ss):
            y = ss[j]
            if not y: j += 1; continue
            if text.startswith(" " + y, b): b += 1 + len(y); j += 1
            else: break
        if best is None or a < best[0] or (a == best[0] and b > best[1]): best = (a, b)
        break                                                   # the first sentence found at/after cur starts the run
    return best


MIN_JUMP = 25          # a match that skips unexplained text must be at least this long (no "Yes." found far ahead)


def _spans(m, EN):
    text = m["text"]; cur = 0; found = []
    for g in m["segs"]:
        e = EN.get(g, "")
        if not e: continue
        ok = lambda a, b: a >= 0 and (not text[cur:a].strip() or b - a >= MIN_JUMP)
        a = text.find(e, cur)
        r = _sent_run(text, [norm(x) for x in sentences(e)], cur)
        if r and not ok(*r): r = None
        if ok(a, a + len(e)) and (r is None or a <= r[0]):
            found.append((g, a, a + len(e), "whole")); cur = a + len(e)
        elif r:
            found.append((g, r[0], r[1], "sentences")); cur = r[1]
        else:
            found.append((g, None, None, "missing"))
    return found


def align(m, EN):
    """-> [[seg, a, b, how]] character ranges that partition m["text"] in broadcast order (how = whole | sentences |
    rest); text no chunk explains goes to the chunks missing there, else to the chunk before (or after) it."""
    text = m["text"]; found = _spans(m, EN); parts, pos, pend = [], 0, []

    def gap(upto):
        nonlocal pos
        if text[pos:upto].strip():
            if pend:                                            # split the gap over the missing chunks at spaces
                cuts = [pos] + [text.find(" ", pos + (upto - pos) * (j + 1) // len(pend)) for j in range(len(pend) - 1)] + [upto]
                cuts = [min(max(c if c >= 0 else upto, pos), upto) for c in cuts]
                for j, g in enumerate(pend):
                    if text[cuts[j]:cuts[j + 1]].strip(): parts.append([g, cuts[j], cuts[j + 1], "rest"])
            elif parts: parts[-1][2] = upto
            else: parts.append([None, pos, upto, "rest"])
        elif parts: parts[-1][2] = upto
        pend.clear(); pos = upto

    for g, a, b, how in found:
        if how == "missing": pend.append(g); continue
        gap(a)
        if parts and parts[-1][0] is None: parts[-1] = [g, parts[-1][1], b, how]      # leading text joins the first chunk
        else: parts.append([g, a, b, how])
        pos = b
    gap(len(text))
    if parts and parts[0][0] is None: parts[0][0] = m["segs"][0] if m["segs"] else None
    if parts: parts[0][1] = 0; parts[-1][2] = len(text)
    for x, y in zip(parts, parts[1:]): y[1] = x[2]                                  # contiguous: no character lost
    return parts


if __name__ == "__main__":
    meta = json.load(open(f"{sys.argv[1]}/meta.json"))
    EN, TM = seg_data()
    c, bad = collections.Counter(), []
    chars = collections.Counter()
    for m in meta:
        P = align(m, EN)
        ok = "".join(m["text"][a:b] for g, a, b, how in P) == m["text"] and all(m["text"][a:b].strip() for g, a, b, how in P)
        c["joins back" if ok else "DOES NOT JOIN"] += 1
        if not ok and len(bad) < 5: bad.append(m["id"])
        for g, a, b, how in P: chars[how] += b - a; c["parts"] += 1; c["no time"] += g not in TM
        c["one part"] += len(P) == 1
    tot = sum(chars.values())
    print(dict(c), {k: f"{v / tot:.1%}" for k, v in chars.items()}, "bad:", bad)
