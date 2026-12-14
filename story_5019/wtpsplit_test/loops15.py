"""Translation loops (user 2026-11-28 "fix the repeat loop"): a phrase (1-15 words) said back to back 4+ times in the
English that the regional source does not repeat as often (source run + 3). General rule, no word lists.
   python loops15.py   -> s15/loops.json (chunks of clips_nov14/trans.jsonl + live stories that hold a loop)"""
import json, os, re, collections
BK = os.path.expanduser("~/.cache/translate_bakeoff"); C = f"{BK}/clips_nov14"; W = os.path.dirname(os.path.abspath(__file__))
TOK = re.compile(r"[^\s.,!?;:\"'“”‘’()\[\]{}<>|।॥…—–-]+")       # space-split words without punctuation (\w breaks Indic matras)


def run(text, nmax=15):
    """-> (most back-to-back repeats of one phrase, phrase length, token start) over the text's words."""
    t = [x.lower() for x in TOK.findall(text or "")]; best = (1, 0, 0)
    for n in range(1, nmax + 1):
        i = 0
        while i + 2 * n <= len(t):
            k = 1
            while t[i + k * n:i + (k + 1) * n] == t[i:i + n]: k += 1
            if k > best[0]: best = (k, n, i)
            i += max(1, (k - 1) * n) if k > 1 else 1
    return best


def is_loop(en, src):
    k, n, _ = run(en)
    return k >= 4 and k >= run(src)[0] + 3, k, n


if __name__ == "__main__":
    SRC = {}
    for l in open(f"{C}/asr.jsonl"):
        d = json.loads(l)
        if d.get("ok"):
            for i, g in enumerate(d["segments"]): SRC[d["slot"] * 10000 + d["piece"] * 100 + i] = g["text"]
    out, fin = {}, collections.Counter()
    for l in open(f"{C}/trans.jsonl"):
        for g in json.loads(l)["segs"]:
            if g.get("finish") == "source": continue
            lp, k, n = is_loop(g["en"], SRC.get(g["seg"], ""))
            if lp or g.get("finish") == "length":
                out[g["seg"]] = {"loop": lp, "reps": k, "n": n, "finish": g.get("finish"), "src_reps": run(SRC.get(g["seg"], ""))[0],
                                 "en_words": len(g["en"].split()), "src_words": len(SRC.get(g["seg"], "").split())}
                fin[(lp, g.get("finish"))] += 1
    print("chunks:", dict(fin))
    meta = json.load(open(f"{BK}/clips_nov14/stories/index_ctx_31b_ctx/meta.json"))
    st = []
    for m in meta:
        k, n, i = run(m["text"])
        if k >= 4: st.append({"id": m["id"], "slot": m["slot"], "lang": m["lang"], "reps": k, "n": n,
                              "phrase": " ".join(TOK.findall(m["text"])[i:i + n]), "chunk_loop": any(g in out and out[g]["loop"] for g in m["segs"])})
    print("stories with a 4+ run:", len(st), "| english channel:", sum(s["lang"] == "english" for s in st),
          "| holding a looped chunk:", sum(s["chunk_loop"] for s in st))
    json.dump({"chunks": {str(k): v for k, v in out.items()}, "stories": st}, open(f"{W}/s15/loops.json", "w"), ensure_ascii=False)
