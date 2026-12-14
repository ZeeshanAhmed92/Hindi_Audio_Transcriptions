"""Scores + Excel for boundary_test.py (chunk-edge translation test, 15 Nov 2026). Automatic checks only; the yardstick
for every edge is Sarvam's translation of the two chunks joined into one paragraph (no edge inside).
   python boundary_report.py [out.xlsx]"""
import collections, json, os, re, sys
B = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, B)
import boundary_test as bt
WAYS = ["alone", "ctx15", "ctxfull"]
NAME = {"alone": "Chunk alone (now)", "ctx15": "+15 words of each neighbour", "ctxfull": "+whole neighbour chunks"}
STOP = set("The This That These Those There Then They Their Them What When Where Which Who Why How And But Also Now Here Its "
           "His Her Our Your You We Well Yes Okay So Today Sir Madam Look See Let After Before With From For Into Over Under "
           "Not One Two Some All Any Every Each Mr Mrs Ms Dr Shri Ji".split())


def words(t): return (t or "").split()


def sents(t): return [s for s in re.split(r"(?<=[.!?…])\s+", (t or "").strip()) if s]


def keys(t):
    """numbers and capitalised words that are not the first word of a sentence"""
    k = set(re.findall(r"\d[\d,.]*\d|\d", t or ""))
    for s in sents(t):
        for w in re.findall(r"[A-Za-z][\w'-]*", s)[1:]:
            if w[0].isupper() and len(w) >= 3 and w not in STOP: k.add(w.lower())
    return k


def grams(t, n=5):
    w = [x.lower().strip(".,!?;:\"'“”’") for x in words(t)]
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def load():
    R = bt.runs(); X = {}
    for l in open(bt.OUT):
        x = json.loads(l); X[(x["seg"], x["way"])] = x
    return R, X


def used(X, seg, way):
    x = X.get((seg, way)); a = X.get((seg, "alone"))
    if way == "alone" or (x and x.get("ok")): return (x or {}).get("en") or "", False
    return (a or {}).get("en") or "", True


def main():
    R, X = load(); S = {w: collections.Counter() for w in WAYS}; L = {w: [] for w in WAYS}; edges = []
    for r in R:
        ch = r["chunks"]
        for i, c in enumerate(ch):
            if any((c["seg"], w) not in X for w in WAYS): continue      # not translated (yet) by every way
            for w in WAYS:
                en, fb = used(X, c["seg"], w); s = S[w]; x = X.get((c["seg"], w)) or {}
                s["chunks"] += 1; s["fallback"] += fb; s["out_tok"] += x.get("out_tok", 0); s["in_tok"] += x.get("in_tok", 0)
                s["secs"] += x.get("secs", 0)
                if i + 1 < len(ch):
                    s["ends"] += 1; t = en.rstrip()
                    s["cut_end"] += t.endswith(("...", "…")) or not re.search(r"[.!?\"”’')]$", t)
                if i > 0:
                    s["starts"] += 1; m = re.search(r"[A-Za-z]", en)
                    s["frag_start"] += bool(m and m.group(0).islower())
        for i in range(len(ch) - 1):
            a, b = ch[i], ch[i + 1]; yard = (X.get((a["seg"], "pair")) or {}).get("en") or ""
            if not yard or any((g["seg"], w) not in X for g in (a, b) for w in WAYS): continue
            row = {"run": r["run"], "lang": r["lang"], "channel": r["channel"], "src_end": " ".join(words(a["text"])[-15:]),
                   "src_start": " ".join(words(b["text"])[:15]), "yard": yard}
            ky = keys(yard)
            for w in WAYS:
                ea, fa = used(X, a["seg"], w); eb, fb2 = used(X, b["seg"], w); both = ea + " " + eb; s = S[w]
                row[w + "_fb"] = "" if w == "alone" else ("; ".join(f"{n}: paragraphs merged, chunk alone used. Raw answer: " + (X.get((g["seg"], w)) or {}).get("out", "")[:700]
                                                                    for n, g, f in (("chunk", a, fa), ("next chunk", b, fb2)) if f))
                miss = sorted(k for k in ky if k not in both.lower())
                s["edges"] += 1; s["keys"] += len(ky); s["keys_missing"] += len(miss); s["edges_missing"] += bool(miss)
                L[w].append(len(words(both)) / max(1, len(words(yard))))
                s["dup"] += bool(grams(ea) & grams(eb))
                sa, sb = sents(ea), sents(eb)
                row[w] = (sa[-1] if sa else "") + "  ‖  " + (sb[0] if sb else ""); row[w + "_miss"] = ", ".join(miss)
            edges.append(row)
    out = {}
    for w in WAYS:
        s = S[w]; l = sorted(L[w])
        out[w] = {"chunks": s["chunks"], "context_fallback": s["fallback"], "cut_endings_pct": round(100 * s["cut_end"] / max(1, s["ends"]), 1),
                  "fragment_starts_pct": round(100 * s["frag_start"] / max(1, s["starts"]), 1), "edges": s["edges"],
                  "yardstick_names_numbers": s["keys"], "missing": s["keys_missing"],
                  "missing_pct": round(100 * s["keys_missing"] / max(1, s["keys"]), 1),
                  "edges_with_a_miss_pct": round(100 * s["edges_missing"] / max(1, s["edges"]), 1),
                  "length_vs_yardstick_median": round(l[len(l) // 2], 3) if l else None,
                  "shorter_than_yardstick_by_20pct": round(100 * sum(v < 0.8 for v in l) / max(1, len(l)), 1),
                  "edges_sharing_5_words_pct": round(100 * s["dup"] / max(1, s["edges"]), 1),
                  "out_tokens_per_chunk": round(s["out_tok"] / max(1, s["chunks"]), 1), "in_tokens_per_chunk": round(s["in_tok"] / max(1, s["chunks"]), 1),
                  "secs_per_chunk": round(s["secs"] / max(1, s["chunks"]), 2)}
    print(json.dumps(out, indent=1))
    hap = [e for e in edges if e["run"].startswith("IndiaTvYT_13") and "हापुड़" in e["src_end"]]
    for e in hap:
        print("HAPUR EDGE |", e["src_end"], "||", e["src_start"]); [print("  ", w, "|", e[w]) for w in WAYS]; print("   pair |", e["yard"][:400])
    if len(sys.argv) > 1: excel(sys.argv[1], out, edges)
    return out, edges


def excel(path, out, edges):
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    H = Font(bold=True, color="FFFFFF"); F = PatternFill("solid", fgColor="4F81BD"); W = Alignment(wrap_text=True, vertical="top")
    wb = Workbook()
    def sheet(t, cols, wid, first=False):
        ws = wb.active if first else wb.create_sheet(t); ws.title = t; ws.append(cols)
        for c, x in zip(ws[1], wid): c.font, c.fill = H, F; ws.column_dimensions[c.column_letter].width = x
        ws.freeze_panes = "A2"; return ws
    rows = [("Chunks translated", "chunks"), ("Context answer unusable -> chunk alone used", "context_fallback"),
            ("Chunk ends cut off ('...' or no full stop), % of chunk ends inside a run", "cut_endings_pct"),
            ("Chunk starts mid-sentence (lower-case first letter), % of chunk starts inside a run", "fragment_starts_pct"),
            ("Chunk edges checked", "edges"), ("Names and numbers in the yardstick (pair joined) at these edges", "yardstick_names_numbers"),
            ("... of them missing from the two chunk translations", "missing"), ("... missing, %", "missing_pct"),
            ("Edges with at least one name/number missing, %", "edges_with_a_miss_pct"),
            ("Words of the two chunks / words of the yardstick (median)", "length_vs_yardstick_median"),
            ("Edges 20%+ shorter than the yardstick, %", "shorter_than_yardstick_by_20pct"),
            ("Edges where both chunks share 5 words in a row (repeated text), %", "edges_sharing_5_words_pct"),
            ("Output tokens per chunk", "out_tokens_per_chunk"), ("Input tokens per chunk", "in_tokens_per_chunk"),
            ("Seconds per chunk (3 at a time, beside the live speech-to-text)", "secs_per_chunk")]
    s = sheet("Summary", ["Check"] + [NAME[w] for w in WAYS], [70, 22, 26, 26], True)
    for label, k in rows: s.append([label] + [out[w][k] for w in WAYS])
    for row in s.iter_rows(min_row=2): [setattr(c, "alignment", W) for c in row]
    e = sheet("Chunk edges", ["5-min run", "Language", "Original: end of chunk", "Original: start of next chunk"]
              + [f"{NAME[w]}: last sentence ‖ next chunk's first sentence" for w in WAYS] + [f"Missing vs yardstick: {NAME[w]}" for w in WAYS]
              + ["Yardstick: both chunks translated as one paragraph"] + [f"{NAME[w]}: answer not usable" for w in WAYS[1:]],
              [18, 10, 40, 40, 50, 50, 50, 18, 18, 18, 70, 60, 60])
    for x in edges:
        e.append([x["run"], x["lang"], x["src_end"], x["src_start"]] + [x[w] for w in WAYS] + [x[w + "_miss"] for w in WAYS] + [x["yard"]] + [x[w + "_fb"] for w in WAYS[1:]])
    for row in e.iter_rows(min_row=2): [setattr(c, "alignment", W) for c in row]
    e.auto_filter.ref = e.dimensions
    n = sheet("How it was run", ["", ""], [24, 150])
    for k, v in [
        ("Why", "User 15 Nov: 'ok test this' -- a sentence running over a 25-s chunk edge is cut in two and each half is translated "
                "alone (India TV 14 Nov 13:17: '...हापुड़ | जाकर आ चुके हैं' became 'Hapur...' | 'He has already arrived in Meerut')."),
        ("Ways", "Sarvam-Translate (8-bit), its own prompt (system 'Translate the text below to English.'), greedy. Chunk alone = now. "
                 "+15 words: three paragraphs (last 15 words of the previous chunk / the chunk / first 15 words of the next chunk), the "
                 "middle paragraph kept. +whole neighbours: the same with the whole previous and next chunk. When the answer did not come "
                 "back with one paragraph per input paragraph, the chunk-alone translation is used and counted."),
        ("Yardstick", "For every edge, the two chunks joined into ONE paragraph and translated: no edge inside, so nothing is cut. "
                      "Names (capitalised words not starting a sentence) and numbers in it are looked for in the two chunk translations "
                      "of each way. The yardstick is itself a model translation and can be wrong; this only shows what each way loses "
                      "against it."),
        ("Data", "The frozen bake-off sample: 24 five-minute runs, 300 database chunks, 9 languages (Hindi 5, Marathi 3, Bengali 3, "
                 "Telugu 3, Gujarati 3, Tamil 3, Malayalam 2, Punjabi 1, Assamese 1), + 6 five-minute clips of 14 Nov (the India TV "
                 "13:15 clip with the Hapur edge + 5 random Indian-language clips, seed 1115)."),
        ("Run", "15 Nov 2026, one Sarvam server on GPU 1 beside the live speech-to-text, 3 requests at a time. Raw model output, "
                "nothing corrected by hand."),
    ]: n.append([k, v])
    for row in n.iter_rows(min_row=2): [setattr(c, "alignment", W) for c in row]
    wb.save(path); print("saved", path)


if __name__ == "__main__":
    main()
