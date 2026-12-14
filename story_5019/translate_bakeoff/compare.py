"""Side-by-side Excel of every translator's raw output + automatic checks (facts, no verdicts).
   python compare.py <out xlsx> tag:Label [tag:Label ...]"""
import json, os, re, sys, statistics as st, collections
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
B = os.path.dirname(os.path.abspath(__file__)); OUT = sys.argv[1]
SYS = [a.split(":", 1) for a in sys.argv[2:]]
runs = json.load(open(f"{B}/sample.json"))
O = {t: {(o["run"], o["seg"]): o for o in map(json.loads, open(f"{B}/out_{t}.jsonl"))} for t, _ in SYS}
INDIC = re.compile(r"[ऀ-෿]")
STOPW = set("The A An In On At For To And Or Of But He She It They We I You This That These Those His Her Their Our Its "
            "There Here So Now Also Then When What Who Why How Mr Mrs Ms Dr Sir Yes No Not Is Are Was Were Be Been".split())
def words(s): return re.findall(r"[\w'’-]+", s or "")
def keys(s):
    """names and numbers in an English output: digits, and capitalised words not at the start of a sentence"""
    s = s or ""; out = set(re.findall(r"\d[\d,.]*\d|\d", s))
    for m in re.finditer(r"(?<![.!?:\"“]\s)(?<!^)\b([A-Z][a-zA-Z]{2,})\b", s):
        if m.group(1) not in STOPW: out.add(m.group(1).lower())
    return {k.replace(",", "") for k in out}
def repeats(s):
    w = [x.lower() for x in words(s)]; g = collections.Counter(tuple(w[i:i + 4]) for i in range(len(w) - 3))
    return [" ".join(k) for k, n in g.items() if n >= 3]
rows, flags = [], collections.defaultdict(collections.Counter)
for r in runs:
    for c in r["chunks"]:
        k = (r["run"], c["seg"]); en = {t: (O[t].get(k) or {}).get("en", "") for t, _ in SYS}
        n = {t: len(words(e)) for t, e in en.items()}; ks = {t: keys(e) for t, e in en.items()}
        row = {"run": r["run"], "channel": r["channel_name"], "lang": r["lang"], "start": c["air_start"], "end": c["air_end"],
               "src": c["text"], "src_words": len(c["text"].split()), "en": en, "chk": {}}
        for t, _ in SYS:
            others = [n[u] for u, _ in SYS if u != t]; med = st.median(others) if others else 0; f = []
            o = O[t].get(k) or {}
            if not en[t]: f.append("NO OUTPUT")
            if med and n[t] < 0.6 * med and med - n[t] >= 8: f.append(f"much shorter than the others ({n[t]} vs {med:.0f} words)")
            if med and n[t] > 1.7 * med and n[t] - med >= 8: f.append(f"much longer than the others ({n[t]} vs {med:.0f} words)")
            rp = repeats(en[t]);  f += [f"repeats: {rp[0]}"] if rp else []
            if INDIC.search(en[t] or ""): f.append("Indian script left untranslated")
            cnt = collections.Counter(x for u, _ in SYS if u != t for x in ks[u])
            miss = sorted(x for x, m in cnt.items() if m >= 2 and x not in ks[t] and x not in (en[t] or "").lower())
            if miss: f.append("names/numbers the other models have, missing here: " + ", ".join(miss[:8]))
            low = " ".join(en[u] or "" for u, _ in SYS if u != t).lower()
            only = sorted(x for x in ks[t] if x not in low and not x.isdigit())
            if only: f.append("names only this model wrote: " + ", ".join(only[:8]))
            if o.get("mode") == "chunk" and o.get("note"): f.append("chunk by chunk (" + o["note"].split(";")[0] + ")")
            row["chk"][t] = f
            for x in f: flags[t][x.split(" (")[0].split(":")[0]] += 1
            flags[t]["chunks"] += 1; flags[t]["words"] += n[t]
        rows.append(row)
wb = Workbook(); S = wb.active; S.title = "Summary"
H = Font(bold=True, color="FFFFFF"); FILL = PatternFill("solid", fgColor="4F81BD"); WRAP = Alignment(wrap_text=True, vertical="top")
def head(ws, cols, widths):
    ws.append(cols)
    for cell, w in zip(ws[1], widths): cell.font, cell.fill = H, FILL; ws.column_dimensions[cell.column_letter].width = w
    ws.freeze_panes = "A2"
kinds = ["NO OUTPUT", "much shorter than the others", "much longer than the others", "repeats", "Indian script left untranslated",
         "names/numbers the other models have, missing here", "names only this model wrote", "chunk by chunk"]
head(S, ["Model", "Chunks", "English words"] + [k[0].upper() + k[1:] for k in kinds], [34, 9, 13] + [16] * len(kinds))
for t, lab in SYS: S.append([lab, flags[t]["chunks"], flags[t]["words"]] + [flags[t][k] for k in kinds])
for row in S.iter_rows(min_row=1): [setattr(c, "alignment", WRAP) for c in row]
X = wb.create_sheet("Side by side")
head(X, ["5-min run", "Channel", "Language", "Chunk start", "Chunk end", "Original transcript"] + [lab for _, lab in SYS]
     + [f"Checks: {lab}" for _, lab in SYS], [16, 18, 10, 19, 19, 60] + [55] * len(SYS) + [28] * len(SYS))
for r in rows:
    X.append([r["run"], r["channel"], r["lang"], r["start"], r["end"], r["src"]] + [r["en"][t] for t, _ in SYS]
             + ["; ".join(r["chk"][t]) for t, _ in SYS])
for row in X.iter_rows(min_row=2): [setattr(c, "alignment", WRAP) for c in row]
X.auto_filter.ref = X.dimensions
if os.path.exists(f"{B}/notes.txt"):
    N = wb.create_sheet("How it was run"); head(N, ["", ""], [24, 150])
    for line in open(f"{B}/notes.txt"):
        if "|" in line: N.append(line.rstrip("\n").split("|", 1))
    for row in N.iter_rows(min_row=2): [setattr(c, "alignment", WRAP) for c in row]
wb.save(OUT); print(OUT)
for t, lab in SYS: print(lab, dict(flags[t]))
