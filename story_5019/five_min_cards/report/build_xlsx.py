"""Client workbook: 5-minute news pipeline benchmarks (processing time, capacity, search accuracy).
Measured values are written as inputs (with their source noted); every derived number is a formula."""
import json, os, statistics as st
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.comments import Comment

C = os.path.expanduser("~/.cache/five_min_cards"); S = C + "/sentq"
OUT = os.path.expanduser("~/Downloads/News_Pipeline_Benchmark_2026-11-01.xlsx")

# ------------------------------------------------------------------ measured data
G = [json.loads(l) for l in open(f"{C}/pipe_g12p.jsonl")]
def pct(xs, p):
    xs = sorted(xs); return round(xs[min(len(xs) - 1, int(p * len(xs)))], 1)
STAGES = [("1. Transcript ready (Machine 1, includes ~10 s to fetch the clip)", lambda g: g["arrive"] - g["win_end"]),
          ("2. Story card written (Machine 2)", lambda g: g["card_end"] - g["win_end"]),
          ("3. Searchable (story card indexed)", lambda g: g["indexed"] - g["win_end"])]
stage_rows = [(n, pct([f(g) for g in G], .5), pct([f(g) for g in G], .9), pct([f(g) for g in G], 1.0)) for n, f in STAGES]
s12 = json.load(open(f"{C}/pipe_g12p_summary.json")); s26 = json.load(open(f"{C}/pipe_g26p_summary.json"))
per_round = [(int(k), v["median_s"], v["max_s"]) for k, v in s12["per_tick"].items()]
asr_rounds = [json.loads(l)["wall_s"] for l in open(f"{C}/logs/asr_full.log") if l.startswith("{")]
b_e4b = json.load(open(f"{C}/bench_bench_e4b_summary.json")); b_g12 = json.load(open(f"{C}/bench_bench_g12_summary.json"))

Q = json.load(open(f"{S}/queries.json")); P = json.load(open(f"{S}/pool.json")); depth = json.load(open(f"{S}/pool_depth.json"))
L = dict(l.rstrip("\n").split("\t")[:2] for l in open(f"{S}/labels.tsv") if "\t" in l)
card = json.load(open(f"{S}/card_out.json")); live = json.load(open(f"{S}/live_out.json")); live1 = json.load(open(f"{S}/live_out_first.json"))
LANG = {"en": "English", "hinglish": "Hinglish (Hindi in Latin script)", "hi": "Hindi (Devanagari)"}
review = []
for q in Q:
    if q.get("neg"):
        continue
    k = q["q"]; pcs = P[k]; r = {"id": k, "text": q["text"], "lang": LANG[q["style"]]}
    for sysn in ("card", "live"):
        top = [p for p in pcs if p["sys"] == sysn and not p["tail"]]; tail = [p for p in pcs if p["sys"] == sysn and p["tail"]]
        r[sysn] = [depth[k][sysn]["units"], len(top), sum(L[p["pid"]] == "G" for p in top),
                   sum(L[p["pid"]] in "GP" for p in top), depth[k][sysn]["tail_units"], len(tail),
                   sum(L[p["pid"]] == "G" for p in tail), sum(L[p["pid"]] in "GP" for p in tail)]
    r["card_secs"] = card[k]["secs"]; r["live_secs"] = live1[k]["done_s"]
    r["union"] = len({p["unit"] for p in pcs if not p["tail"] and L[p["pid"]] in "GP"})
    review.append(r)
negs = [(q["text"], card[q["q"]]["n_wide"], live[q["q"]]["total"]) for q in Q if q.get("neg")]

# ------------------------------------------------------------------ styles
F = "Arial"; NAVY = "1F3864"; GREY = "595959"
f_title = Font(name=F, size=16, bold=True, color=NAVY); f_sub = Font(name=F, size=10, italic=True, color=GREY)
f_sec = Font(name=F, size=12, bold=True, color=NAVY); f_head = Font(name=F, size=10, bold=True, color="FFFFFF")
f_body = Font(name=F, size=10); f_bold = Font(name=F, size=10, bold=True); f_note = Font(name=F, size=9, italic=True, color=GREY)
fill_head = PatternFill("solid", fgColor=NAVY); fill_band = PatternFill("solid", fgColor="F2F2F2")
fill_new = PatternFill("solid", fgColor="DDEBF7"); fill_key = PatternFill("solid", fgColor="E2EFDA")
thin = Side(style="thin", color="BFBFBF"); box = Border(left=thin, right=thin, top=thin, bottom=thin)
wrap = Alignment(wrap_text=True, vertical="top"); center = Alignment(horizontal="center", vertical="top", wrap_text=True)


SUB_SPAN = {"Summary": 3, "Processing Time": 8, "Capacity": 8, "Search Accuracy": 6, "Question Details": 11,
            "Review Data": 10, "Method & Notes": 2}


def title(ws, t, sub):
    ws["A1"] = t; ws["A1"].font = f_title
    ws["A2"] = sub; ws["A2"].font = f_sub; ws["A2"].alignment = Alignment(wrap_text=True, vertical="top")
    ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=SUB_SPAN[ws.title])
    ws.row_dimensions[2].height = 30
    ws.sheet_view.showGridLines = False


def section(ws, row, text):
    ws.cell(row=row, column=1, value=text).font = f_sec


def header(ws, row, labels, col=1):
    for i, h in enumerate(labels):
        c = ws.cell(row=row, column=col + i, value=h); c.font = f_head; c.fill = fill_head; c.alignment = center; c.border = box
    ws.row_dimensions[row].height = 32


def body(ws, row, values, col=1, fmts=None, bold=False, band=False, fills=None):
    for i, v in enumerate(values):
        c = ws.cell(row=row, column=col + i, value=v); c.font = f_bold if bold else f_body; c.border = box
        c.alignment = wrap if i == 0 else center
        if fmts and fmts[i]:
            c.number_format = fmts[i]
        if band:
            c.fill = fill_band
        if fills and fills[i]:
            c.fill = fills[i]


def note(ws, row, text, height=None):
    c = ws.cell(row=row, column=1, value=text); c.font = f_note; c.alignment = Alignment(wrap_text=False, vertical="top")
    if height:
        ws.row_dimensions[row].height = height


def widths(ws, ws_w):
    for col, w in ws_w.items():
        ws.column_dimensions[col].width = w


wb = Workbook()
ws_sum = wb.active; ws_sum.title = "Summary"
ws_pt = wb.create_sheet("Processing Time"); ws_cap = wb.create_sheet("Capacity")
ws_acc = wb.create_sheet("Search Accuracy"); ws_q = wb.create_sheet("Question Details")
ws_rd = wb.create_sheet("Review Data"); ws_m = wb.create_sheet("Method & Notes")
for ws, colr in ((ws_sum, NAVY), (ws_pt, "2E75B6"), (ws_cap, "2E75B6"), (ws_acc, "548235"), (ws_q, "548235"),
                 (ws_rd, "A6A6A6"), (ws_m, "A6A6A6")):
    ws.sheet_properties.tabColor = colr

# ================================================================== Processing Time
ws = ws_pt
title(ws, "Processing time: from broadcast to searchable",
      "Test hour: 31 Oct 2026, 21:00–22:00 IST, 92 TV news channels. Machine 1 transcribes; Machine 2 writes story cards "
      "(Gemma 4 12B) and indexes them. Each channel's 5-minute segment moves to the next step the moment it is ready.")
section(ws, 4, "A. Time from the end of each 5-minute segment until it is searchable")
header(ws, 5, ["Step", "Typical (minutes)", "90% of segments within (minutes)", "Worst case (minutes)",
               "Typical (seconds)", "90% within (seconds)", "Worst case (seconds)"])
for i, (n, a, b, c) in enumerate(stage_rows):
    r = 6 + i
    body(ws, r, [n, f"=E{r}/60", f"=F{r}/60", f"=G{r}/60", a, b, c],
         fmts=[None, "0.0", "0.0", "0.0", "0", "0", "0"], bold=(i == 2), fills=[None, fill_key, fill_key, fill_key, None, None, None] if i == 2 else None)
note(ws, 9, "Measured over all 1,104 segments of the hour (92 channels × 12 segments). Each step's time includes the steps before it.")
ws["E6"].comment = Comment("Clip fetch from the recorder assumed 10 s (measured 5-minute export: 7.4 s).", "Benchmark")

section(ws, 11, "B. When does each part of the 21:00–22:00 hour become searchable?")
header(ws, 12, ["Segment aired", "Segment ends", "Typical channel searchable by", "Last channel searchable by",
                "Typical delay (minutes)", "Worst delay (minutes)", "Typical delay (seconds)", "Worst delay (seconds)"])
for i, (k, med, mx) in enumerate(sorted(per_round)):
    r = 13 + i
    s_h, s_m = divmod(21 * 60 + 5 * k, 60); e_h, e_m = divmod(21 * 60 + 5 * (k + 1), 60)
    body(ws, r, [f"{s_h:02d}:{s_m:02d}–{e_h:02d}:{e_m:02d}", "=TIME(21,5,0)" if i == 0 else f"=B{r-1}+TIME(0,5,0)",
                 f"=B{r}+G{r}/86400", f"=B{r}+H{r}/86400", f"=G{r}/60", f"=H{r}/60", med, mx],
         fmts=[None, "hh:mm", "hh:mm:ss", "hh:mm:ss", "0.0", "0.0", "0", "0"], band=(i % 2 == 1))
LAST = 13 + len(per_round) - 1
body(ws, LAST + 2, ["Entire 21:00–22:00 hour searchable by", None, None, f"=MAX(D13:D{LAST})"],
     fmts=[None, None, None, "hh:mm:ss"], bold=True, fills=[None, None, None, fill_key])
body(ws, LAST + 3, ["Minutes after the hour ends", None, None, f"=(D{LAST+2}-B{LAST})*1440"],
     fmts=[None, None, None, "0.0"], bold=True, fills=[None, None, None, fill_key])
HOUR_DONE = f"'Processing Time'!D{LAST+2}"; HOUR_MIN = f"'Processing Time'!D{LAST+3}"

r0 = LAST + 6
section(ws, r0, "C. Compared with the current process (whole-hour files)")
header(ws, r0 + 1, ["", "Current process (hour files, transcripts only)", "New 5-minute pipeline"])
body(ws, r0 + 2, ["News aired 21:00–21:05: transcript ready (typical channel)",
                  '=TEXT(TIME(22,1,13),"hh:mm")&" – "&TEXT(TIME(22,38,31),"hh:mm")', "=B13+E6/86400"],
     fmts=[None, None, "hh:mm"], fills=[None, None, fill_new])
body(ws, r0 + 3, ["Entire 21:00 hour searchable", "=TIME(22,38,31)", f"=D{LAST+2}"], fmts=[None, "hh:mm", "hh:mm"],
     fills=[None, None, fill_new], band=True)
body(ws, r0 + 4, ["Story cards (who / what / where for every story)", "No", "Yes, for every 5-minute segment"],
     fills=[None, None, fill_new])
body(ws, r0 + 5, ["Top-10 search results that exactly match a sentence question", "='Search Accuracy'!C9", "='Search Accuracy'!B9"],
     fmts=[None, "0%", "0%"], fills=[None, None, fill_new], band=True)
ws.cell(row=r0 + 2, column=2).comment = Comment("Source: production database, 31 Oct 2026: the first 21:00-hour file finished "
                                                "transcription at 22:01:13, the last at 22:38:31 (transcripts only, no story cards).", "Benchmark")
note(ws, r0 + 7, "Current process: a channel's hour file is transcribed only after the hour has ended. In an earlier test (24 Oct 2026), "
     "writing story cards for whole-hour files took about 3 h 10 min per broadcast hour on the same GPUs.")
widths(ws, {"A": 58, "B": 17, "C": 22, "D": 22, "E": 17, "F": 17, "G": 15, "H": 15})
ws.freeze_panes = "A4"

# ================================================================== Capacity
ws = ws_cap
title(ws, "Capacity: can each machine keep up?",
      "Every channel sends a new 5-minute segment every 300 seconds, so each machine must finish a full round "
      "(all channels) in under 300 seconds to keep up.")
section(ws, 4, "A. Inputs (measured)")
header(ws, 5, ["Input", "Value", "Source"])
inp = [("Channels in the test", 92, "31 Oct 2026, 21:00–22:00 IST"),
       ("Time limit per round (seconds)", 300, "One new 5-minute segment per channel every 300 s"),
       ("Transcription: average round time, 92 channels (seconds)", "=AVERAGE(B27:B38)", "Measured, 12 rounds (table D)"),
       ("Transcription: slowest round, 92 channels (seconds)", "=MAX(B27:B38)", "Measured, 12 rounds (table D)"),
       ("Story cards per second, Gemma 4 12B on Machine 2", 0.393, "Measured, 8-minute full-load run"),
       ("Comfortable = round uses at most this share of the limit", 0.85, "Assumption: leaves room for busy rounds")]
for i, (a, b, c) in enumerate(inp):
    body(ws, 6 + i, [a, b, c], fmts=[None, "0.00" if i in (4,) else ("0%" if i == 5 else "0"), None], band=(i % 2 == 1))
    ws.cell(row=6 + i, column=3).alignment = wrap

section(ws, 13, "B. Headroom by number of channels")
header(ws, 14, ["Channels", "Transcription: average round (s)", "Transcription: slowest round (s)", "Transcription",
                "Story cards: round (s)", "Story cards", "Basis"])
for i, (n, basis) in enumerate([(80, "Scaled from the 92-channel measurement"), (92, "Measured"),
                                (116, "Scaled: daytime peak (~116 hour files per hour in production)")]):
    r = 15 + i
    body(ws, r, [n, f"=ROUND($B$8*A{r}/$B$6,0)", f"=ROUND($B$9*A{r}/$B$6,0)",
                 f'=IF(C{r}<=$B$11*$B$7,"Comfortable",IF(C{r}<=$B$7,"OK",IF(B{r}<=$B$7,"At limit","Falls behind")))',
                 f"=ROUND(A{r}/$B$10,0)", f'=IF(E{r}<=$B$11*$B$7,"Comfortable",IF(E{r}<=$B$7,"At limit","Falls behind"))', basis],
         fmts=["0", "0", "0", None, "0", None, None], band=(i % 2 == 1), bold=(n == 92))
    ws.cell(row=r, column=7).alignment = wrap
note(ws, 18, "At the daytime peak both machines run at their limit, so delays would stretch during those hours. Options not yet tested: "
     "a second Indian-language transcription copy on Machine 1's English GPU (idle ~90% of each round).")

section(ws, 20, "C. Story-card model comparison (same card machine, 92 channels)")
header(ws, 21, ["Model", "Story cards per second", "Keeps up with 92 channels?", "Typical delay (minutes)", "Worst delay (minutes)",
                "Hour searchable after it ends (minutes)", "Stories with an English name", "Verdict"])
models = [("Gemma 4 12B (recommended)", 0.393, "='Processing Time'!B8", "='Processing Time'!D8", f"={HOUR_MIN}", 0.945,
           "Recommended: keeps up, good name extraction"),
          ("Gemma 4 26B", 0.306, f"={s26['searchable_after_window_end_s']['median']}/60", f"={s26['searchable_after_window_end_s']['max']}/60",
           f"={s26['hour_fully_searchable_after_hour_end_s']}/60", 0.941, "Too slow: delay grows every round"),
          ("Gemma 4 E4B", 0.699, "~2.5 (estimate)", "~5.5 (estimate)", "~5–6 (estimate)", 0.566,
           "Fast, but misses many names: not recommended")]
for i, m in enumerate(models):
    r = 22 + i
    body(ws, r, [m[0], m[1], f'=IF($B$6/B{r}<=$B$7,"Yes","No")', m[2], m[3], m[4], m[5], m[6]],
         fmts=[None, "0.000", None, "0.0", "0.0", "0.0", "0%", None], band=(i % 2 == 1), bold=(i == 0),
         fills=[fill_new] * 8 if i == 0 else None)
    ws.cell(row=r, column=8).alignment = wrap
ws.cell(row=23, column=6).comment = Comment("Measured over one hour; the delay was still growing at the end of the hour.", "Benchmark")
ws.cell(row=24, column=4).comment = Comment("E4B was not run end-to-end for a full hour; estimated from its measured card speed.", "Benchmark")
ws.cell(row=22, column=7).comment = Comment("Share of news stories whose card lists at least one person, organisation or place in "
                                            "English; same 149 segments for all three models.", "Benchmark")

section(ws, 26 - 1, "D. Measured transcription time per 5-minute round (Machine 1, 92 channels)")
ws.cell(row=25, column=1).value = None
section(ws, 25, "D. Measured transcription time per 5-minute round (Machine 1, 92 channels)")
header(ws, 26, ["Segment", "Seconds for all 92 channels"])
for i, sec in enumerate(asr_rounds):
    r = 27 + i; s_h, s_m = divmod(21 * 60 + 5 * i, 60); e_h, e_m = divmod(21 * 60 + 5 * (i + 1), 60)
    body(ws, r, [f"{s_h:02d}:{s_m:02d}–{e_h:02d}:{e_m:02d}", sec], fmts=[None, "0"], band=(i % 2 == 1))
body(ws, 39, ["Average", "=AVERAGE(B27:B38)"], fmts=[None, "0"], bold=True)
body(ws, 40, ["Slowest", "=MAX(B27:B38)"], fmts=[None, "0"], bold=True)

section(ws, 42, "E. Single-machine option tested (1 GPU transcribes, 1 GPU writes cards), one 5-minute round of 92 channels")
header(ws, 43, ["Card model", "Transcription of all channels (s)", "All channels searchable (s)", "All channels searchable (minutes)", "Verdict"])
body(ws, 44, ["Gemma 4 E4B", b_e4b["asr_all_done_s"], b_e4b["ALL_SEARCHABLE_s"], "=C44/60", "Keeps up only just, and its cards are weaker"],
     fmts=[None, "0", "0", "0.0", None])
body(ws, 45, ["Gemma 4 12B", b_g12["asr_all_done_s"], b_g12["ALL_SEARCHABLE_s"], "=C45/60",
              "Cannot keep up on one GPU: 12B needs its own 2-GPU card machine"], fmts=[None, "0", "0", "0.0", None], band=True)
for r in (44, 45):
    ws.cell(row=r, column=5).alignment = wrap
widths(ws, {"A": 52, "B": 18, "C": 36, "D": 18, "E": 26, "F": 20, "G": 36, "H": 40})
ws.freeze_panes = "A4"

# ================================================================== Review Data (raw counts behind the accuracy figures)
ws = ws_rd
title(ws, "Review data (raw counts behind the search-accuracy figures)",
      "One row per question. 'Result' = one 5-minute segment of one channel. Top 10 results of each search reviewed in full; "
      "3 random results from deeper in each list reviewed to estimate the rest.")
hdr = ["ID", "Question", "Language"]
sub = ["Results returned", "Top-10 reviewed", "Exact in top 10", "Exact + close in top 10", "Results beyond top 10",
       "Deeper results sampled", "Exact in sample", "Exact + close in sample", "Est. exact in full list",
       "Est. exact + close in full list", "Response time (s)"]
header(ws, 4, hdr + [f"New: {x}" for x in sub] + [f"Current: {x}" for x in sub] + ["Both searches: exact + close in top 10 (distinct)"])
RD0 = 5
for i, r in enumerate(review):
    row = RD0 + i
    vals = [r["id"], r["text"], r["lang"]]
    for sysn, secs, c0 in (("card", r["card_secs"], 4), ("live", r["live_secs"], 15)):
        u, n, ex, rel, tl, tn, tex, trel = r[sysn]
        cl = lambda j: ws.cell(row=row, column=c0 + j).column_letter
        vals += [u, n, ex, rel, tl, tn, tex, trel,
                 f"={cl(2)}{row}+IF({cl(5)}{row}>0,{cl(4)}{row}*{cl(6)}{row}/{cl(5)}{row},0)",
                 f"={cl(3)}{row}+IF({cl(5)}{row}>0,{cl(4)}{row}*{cl(7)}{row}/{cl(5)}{row},0)", secs]
    vals.append(r["union"])
    body(ws, row, vals, fmts=[None, None, None] + ["0"] * 8 + ["0.0", "0.0", "0.0"] + ["0"] * 8 + ["0.0", "0.0", "0.0"] + ["0"],
         band=(i % 2 == 1))
RD1 = RD0 + len(review) - 1
body(ws, RD1 + 1, ["Total", None, None] + [f"=SUM({ws.cell(row=RD0, column=c).column_letter}{RD0}:{ws.cell(row=RD0, column=c).column_letter}{RD1})"
                                           for c in range(4, 27)], fmts=[None] * 3 + ["0"] * 8 + ["0", "0", "0.0"] + ["0"] * 8 + ["0", "0", "0.0"] + ["0"], bold=True)
ws.cell(row=RD1 + 1, column=14).value = None; ws.cell(row=RD1 + 1, column=25).value = None   # no total for response times
NG0 = RD1 + 4
section(ws, NG0 - 1, "Questions on topics that did not air in this hour (every result is off-topic)")
header(ws, NG0, ["Question", "New: results returned", "Current: results returned"])
for i, (t, a, b) in enumerate(negs):
    body(ws, NG0 + 1 + i, [t, a, b], fmts=[None, "0", "0"], band=(i % 2 == 1))
NG1 = NG0 + len(negs)
widths(ws, {"A": 6, "B": 60, "C": 26})
for c in range(4, 27):
    ws.column_dimensions[ws.cell(row=4, column=c).column_letter].width = 13
ws.freeze_panes = "D5"
RD = "'Review Data'!"
col = lambda c: ws.cell(row=4, column=c).column_letter
R = lambda c: f"{RD}${col(c)}${RD0}:${col(c)}${RD1}"
NEW = {"units": 4, "top": 5, "ex": 6, "rel": 7, "estex": 12, "estrel": 13, "secs": 14}
CUR = {k: v + 11 for k, v in NEW.items()}

# ================================================================== Search Accuracy
ws = ws_acc
title(ws, "Search accuracy: sentence questions",
      "30 natural-language questions about news aired 21:00–22:00 on 31 Oct 2026 (92 channels), plus 4 questions on topics "
      "that did not air. New AI story-card search vs the current search, both limited to the same hour.")
section(ws, 4, "A. Overall results")
header(ws, 5, ["Measure", "New: AI story-card search", "Current search", "Difference (new − current)"])
rows = [("Questions tested", f"=COUNTA({RD}$A${RD0}:$A${RD1})", f"=COUNTA({RD}$A${RD0}:$A${RD1})", None, "0"),
        ("Results reviewed (top 10 per question)", f"=SUM({R(NEW['top'])})", f"=SUM({R(CUR['top'])})", None, "0"),
        ("Exact matches in the top 10", f"=SUM({R(NEW['ex'])})", f"=SUM({R(CUR['ex'])})", "=B8-C8", "0"),
        ("Share of top-10 results that exactly match", "=B8/B7", "=C8/C7", "=B9-C9", "0%"),
        ("Exact + close-in-context results in the top 10", f"=SUM({R(NEW['rel'])})", f"=SUM({R(CUR['rel'])})", "=B10-C10", "0"),
        ("Share of top-10 results that are relevant (exact or close)", "=B10/B7", "=C10/C7", "=B11-C11", "0%"),
        ("Relevant results found in the full list: exact (estimated)", f"=SUM({R(NEW['estex'])})", f"=SUM({R(CUR['estex'])})", "=B12-C12", "0"),
        ("Relevant results found in the full list: exact + close (estimated)", f"=SUM({R(NEW['estrel'])})", f"=SUM({R(CUR['estrel'])})", "=B13-C13", "0"),
        ("Questions with no exact match in the top 10", f"=COUNTIF({R(NEW['ex'])},0)", f"=COUNTIF({R(CUR['ex'])},0)", "=B14-C14", "0"),
        ("Questions where this search found more exact matches", f"=SUMPRODUCT(--({R(NEW['estex'])}>{R(CUR['estex'])}+0.5))",
         f"=SUMPRODUCT(--({R(CUR['estex'])}>{R(NEW['estex'])}+0.5))", None, "0"),
        ("Questions where this search found more relevant results (exact or close)",
         f"=SUMPRODUCT(--({R(NEW['estrel'])}>{R(CUR['estrel'])}+0.5))", f"=SUMPRODUCT(--({R(CUR['estrel'])}>{R(NEW['estrel'])}+0.5))", None, "0"),
        ("Off-topic results for the 4 topics that did not air", f"=SUM({RD}B{NG0+1}:B{NG1})", f"=SUM({RD}C{NG0+1}:C{NG1})", "=B17-C17", "0"),
        ("Median response time (seconds)", f"=MEDIAN({R(NEW['secs'])})", f"=MEDIAN({R(CUR['secs'])})", "=B18-C18", "0.0")]
for i, (a, b, c, d, fm) in enumerate(rows):
    r = 6 + i; key = r in (9, 11, 13, 18)
    body(ws, r, [a, b, c, d], fmts=[None, fm, fm, ("0%;-0%;0%" if fm == "0%" else fm)], band=(i % 2 == 1), bold=key,
         fills=[None, fill_new, None, None])
ws["C18"].comment = Comment("First-time searches, measured overnight while a maintenance job shared the translation service. "
                            "Repeated searches of the current system usually take 2–10 s.", "Benchmark")
note(ws, 19, 'Questions not counted in either "found more" row were ties (see Question Details).')

section(ws, 20, "B. By question language")
header(ws, 21, ["Question language", "Questions", "New: exact in top 10", "Current: exact in top 10",
                "New: exact + close in top 10", "Current: exact + close in top 10"])
for i, lang in enumerate(LANG.values()):
    r = 22 + i; lr = f"{RD}$C${RD0}:$C${RD1}"
    sumif = lambda c: f'SUMIFS({R(c)},{lr},$A{r})'
    body(ws, r, [lang, f"=COUNTIF({lr},$A{r})", f"={sumif(NEW['ex'])}/{sumif(NEW['top'])}", f"={sumif(CUR['ex'])}/{sumif(CUR['top'])}",
                 f"={sumif(NEW['rel'])}/{sumif(NEW['top'])}", f"={sumif(CUR['rel'])}/{sumif(CUR['top'])}"],
         fmts=[None, "0", "0%", "0%", "0%", "0%"], band=(i % 2 == 1), fills=[None, None, fill_new, None, fill_new, None])

section(ws, 26, "C. Combining both searches")
header(ws, 27, ["", "New search alone", "Both searches together", "Gain from combining"])
body(ws, 28, ["Distinct relevant results (exact + close) in the top 10, all questions", "=B10",
              f"=SUM({RD}${col(26)}${RD0}:${col(26)}${RD1})", "=C28/B28-1"], fmts=[None, "0", "0", "0%"], bold=True,
     fills=[None, None, fill_key, fill_key])
note(ws, 29, "Each search finds results the other misses. The current search is stronger on a few talk-show / discussion topics "
     "(e.g. stock-investment advice) whose short card summary lacks the question's words.")

section(ws, 31, "D. What the terms mean")
terms = [("Result", "One 5-minute segment of one channel."),
         ("Exact match", "The result reports the news story the question asks about (any language, any angle of the same event)."),
         ("Close in context", "Same topic or event family: a related story, the same people on a related matter, or background to it."),
         ("Not relevant", "Other news, advertisements, promos, music."),
         ("Estimated (full list)", "Top-10 results reviewed in full; 3 random deeper results per question and search reviewed, "
                                   "and the remaining results counted at the sampled rate.")]
header(ws, 32, ["Term", "Meaning"])
for i, (a, b) in enumerate(terms):
    body(ws, 33 + i, [a, b], band=(i % 2 == 1)); ws.cell(row=33 + i, column=2).alignment = wrap
    ws.merge_cells(start_row=33 + i, start_column=2, end_row=33 + i, end_column=6)
    ws.row_dimensions[33 + i].height = 28
widths(ws, {"A": 62, "B": 24, "C": 22, "D": 24, "E": 22, "F": 24})
ws.freeze_panes = "A4"

# ================================================================== Question Details
ws = ws_q
title(ws, "Results for each question", "Relevant results found = exact + close in context, estimated over each search's full result list.")
header(ws, 4, ["#", "Question", "Language", "New: exact in top 10", "Current: exact in top 10",
               "New: exact found (est.)", "Current: exact found (est.)", "More exact matches",
               "New: relevant found (est.)", "Current: relevant found (est.)", "More relevant results"])
for i, r in enumerate(review):
    row = 5 + i; src = RD0 + i
    body(ws, row, [i + 1, f"={RD}B{src}", f"={RD}C{src}", f"={RD}{col(NEW['ex'])}{src}&\" of \"&{RD}{col(NEW['top'])}{src}",
                   f"={RD}{col(CUR['ex'])}{src}&\" of \"&{RD}{col(CUR['top'])}{src}",
                   f"=ROUND({RD}{col(NEW['estex'])}{src},0)", f"=ROUND({RD}{col(CUR['estex'])}{src},0)",
                   f'=IF({RD}{col(NEW["estex"])}{src}>{RD}{col(CUR["estex"])}{src}+0.5,"New",IF({RD}{col(CUR["estex"])}{src}>{RD}{col(NEW["estex"])}{src}+0.5,"Current","Tie"))',
                   f"=ROUND({RD}{col(NEW['estrel'])}{src},0)", f"=ROUND({RD}{col(CUR['estrel'])}{src},0)",
                   f'=IF({RD}{col(NEW["estrel"])}{src}>{RD}{col(CUR["estrel"])}{src}+0.5,"New",IF({RD}{col(CUR["estrel"])}{src}>{RD}{col(NEW["estrel"])}{src}+0.5,"Current","Tie"))'],
         fmts=["0", None, None, None, None, "0", "0", None, "0", "0", None], band=(i % 2 == 1))
    ws.cell(row=row, column=2).alignment = wrap
QE = 5 + len(review) - 1
for c, letter in ((8, "H"), (11, "K")):
    for k, lab in enumerate(("New", "Current", "Tie")):
        cell = ws.cell(row=QE + 1 + k, column=c, value=f'=COUNTIF({letter}5:{letter}{QE},"{lab}")')
        cell.font = f_bold; cell.border = box; cell.alignment = center
        lc = ws.cell(row=QE + 1 + k, column=c - 1, value={"New": "New search ahead", "Current": "Current search ahead", "Tie": "Ties"}[lab])
        lc.font = f_bold; lc.alignment = Alignment(horizontal="right")
section(ws, QE + 5, "Questions on topics that did not air (any result is off-topic)")
header(ws, QE + 6, ["#", "Question", "", "New: results", "Current: results"])
for i in range(len(negs)):
    row = QE + 7 + i
    body(ws, row, [i + 1, f"={RD}A{NG0+1+i}", None, f"={RD}B{NG0+1+i}", f"={RD}C{NG0+1+i}"], fmts=["0", None, None, "0", "0"], band=(i % 2 == 1))
widths(ws, {"A": 5, "B": 64, "C": 26, "D": 13, "E": 13, "F": 13, "G": 13, "H": 13, "I": 13, "J": 13, "K": 13})
ws.freeze_panes = "C5"

# ================================================================== Method & Notes
ws = ws_m
title(ws, "Method and notes", "How the benchmarks were run, and what to keep in mind when reading them.")
items = [
    ("Test data", "Broadcast hour 31 Oct 2026, 21:00–22:00 IST. 92 TV news channels in 10 languages (Hindi 39, English 13, "
                  "Marathi 8, Telugu 8, Gujarati 7, Tamil 6, Bengali 6, Malayalam 3, Punjabi 1, Assamese 1), cut into 1,104 "
                  "five-minute segments."),
    ("Hardware", "Each machine: 2 × NVIDIA RTX 3060 12 GB GPUs. The card machine was run on identical hardware."),
    ("Machine 1: transcription", "Current production speech-to-text: Indian languages on one GPU, English on the other."),
    ("Machine 2: story cards", "Gemma 4 12B (open-source, Apache 2.0) writes one card per 5-minute segment: every news story "
                               "with its start time, a one-line summary, people, organisations, places (in English and as "
                               "spoken) and keywords. Advertisements are flagged."),
    ("Machine 2: index and search", "Cards are indexed with multilingual embedding models (Snowflake Arctic Embed L v2, "
                                    "Google EmbeddingGemma 300M) and results re-ranked with BAAI bge-reranker-v2-m3."),
    ("How processing time was measured", "Transcription was measured for all 12 five-minute rounds of the hour. The card machine "
                                         "was then run in real time: each segment's transcript was delivered at the exact moment "
                                         "it became ready, its card written immediately and indexed immediately. Fetching each "
                                         "5-minute clip from the recorder is counted as 10 s (measured: 7.4 s)."),
    ("How search accuracy was measured", "30 questions were written from randomly chosen segments before either search was run "
                                         "(24 English, 3 Hinglish, 3 Hindi in Devanagari), plus 4 questions on topics absent from "
                                         "the hour. Both searches covered the same hour. The top 10 results of each search were "
                                         "reviewed, plus 3 random deeper results per list to estimate the full list."),
    ("Review", "Results were judged by a single reviewer (AI-assisted), blind to which search returned each result."),
    ("Limitations", "One broadcast hour and 30 questions. Full-list counts are estimates from samples. Daytime-peak capacity is "
                    "scaled from the measured 92-channel run. The E4B timeline is estimated from its measured speed. Current-search "
                    "response times were measured overnight under a maintenance load."),
]
header(ws, 4, ["Topic", "Detail"])
for i, (a, b) in enumerate(items):
    r = 5 + i
    body(ws, r, [a, b], band=(i % 2 == 1), bold=False)
    ws.cell(row=r, column=1).font = f_bold; ws.cell(row=r, column=2).alignment = wrap
    ws.row_dimensions[r].height = max(30, 15 * (len(b) // 95 + 1))
widths(ws, {"A": 32, "B": 110})

# ================================================================== Summary
ws = ws_sum
title(ws, "5-Minute News Pipeline: Benchmark Results",
      "Test hour: 31 Oct 2026, 21:00–22:00 IST  ·  92 TV news channels  ·  10 languages  ·  Report date: 1 Nov 2026")
section(ws, 4, "Headline results")
header(ws, 5, ["Measure", "New 5-minute pipeline", "Current process (hour files, transcripts only)"])
summ = [("21:00–22:00 hour fully searchable by", f"={HOUR_DONE}", "='Processing Time'!B" + str(r0 + 3), "hh:mm"),
        ("…minutes after the hour ends", f"={HOUR_MIN}", "=('Processing Time'!B" + str(r0 + 3) + "-TIME(22,0,0))*1440", "0"),
        ("News searchable after its 5-minute segment ends: typical (minutes)", "='Processing Time'!B8",
         "After the channel's full hour is transcribed", "0.0"),
        ("News searchable after its 5-minute segment ends: worst case (minutes)", "='Processing Time'!D8", "After the channel's full hour is transcribed", "0.0"),
        ("Search response time, median (seconds)", "='Search Accuracy'!B18", "='Search Accuracy'!C18", "0.0"),
        ("Top-10 results that exactly match the question", "='Search Accuracy'!B9", "='Search Accuracy'!C9", "0%"),
        ("Top-10 results that are relevant (exact or close in context)", "='Search Accuracy'!B11", "='Search Accuracy'!C11", "0%"),
        ("Relevant results found for 30 questions (estimated)", "='Search Accuracy'!B13", "='Search Accuracy'!C13", "0"),
        ("Off-topic results for 4 topics that did not air", "='Search Accuracy'!B17", "='Search Accuracy'!C17", "0"),
        ("Story cards (who / what / where for every story)", "Yes", "No", None)]
for i, (a, b, c, fm) in enumerate(summ):
    r = 6 + i
    body(ws, r, [a, b, c], fmts=[None, fm, fm], band=(i % 2 == 1), fills=[None, fill_new, None])
    ws.cell(row=r, column=1).font = f_bold
for cc in ("C8", "C9"):
    ws[cc].alignment = Alignment(wrap_text=True, vertical="top", horizontal="center")

section(ws, 17, "Recommended setup")
header(ws, 18, ["Machine", "Role", "Measured performance"])
setup = [("Machine 1: 2 GPUs (existing)", "Speech-to-text for every 5-minute segment (Indian languages on one GPU, English on the other)",
          "All 92 channels' segments transcribed in ~3.5 minutes per round"),
         ("Machine 2: 2 × 12 GB GPUs", "Gemma 4 12B story cards (one copy per GPU), search index and search",
          "Keeps up with 92 channels; a card waits a median of 7 s; search answers in ~2.5 s")]
for i, (a, b, c) in enumerate(setup):
    body(ws, 19 + i, [a, b, c], band=(i % 2 == 1))
    for cc in (1, 2, 3):
        ws.cell(row=19 + i, column=cc).alignment = wrap
    ws.row_dimensions[19 + i].height = 32
note(ws, 22, "Capacity: comfortable up to ~92 channels; at the ~116-channel daytime peak both machines run at their limit (see Capacity).")

section(ws, 24, "Sheets in this workbook")
sheets = [("Processing Time", "How long each step takes, and when each part of the hour becomes searchable"),
          ("Capacity", "Headroom by number of channels, model comparison, single-machine option"),
          ("Search Accuracy", "New vs current search on 30 sentence questions, by language, and combined"),
          ("Question Details", "Results for each of the 30 questions and the 4 absent topics"),
          ("Review Data", "Raw review counts behind the accuracy figures"),
          ("Method & Notes", "Test data, hardware, models, method and limitations")]
for i, (a, b) in enumerate(sheets):
    c = ws.cell(row=25 + i, column=1, value=a); c.font = Font(name=F, size=10, bold=True, color="2E75B6", underline="single")
    c.hyperlink = f"#'{a}'!A1"
    ws.cell(row=25 + i, column=2, value=b).font = f_body
    ws.merge_cells(start_row=25 + i, start_column=2, end_row=25 + i, end_column=3)
widths(ws, {"A": 66, "B": 40, "C": 40})

import math
from openpyxl.utils import get_column_letter
def autofit_rows(w):
    """Row heights from wrapped plain text (formulas are left to the viewer); merged cells use their merged width."""
    span = {}
    for m in w.merged_cells.ranges:
        span[(m.min_row, m.min_col)] = sum((w.column_dimensions[get_column_letter(c)].width or 9) for c in range(m.min_col, m.max_col + 1))
    for row in w.iter_rows(min_row=3):
        need = 0
        for c in row:
            if isinstance(c.value, str) and not c.value.startswith("=") and c.alignment is not None and c.alignment.wrap_text:
                wid = span.get((c.row, c.column), w.column_dimensions[c.column_letter].width or 9)
                need = max(need, math.ceil(len(c.value) / max(wid * 1.05, 1)))
        if need > 1:
            h = need * 13 + 3
            if (w.row_dimensions[row[0].row].height or 0) < h:
                w.row_dimensions[row[0].row].height = h


for w in wb.worksheets:
    autofit_rows(w)
    w.page_setup.orientation = "landscape"; w.page_setup.fitToWidth = 1; w.page_setup.fitToHeight = 0
    w.sheet_properties.pageSetUpPr.fitToPage = True
wb.save(OUT)
print(OUT)
