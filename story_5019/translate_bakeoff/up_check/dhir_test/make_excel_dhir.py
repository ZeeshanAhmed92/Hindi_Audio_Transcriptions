"""Excel of the Dhir-5B test (2026-11-23) -> ~/Downloads/dhir_5b_test_2026-11-23.xlsx   (python3 make_excel_dhir.py)"""
import json, os, re
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
D = os.path.dirname(os.path.abspath(__file__)); B = "/home/mediaplanet/.cache/translate_bakeoff"; DP = f"{B}/up_check/devplan_test"
OUT = os.path.expanduser("~/Downloads/dhir_5b_test_2026-11-23.xlsx")
P = {r["id"]: r for r in json.load(open(f"{D}/prepared.json"))}
O = {json.loads(l)["id"]: json.loads(l) for l in open(f"{D}/out_old.jsonl")}
LD = json.load(open(f"{D}/labels_dhir.json")); L12 = json.load(open(f"{DP}/labels.json"))
SM = json.load(open(f"{D}/summary_dhir.json")); C = SM["counts"]; TD, T12 = SM["timing_dhir"], SM["timing_12b"]
TK = json.load(open(f"{D}/ticks_timing.json")); TK12 = json.load(open(f"{DP}/ticks_timing.json"))
F = "Arial"; HB = Font(name=F, bold=True, color="FFFFFF"); HF = PatternFill("solid", fgColor="1F4E79"); NF = Font(name=F)
BF = Font(name=F, bold=True); WR = Alignment(wrap_text=True, vertical="top")
wb = Workbook()


def sheet(name, head, rows, widths):
    ws = wb.create_sheet(name); ws.append(head)
    for c in ws[1]: c.font, c.fill, c.alignment = HB, HF, WR
    for r in rows: ws.append(r)
    for row in ws.iter_rows(min_row=2):
        for c in row: c.font, c.alignment = NF, WR
    for i, w in enumerate(widths): ws.column_dimensions[chr(65 + i)].width = w
    ws.freeze_panes = "A2"
    return ws


def dhir_ctx(t):
    m = re.search(r"(?i)context\s*:\s*([^\n]*)", t or ""); return m.group(1).strip() if m else ""


def dhir_tone(t):
    m = re.search(r"(?i)tone\s*:\s*(\w+)", t or ""); return m.group(1).lower() if m else ""


# ---- context lines read (60) ----
rows = []
for sid, lab in LD.items():
    if sid.startswith("_"): continue
    p = P[sid]; t = O[sid].get("text", "")
    rows.append([sid, p["channel"], p["words"], " ".join(p["src"]["story"].split()[:70]), p["cur"]["context"] or "-",
                 dhir_ctx(t) or "-", L12[sid]["cur"], lab["dhir"], lab.get("note", ""), p["cur"]["tone"], dhir_tone(t), t[:600]])
sheet("Context lines read (60)", ["Story id", "Channel", "Words", "Story (first 70 words)", "12B line (live)", "Dhir line",
      "12B: my label", "Dhir: my label", "Note on the Dhir line", "12B tone", "Dhir tone", "Dhir full answer"], rows,
      [14, 16, 7, 60, 40, 40, 11, 11, 40, 9, 9, 60])

# ---- known wrong lines (5) ----
rows = []
for sid, res in LD["_known"].items():
    p = P[sid]; t = O[sid].get("text", "")
    rows.append([sid, p["channel"], " ".join(p["src"]["story"].split()[:60]), p["cur"]["context"], dhir_ctx(t) or "-", res])
sheet("Known U19 lines (5)", ["Story id", "Channel", "Story (first 60 words)", "12B line", "Dhir line", "Result"], rows,
      [14, 16, 60, 40, 40, 50])

# ---- translation (300 chunks) ----
S = {(o["run"], o["seg"]): o["en"] for o in map(json.loads, open(f"{B}/out_sarvam_fullgpu.jsonl"))}
DT = {(o["run"], o["seg"]): o for o in map(json.loads, open(f"{B}/out_dhir5b.jsonl"))}
rows = []
for r in json.load(open(f"{B}/sample.json")):
    for c in r["chunks"]:
        k = (r["run"], c["seg"]); s = S.get(k, ""); d = DT.get(k, {}).get("en", ""); fl = []
        if "25-second piece" in d or "Output only the translation" in d: fl.append("instruction text copied into the translation")
        if len(d.split()) > 1.7 * max(1, len(s.split())) and len(d.split()) - len(s.split()) >= 8: fl.append("much longer than Sarvam")
        if len(d.split()) < 0.6 * len(s.split()) and len(s.split()) - len(d.split()) >= 8: fl.append("much shorter than Sarvam")
        rows.append([r["channel_name"], r["lang"], c["air_start"][11:19], c["text"], s, d, len(s.split()), len(d.split()), "; ".join(fl)])
sheet("Translation (300 chunks)", ["Channel", "Language", "Time", "Source text", "Sarvam (live translator)", "Dhir",
      "Sarvam words", "Dhir words", "Automatic flags (Dhir)"], rows, [16, 9, 9, 50, 50, 50, 8, 8, 30])

# ---- summary ----
ws = wb.active; ws.title = "Summary"
for col, w in zip("ABCD", (62, 16, 16, 64)): ws.column_dimensions[col].width = w
CL = "'Context lines read (60)'"; TR = "'Translation (300 chunks)'"
r = [["Dhir-5B-A1.7B (8-bit) vs Gemma 4 12B, 23 Nov 2026: same inputs, live prompts, both GPUs, live server settings", None, None, None],
     [None, None, None, None],
     ["TEST 1: story split, Aaj Tak hand-marked hour (104 stories)", "12B", "Dhir", "Pass rule: F1 with check >= 0.80"],
     ["Stories after the first pass", 128, 302, None],
     ["F1, first pass", 0.79, 0.45, None],
     ["F1 after the NEW/SAME check (live)", 0.83, 0.56, None],
     ["Headlines found (of 86)", 74, 42, "after the check"],
     ["News chunks wrongly tagged ad (of 121)", 2, 33, None],
     [None, None, None, None],
     ["TEST 2: two 14 Nov ticks (78 clips), first pass + check per cut", "12B", "Dhir", "Pass rule: >= 1.3x faster AND quality passes"],
     ["Seconds, 09:00 tick 5", TK12[0]["first_pass_s"] + TK12[0]["percut_s"], TK[0]["first_pass_s"] + TK[0]["percut_s"], None],
     ["Seconds, 19:00 tick 8", TK12[1]["first_pass_s"] + TK12[1]["percut_s"], TK[1]["first_pass_s"] + TK[1]["percut_s"], None],
     ["Times faster (both ticks)", None, "=(B11+B12)/(C11+C12)", None],
     ["Cuts made by the first pass", TK12[0]["cuts"] + TK12[1]["cuts"], TK[0]["cuts"] + TK[1]["cuts"], None],
     ["Story starts kept after the check", TK12[0]["cuts"] - TK12[0]["percut_same"] + TK12[1]["cuts"] - TK12[1]["percut_same"],
      TK[0]["final_starts_dhir"] + TK[1]["final_starts_dhir"], None],
     ["Story starts both models agree on", None, TK[0]["starts_both"] + TK[1]["starts_both"], None],
     [None, None, None, None],
     ["TEST 3: context line, live prompt, 1,004 stories", "12B", "Dhir", "Pass rule: right >= 52 and wrong <= 3 of 60"],
     ["Stories per second", T12["stories_per_s"], TD["stories_per_s"], None],
     ["Times faster", None, "=C19/B19", None],
     ["Lines the live parser can read (of 999)", C["g12_line"], C["dhir_line"], "Dhir often writes 'Tone: .. | Category: .. | Context: ..' on one line, or no Place/Event keys"],
     ["Answers cut off at the token limit (looping)", T12["finish_length"], TD["finish_length"], None],
     ["Tone same as the 12B (of 999)", None, C["tone_same"], "e.g. road-rage attack, floods, gang rape case tagged 'positive' by Dhir"],
     ["Read by me, 60 stories: right", f"=COUNTIF({CL}!G2:G61,\"right\")", f"=COUNTIF({CL}!H2:H61,\"right\")", "Dhir read leniently (Context text wherever it is)"],
     ["Small error", f"=COUNTIF({CL}!G2:G61,\"small\")", f"=COUNTIF({CL}!H2:H61,\"small\")", None],
     ["Wrong", f"=COUNTIF({CL}!G2:G61,\"wrong\")", f"=COUNTIF({CL}!H2:H61,\"wrong\")", "7 of Dhir's 8: a fact from the neighbouring story"],
     ["Empty", f"=COUNTIF({CL}!G2:G61,\"empty\")", f"=COUNTIF({CL}!H2:H61,\"empty\")", None],
     ["Known U19 lines (5)", None, None, "Dhir: 1 fixed (U19 Asia Cup named), 2 wrong events gone, 1 still IPL, 1 same"],
     [None, None, None, None],
     ["TEST 4: translation, 300-chunk bake-off sample (report only)", "Sarvam", "Dhir", "flags from compare.py (5-way) and this sheet"],
     ["Words written", f"=SUM({TR}!G2:G301)", f"=SUM({TR}!H2:H301)", None],
     ["Chunks with the instruction text copied into the translation", 0, f"=COUNTIF({TR}!I2:I301,\"*instruction text*\")", None],
     ["Chunks much longer than Sarvam", None, f"=COUNTIF({TR}!I2:I301,\"*much longer*\")", None],
     ["Names/numbers the other 4 models have, missing (5-way check)", 112, 189, "IndicTrans2 138, Gemma E4B 142, bodhan 117"],
     ["Names only this model wrote (5-way check)", 69, 151, None],
     ["Runs kept as one document (of 24)", None, 2, "Dhir: 274 of 300 chunks redone one by one"],
     [None, None, None, None],
     ["VERDICT", None, None, "Fails every quality rule; 1.9x (split) to 4.7x (context) faster. Not adopted; nothing live changed."]]
for row in r: ws.append(row)
for row in ws.iter_rows():
    for c in row: c.font, c.alignment = NF, WR
for i in (1, 3, 10, 18, 30, 38):
    for c in ws[i]: c.font = BF
ws["C13"].number_format = "0.0"; ws["C20"].number_format = "0.0"
wb.save(OUT); print(OUT)
