"""Excel of the developer-plan test (2026-11-21) -> ~/Downloads/developer_plan_test_2026-11-21.xlsx   (python3 make_excel.py)"""
import json, os, re, sys
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, D)
import analyze as an
OUT = os.path.expanduser("~/Downloads/developer_plan_test_2026-11-21.xlsx")
P = {r["id"]: r for r in json.load(open(f"{D}/prepared.json"))}
V = {}
for l in open(f"{D}/out_v2.jsonl"):
    r = json.loads(l)
    try: V[r["id"]] = json.loads(r["text"])
    except Exception: V[r["id"]] = None
LB = json.load(open(f"{D}/labels.json")); LB.pop("_how")
CL = json.load(open(f"{D}/cut_labels.json"))["labels"]
SM = json.load(open(f"{D}/summary.json")); T = SM["timing"]; C = SM["counts"]; Wd = SM["where_words"]
TK = json.load(open(f"{D}/ticks_timing.json")); AJ = json.load(open(f"{D}/seg_aajtak_g12b_p1b.json"))["verify"]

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


# ---- context lines read ----
rows = []
for sid, lab in LB.items():
    p = P[sid]; j = V.get(sid) or {}; L = an.v2_lines(j, p["src"]) if j else {}
    rows.append([sid, p["channel"], p["start"][11:16], p["words"], " ".join(p["src"]["story"].split()[:70]),
                 p["cur"]["context"] or "-", L.get("R2") or "-", lab["cur"], lab["r2"], lab.get("lost", ""), lab.get("note", ""),
                 j.get("search_description", "")])
sheet("Context lines read (60)", ["Story id", "Channel", "Time", "Words", "Story (first 70 words)", "Current line",
      "New line (after quote check)", "Current: my label", "New: my label", "Correct fact the new line loses",
      "Note", "New: search description (not in the line)"], rows, [14, 16, 7, 7, 60, 40, 40, 12, 12, 30, 34, 40])

# ---- known wrong lines ----
rows = []
note = {"357965929_007": "Wrong event removed; no line left (U19 Asia Cup not named)",
        "357203336_033": "Wrong 'ICC Cricket World Cup 2026' removed; U19 Asia Cup not named",
        "357966031_003": "Wrong 'T20 International' removed; name guess 'Mohit Sharma' stays (transcript: Mohit Ulba/Alwa)",
        "356656716_039": "Not fixed: the translated story itself says 'Under-19 World Cup' (speech/translation error)",
        "357824021_049": "Not fixed: the story says 'this IPL', so the quote check passes"}
for sid in [k for k in P if P[k]["known"]]:
    p = P[sid]; j = V.get(sid) or {}; L = an.v2_lines(j, p["src"]) if j else {}
    rows.append([sid, p["channel"], p["start"][11:16], " ".join(p["src"]["story"].split()[:60]), p["cur"]["context"],
                 L.get("R0", ""), L.get("R2", "") or "-", note.get(sid, "")])
sheet("Known wrong lines (5)", ["Story id", "Channel", "Time", "Story (first 60 words)", "Current line", "New line as written",
      "New line after quote check", "Result"], rows, [14, 16, 7, 60, 40, 40, 40, 50])

# ---- cut disagreements ----
blocks = open(f"{D}/read_cuts.txt").read().split("\n#### ")[1:]; rows = []
for k, b in enumerate(blocks):
    L = b.split("\n"); h = L[0]
    pc, clip = re.search(r"per-cut (\w+) \| per-clip (\w+)", h).groups()
    m = re.match(r"(\d+) (.+?) (2026-11-14 \d\d:\d+) cut (\d+)", h)
    B = [x[5:] for x in L if x.startswith("  B: ")]; A = [x[5:] for x in L if x.startswith("  A: ")]
    who = {"percut": "One request per cut (live)", "perclip": "One request per clip (developer)", "unclear": "Unclear"}[CL[str(k + 1)]]
    rows.append([k + 1, m.group(2), m.group(3), " / ".join(B), " / ".join(A), pc, clip, who])
sheet("Cut check disagreements (60)", ["#", "Channel", "Hour:tick", "Sentences BEFORE the cut", "Sentences AFTER the cut",
      "Live: one request per cut", "Developer: one request per clip", "Right by my reading"], rows, [5, 18, 16, 60, 60, 12, 12, 26])

# ---- summary (counts from the sheets by formula) ----
ws = wb.active; ws.title = "Summary"; ws.column_dimensions["A"].width = 62; ws.column_dimensions["B"].width = 16
ws.column_dimensions["C"].width = 16; ws.column_dimensions["D"].width = 60
r = [["Developer plan test, 21 Nov 2026 (14 Nov stories, Gemma 4 12B, both GPUs, live settings)", None, None, None],
     [None, None, None, None],
     ["TEST 1: context line, current prompt vs new JSON prompt", "Current", "New (JSON)", "Note"],
     ["Stories per second (32 in flight, 2 GPUs)", T["old"]["stories_per_s"], T["v2"]["stories_per_s"], "current: 500 stories; new: 1,004 stories; same window"],
     ["Prompt tokens per story", T["old"]["prompt_tok"], T["v2"]["prompt_tok"], "new: fixed instructions first"],
     ["  of which reused from cache", T["old"]["prompt_cached"], T["v2"]["prompt_cached"], None],
     ["Answer tokens per story", T["old"]["answer_tok"], T["v2"]["answer_tok"], "new: ~59 are JSON spaces, ~30 description, ~28 subject/main event/topic"],
     ["Times slower", None, "=B4/C4", None],
     ["Context step per 5-min tick, 51 channels (s)", 166, "=B9*C8", "166 s measured 16 Nov; new = scaled by speed"],
     ["Random stories with a line (of 999)", C["cur_line"], C["v2_R2_line"], "new = after the quote check"],
     ["Lines whose place or event appears only in the neighbouring story", Wd.get("cur_place_neighbour", 0) + Wd.get("cur_event_neighbour", 0),
      Wd.get("v2_place_neighbour", 0) + Wd.get("v2_event_neighbour", 0), "new = as the model wrote it, before the quote check (the check removes these)"],
     ["Lines with an event part (of 999)", sum(v for k, v in Wd.items() if k.startswith("cur_event_")), C["v2_ev"], "current: mostly the story's own topic; new: only a wider event"],
     [None, None, None, None],
     ["Read by me: 60 random stories", "Current", "New (checked)", None],
     ["Right", "=COUNTIF('Context lines read (60)'!H:H,\"right\")", "=COUNTIF('Context lines read (60)'!I:I,\"right\")", None],
     ["Small error", "=COUNTIF('Context lines read (60)'!H:H,\"small\")", "=COUNTIF('Context lines read (60)'!I:I,\"small\")", None],
     ["Wrong", "=COUNTIF('Context lines read (60)'!H:H,\"wrong\")", "=COUNTIF('Context lines read (60)'!I:I,\"wrong\")", None],
     ["Empty", "=COUNTIF('Context lines read (60)'!H:H,\"empty\")", "=COUNTIF('Context lines read (60)'!I:I,\"empty\")", None],
     ["New line loses a correct fact the current line has", None, "=COUNTIF('Context lines read (60)'!J2:J61,\"?*\")", "states, wider event, same-segment topic"],
     [None, None, None, None],
     ["TEST 2: NEW/SAME cut check, one request per cut vs one per clip", "Per cut (live)", "Per clip (developer)", None],
     ["Check seconds, 14 Nov 09:00 tick 5 (39 clips, 285 cuts)", TK[0]["percut_s"], TK[0]["batched_s"], f"first pass {TK[0]['first_pass_s']} s"],
     ["Check seconds, 14 Nov 19:00 tick 8 (39 clips, 285 cuts)", TK[1]["percut_s"], TK[1]["batched_s"], f"first pass {TK[1]['first_pass_s']} s"],
     ["Cuts judged SAME (removed), both ticks", TK[0]["percut_same"] + TK[1]["percut_same"], TK[0]["batched_same"] + TK[1]["batched_same"], "of 570 cuts"],
     ["Cuts where the two agree", None, TK[0]["agree"] + TK[1]["agree"], "of 570"],
     ["Disagreements read by me (60): right", "=COUNTIF('Cut check disagreements (60)'!H:H,\"One request per cut*\")",
      "=COUNTIF('Cut check disagreements (60)'!H:H,\"One request per clip*\")", "3 unclear"],
     ["Aaj Tak hand-marked hour: F1", 0.83, 0.36, f"per clip: {AJ['same']} of {AJ['cuts']} cuts removed in {AJ['requests']} requests; headlines found 74/86 vs 12/86"]]
for row in r: ws.append(row)
for row in ws.iter_rows():
    for c in row: c.font, c.alignment = NF, WR
for i in (1, 3, 14, 21):
    for c in ws[i]: c.font = BF
ws["C8"].number_format = "0.0"; ws["C9"].number_format = "0"
wb.save(OUT); print(OUT)
