"""ctx_preview.json -> ~/Downloads/context_lines_preview_2026-11-16.xlsx (read-only preview, no verdict column)."""
import json, os
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
S = "/home/mediaplanet/.cache/translate_bakeoff/clips_nov14/stories"
meta = json.load(open(f"{S}/index_ctx/meta.json", encoding="utf-8")); P = json.load(open("ctx_preview.json"))
OUT = os.path.expanduser("~/Downloads/context_lines_preview_2026-11-16.xlsx")
HEAD = PatternFill("solid", fgColor="FFD54F"); HF = Font(bold=True); WRAP = Alignment(wrap_text=True, vertical="top")
GF = {"Direct": "E3F2FD", "Related by context": "FFF3E0", "Your words": "F1F8E9"}
wb = Workbook()


def sheet(ws, head, widths):
    ws.append(head)
    for c, w in zip(ws[1], widths): c.fill, c.font, c.alignment = HEAD, HF, WRAP; ws.column_dimensions[c.column_letter].width = w
    ws.freeze_panes = "B2"


def story(s):
    m = meta[s]; return m["channel_name"], m["start"][:16].replace("T", " "), m["text"][:3000], m.get("context") or ""


ws = wb.active; ws.title = "Summary"
ws.append(["Stories + context lines vs old stories, 31 test questions, 14 Nov (8-10 AM, 1-2 PM, 6-8 PM, 39 channels). Same steps as the :5014 engine; no LLM; nothing judged."])
ws.append(["Direct = the story's own text (context line removed) passes the reranker. Related by context = passes only with the 12B context line. Your words = every word of the question in the story's own text, reranker below Match."])
ws.append(["Sheet 'Results' = every story the context-line version shows (filter by Question / Group). Sheet 'Dropped' = stories the old version shows and the context-line version does not."])
ws.append([])
head = ["Question", "OLD Match", "OLD Lower", "OLD Your words", "OLD total", "NEW Direct Match", "NEW Direct Lower", "NEW Related by context Match",
        "NEW Related by context Lower", "NEW Your words", "NEW total", "Dropped (old only)"]
ws.append(head)
for c in ws[5]: c.fill, c.font, c.alignment = HEAD, HF, WRAP
for i, w in enumerate([40] + [13] * 11): ws.column_dimensions[chr(65 + i)].width = w
ws.row_dimensions[5].height = 45
T = [0] * 11
for q, v in P.items():
    r = v["new"]; c = lambda g, t=None: sum(x["group"] == g and (t is None or x["tab"] == t) for x in r); oc = v["old_counts"]
    vals = [oc["Match"], oc["Lower"], oc["Your words"], sum(oc.values()), c("Direct", "Match"), c("Direct", "Lower"), c("Related by context", "Match"),
            c("Related by context", "Lower"), c("Your words"), len(r), len(v["dropped"])]
    ws.append([q] + vals); T = [a + b for a, b in zip(T, vals)]
ws.append(["TOTAL"] + T)
for c in ws[ws.max_row]: c.font = HF

ws = wb.create_sheet("Results")
sheet(ws, ["Question", "Group", "Tab (context-line version)", "Old stories showed it as", "Reranker with line", "Reranker story alone", "Channel",
           "Air time", "Story (English)", "Context line (12B)", "Story id"], [30, 18, 14, 14, 11, 11, 20, 16, 100, 45, 16])
GO, TO = {"Direct": 0, "Related by context": 1, "Your words": 2}, {"Match": 0, "Lower": 1, "Your words": 2}
for q, v in P.items():
    for x in sorted(v["new"], key=lambda x: (GO[x["group"]], TO[x["tab"]], -x["with_line"])):
        ch, t, tx, cx = story(x["s"])
        ws.append([q, x["group"], x["tab"], x["old"], x["with_line"], x["without_line"], ch, t, tx, cx, meta[x["s"]]["id"]])
        fill = PatternFill("solid", fgColor=GF[x["group"]]); row = ws[ws.max_row]
        for c in row: c.alignment = WRAP
        row[1].fill = fill
ws.auto_filter.ref = ws.dimensions

ws = wb.create_sheet("Dropped")
sheet(ws, ["Question", "Old stories showed it as", "Old reranker", "Context-line reranker", "Channel", "Air time", "Story (English)", "Context line (12B)", "Story id"],
      [30, 14, 11, 11, 20, 16, 100, 45, 16])
for q, v in P.items():
    for x in sorted(v["dropped"], key=lambda x: -x["old_score"]):
        ch, t, tx, cx = story(x["s"]); ws.append([q, x["old"], x["old_score"], x["new_score"] if x["new_score"] >= 0 else "not read", ch, t, tx, cx, meta[x["s"]]["id"]])
        for c in ws[ws.max_row]: c.alignment = WRAP
ws.auto_filter.ref = ws.dimensions
wb.save(OUT); print(OUT, {s.title: s.max_row - 1 for s in wb})
