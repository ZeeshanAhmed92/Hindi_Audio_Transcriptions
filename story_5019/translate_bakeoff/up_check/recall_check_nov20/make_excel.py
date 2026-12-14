"""Excel of the :5019 recall check (user 2026-11-21: "give me comparison excel sheet ... like 48 stories missed and etc";
"is it issue related to model or prompt?"). Labels are mine, by reading (no LLM). Scores re-computed offline with the
engine's own models (Arctic + EmbeddingGemma similarity, mxbai-rerank-base-v1). Output: ~/Downloads/..."""
import json, os, re, sys
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

R = os.path.dirname(os.path.abspath(__file__)); B = "/home/mediaplanet/.cache/translate_bakeoff"
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/Downloads/story_search_recall_check_2026-11-21.xlsx")
meta = {m["id"]: m for m in json.load(open(f"{B}/clips_nov14/stories/index_ctx/meta.json"))}
ms = json.load(open(f"{R}/miss_scores.json")); mw = json.load(open(f"{R}/miss_words.json"))
F = "Arial"; HF = PatternFill("solid", fgColor="404040"); HFont = Font(name=F, bold=True, color="FFFFFF")
TFill = PatternFill("solid", fgColor="D9E1F2"); body = Font(name=F, size=10); bold = Font(name=F, size=10, bold=True)
LBL = {"on-topic": "E2EFDA", "borderline": "FFF2CC", "junk": "F8CBAD", "off-topic": "F8CBAD", "correctly left out": "EDEDED"}
wb = Workbook()


def sheet(name, head, rows, widths, wrap=(), label_col=None):
    ws = wb.create_sheet(name)
    ws.append(head)
    for c in ws[1]: c.font, c.fill, c.alignment = HFont, HF, Alignment(wrap_text=True, vertical="center")
    for r in rows: ws.append(r)
    for i, w in enumerate(widths, 1): ws.column_dimensions[get_column_letter(i)].width = w
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.font = body; c.alignment = Alignment(wrap_text=c.column in wrap, vertical="top")
        if label_col and row[label_col - 1].value in LBL:
            row[label_col - 1].fill = PatternFill("solid", fgColor=LBL[row[label_col - 1].value])
    ws.freeze_panes = "B2"; ws.auto_filter.ref = ws.dimensions
    return ws


def cut(t, n=1500): t = " ".join((t or "").split()); return t if len(t) <= n else t[:n] + " ..."


# ---------------- Hindu vote: found (181 rows, order of hv_returned.txt = :5019 order by tab/level/score)
hv_lines = [l for l in open(f"{R}/hv_returned.txt") if l.strip()]
hv_label = {}
BORDER = {100, 102, 113, 119, 126, 130, 150, 152, 160, 164, 165}
JUNK = {93, 99, 101, 109, 111, 115, 120, 132, 133, 136, 137, 138, 140, 143, 157, 158, 161, 162, 166, 167, 168, 169, 173}
for n, l in enumerate(hv_lines, 1):
    hv_label[l.split()[0]] = "junk" if n in JUNK else "borderline" if n in BORDER else "on-topic"


def note_hv(t, lab):
    if lab == "on-topic": return ""
    if "Durga Puja" in t or "Kanwar" in t: return "SP MP's remark on Durga Puja / Kanwar Yatra: Hindu festivals, not votes"
    if "Rajbhar" in t: return "Rajbhar's reply to the SP MP's festival remark: not about votes"
    if "Godhra" in t: return "Godhra case; 'Hindus' and 'vote bank' only in passing"
    if "Palestin" in t: return "UN vote on a Palestine resolution ('voted'), found through its context line"
    if len(t.split()) < 6: return "3-word scrap, found only through its context line"
    if re.search(r"\b(Mokumantri|Madda|Madata|Une Lata|Korur)\b", t): return "Garbled translation (romanised Hindi)"
    return ("Hindu mentioned, not about Hindu votes" if lab == "junk"
            else "Hindu-Muslim politics / Hindutva image; the vote angle is only implied")


rows = []
for b, tab in (("b6", "Direct"), ("b7", "Related by context")):
    for r in json.load(open(f"{R}/s5019_Stories_on_hindu_vote_{b}.json"))["rows"]:
        lab = hv_label[r["story_id"]]
        rows.append([len(rows) + 1, tab, r["tag"].split(" ·")[0], r["p"], r["sim"], "yes" if r.get("words") else "",
                     r["channel_name"], r["air_time"][11:19], r["story_type"], lab, note_hv(r["text"], lab),
                     r.get("context") or "", r["story_id"], cut(r["text"])])
HVF = len(rows)
sheet("Hindu vote found", ["#", "Tab", "Level", "Reranker score", "Similarity", "Says every word", "Channel", "Air time",
      "Story type", "My label", "Note", "Context line (12B)", "Story id", "Story text (English)"], rows,
      [5, 16, 11, 9, 9, 8, 18, 9, 8, 11, 34, 40, 15, 90], wrap=(11, 12, 14), label_col=10)

# ---------------- Hindu vote: missed (48)
hv_m = re.findall(r"^## (\S+)", open(f"{R}/hv_missed.txt").read(), re.M)
ON = {1, 2, 5, 6, 9, 15, 16, 17, 18, 19, 22, 23, 24, 27, 28, 29, 31, 33, 34, 36, 37, 39, 40, 42, 43, 44, 48}; OFF = {8, 32}
rows = []
for n, sid in enumerate(hv_m, 1):
    m, s, w = meta[sid], ms["hindu vote"][sid], mw[sid]
    lab = "on-topic" if n in ON else "off-topic" if n in OFF else "borderline"
    said = ", ".join(k for k, v in (("Hindu", w["hindu"]), ("Hindus", w["hindus"]), ("vote(s)", w["vote"]), ("voter(s)", w["voter"]),
                                    ("Hindutva", w["hindutva"])) if v)
    read = s["above_cut"] > 0
    why = (f"Reranker scored {s['rr_if_read']:.2f}, under the 0.33 cut-off" if read
           else f"Similarity {s['sim']:.2f}, under the 0.30 cut-off: never read by the reranker")
    rows.append([n, m["channel_name"], m["start"][11:19], m["type"], len(m["text"].split()), lab, said, w["word_step_why"],
                 s["sim"], "yes" if read else "no", s["rr_if_read"] if read else None,
                 "Reranker below 0.33" if read else "Similarity below 0.30", why, m.get("context") or "", sid, cut(m["text"])])
sheet("Hindu vote missed", ["#", "Channel", "Air time", "Story type", "Words", "My label", "Search words it says",
      "Word step: why it did not match", "Best similarity", "Read by reranker?", "Reranker score", "Where it stopped",
      "Why :5019 did not show it", "Context line (12B)", "Story id", "Story text (English)"], rows,
      [5, 18, 9, 8, 7, 11, 22, 36, 9, 9, 9, 18, 40, 40, 15, 90], wrap=(7, 8, 13, 14, 16), label_col=6)
HVM = len(rows)

# ---------------- U19: found (117)
rows = []
for b, tab in (("b6", "Direct"), ("b7", "Related by context")):
    for r in json.load(open(f"{R}/s5019_Stories_on_under_19_Asia_cup_{b}.json"))["rows"]:
        junk = r["story_id"] == "357202915_045"
        rows.append([len(rows) + 1, tab, r["tag"].split(" ·")[0], r["p"], r["sim"], "yes" if r.get("words") else "",
                     r["channel_name"], r["air_time"][11:19], r["story_type"], "junk" if junk else "on-topic",
                     "Next programme's line ('Akhil is in the top three') given the U19 context line of its neighbour" if junk else "",
                     r.get("context") or "", r["story_id"], cut(r["text"])])
U19F = len(rows)
sheet("U19 found", ["#", "Tab", "Level", "Reranker score", "Similarity", "Says every word", "Channel", "Air time",
      "Story type", "My label", "Note", "Context line (12B)", "Story id", "Story text (English)"], rows,
      [5, 16, 11, 9, 9, 8, 18, 9, 8, 11, 34, 40, 15, 90], wrap=(11, 12, 14), label_col=10)

# ---------------- U19: missed (12 + 8 correctly left out)
U19M = [
    ("357203336_033", "on-topic", "Wrong context line", "Studio talk during the final; 12B line says 'ICC Cricket World Cup 2026' (nothing in its input named a tournament)"),
    ("357203336_034", "on-topic", "Context line names no tournament", "Studio talk during the final; line 'India vs Pakistan cricket match · Sehwag'; similarity 0.299, just under 0.30 -- the reranker would give 0.67 (a Match)"),
    ("357203336_035", "on-topic", "No context line ('other' story)", "Studio discussion with Sushil on Pakistan's under-19 bowlers"),
    ("357824021_049", "on-topic", "Wrong context line", "Impact of the U19 win on IPL bidding; line 'IPL cricket tournament' (prompt: story first)"),
    ("357966065_002", "on-topic", "No context line ('other' story)", "NDTV India sports editor Vimal Mohan on the final"),
    ("357965794_002", "on-topic", "No context line ('other' story)", "CNN-News18 with Rakesh Rao on Mohit / Manal's last-wicket stand"),
    ("357966065_003", "on-topic", "No context line ('other' story)", "NDTV India: the winning moment and celebrations"),
    ("357966031_003", "on-topic", "Wrong context line", "Mohit Olwa interview from Oman; line 'T20 International cricket series · Mohit Sharma, IPL teams'"),
    ("357824354_035", "on-topic", "No context line ('other' story)", "Translation garble 'under-190 Disha Cup final against Pakistan'; read by the reranker, 0.22"),
    ("357965929_005", "borderline", "No context line ('other' story)", "Link: 'news from the world of sports and a proud moment for India'"),
    ("357965929_008", "borderline", "No context line ('other' story)", "Link: 'Nikhil Naz joining us with more details about the match'"),
    ("357966133_053", "on-topic", "Story split merged it", "The U19 headline was merged into an SP seat-sharing story ('Under the 19th Asia Cup, Samajwadi Party ...'); reranker 0.82 on its own text"),
] + [(s, "correctly left out", "Not the tournament", "U19 woman cricketer Nandini's suicide in Telangana (says 'under-19', not about the Asia Cup)")
     for s in "356656645_019 356656692_081 356759768_024 356759917_062 356759719_082 357203812_003 357203700_018".split()] + [
    ("357966606_082", "correctly left out", "Not the tournament", "Complaint by Nandini's family against Kirti Azad (says 'Under-19')")]
rows = []
for n, (sid, lab, cause, note) in enumerate(U19M, 1):
    m, s = meta[sid], ms["under 19 Asia cup"][sid]; read = s["above_cut"] > 0
    why = (f"Reranker scored {s['rr_if_read']:.2f}, under the 0.33 cut-off" if read
           else f"Similarity {s['sim']:.2f}, under the 0.30 cut-off: never read by the reranker")
    rows.append([n, m["channel_name"], m["start"][11:19], m["type"], len(m["text"].split()), lab, cause, note, s["sim"],
                 "yes" if read else "no", s["rr_if_read"] if read else None, why, m.get("context") or "", sid, cut(m["text"])])
sheet("U19 missed", ["#", "Channel", "Air time", "Story type", "Words", "My label", "Cause", "What it is", "Best similarity",
      "Read by reranker?", "Reranker score", "Why :5019 did not show it", "Context line (12B)", "Story id", "Story text (English)"],
      rows, [5, 18, 9, 8, 7, 14, 26, 50, 9, 9, 9, 36, 40, 15, 90], wrap=(7, 8, 12, 13, 15), label_col=6)
U19N = len(rows)

# ---------------- Wrong context lines (U19): what the 12B saw -> model or prompt
W = json.load(open(f"{R}/wrong_ctx_inputs.json"))
WR = [
    ("357203336_033", "no", "no", "no", "no (0 found)", "Under-19 Asia Cup final, India vs Pakistan", "MODEL",
     "Invented 'ICC Cricket World Cup 2026'. Nothing in its input named the tournament; the prompt says write - and never guess."),
    ("357966031_003", "no ('IPL teams' only)", "no ('the final', 'this tournament')", "no", "no (0 found)", "Under-19 Asia Cup final; Mohit Olwa", "MODEL",
     "Invented 'T20 International cricket series' and changed Mohit Olwa/Ulba to the well-known IPL bowler Mohit Sharma."),
    ("357965929_007", "no", "'under-19', 'lifting the trophy'", "no", "no (0 found)", "Under-19 Asia Cup", "MODEL",
     "Filled the missing tournament name with 'Under-19 Cricket World Cup' instead of writing -."),
    ("357824021_049", "IPL (the story is about IPL bidding)", "after: 'India won the Under-19 Asia Cup title by defeating Pakistan'", "", "no (0 found)",
     "Under-19 Asia Cup win, and its effect on IPL bidding", "PROMPT",
     "The prompt says 'use the STORY first' and gives one Event slot, so it named IPL although the next story said Under-19 Asia Cup."),
    ("356656716_039", "story says 'Under-19 World Cup match'", "no", "no", "no (0 found)", "Under-19 Asia Cup final", "NEITHER (speech / ASR)",
     "The Hindi transcript says 'अंडर नाइनटीन का वर्ल्ड ये मैच'; Sarvam wrote 'Under-19 World Cup' and the 12B copied it -- right for its input."),
]
rows = []
for n, (sid, in_story, in_nb, _, tw, right, who, why) in enumerate(WR, 1):
    m = meta[sid]
    rows.append([n, m["channel_name"], m["start"][11:19], m["type"], W[sid]["context"], right, in_story, in_nb, tw, who, why,
                 cut(m["text"], 600), sid])
sheet("Wrong context lines", ["#", "Channel", "Air time", "Story type", "Context line the 12B wrote", "What it should say",
      "Tournament named in the story?", "Named in the 60 words before / after?", "Same story on other channels?",
      "Model or prompt?", "Why", "Story text (English)", "Story id"], rows,
      [5, 16, 9, 8, 40, 30, 22, 30, 14, 16, 60, 70, 15], wrap=(5, 6, 7, 8, 11, 12))

# ---------------- 21 Nov test: context lines for 'other' stories (not live)
T = f"{B}/up_check/other_ctx_test"; tm = {m["id"]: m for m in json.load(open(f"{B}/clips_nov14/stories/index_ctx_other/meta.json"))}
res = json.load(open(f"{T}/results.json")); lab = json.load(open(f"{T}/labels.json")); rows = []
for q, d in res.items():
    o = {r["id"]: r for r in d["old"]["rows"]}; nw = {r["id"]: r for r in d["new"]["rows"]}
    for kind, ids in (("added", [i for i in nw if i not in o]), ("lost", [i for i in o if i not in nw])):
        for i in ids:
            r = (nw if kind == "added" else o)[i]; m = tm[i]
            rows.append([len(rows) + 1, d["batch"], q, kind, lab["add" if kind == "added" else "lost"][f"{q}|{i}"], m["channel_name"],
                         m["start"][11:19], m["type"], len(m["text"].split()), f"{r['tab']} / {r['level']}", r["p"],
                         m["context"] if m["type"] == "other" else (m["context"] or ""), cut(m["text"], 600), i])
sheet("Other lines test 21 Nov", ["#", "Batch", "Question", "Change", "My label", "Channel", "Air time", "Story type", "Words",
      "Tab / level", "Reranker score", "Context line", "Story text (English)", "Story id"], rows,
      [5, 6, 26, 8, 11, 18, 9, 8, 7, 22, 9, 45, 80, 15], wrap=(12, 13), label_col=5)
OT = len(rows)

# ---------------- Summary (formulas over the sheets above)
ws = wb["Sheet"]; ws.title = "Summary"
def L(s, col, n): return f"'{s}'!${col}$2:${col}${n + 1}"
hvf, hvm, uf, um = L("Hindu vote found", "J", HVF), L("Hindu vote missed", "F", HVM), L("U19 found", "J", U19F), L("U19 missed", "F", U19N)
ws["A1"] = ":5019 recall check: 14 Nov stories (39 channels; 8-10 AM, 1-2 PM, 6-8 PM), searches made 20 Nov"; ws["A1"].font = Font(name=F, bold=True, size=13)
ws["A2"] = ("Answer key built by reading the stories (no LLM, no production search). Labels are mine. Scores re-computed with "
            "the engine's own models. :5019 is unchanged (old index) -- user 21 Nov: do not put the new index.")
ws["A2"].font = Font(name=F, size=10, italic=True)
tbl = [("", "Stories on hindu vote", "Stories on under 19 Asia cup"),
       ("Rows :5019 shows (Direct + Related by context)", f"=COUNTA({L('Hindu vote found', 'A', HVF)})", f"=COUNTA({L('U19 found', 'A', U19F)})"),
       ("  on-topic", f'=COUNTIF({hvf},"on-topic")', f'=COUNTIF({uf},"on-topic")'),
       ("  borderline", f'=COUNTIF({hvf},"borderline")', f'=COUNTIF({uf},"borderline")'),
       ("  junk", f'=COUNTIF({hvf},"junk")', f'=COUNTIF({uf},"junk")'),
       ("Missed: on-topic", f'=COUNTIF({hvm},"on-topic")', f'=COUNTIF({um},"on-topic")'),
       ("Missed: borderline", f'=COUNTIF({hvm},"borderline")', f'=COUNTIF({um},"borderline")'),
       ("Missed: off-topic / correctly left out", f'=COUNTIF({hvm},"off-topic")', f'=COUNTIF({um},"correctly left out")'),
       ("Found share of on-topic stories (recall)", "=B6/(B6+B9)", "=C6/(C6+C9)"),
       ("Junk share of the rows shown", "=B8/B5", "=C8/C5")]
for i, r in enumerate(tbl, 4):
    for j, v in enumerate(r, 1):
        c = ws.cell(row=i, column=j, value=v); c.font = HFont if i == 4 else (bold if j == 1 else body)
        if i == 4: c.fill = HF
for c in ("B12", "C12", "B13", "C13"): ws[c].number_format = "0.0%"
ws["A15"] = "Why the Hindu vote stories were missed"; ws["A15"].font = Font(name=F, bold=True, size=11)
mm = L("Hindu vote missed", "L", HVM); wsw = L("Hindu vote missed", "H", HVM)
why = [("Read by the reranker, scored under 0.33", f'=COUNTIF({mm},"Reranker below 0.33")'),
       ("Similarity under 0.30, never read by the reranker", f'=COUNTIF({mm},"Similarity below 0.30")'),
       ("Word step: says 'voter(s)', not 'vote(s)'", f'=COUNTIF({wsw},"says \'voter(s)\' not \'vote(s)\'")'),
       ("Word step: says 'Hindus' (not treated as 'Hindu')", f'=COUNTIF({wsw},"says \'Hindus\' (not stemmed to hindu)")'),
       ("Word step: both of the above", f'=COUNTIF({wsw},"says \'Hindus\'*voter*")'),
       ("Word step: 'Hindu' and 'vote' in different passages of a long story", f'=COUNTIF({wsw},"\'Hindu\' and \'vote\'*")'),
       ("Word step: says only 'Hindutva'", f'=COUNTIF({wsw},"says only*")')]
for i, (a, f) in enumerate(why, 16):
    ws.cell(row=i, column=1, value=a).font = body; ws.cell(row=i, column=2, value=f).font = body
ws["A24"] = "Why the U19 stories were missed"; ws["A24"].font = Font(name=F, bold=True, size=11)
uc = L("U19 missed", "G", U19N)
for i, a in enumerate(["No context line ('other' story)", "Wrong context line", "Context line names no tournament",
                       "Story split merged it", "Not the tournament"], 25):
    ws.cell(row=i, column=1, value=a).font = body; ws.cell(row=i, column=2, value=f'=COUNTIF({uc},"{a}")').font = body
ws["A31"] = "Word step = the step that adds stories saying every search word ('Your words'). Similarity cut 0.30, reranker cut-offs 0.33 (Lower) / 0.56 (Match)."
ws["A31"].font = Font(name=F, size=9, italic=True)
ws.column_dimensions["A"].width = 62; ws.column_dimensions["B"].width = 24; ws.column_dimensions["C"].width = 28

# ---------------- Model or prompt?
MP = [("Problem", "What I found", "Model or prompt?", "General fix to test (not built)"),
      ("'vote' does not match 'voters'; 'Hindus' does not match 'Hindu'",
       "The word step matches whole words after a light plural rule: votes -> vote, but voters stays voter, and Hindus stays "
       "Hindus because the rule skips words ending in -us (to protect bus, status). 30 of the 48 misses fail on one or both.",
       "Neither: our own word-matching code (story_query.py), not an AI model.",
       "A plural rule for proper names ending -us; word forms (voter <-> vote) were tested 20 Nov and added more junk than good."),
      ("Hindu-voter stories score low",
       "42 of the 48 misses were read by the reranker (mxbai-rerank-base-v1) and scored 0.06-0.31, under 0.33. The same "
       "report ('1.27 crore Hindu voters cut off') scores 0.77 on India TV 09:57 and 0.21 on India TV Speed 13:31.",
       "MODEL: the small reranker, not the 12B and not a prompt.", "Try a larger open reranker on the same answer key."),
      ("'other' stories have no context line",
       "The context step was only run on news stories. Tested 21 Nov: lines for all 2,209 'other' stories add 7 good / 13 "
       "borderline / 19 junk rows on 90 fresh questions; you chose not to use it.",
       "Neither: our pipeline choice.", "Dropped (user 21 Nov)."),
      ("Wrong context lines (5 U19 stories checked)",
       "3 of 5: the 12B invented a tournament its input never named (ICC World Cup 2026, T20 International series + Mohit "
       "Sharma, Under-19 World Cup) although the prompt says 'write - ... never guess'. 1 of 5: the prompt's 'use the STORY "
       "first' + one Event slot gave 'IPL' although the next story said Under-19 Asia Cup. 1 of 5: the Hindi speech says "
       "'under nineteen ka world', so the translation said World Cup and the line copied it.",
       "Mostly MODEL (3 of 5: guessing against the instruction), 1 PROMPT, 1 neither (speech / ASR). The prompt also gives "
       "little to go on: 60 words before/after and no programme intro.",
       "Same inputs on Gemma 4 26B (model test) and on the 12B with a wider window + 'name only a tournament the text names' "
       "(prompt test); read the lines."),
      ("Similarity cut (U19)",
       "11 of the 12 U19 misses had similarity under 0.30, so the reranker never read them; IndiaNews 13:36 sits at 0.299 "
       "and would score 0.67 (a Match).",
       "Embedding models + our 0.30 cut, not the 12B.", "Measure a lower cut on fresh questions (more rows read = slower, maybe more junk).")]
sheet("Model or prompt", list(MP[0]), [list(r) for r in MP[1:]], [34, 80, 42, 50], wrap=(1, 2, 3, 4))
wb.move_sheet("Model or prompt", offset=-(len(wb.sheetnames) - 2))
wb.save(OUT); print(OUT, {"hv_found": HVF, "hv_missed": HVM, "u19_found": U19F, "u19_missed": U19N, "other_test": OT})
