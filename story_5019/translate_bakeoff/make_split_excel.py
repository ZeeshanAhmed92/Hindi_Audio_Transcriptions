"""Excel for the story-splitting test (14 Nov 2026): prompt/model scores on the hand-marked Aaj Tak hour, the stories of
the best setup on the 24 multilingual pieces and on the Aaj Tak hour, the hand marks, and how it was run.
   python make_split_excel.py <out.xlsx>"""
import json, os, re, sys, collections
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
B = os.path.dirname(os.path.abspath(__file__)); OUT = sys.argv[1]
H = Font(bold=True, color="FFFFFF"); FILL = PatternFill("solid", fgColor="4F81BD"); WRAP = Alignment(wrap_text=True, vertical="top")
GREY = PatternFill("solid", fgColor="D9D9D9"); PALE = PatternFill("solid", fgColor="F2F2F2")
wb = Workbook()
def sheet(title, cols, widths, first=False):
    ws = wb.active if first else wb.create_sheet(title); ws.title = title; ws.append(cols)
    for c, w in zip(ws[1], widths): c.font, c.fill = H, FILL; ws.column_dimensions[c.column_letter].width = w
    ws.freeze_panes = "A2"; return ws
def wrap(ws):
    for row in ws.iter_rows(min_row=2): [setattr(c, "alignment", WRAP) for c in row]
# 1. scores
S = sheet("Prompt test (Aaj Tak hour)", ["Model", "Prompt", "Second pass", "Stories", "Hand-marked starts found", "Cuts that are real",
          "F1", "Headlines found (of 86)", "Reports found (of 13)", "Ad breaks found (of 5)", "Ad-break chunks tagged ad (of 21)",
          "Other chunks tagged ad (of 121)"], [16, 22, 12, 9, 13, 11, 7, 12, 12, 11, 14, 14], first=True)
NAME = {"e4b": "Gemma 4 E4B", "g12b": "Gemma 4 12B", "g26b": "Gemma 4 26B (MoE)"}
PR = {"p1": "plain (ranges + type)", "p2": "+ topic note per story"}
for l in open(f"{B}/split_scores.txt"):
    m = re.match(r"(\w+) (p\d)(v?): stories (\d+) vs gold \d+ \| P ([\d.]+) R ([\d.]+) F1 ([\d.]+) \| found headline (\d+)/\d+ report (\d+)/\d+ ad (\d+)/\d+ \| ad chunks tagged (\d+)/\d+, news chunks tagged ad (\d+)/\d+", l)
    if m:
        g = m.groups(); S.append([NAME[g[0]], PR[g[1]], "yes" if g[2] else "no", int(g[3]), float(g[5]), float(g[4]), float(g[6]),
                                  int(g[7]), int(g[8]), int(g[9]), int(g[10]), int(g[11])])
wrap(S)
# 2. stories, 24 pieces
R = json.load(open(f"{B}/seg_sample_g12b_p1v.json"))
X = sheet("Stories - 24 pieces", ["5-min piece", "Channel", "Language", "Story", "Start (chunk)", "End (chunk)", "Type", "Sentences",
          "Story text (Sarvam English, full)"], [16, 20, 10, 7, 19, 19, 7, 9, 120])
n = collections.Counter()
for s in R["stories"]:
    n[s["run"]] += 1; X.append([s["run"], s["channel"], s["lang"], n[s["run"]], s["start"], s["end"], s["type"], s["n_sent"], s["text"]])
    if s["type"] != "news":
        for c in X[X.max_row]: c.fill = GREY if s["type"] == "ad" else PALE
wrap(X); X.auto_filter.ref = X.dimensions
# 3. stories, Aaj Tak hour + whether a hand-marked start falls in the story's first chunk
A = json.load(open(f"{B}/seg_aajtak_g12b_p1v.json")); G = json.load(open(f"{B}/gold_aajtak_0900.json"))
CH = [c for r in json.load(open(f"{B}/aajtak_0900.json")) for c in r["chunks"]]
sec = lambda h: int(h[:2]) * 3600 + int(h[3:5]) * 60 + int(h[6:8])
cs = [(sec(c["air_start"][11:]), sec(c["air_end"][11:])) for c in CH]; idx = {c["seg"]: i for i, c in enumerate(CH)}
def chunk_of(t):
    for i, (a, b) in enumerate(cs):
        if a <= t < b or t < a: return i
    return len(cs) - 1
gc = collections.Counter(chunk_of(sec(x["start"])) for x in G)
Y = sheet("Stories - Aaj Tak hour", ["Story", "Start (chunk)", "End (chunk)", "Type", "Sentences", "Hand-marked starts in its first chunk",
          "Story text (Sarvam English, full)"], [7, 19, 19, 7, 9, 14, 120])
for s in A["stories"]:
    Y.append([s["id"], s["start"], s["end"], s["type"], s["n_sent"], gc[idx[s["segs"][0]]], s["text"]])
    if s["type"] != "news":
        for c in Y[Y.max_row]: c.fill = GREY if s["type"] == "ad" else PALE
wrap(Y)
Z = sheet("Aaj Tak hand-marked", ["#", "Start", "End", "Kind", "Text (Hindi transcript, as marked 2-3 Oct)"], [6, 10, 10, 10, 120])
for x in G: Z.append([x["id"], x["start"], x["end"], x["kind"], x["text"]])
wrap(Z)
# 4. how it was run
sys.argv = ["split.py", "aajtak", "x", "x", "1", "p1"]
src = open(f"{B}/split.py").read(); head = re.search(r'HEAD = \((.*?)\)\nTAIL', src, re.S).group(1)
head = "".join(eval(x) for x in re.findall(r'"(?:[^"\\]|\\.)*"', head))
vq = re.search(r'Q = \((.*?)\)\n', open(f"{B}/verify.py").read(), re.S).group(1)
vq = "".join(eval(x) for x in re.findall(r'"(?:[^"\\]|\\.)*"', vq))
N = sheet("How it was run", ["", ""], [24, 150])
for k, v in [
    ("What this is", "Story splitting of the Sarvam-Translate English (user 14 Nov: 'carry sarvam translation, then split through LLM, check "
     "model prompting'; 'dont include ads in search but tag intelligently that its ad or not'). Raw model output; nothing corrected by hand."),
    ("How a story is made", "Each 25-s database chunk's English is cut into sentences. The LLM sees numbered sentences ('[n] time | "
     "sentence') and answers only with ranges and a type per item ('12-15 news'); it never rewrites text, so nothing can be dropped. Code "
     "checks every sentence is in exactly one item. Story time = start of its first chunk .. end of its last chunk (stories inside one chunk "
     "share that chunk's times). Story text = all its translated sentences. Types: news / ad (ads and channel self-promotion: to be kept OUT "
     "of search) / other (greetings, programme open/close, songs, one-word chunks like 'Hmm')."),
    ("Yardstick", "Aaj Tak 1 Oct 2026 09:00-10:00 (142 chunks): 104 story starts I hand-marked on 2-3 Oct (86 headlines, 13 reports, 5 ad "
     "breaks). Scored per chunk: a hand-marked start counts as found when the model starts a story in the same chunk (or the one next to "
     "it). F1 combines 'starts found' and 'cuts that are real'. In the 2-3 Oct test on the Hindi transcript the best open setup was Gemma 4 "
     "26B + second pass, 0.88 (same hour, so it is not a fresh test)."),
    ("Windows", "Aaj Tak hour: 10-minute windows (24 chunks) with 2 chunks of context before and after. 24 pieces: each 5-minute piece "
     "alone (no neighbours were translated)."),
    ("Prompt (first pass)", head + "[plain] Output one line per item, in order, and nothing else: <first number>-<last number> "
     "<news|ad|other>\n[topic note] ... <news|ad|other> | <what it is about, at most 6 words>  (the note is never shown or searched)"),
    ("Second pass", "Every cut is shown with up to 3 sentences before and 4 after: " + vq + "  SAME cuts are removed; back-to-back ad items "
     "become one ad item."),
    ("Models", "Gemma 4 E4B 4-bit, Gemma 4 12B (QAT 4-bit), Gemma 4 26B MoE 4-bit; greedy, thinking off; all run beside the live "
     "speech-to-text on GPU 1 (12B with 22 layers on the GPU, 26B with its experts on the CPU) -- no production stop."),
    ("Best", "Gemma 4 12B, plain prompt + second pass: F1 0.83 (starts found 0.88, cuts real 0.80). Used for both story sheets."),
    ("Ad tag", "On the hour every chunk with ad wording was tagged ad; the 5 ad-break chunks not tagged ad are one-word chunks ('Hmm', "
     "'Uff!', 'Yes.') tagged other. 2 chunks right after an ad break (09:50:19-09:51:07, 'learn the recipe for a happy family...') were "
     "tagged ad though not in a hand-marked ad break; they read like a show promo."),
    ("Time", "Gemma 4 12B beside the speech-to-text: ~7 minutes per broadcast hour (first pass ~3.5 + second pass ~3.5). Not measured on "
     "a free GPU yet."),
]:
    N.append([k, v])
wrap(N)
wb.save(OUT); print(OUT)
