"""Trace each production 'election + UP' chunk through the 14 Nov clip run: clip ASR -> Sarvam English -> story -> search band."""
import collections, json, os, re, sys
B = os.path.expanduser("~/.cache/translate_bakeoff/clips_nov14"); SC = "/tmp/claude-1000/-home-mediaplanet-Projects-Hindi-Audio-Transcriptions/52406011-c3e5-4646-b35b-81e8daf721c6/scratchpad"
P = json.load(open("prod.json")); M = json.load(open(f"{B}/stories/index/meta.json"))
band = {}
for b in (6, 5):
    for r in json.load(open(f"{SC}/up_b{b}.json"))["rows"]: band[r["story_id"]] = (b, r["rr"])
# clip ASR segments (wav-relative seconds) and translations
CS = collections.defaultdict(list)
for r in (json.loads(l) for l in open(f"{B}/asr.jsonl")):
    if not r["ok"]: continue
    for j, g in enumerate(r["segments"] or []):
        tx = " ".join((g.get("text") or "").split())
        if tx: CS[r["slot"]].append({"seg": r["slot"] * 10000 + r["piece"] * 100 + j, "a": r["piece"] * 300 + g["start"], "b": r["piece"] * 300 + g["end"], "text": tx})
EN = {}
for r in (json.loads(l) for l in open(f"{B}/trans.jsonl")):
    for g in r["segs"]: EN[g["seg"]] = g["en"]
ST = collections.defaultdict(list)
for i, s in enumerate(M): ST[s["slot"]].append(i)
ELEC = re.compile(r"चुनाव|इलेक्शन|निर्वाचन|मतदाता सूची|वोटर लिस्ट|एसआईआर|एस आई आर|एसआइआर|\belection|\bpolls?\b|\bS\.?I\.?R\b|\bvoter list", re.I)
UP = re.compile(r"यूपी|यू पी|उत्तर प्रदेश|उत्तरप्रदेश|\bUP\b|Uttar Pradesh")
EEL = re.compile(r"election|\bpolls?\b|\bS\.?\s?I\.?\s?R\b|\bS\.?S\.?R\b|voter|electoral|assembly", re.I)
EUP = re.compile(r"\bUP\b|Uttar Pradesh|U\.P\.")
ov = lambda a, b, c, d: max(0.0, min(b, d) - max(a, c))
res = []
for x in P:
    if not (x["e"] and x["u"]): continue
    cl = [g for g in CS[x["slot"]] if ov(x["a"], x["b"], g["a"], g["b"]) >= 3]
    asr_t = " ".join(g["text"] for g in cl); en_t = " ".join(EN.get(g["seg"], "") for g in cl)
    sts = sorted(((ov(x["a"], x["b"], M[i]["start_sec"], M[i]["end_sec"]), i) for i in ST[x["slot"]]), reverse=True)
    sts = [(o, i) for o, i in sts if o > 0]
    hit = [(i, band.get(M[i]["id"])) for o, i in sts]
    best = max((h[1] for h in hit if h[1]), default=None, key=lambda t: (t[0], t[1]))
    res.append({"pid": x["id"], "slot": x["slot"], "a": x["a"], "b": x["b"], "prod": x["text"],
                "asr_has": bool(ELEC.search(asr_t)) and bool(UP.search(asr_t)), "asr_e": bool(ELEC.search(asr_t)), "asr_u": bool(UP.search(asr_t)),
                "en_has": bool(EEL.search(en_t)) and bool(EUP.search(en_t)), "en_e": bool(EEL.search(en_t)), "en_u": bool(EUP.search(en_t)),
                "asr": asr_t, "en": en_t, "stories": [M[i]["id"] for o, i in sts], "types": [M[i]["type"] for o, i in sts],
                "band": best[0] if best else 0, "rr": best[1] if best else None})
json.dump(res, open("trace.json", "w"), ensure_ascii=False, indent=0)
N = len(res); c = collections.Counter
print("production chunks with election + UP words:", N)
print(" clip ASR (same audio, same seconds) also has election + UP words:", sum(r["asr_has"] for r in res), "| election only", sum(r["asr_e"] and not r["asr_u"] for r in res), "| UP only", sum(r["asr_u"] and not r["asr_e"] for r in res), "| neither", sum(not r["asr_e"] and not r["asr_u"] for r in res), "| no clip text", sum(not r["asr"] for r in res))
print(" English translation has election + UP:", sum(r["en_has"] for r in res), "| of those whose ASR had both:", sum(r["en_has"] for r in res if r["asr_has"]), "/", sum(r["asr_has"] for r in res))
print(" in a story:", sum(bool(r["stories"]) for r in res), "| story types:", c(t for r in res for t in set(r["types"])))
print(" best band of its stories: Matches", sum(r["band"] == 6 for r in res), "| Lower", sum(r["band"] == 5 for r in res), "| not found", sum(r["band"] == 0 for r in res))
# unique stories touched
S = {}
for r in res:
    for s, t in zip(r["stories"], r["types"]): S[s] = t
print("unique stories touched:", len(S), c(S.values()), "| in Matches", sum(band.get(s, (0,))[0] == 6 for s in S), "| Lower", sum(band.get(s, (0,))[0] == 5 for s in S), "| neither", sum(s not in band for s in S))
