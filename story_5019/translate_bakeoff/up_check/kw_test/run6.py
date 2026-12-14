"""PLAN6 runs on the engine copy :5064: sanity (kw=0 on the first 5 questions must give results4 LC's Direct sets), then
KW (kw=1) on all 93 questions -> results6.json.   python run6.py results6.json"""
import json, sys, time, urllib.parse, urllib.request
OUT = sys.argv[1]; PORT = "5064"; W = "/home/mediaplanet/.cache/translate_bakeoff/up_check/wordgate_test/"
QS = [(s, q) for s, f in (("S5", "questions5.json"), ("S6", "questions6.json"), ("S7", "questions7.json")) for q in json.load(open(W + f))["questions"]] + \
     [("IN", "Stories on hindu vote"), ("IN", "Stories on under 19 Asia cup"), ("AD", "anything on rahul dravid son anvay dravid")]
LC = json.load(open(W + "results4.json"))
def get(q, band, kw):
    p = {"q": q, "band": band, "wait": "1", "page_size": "500", "kw": kw}
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/dash/search?" + urllib.parse.urlencode(p), timeout=900) as r: return json.load(r)
def run(q, kw):
    t = time.time(); d6 = get(q, "6", kw); d7 = get(q, "7", kw); c = d6["cards"]
    rows = [{"id": r["story_id"], "tab": "direct" if b == 6 else "context", "level": r["tag"].split(" ·")[0], "p": r["p"], "sim": r["sim"],
             "kw": bool(r.get("kw"))} for b, d in ((6, d6), (7, d7)) for r in d["rows"]]
    return {"rows": rows, "secs": round(time.time() - t, 1), "engine_secs": c.get("secs") or {}, "keywords": c.get("keywords"),
            "words": {k: v for k, v in (c.get("words") or {}).items() if k in ("stories", "added", "passages_read", "capped")},
            "stop": c.get("stop"), "error": c.get("stop") if str(c.get("stop", "")).startswith("error") else None}
out = {}
try: out = json.load(open(OUT))
except Exception: pass
direct = lambda rows: {r["id"] for r in rows if r["tab"] == "direct"}
for n, (s, q) in enumerate(QS):
    if q in out and "KW" in out[q] and not out[q]["KW"].get("error"): continue
    out[q] = {"set": s}
    try:
        if n < 5:
            out[q]["LC0"] = r0 = run(q, "0"); lc = direct(LC[q]["LC"]["rows"]); same = direct(r0["rows"]) == lc
            print(f"SANITY {q}: kw=0 Direct {len(direct(r0['rows']))} vs results4 LC {len(lc)} -> {'SAME' if same else 'DIFFERENT'} ({r0['secs']} s)", flush=True)
            if not same:
                json.dump(out, open(OUT, "w"), indent=0); print("SANITY FAILED -- stop", flush=True); sys.exit(2)
        out[q]["KW"] = k = run(q, "1"); kk = k["keywords"] or {}
        print(f"{s} {q[:34]:34} KW direct {len(direct(k['rows'])):4} (LC {len(direct(LC[q]['LC']['rows'])):4}) kw stories {kk.get('stories')} "
              f"passages {kk.get('passages_read')} added {kk.get('added')} direct+ {kk.get('added_direct')} kw {kk.get('secs')} s | {k['secs']} s", flush=True)
    except Exception as e:
        out[q]["KW"] = {"error": str(e)[:200]}; print(f"ERROR {q}: {e}", flush=True)
    json.dump(out, open(OUT, "w"), indent=0)
print("DONE", flush=True)
