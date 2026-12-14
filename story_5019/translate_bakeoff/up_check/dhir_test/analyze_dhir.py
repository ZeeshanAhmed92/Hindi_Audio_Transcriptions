"""Dhir-5B test analysis (no LLM; context lines are labelled by my reading into labels_dhir.json).
   python analyze_dhir.py  -> summary_dhir.json, read_ctx_dhir.txt (the same 60 read + 5 known stories as the 12B test)
Counts over the random 999 stories: Dhir line present / parse failure / tone and category same as the 12B's stored line /
place or event found only in the neighbouring stories (devplan analyze.where_words, same rule as the 12B test)."""
import collections, json, os, sys
D = os.path.dirname(os.path.abspath(__file__)); DP = "/home/mediaplanet/.cache/translate_bakeoff/up_check/devplan_test"
sys.path.insert(0, "/home/mediaplanet/.cache/translate_bakeoff"); sys.path.insert(0, DP)
import ctxpipe as cp
import analyze as an                                     # where_words, toks (devplan test, unchanged)
P = {r["id"]: r for r in json.load(open(f"{D}/prepared.json"))}


def main():
    out = {}
    for l in open(f"{D}/out_old.jsonl"):
        r = json.loads(l); out[r["id"]] = r
    rnd = [i for i in P if not (P[i]["known"] and not P[i]["read"])]
    sm = collections.Counter(); spill = collections.Counter()
    for i in rnd:
        p = P[i]; r = out.get(i, {}); sm["stories"] += 1
        if "error" in r or not r: sm["request_error"] += 1; continue
        j = cp.parse(r.get("text", "")); sm["has_context_field"] += "parts" in j
        sm["dhir_line"] += bool(j.get("context")); sm["g12_line"] += bool(p["cur"]["context"])
        sm["tone_same"] += j.get("tone") == p["cur"]["tone"]; sm["cat_same"] += j.get("category") == p["cur"]["category"]
        sm["tone_missing"] += not j.get("tone"); sm["cat_missing"] += not j.get("category")
        sm["finish_length"] += r.get("finish") == "length"
        for who, parts in (("dhir", j.get("parts") or {}), ("g12", p["cur"]["parts"] or {})):
            for k in ("place", "event"):
                v = parts.get(k, "")
                if v and v not in ("-", "—", "none", "unknown", "n/a"): spill[f"{who}_{k}_" + an.where_words(v, p["src"])] += 1
    T = json.load(open(f"{D}/timing_old.json")) if os.path.exists(f"{D}/timing_old.json") else {}
    T12 = json.load(open(f"{DP}/timing_old.json"))
    S = {"counts": sm, "where_words": spill, "timing_dhir": T, "timing_12b": T12}
    json.dump(S, open(f"{D}/summary_dhir.json", "w"), indent=1); print(json.dumps(S, indent=1))
    R = [i for i in P if P[i]["read"]] + [i for i in P if P[i]["known"] and not P[i]["read"]]
    w = []
    for i in R:
        p = P[i]; src = p["src"]; r = out.get(i, {}); j = cp.parse(r.get("text", ""))
        w.append(f"\n######## {i} {'KNOWN ' if p['known'] else ''}{p['channel']} {p['start'][11:16]} {p['words']}w twins {len(src['twins'])}")
        w.append("STORY: " + " ".join(src["story"].split()[:140]))
        w.append("BEFORE: " + " ".join(src["before"].split()[-35:]))
        w.append("AFTER: " + " ".join(src["after"].split()[:35]))
        for t in src["twins"]: w.append("TWIN: " + " ".join(t.split()[:30]))
        w.append(f"12B:  {p['cur']['context'] or '-'}   [{p['cur']['tone']}/{p['cur']['category']}]")
        w.append(f"DHIR: {j.get('context') or '-'}   [{j.get('tone')}/{j.get('category')}]   parts {j.get('parts')}")
        if "parts" not in j: w.append(f"DHIR RAW: {r.get('text', '')[:300]!r} {r.get('error', '')}")
    open(f"{D}/read_ctx_dhir.txt", "w").write("\n".join(w) + "\n")


if __name__ == "__main__":
    main()
