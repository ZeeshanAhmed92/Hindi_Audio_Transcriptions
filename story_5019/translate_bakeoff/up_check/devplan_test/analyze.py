"""Analysis of the developer-plan test (no LLM; lines are labelled by my reading in labels.json).
   python analyze.py   -> summary.json, read_ctx.txt (60 fixed + 5 known stories), read_cuts.txt (cut disagreements)
Quote check (code): an evidence quote counts when every piece of it (split at '...') is found, after lower-casing and
dropping punctuation, in the STORY, else in an OTHER-CHANNEL story, else in the same-channel neighbours.
Lines: R0 = model fields as written; R1 = location / wider event kept only with a quote found anywhere, names kept when a
word of the name is in the texts; R2 = as R1 but only quotes / names found in the STORY or an OTHER-CHANNEL story."""
import collections, json, os, random, re
D = os.path.dirname(os.path.abspath(__file__))
P = {r["id"]: r for r in json.load(open(f"{D}/prepared.json"))}
STOP = set("the a an of in on at for to and or with by from as is are was be his her their its this that new news india "
           "indian state district city party government minister chief".split())


def norm(s):
    return " ".join(re.sub(r"[^\w]+", " ", (s or "").lower()).split())


def toks(s):
    return {w for w in norm(s).split() if len(w) >= 3 and w not in STOP}


def where_quote(ev, src, semi=False):
    if not ev: return None
    pcs = [norm(p) for p in re.split(r"\.\.\.|…|;" if semi else r"\.\.\.|…", ev) if norm(p)]
    if not pcs: return None
    tw = " | ".join(norm(t) for t in src["twins"]); nb = norm(src["before"]) + " | " + norm(src["after"])
    for name, txt in (("story", norm(src["story"])), ("twin", tw), ("neighbour", nb)):
        if all(p in txt for p in pcs): return name
    return None


def where_words(val, src):
    """for a value (place, event, name): own = a word of it is in the story or a twin; neighbour = only in the neighbours;
    none = in no text (general knowledge or a guess)"""
    t = toks(val)
    if not t: return "none"
    own = toks(src["story"]) | set().union(*[toks(x) for x in src["twins"]]) if src["twins"] else toks(src["story"])
    if t & own: return "own"
    if t & (toks(src["before"]) | toks(src["after"])): return "neighbour"
    return "none"


def line(loc, ev, names):
    return " · ".join(x for x in (loc, ev, ", ".join(n for n in names if n)) if x)


def v2_lines(j, src):
    loc, ev = j.get("location"), j.get("related_event")
    lq, eq = where_quote(j.get("location_evidence"), src), where_quote(j.get("related_event_evidence"), src)
    names = [n for n in (j.get("entities") or []) if n]
    nw = {n: where_words(n, src) for n in names}
    r0 = line(loc, ev, names)
    r1 = line(loc if loc and lq else "", ev if ev and eq else "", [n for n in names if nw[n] != "none"])
    r2 = line(loc if loc and lq in ("story", "twin") else "", ev if ev and eq in ("story", "twin") else "",
              [n for n in names if nw[n] == "own"])
    lq2, eq2 = where_quote(j.get("location_evidence"), src, True), where_quote(j.get("related_event_evidence"), src, True)
    r2s = line(loc if loc and lq2 in ("story", "twin") else "", ev if ev and eq2 in ("story", "twin") else "",
               [n for n in names if nw[n] == "own"])          # added after reading: two quotes joined by ';'
    return {"R0": r0, "R1": r1, "R2": r2, "R2s": r2s, "loc_q": lq, "ev_q": eq, "loc_q2": lq2, "ev_q2": eq2, "names_w": nw}


def main():
    V = {}
    for l in open(f"{D}/out_v2.jsonl"):
        r = json.loads(l); j = None
        try: j = json.loads(r.get("text") or "")
        except Exception: pass
        V[r["id"]] = {"raw": r, "j": j}
    old = {json.loads(l)["id"]: json.loads(l) for l in open(f"{D}/out_old.jsonl")} if os.path.exists(f"{D}/out_old.jsonl") else {}
    sm = collections.Counter(); rnd = [i for i in P if not P[i]["known"] or i in json.load(open(f"{D}/frozen.json"))["read"]]
    rnd = [i for i in P if not (P[i]["known"] and not P[i]["read"])]          # the random 1,000 (known ones only if drawn)
    sc = collections.Counter(); spill = collections.Counter(); out = {}
    import sys; sys.path.insert(0, "/home/mediaplanet/.cache/translate_bakeoff"); import ctxpipe as cp
    for i in rnd:
        p = P[i]; src = p["src"]; v = V.get(i, {}); j = v.get("j")
        sm["stories"] += 1; scrap = p["words"] < 12; sm["scraps"] += scrap
        cur = p["cur"]["context"]; sm["cur_line"] += bool(cur); sm["cur_line_scrap"] += bool(cur) and scrap
        cp_ = p["cur"]["parts"] or {}
        for k in ("place", "event"):
            val = cp_.get(k, "")
            if val and val not in ("-", "—"): spill[f"cur_{k}_" + where_words(val, src)] += 1
        if j is None:
            sm["v2_json_fail"] += 1; continue
        L = v2_lines(j, src); out[i] = L
        for R in ("R0", "R1", "R2", "R2s"):
            sm[f"v2_{R}_line"] += bool(L[R]); sm[f"v2_{R}_line_scrap"] += bool(L[R]) and scrap
        for k, val in (("place", j.get("location")), ("event", j.get("related_event"))):
            if val: spill[f"v2_{k}_" + where_words(val, src)] += 1
        sm["v2_loc"] += bool(j.get("location")); sm["v2_ev"] += bool(j.get("related_event"))
        sc[f"loc_quote_{L['loc_q']}"] += bool(j.get("location")); sc[f"ev_quote_{L['ev_q']}"] += bool(j.get("related_event"))
        sc[f"loc_quote2_{L['loc_q2']}"] += bool(j.get("location")); sc[f"ev_quote2_{L['ev_q2']}"] += bool(j.get("related_event"))
        nwc = collections.Counter(L["names_w"].values()); [sc.__setitem__(f"names_{k}", sc[f"names_{k}"] + v) for k, v in nwc.items()]
        sm["tone_same"] += j.get("tone") == p["cur"]["tone"]; sm["cat_same"] += j.get("category") == p["cur"]["category"]
        sm["desc_words"] += len((j.get("search_description") or "").split())
        if i in old:
            sm["old_rerun"] += 1; sm["old_rerun_same_line"] += (cp.parse(old[i].get("text", "")).get("context") or "") == cur
    T = {v: json.load(open(f"{D}/timing_{v}.json")) for v in ("old", "v2") if os.path.exists(f"{D}/timing_{v}.json")}
    json.dump({"counts": sm, "quotes": sc, "where_words": spill, "timing": T}, open(f"{D}/summary.json", "w"), indent=1)
    print(json.dumps({"counts": sm, "quotes": sc, "where_words": spill, "timing": T}, indent=1))

    # reading file: the 60 fixed stories + the 5 known wrong-line stories
    R = [i for i in P if P[i]["read"]] + [i for i in P if P[i]["known"] and not P[i]["read"]]
    w = []
    for i in R:
        p = P[i]; src = p["src"]; v = V.get(i, {}); j = v.get("j") or {}; L = out.get(i) or v2_lines(j, src) if j else {}
        w.append(f"\n######## {i} {'KNOWN ' if p['known'] else ''}{p['channel']} {p['start'][11:16]} {p['words']}w twins {len(src['twins'])}")
        w.append("STORY: " + " ".join(src["story"].split()[:140]))
        w.append("BEFORE: " + " ".join(src["before"].split()[-35:]))
        w.append("AFTER: " + " ".join(src["after"].split()[:35]))
        for t in src["twins"]: w.append("TWIN: " + " ".join(t.split()[:30]))
        w.append(f"CUR: {p['cur']['context'] or '-'}   [{p['cur']['tone']}/{p['cur']['category']}]")
        if j:
            w.append(f"V2 subject: {j.get('subject')} | main: {j.get('main_event')} | topic: {j.get('topic')}  [{j.get('tone')}/{j.get('category')}]")
            w.append(f"V2 loc: {j.get('location')}  <- {j.get('location_evidence')!r} ({L.get('loc_q')})")
            w.append(f"V2 event: {j.get('related_event')}  <- {j.get('related_event_evidence')!r} ({L.get('ev_q')})")
            w.append(f"V2 names: {L.get('names_w')}")
            w.append(f"V2 desc: {j.get('search_description')}")
            w.append(f"V2 R0: {L.get('R0') or '-'}\nV2 R2: {L.get('R2') or '-'}")
        else:
            w.append(f"V2 FAILED: {(v.get('raw') or {}).get('text', '')[:200]} {(v.get('raw') or {}).get('error', '')}")
    open(f"{D}/read_ctx.txt", "w").write("\n".join(w) + "\n")

    # cut disagreements (per cut vs per clip) for reading
    if os.path.exists(f"{D}/ticks_out.json"):
        cl = json.load(open(f"{D}/ticks_out.json")); dis = []
        for c in cl:
            allu = c["ctx_units"] + c["U"]; n = c["nctx"]
            for k in c["cuts"]:
                a, b = c.get("percut", {}).get(str(k), c.get("percut", {}).get(k)), c["batched"].get(str(k), c["batched"].get(k))
                if a != b:
                    dis.append((c["slot"], c["channel"], c["hour"], c["tick"], k, a, b,
                                [x["text"] for x in allu[max(0, n + k - 3): n + k]], [x["text"] for x in c["U"][k:k + 4]], c["U"][k]["type"]))
        random.Random("cuts-2026-11-21").shuffle(dis)
        w = [f"{len(dis)} disagreements; showing {min(len(dis), 60)}"]
        for d in dis[:60]:
            w.append(f"\n#### {d[0]} {d[1]} {d[2]}:{d[3]} cut {d[4]}  per-cut {d[5]} | per-clip {d[6]}  (first pass type {d[9]})")
            w += ["  B: " + x for x in d[7]] + ["  A: " + x for x in d[8]]
        open(f"{D}/read_cuts.txt", "w").write("\n".join(w) + "\n")


if __name__ == "__main__":
    main()
