"""Cut check: one NEW/SAME request per cut (live, storypipe.VQ) vs one request per clip (developer's batching, v2prompt.VB)
on the SAME first-pass split (GPU window only).
   python split_check_test.py ticks <port,port>   -> ticks_out.json + ticks_timing.json (two 14 Nov ticks, 78 clips:
        phase A first pass for every clip exactly as clippipe.split_clip, phase B every cut alone, phase C one request per clip)
   python split_check_test.py aajtak <port,port>  -> seg_aajtak_g12b_p1b.json (batched check on the saved Aaj Tak first pass;
        score: python ../../eval_seg.py seg_aajtak_g12b_p1b.json)"""
import collections, concurrent.futures as cf, json, os, re, sys, time
import requests
D = os.path.dirname(os.path.abspath(__file__)); B = "/home/mediaplanet/.cache/translate_bakeoff"
sys.path.insert(0, B); sys.path.insert(0, D)
import storypipe as sp
import v2prompt as v2
W = 32


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def batched(port, places):
    """one request for all places of a clip -> list of NEW|SAME (None on failure)"""
    body = {"messages": [{"role": "user", "content": v2.vb_prompt(places)}], "temperature": 0, "top_k": 1,
            "max_tokens": 8 * len(places) + 20, "chat_template_kwargs": {"enable_thinking": False},
            "json_schema": v2.vb_schema(len(places))}
    for attempt in range(3):
        try:
            j = requests.post(f"http://127.0.0.1:{port}/v1/chat/completions", json=body, timeout=1800).json()
            if "choices" in j:
                a = json.loads(j["choices"][0]["message"]["content"])
                if isinstance(a, list) and len(a) == len(places) and all(x in ("NEW", "SAME") for x in a): return a
            log("batched bad answer", json.dumps(j)[:300])
        except Exception as e:
            log("batched error", repr(e)[:200])
        time.sleep(3)
    return None


def places_of(allu, nctx, U, cuts):
    return [([x["text"] for x in allu[max(0, nctx + i - 3): nctx + i]], [x["text"] for x in U[i:i + 4]]) for i in cuts]


def ticks(ports):
    C = json.load(open(f"{D}/ticks.json")); res, tim = [], []
    for key in sorted({(c["hour"], c["tick"]) for c in C}):
        cl = [c for c in C if (c["hour"], c["tick"]) == key]
        t0 = time.time()

        def first(i_c):                                   # = clippipe.split_clip up to the cut list
            i, c = i_c; U = [dict(u) for u in c["units"]]; ctxu = c["ctx_units"]; nctx = len(ctxu)
            if not U: return {**c, "U": [], "nctx": nctx, "cuts": []}
            allu = ctxu + U
            body = "\n".join(f"[{k + 1}] {u['t']} | {u['text']}" for k, u in enumerate(allu))
            out, fin = sp.chat(ports[i % len(ports)], [{"role": "user", "content": sp.HEAD + body}], 3000)
            start, typ, rep = sp.label(len(allu), out)
            for k, u in enumerate(U): u["start"], u["type"] = start[nctx + k], typ[nctx + k]
            if nctx and not U[0]["start"]: U[0]["cont"] = True
            if not nctx: U[0]["start"] = True
            cuts = [k for k in range(len(U)) if U[k]["start"] and not U[k].get("cont") and (k > 0 or nctx)]
            return {**c, "U": U, "nctx": nctx, "cuts": cuts, "first_out": out}

        with cf.ThreadPoolExecutor(W) as ex: cl = list(ex.map(first, enumerate(cl)))
        ta = time.time() - t0
        jobs = [(ci, k, p) for ci, c in enumerate(cl) for k, p in zip(c["cuts"], places_of(c["ctx_units"] + c["U"], c["nctx"], c["U"], c["cuts"]))]

        def percut(j_job):
            j, (ci, k, (b, a)) = j_job
            ans = sp.chat(ports[j % len(ports)], [{"role": "user", "content": sp.VQ.format(before="\n".join(b), after="\n".join(a))}], 5)[0]
            return ci, k, "SAME" if re.search(r"\bSAME\b", ans, re.I) else "NEW"

        t1 = time.time()
        with cf.ThreadPoolExecutor(W) as ex:
            for ci, k, v in ex.map(percut, enumerate(jobs)): cl[ci].setdefault("percut", {})[k] = v
        tb = time.time() - t1

        def batch(i_c):
            i, c = i_c
            if not c["cuts"]: return i, None, 0
            pl = places_of(c["ctx_units"] + c["U"], c["nctx"], c["U"], c["cuts"]); t = time.time()
            return i, batched(ports[i % len(ports)], pl), time.time() - t

        t2 = time.time(); fails = 0
        with cf.ThreadPoolExecutor(W) as ex:
            for i, a, s in ex.map(batch, enumerate(cl)):
                c = cl[i]
                if c["cuts"] and a is None: fails += 1; a = ["NEW"] * len(c["cuts"])
                c["batched"] = dict(zip(c["cuts"], a or []))
        tc = time.time() - t2
        n = sum(len(c["cuts"]) for c in cl)
        agree = sum(c.get("percut", {}).get(k) == c["batched"].get(k) for c in cl for k in c["cuts"])
        sp_ = sum(v == "SAME" for c in cl for v in c.get("percut", {}).values()); sb = sum(v == "SAME" for c in cl for v in c["batched"].values())
        t = {"hour": key[0], "tick": key[1], "clips": len(cl), "cuts": n, "first_pass_s": round(ta, 1), "percut_s": round(tb, 1),
             "batched_s": round(tc, 1), "percut_same": sp_, "batched_same": sb, "agree": agree, "batched_failures": fails}
        tim.append(t); log("tick", t); res += cl
        json.dump(res, open(f"{D}/ticks_out.json", "w"), ensure_ascii=False); json.dump(tim, open(f"{D}/ticks_timing.json", "w"), indent=1)


def aajtak(ports):
    src = f"{B}/seg_aajtak_g12b_p1.json"; R = json.load(open(src)); U = R["units"]
    CH = [c for r in json.load(open(f"{B}/aajtak_0900.json")) for c in r["chunks"]]; idx = {c["seg"]: i for i, c in enumerate(CH)}
    cut = [i for i, u in enumerate(U) if i and u["start"] and not u.get("cont")]
    win = collections.defaultdict(list)
    for i in cut: win[idx[U[i]["seg"]] // R["win"]].append(i)
    t0 = time.time(); dec = {}

    def one(k_w):
        k, (w, L) = k_w
        pl = [([U[j]["text"] for j in range(max(0, i - 3), i)], [U[j]["text"] for j in range(i, min(len(U), i + 4))]) for i in L]
        return L, batched(ports[k % len(ports)], pl)

    fails = 0
    with cf.ThreadPoolExecutor(W) as ex:
        for L, a in ex.map(one, enumerate(sorted(win.items()))):
            if a is None: fails += 1; a = ["NEW"] * len(L)
            dec.update(zip(L, a))
    secs = time.time() - t0
    V = json.load(open(f"{B}/seg_aajtak_g12b_p1v.json"))["units"]
    agree = sum((dec[i] == "SAME") == bool(V[i].get("merged")) for i in cut)
    same = [i for i in cut if dec[i] == "SAME"]
    for i in same:
        U[i]["start"] = False; U[i]["merged"] = True
    for i in range(1, len(U)):
        if U[i]["start"] and U[i]["type"] == "ad" and U[i - 1]["type"] == "ad": U[i]["start"] = False; U[i]["ad_merged"] = True
    runs = json.load(open(f"{B}/aajtak_0900.json")); CHK = {(r["run"], c["seg"]): (r, c) for r in runs for c in r["chunks"]}
    stories, cur = [], None
    for u in U:
        if cur is None or (u["start"] and not u.get("cont")): cur = {"sents": [], "type": u["type"]}; stories.append(cur)
        cur["sents"].append(u)
    out = []
    for k, s in enumerate(stories):
        r0, c0 = CHK[(s["sents"][0]["run"], s["sents"][0]["seg"])]; r1, c1 = CHK[(s["sents"][-1]["run"], s["sents"][-1]["seg"])]
        out.append({"id": k + 1, "channel": r0["channel_name"], "lang": r0["lang"], "type": s["type"], "start": c0["air_start"],
                    "end": c1["air_end"], "segs": sorted({x["seg"] for x in s["sents"]}), "n_sent": len(s["sents"]),
                    "text": " ".join(x["text"] for x in s["sents"]), "run": r0["run"]})
    R.update(stories=out, units=U, prompt="p1b", secs=round(secs, 1),
             verify={"cuts": len(cut), "same": len(same), "secs": round(secs, 1), "requests": len(win), "failures": fails,
                     "agree_with_percut": agree})
    json.dump(R, open(f"{D}/seg_aajtak_g12b_p1b.json", "w"), ensure_ascii=False, indent=1)
    log(f"aajtak batched: {len(cut)} cuts in {len(win)} requests, SAME {len(same)}, agree with per-cut {agree}/{len(cut)}, "
        f"failures {fails}, {secs:.1f} s")


if __name__ == "__main__":
    {"ticks": ticks, "aajtak": aajtak}[sys.argv[1]]([int(p) for p in sys.argv[2].split(",")])
