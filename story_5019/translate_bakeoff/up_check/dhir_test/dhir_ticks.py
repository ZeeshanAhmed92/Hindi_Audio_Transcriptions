"""Dhir-5B test 2 (2026-11-23): the two 14 Nov ticks (78 clips) through the LIVE split path -- first pass exactly as
clippipe.split_clip (storypipe.HEAD + numbered sentences, storypipe.label, cont/cut rules) then one storypipe.VQ NEW/SAME
request per cut. Same code as up_check/devplan_test/split_check_test.py phases A + B (phase C, the batched check, left out).
   python dhir_ticks.py <port,port>  -> ticks_out.json + ticks_timing.json (+ agreement with the 12B's final story starts)"""
import concurrent.futures as cf, json, os, re, sys, time
D = os.path.dirname(os.path.abspath(__file__)); B = "/home/mediaplanet/.cache/translate_bakeoff"
sys.path.insert(0, B)
import storypipe as sp
W = 32
G12 = f"{B}/up_check/devplan_test/ticks_out.json"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def places_of(allu, nctx, U, cuts):
    return [([x["text"] for x in allu[max(0, nctx + i - 3): nctx + i]], [x["text"] for x in U[i:i + 4]]) for i in cuts]


def final_starts(c):
    return {k for k in c["cuts"] if c.get("percut", {}).get(str(k), c.get("percut", {}).get(k)) != "SAME"}


def main(ports):
    C = json.load(open(f"{D}/ticks.json")); res, tim = [], []
    g12 = {(c["slot"], c["hour"], c["tick"]): c for c in json.load(open(G12))}
    for key in sorted({(c["hour"], c["tick"]) for c in C}):
        cl = [c for c in C if (c["hour"], c["tick"]) == key]
        t0 = time.time()

        def first(i_c):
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
            return {**c, "U": U, "nctx": nctx, "cuts": cuts, "first_out": out, "first_finish": fin, "repairs": rep}

        with cf.ThreadPoolExecutor(W) as ex: cl = list(ex.map(first, enumerate(cl)))
        ta = time.time() - t0
        jobs = [(ci, k, p) for ci, c in enumerate(cl) for k, p in zip(c["cuts"], places_of(c["ctx_units"] + c["U"], c["nctx"], c["U"], c["cuts"]))]

        def percut(j_job):
            j, (ci, k, (b, a)) = j_job
            ans = sp.chat(ports[j % len(ports)], [{"role": "user", "content": sp.VQ.format(before="\n".join(b), after="\n".join(a))}], 5)[0]
            return ci, k, "SAME" if re.search(r"\bSAME\b", ans, re.I) else "NEW", ans

        t1 = time.time(); odd = 0
        with cf.ThreadPoolExecutor(W) as ex:
            for ci, k, v, ans in ex.map(percut, enumerate(jobs)):
                cl[ci].setdefault("percut", {})[k] = v; odd += not re.search(r"\b(NEW|SAME)\b", ans, re.I)
        tb = time.time() - t1
        n = sum(len(c["cuts"]) for c in cl); same = sum(v == "SAME" for c in cl for v in c.get("percut", {}).values())
        both = only12 = onlyd = 0
        for c in cl:
            o = g12.get((c["slot"], c["hour"], c["tick"]))
            if not o: continue
            a, b = final_starts(o), final_starts(c)
            both += len(a & b); only12 += len(a - b); onlyd += len(b - a)
        t = {"hour": key[0], "tick": key[1], "clips": len(cl), "cuts": n, "first_pass_s": round(ta, 1), "percut_s": round(tb, 1),
             "percut_same": same, "check_answer_not_new_or_same": odd,
             "first_pass_length_stops": sum(c.get("first_finish") == "length" for c in cl),
             "first_pass_errors": sum(c.get("first_finish") == "error" for c in cl),
             "final_starts_dhir": sum(len(final_starts(c)) for c in cl), "starts_both": both, "starts_only_12b": only12,
             "starts_only_dhir": onlyd}
        tim.append(t); log("tick", t); res += cl
        json.dump(res, open(f"{D}/ticks_out.json", "w"), ensure_ascii=False); json.dump(tim, open(f"{D}/ticks_timing.json", "w"), indent=1)


if __name__ == "__main__":
    main([int(p) for p in sys.argv[1].split(",")])
