"""PLAN14 test 2: a small trained "does a new story start at this sentence?" model (non-LLM splitter), taught by Gemma 4
31B's own final story cuts on SaT sentence units. See PLAN14.txt (pre-registered).
   python bnd.py data                 -> data.json (units of every teacher slot, train/dev by slot)
   python bnd.py train <xlmr|muril> <gpu>   -> ck_<enc>.pt (best epoch on dev) + dev_<enc>.json
   python bnd.py pick                 -> pick.json (encoder + threshold chosen on DEV only)
   python bnd.py gold <gpu>           -> gold/<lang>.json (story_start_chunks like seg13) + gold_score.txt (scored ONCE)
   python bnd.py speed <gpu>          -> speed.json (label every unit of the 192 28 Nov slot-hours)
BND_SMOKE=1 = tiny CPU run of the code path only."""
import collections, glob, json, math, os, random, sys, time
import torch, torch.nn as nn
from transformers import AutoModel, AutoTokenizer
B = os.path.dirname(os.path.abspath(__file__)); W = os.path.expanduser("~/.cache/wtpsplit_test"); N = os.path.expanduser("~/.cache/nov28")
ENC = {"xlmr": "FacebookAI/xlm-roberta-base", "muril": "google/muril-base-cased"}
TYPES = ["news", "ad", "other"]; SIDE = 120; SMOKE = os.environ.get("BND_SMOKE") == "1"
EPOCHS, BS, LR = (1, 4, 3e-5) if SMOKE else (3, 32, 3e-5)
GRID = [round(0.05 * k, 2) for k in range(2, 19)]


def log(*a): print(time.strftime("%T"), *a, flush=True)


# ---- chunk rule = score13.py / score12.py (unchanged)
def chunk_match(gc, pc):
    tp, gl, pl = 0, collections.Counter(), collections.Counter()
    for i in set(gc) | set(pc):
        m = min(gc[i], pc[i]); tp += m; gl[i] = gc[i] - m; pl[i] = pc[i] - m
    for i in sorted(gl):
        for j in (i - 1, i + 1):
            m = min(gl[i], pl[j])
            if m: tp += m; gl[i] -= m; pl[j] -= m
    return tp, sum(pc.values()), sum(gc.values())
def f1(tp, p, g): P, R = tp / max(p, 1), tp / max(g, 1); return 2 * P * R / (P + R) if P + R else 0.0
def pooled(rs): return f1(*[sum(r[k] for r in rs) for k in range(3)])


def seg_units(v):                                         # = nov28/split28.py
    UC = [[] for _ in v["segs"]]; w, pb, ws = v["words"], v["pb"], v["word_seg"]; cur = []
    for j in range(len(w)):
        cur.append(w[j])
        if j + 1 == len(w) or ws[j + 1] != ws[j] or pb[j] > 0.25:
            UC[ws[j]].append(" ".join(cur)); cur = []
    return [(i, s) for i in range(len(UC)) for s in UC[i]]


def data():
    D = []
    for f in sorted(glob.glob(f"{W}/s14/seg/*.json")) + sorted(glob.glob(f"{B}/teacher/*.json")):
        d = json.load(open(f)); U = d["units"]
        if len(U) < 2: continue
        st = set(d["story_starts"])
        D.append({"slot": d["slot"], "lang": d["lang"], "src": "14nov" if "/s14/" in f else "28nov", "text": [u["text"] for u in U],
                  "ci": [u["ci"] for u in U], "start": [int(i in st) for i in range(len(U))], "type": [u["type"] if u["type"] in TYPES else "other" for u in U]})
    by = collections.defaultdict(list)
    for d in D: by[d["lang"]].append(d)
    for l, L in by.items():
        L.sort(key=lambda d: d["slot"]); random.Random(14).shuffle(L); nd = max(1, round(0.15 * len(L)))
        for k, d in enumerate(L): d["dev"] = k < nd
    json.dump(D, open(f"{B}/data.json", "w"), ensure_ascii=False)
    s = collections.Counter((d["lang"], d["dev"]) for d in D)
    log("data:", len(D), "slots,", sum(len(d["text"]) for d in D), "units,", sum(sum(d["start"]) for d in D), "starts |",
        {l: f"{s[(l, False)]} train / {s[(l, True)]} dev" for l in by})


class M(nn.Module):
    def __init__(s, path):
        super().__init__(); s.enc = AutoModel.from_pretrained(path); h = s.enc.config.hidden_size
        s.drop = nn.Dropout(0.1); s.st = nn.Linear(h, 1); s.ty = nn.Linear(h, len(TYPES))
    def forward(s, ids, att, tt=None):
        x = s.enc(input_ids=ids, attention_mask=att, **({"token_type_ids": tt} if tt is not None else {})).last_hidden_state[:, 0]
        x = s.drop(x); return s.st(x).squeeze(-1), s.ty(x)


class Enc:
    def __init__(s, name):
        s.name = name; s.tok = AutoTokenizer.from_pretrained(ENC[name]); s.bert = name == "muril"
        s.cls, s.sep, s.pad = s.tok.cls_token_id, s.tok.sep_token_id, s.tok.pad_token_id
    def ids(s, texts): return [s.tok(t, add_special_tokens=False)["input_ids"] for t in texts]
    def examples(s, T):                                    # T = token ids per unit -> (input ids, token types) per unit
        out = []
        for i in range(len(T)):
            L, k = [], i - 1
            while k >= 0 and len(L) < SIDE: L = T[k] + L; k -= 1
            R, k = [], i
            while k < len(T) and len(R) < SIDE: R = R + T[k]; k += 1
            L, R = L[-SIDE:], R[:SIDE]
            if s.bert: x = [s.cls] + L + [s.sep] + R + [s.sep]; tt = [0] * (len(L) + 2) + [1] * (len(R) + 1)
            else: x = [s.cls] + L + [s.sep, s.sep] + R + [s.sep]; tt = None
            out.append((x, tt))
        return out
    def batch(s, ex, dev):
        n = max(len(x) for x, _ in ex); ids = torch.full((len(ex), n), s.pad); att = torch.zeros((len(ex), n), dtype=torch.long)
        tt = torch.zeros((len(ex), n), dtype=torch.long) if s.bert else None
        for r, (x, t) in enumerate(ex):
            ids[r, :len(x)] = torch.tensor(x); att[r, :len(x)] = 1
            if s.bert: tt[r, :len(x)] = torch.tensor(t)
        return ids.to(dev), att.to(dev), (tt.to(dev) if s.bert else None)


@torch.no_grad()
def predict(model, E, docs_ex, dev, bs=128):
    model.eval(); out = []
    for ex in docs_ex:
        P, T = [], []
        order = sorted(range(len(ex)), key=lambda i: len(ex[i][0])); ps, ts = [0.0] * len(ex), [0] * len(ex)
        for a in range(0, len(order), bs):
            idx = order[a:a + bs]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                st, ty = model(*E.batch([ex[i] for i in idx], dev))
            for i, p, t in zip(idx, torch.sigmoid(st.float()).tolist(), ty.float().argmax(-1).tolist()): ps[i], ts[i] = p, t
        out.append((ps, ts))
    return out


def starts_of(ps, ts, thr):
    st = [i for i in range(len(ps)) if i == 0 or ps[i] > thr]
    return [i for i in st if not (i and TYPES[ts[i]] == "ad" and i - 1 >= 0 and TYPES[ts[i - 1]] == "ad")]  # back-to-back ads merged


def dev_scores(docs, preds):
    R = {}
    for thr in GRID:
        per = collections.defaultdict(list)
        for d, (ps, ts) in zip(docs, preds):
            st = starts_of(ps, ts, thr)
            per[d["lang"]].append(chunk_match(collections.Counter(d["ci"][i] for i in range(len(d["ci"])) if i == 0 or d["start"][i]),
                                              collections.Counter(d["ci"][i] for i in st)))
        L = {l: round(pooled(v), 4) for l, v in per.items()}
        R[thr] = {"mean_lang": round(sum(L.values()) / len(L), 4), "pooled": round(pooled([x for v in per.values() for x in v]), 4), "lang": L}
    ty = [(TYPES[t] == d["type"][i]) for d, (_, ts) in zip(docs, preds) for i, t in enumerate(ts)]
    return R, round(sum(ty) / max(len(ty), 1), 4)


def train(name, gpu):
    dev = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() and not SMOKE else "cpu"); torch.manual_seed(14); random.seed(14)
    D = json.load(open(f"{B}/data.json")); E = Enc(name)
    if SMOKE: D = [d for d in D if d["dev"]][:1] + [d for d in D if not d["dev"]][:1]; D = [{**d, **{k: d[k][:40] for k in ("text", "ci", "start", "type")}} for d in D]
    t0 = time.time(); EX = [E.examples(E.ids(d["text"])) for d in D]; log(name, "tokenised", sum(map(len, EX)), "examples in", round(time.time() - t0), "s")
    tr = [(x, d["start"][i] if i else -1, TYPES.index(d["type"][i])) for d, ex in zip(D, EX) if not d["dev"] for i, x in enumerate(ex)]
    dv = [k for k, d in enumerate(D) if d["dev"]]
    model = M(ENC[name]).to(dev); opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * math.ceil(len(tr) / BS); warm = int(0.06 * steps)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / max(warm, 1)) * max(0.0, (steps - s) / max(steps - warm, 1)))
    bce, ce = nn.BCEWithLogitsLoss(reduction="none"), nn.CrossEntropyLoss(); best, hist = -1, []
    for ep in range(EPOCHS):
        model.train(); random.Random(14 + ep).shuffle(tr); t1 = time.time(); tl = 0
        for a in range(0, len(tr), BS):
            b = tr[a:a + BS]; ids, att, tt = E.batch([x for x, _, _ in b], dev)
            ys = torch.tensor([max(y, 0) for _, y, _ in b], dtype=torch.float, device=dev); m = torch.tensor([y >= 0 for _, y, _ in b], dtype=torch.float, device=dev)
            yt = torch.tensor([t for _, _, t in b], device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                st, ty = model(ids, att, tt)
            loss = (bce(st.float(), ys) * m).sum() / m.sum().clamp(min=1) + 0.5 * ce(ty.float(), yt)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step(); tl += loss.item()
            if (a // BS) % 300 == 0: log(name, f"ep {ep} step {a // BS}/{math.ceil(len(tr) / BS)} loss {tl / (a // BS + 1):.4f} {time.time() - t1:.0f} s")
        preds = predict(model, E, [EX[k] for k in dv], dev); R, tacc = dev_scores([D[k] for k in dv], preds)
        thr = max(R, key=lambda t: R[t]["mean_lang"]); hist.append({"epoch": ep, "train_s": round(time.time() - t1), "thr": thr, **R[thr], "type_acc": tacc})
        log(name, "dev", json.dumps(hist[-1]))
        if R[thr]["mean_lang"] > best:
            best = R[thr]["mean_lang"]
            if not SMOKE: torch.save(model.state_dict(), f"{B}/ck_{name}.pt")
    json.dump({"enc": name, "examples_train": len(tr), "epochs": hist, "best_mean_lang": best}, open(f"{B}/dev_{name}{'_smoke' if SMOKE else ''}.json", "w"), indent=1)


def pick():
    C = [json.load(open(f)) for f in sorted(glob.glob(f"{B}/dev_*.json")) if "smoke" not in f]
    best = max(((c["enc"], e) for c in C for e in c["epochs"]), key=lambda x: x[1]["mean_lang"])
    ep = max((e for e in json.load(open(f"{B}/dev_{best[0]}.json"))["epochs"]), key=lambda e: e["mean_lang"])
    out = {"enc": best[0], "epoch": ep["epoch"], "thr": ep["thr"], "dev": ep, "others": {c["enc"]: max(e["mean_lang"] for e in c["epochs"]) for c in C}}
    json.dump(out, open(f"{B}/pick.json", "w"), indent=1); log("pick", json.dumps(out))


def load_pick(gpu):
    p = json.load(open(f"{B}/pick{'_smoke' if SMOKE else ''}.json")); dev = torch.device("cpu" if SMOKE else f"cuda:{gpu}"); E = Enc(p["enc"]); model = M(ENC[p["enc"]])
    if not SMOKE: model.load_state_dict(torch.load(f"{B}/ck_{p['enc']}.pt", map_location="cpu"))
    return p, E, model.to(dev), dev


def gold(gpu):
    p, E, model, dev = load_pick(gpu); H = json.load(open(f"{W}/hours.json")); PR = json.load(open(f"{W}/probs_sat-12l-sm_regional.json"))
    os.makedirs(f"{B}/gold", exist_ok=True); S, lines = {}, []
    for l in (list(H)[:2] if SMOKE else H):                # units = split12.py regional (SaT @0.25 + chunk starts)
        P = PR[l]; w, pb, wc = P["words"], P["pb"], P["word_chunk"]; U, cur = [], []
        for j in range(len(w)):
            cur.append(w[j])
            if j + 1 == len(w) or wc[j + 1] != wc[j] or pb[j] > 0.25: U.append((wc[j], " ".join(cur))); cur = []
        t = time.time(); (ps, ts), = predict(model, E, [E.examples(E.ids([x for _, x in U]))], dev); secs = time.time() - t
        st = starts_of(ps, ts, p["thr"]); sc = [U[i][0] for i in st]
        gc = collections.Counter(H[l]["word_chunk"][g["word"]] for g in H[l]["gold"]); S[l] = chunk_match(gc, collections.Counter(sc))
        ads = sum(TYPES[ts[i]] == "ad" for i in st)
        json.dump({"lang": l, "units": len(U), "story_start_chunks": sc, "story_types": [TYPES[ts[i]] for i in st], "secs": round(secs, 2),
                   "enc": p["enc"], "thr": p["thr"]}, open(f"{B}/gold/{l}.json", "w"), ensure_ascii=False)
        lines.append(f"{l:9} F1 {f1(*S[l]):.3f}  stories {S[l][1]:4} (gold {S[l][2]:4})  ads {ads:3}  {secs:.1f} s")
    if SMOKE: print("\n".join(lines)); return
    NINE = [l for l in H if l != "English"]; UNSEEN = ["Marathi", "Punjabi", "Bengali", "Odia"]
    MIX = {"Hindi": 24, "Telugu": 15, "English": 10, "Kannada": 8, "Tamil": 6, "Gujarati": 1}
    lines += [f"pooled 9   {pooled([S[l] for l in NINE]):.3f}   (R1 >= .742, R2 >= .797)", f"English    {f1(*S['English']):.3f}",
              f"28 Nov mix {sum(f1(*S[l]) * n for l, n in MIX.items()) / sum(MIX.values()):.3f}   (R2 >= .77)",
              f"seen langs (hi gu te kn ta en) pooled {pooled([S[l] for l in MIX]):.3f} | unseen (mr pa bn or) pooled {pooled([S[l] for l in UNSEEN]):.3f}",
              f"setting: {p['enc']} epoch {p['epoch']} threshold {p['thr']} (dev mean-lang F1 {p['dev']['mean_lang']}, type agreement {p['dev']['type_acc']})"]
    open(f"{B}/gold_score.txt", "w").write("\n".join(lines) + "\n"); print("\n".join(lines), flush=True)


def speed(gpu):
    p, E, model, dev = load_pick(gpu); V = [json.load(open(f)) for f in sorted(glob.glob(f"{N}/units/*.json"))]; V = [v for v in V if v["segs"]][:2 if SMOKE else None]
    t0 = time.time(); EX = [E.examples(E.ids([s for _, s in seg_units(v)])) for v in V]; t_tok = time.time() - t0
    t1 = time.time(); preds = predict(model, E, EX, dev); t_gpu = time.time() - t1
    n = sum(map(len, EX)); stories = sum(len(starts_of(ps, ts, p["thr"])) for ps, ts in preds)
    out = {"slot_hours": len(V), "units": n, "stories": stories, "tokenise_s": round(t_tok, 1), "model_s": round(t_gpu, 1), "total_s": round(t_tok + t_gpu, 1),
           "per_5min_tick_s": round((t_tok + t_gpu) / 36, 1), "enc": p["enc"], "gpu": gpu}
    json.dump(out, open(f"{B}/speed{'_smoke' if SMOKE else ''}.json", "w"), indent=1); log("speed", json.dumps(out))


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "data": data()
    elif c == "train": train(sys.argv[2], int(sys.argv[3]))
    elif c == "pick": pick()
    elif c == "gold": gold(int(sys.argv[2]))
    elif c == "speed": speed(int(sys.argv[2]))
