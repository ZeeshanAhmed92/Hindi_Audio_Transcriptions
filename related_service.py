"""Related search service: the meaning layer beside word search (user, 2026-10-20: "make hybrid word search +
Arctic/Gemma vector search the default search/Related path").

Measured on 16-18 Oct, 11 queries read by hand (~/Downloads/hybrid_word_vector_reranker_2026-10-20.xlsx): word search
alone found 32% of the genuine chunks any method found, word search + this layer 65% at 89% precision. No reranker
(Qwen3-Reranker threw away 97% of the Hindi भगदड़ rows for "stampede").

What it does:
  - embeds every segment said in the last RELATED_DAYS days with Snowflake Arctic-Embed-L v2.0 and Google
    EmbeddingGemma-300m (each model's own document prompt, 512 tokens, first 512 dims, int8) into related_store, then
    keeps up with new segments (a few GPU-minutes per hour of TV);
  - scores a query's words against them on request (POST /score), for hsearch_app.py, which applies the AND / OR / NOT
    rule and keeps only chunks no word tab already has.
Embedding waits while an English slot is being transcribed (English ASR shares the GPU and comes first); a query
never waits for that, only for the batch on the GPU at that moment (< 1 s).

  GET  /health   rows stored per day, embedding cursor and lag
  POST /score    {"leaves": [[text, min_score], ...], "from": "YYYY-MM-DD HH:MM:SS", "to": "...", "channels": [...]}
                 -> {"leaves": {text: [[id, score], ...]}, "meta": {id: [said_ts, channel, language, words]}, ...}

  ./run_all.sh start related     (port RELATED_PORT, default 5011; GPU from RELATED_GPU in .env)
"""
import copy
import datetime
import logging
import os
import sys
import threading
import time
import traceback

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np  # noqa: E402
import psycopg2  # noqa: E402
from flask import Flask, jsonify, request  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import related_store as rs  # noqa: E402

PORT = int(os.environ.get("RELATED_PORT", "5011"))
DAYS = int(os.environ.get("RELATED_DAYS", "15"))          # search's 14 days start at 00:00 13 days back; one spare
GPU_GB = float(os.environ.get("RELATED_GPU_GB", "3.0"))
FETCH = int(os.environ.get("RELATED_FETCH", "2000"))       # segments per embedding round
POLL_SEC = float(os.environ.get("RELATED_POLL_SEC", "30"))
LOOKBACK = int(os.environ.get("RELATED_LOOKBACK", "20000"))  # ingest lanes commit out of id order: re-check this far back
BUDGET = int(os.environ.get("RELATED_BLOCK_TOKENS", "8192"))
MIN_WORDS_STORED = 1
HUB = os.path.expanduser("~/.cache/huggingface/hub")
# (repo, dtype name, query prompt name, document prompt name); Gemma 3 has no fp16
SPEC = {"arc": ("Snowflake/snowflake-arctic-embed-l-v2.0", "float16", "query", None),
        "gem": ("google/embeddinggemma-300m", "bfloat16", "query", "document")}
# Sentence search reranker (test, 2026-10-22; "" = none): a cross-encoder that reads the question and a chunk together,
# for POST /rerank. BAAI/bge-reranker-v2-m3 (Apache-2.0, multilingual XLM-R large, ~1.1 GB in fp16).
RERANKER = os.environ.get("RELATED_RERANKER", "")
RERANK_TOKENS = int(os.environ.get("RELATED_RERANK_TOKENS", "8192"))     # tokens per GPU batch
# Sentence search v5 (test, 2026-10-22; "" = none): which names a sentence gives are companies or institutions, for
# POST /ner. ai4bharat/IndicNER (MIT, mBERT, PER / LOC / ORG; trained on 11 Indian languages, reads typed English
# questions too: HFCL, Bajaj Finance, Jio ORG; Rahul Gandhi PER; Kolkata LOC).
NER = os.environ.get("RELATED_NER", "")

app = Flask(__name__)
_gpu = threading.Lock()
_models = {}
_len_tok = {}          # a tokenizer copy per model for counting tokens: a fast tokenizer used by two threads at once
                      # raises "Already borrowed" (a query's encode vs the embed loop, 2026-10-20 19:46)
_rr = {"lock": threading.Lock()}          # RERANKER: model, tok, dev
_ner = {}                                 # NER: pipe
_state = {"cursor": None, "newest": None, "embedded": 0, "rounds": 0, "waiting_for_english": False,
          "last_error": None, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "phase": "loading"}


def _log(msg):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def _snapshot(repo):
    d = os.path.join(HUB, "models--" + repo.replace("/", "--"), "snapshots")
    return os.path.join(d, sorted(os.listdir(d))[-1])


def _load():
    import torch
    from sentence_transformers import SentenceTransformer
    import transformers
    torch.set_num_threads(4)
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(GPU_GB * 2**30 / torch.cuda.get_device_properties(0).total_memory, 0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dk = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"
    for k, (repo, dt, _q, _d) in SPEC.items():
        m = SentenceTransformer(_snapshot(repo), device=dev, local_files_only=True,
                                model_kwargs={dk: getattr(torch, dt) if dev == "cuda" else torch.float32})
        m.max_seq_length = 512
        if hasattr(m[0].auto_model.config, "use_cache"):
            m[0].auto_model.config.use_cache = False
        _models[k] = m
        _len_tok[k] = copy.deepcopy(m.tokenizer)
    _log(f"models loaded on {dev}" + (f", {torch.cuda.memory_allocated() / 2**30:.2f} GiB" if dev == "cuda" else ""))
    if RERANKER:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        path = _snapshot(RERANKER)
        m = AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True, **{dk: torch.float16 if dev == "cuda" else torch.float32}).to(dev).eval()
        _rr.update(model=m, tok=AutoTokenizer.from_pretrained(path, local_files_only=True), dev=dev)
        _log(f"reranker {RERANKER} loaded" + (f", {torch.cuda.memory_allocated() / 2**30:.2f} GiB" if dev == "cuda" else ""))
    if NER:
        from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline
        path = _snapshot(NER)
        m = AutoModelForTokenClassification.from_pretrained(
            path, local_files_only=True, **{dk: torch.float16 if dev == "cuda" else torch.float32}).to(dev).eval()
        _ner["pipe"] = pipeline("token-classification", model=m, tokenizer=AutoTokenizer.from_pretrained(path, local_files_only=True),
                                aggregation_strategy="simple", device=0 if dev == "cuda" else -1)
        _log(f"NER {NER} loaded" + (f", {torch.cuda.memory_allocated() / 2**30:.2f} GiB" if dev == "cuda" else ""))


def _rerank(query, passages):
    """The reranker's logit for each (query, passage): length-sorted batches of RERANK_TOKENS, the GPU lock per batch."""
    import torch
    with _rr["lock"]:                       # one tokenizer, two requests at once: "Already borrowed"
        enc = _rr["tok"]([query] * len(passages), passages, truncation="only_second", max_length=512)
    ids = enc["input_ids"]
    order = sorted(range(len(passages)), key=lambda i: len(ids[i]))
    out = [0.0] * len(passages)
    b = 0
    while b < len(order):
        bs = 1
        while b + bs < len(order) and (bs + 1) * len(ids[order[b + bs]]) <= RERANK_TOKENS:
            bs += 1
        idx = order[b:b + bs]
        batch = _rr["tok"].pad({"input_ids": [ids[i] for i in idx], "attention_mask": [enc["attention_mask"][i] for i in idx]},
                               return_tensors="pt")
        with _gpu, torch.inference_mode():
            logits = _rr["model"](**{k: v.to(_rr["dev"]) for k, v in batch.items()}).logits.view(-1).float().cpu().tolist()
        for i, s in zip(idx, logits):
            out[i] = s
        b += bs
    return out


def _encode(key, texts, query=False):
    """Unit vectors (n, full dims) as float32. Length-sorted, token-budget batches; the GPU lock is held per batch,
    so a query waits for one batch at most."""
    m = _models[key]
    kw = {"prompt_name": SPEC[key][2]} if query else ({"prompt_name": SPEC[key][3]} if SPEC[key][3] else {})
    if query:
        with _gpu:
            return m.encode(texts, batch_size=32, normalize_embeddings=True, convert_to_numpy=True, **kw).astype(np.float32)
    L = [min(len(x), 512) for x in _len_tok[key](texts, add_special_tokens=True)["input_ids"]]
    order = sorted(range(len(texts)), key=lambda i: L[i])
    dim = (getattr(m, "get_embedding_dimension", None) or m.get_sentence_embedding_dimension)()
    out = np.zeros((len(texts), dim), np.float32)
    b = 0
    while b < len(order):
        bs = max(1, min(256, BUDGET // max(1, L[order[min(len(order) - 1, b + 255)]])))
        while bs > 1 and BUDGET // L[order[min(len(order) - 1, b + bs - 1)]] < bs:
            bs -= 1
        idx = order[b:b + bs]
        _wait_english()
        with _gpu:
            out[idx] = m.encode([texts[i] for i in idx], batch_size=bs, normalize_embeddings=True,
                                convert_to_numpy=True, **kw).astype(np.float32)
        b += bs
    return out


def _db():
    return psycopg2.connect(os.environ["PG_DSN"])


_eng = {"at": 0.0, "busy": False}


def _english_busy():
    if time.time() - _eng["at"] > 2:
        try:
            con = _db()
            try:
                cur = con.cursor()
                cur.execute("SELECT count(*) FROM slots WHERE language = 'english' AND status = 'processing'")
                _eng["busy"] = cur.fetchone()[0] > 0
            finally:
                con.close()
        except Exception:
            _eng["busy"] = False
        _eng["at"] = time.time()
    return _eng["busy"]


def _wait_english():
    while _english_busy():
        _state["waiting_for_english"] = True
        time.sleep(2)
    _state["waiting_for_english"] = False


def _window_start_id(con):
    first = (datetime.date.today() - datetime.timedelta(days=DAYS - 1)).strftime("%Y%m%d")
    cur = con.cursor()
    cur.execute("SELECT min(id) FROM segments WHERE slot_id IN (SELECT id FROM slots WHERE date >= %s)", (first,))
    return (cur.fetchone()[0] or 1) - 1


def _embed_loop():
    codes = rs.Codes()
    known = rs.stored_ids()                 # sorted; plus `recent` for what was added since
    recent, skip = set(), set()
    con = _db()
    cursor = _window_start_id(con)
    _state.update(cursor=cursor, phase="backfill")
    _log(f"embedding from segment id {cursor + 1}; {len(known):,} already stored")
    last_prune = 0.0
    while True:
        try:
            if con.closed:
                con = _db()
            cur = con.cursor()
            if time.time() - last_prune > 3600:
                gone = rs.prune(DAYS)
                if gone:
                    _log(f"pruned {gone}")
                last_prune = time.time()
            # ids first (cheap), then text only for what is missing
            cur.execute("SELECT id FROM segments WHERE id > %s ORDER BY id LIMIT %s", (cursor - LOOKBACK, LOOKBACK + FETCH))
            ids = np.array([r[0] for r in cur.fetchall()], np.int64)
            if len(recent) > 200_000:
                known = np.union1d(known, np.fromiter(recent, np.int64)); recent.clear()
            miss = ids[~np.isin(ids, known)] if len(ids) else ids
            miss = np.array([i for i in miss.tolist() if i not in recent and i not in skip], np.int64)[:FETCH]
            cur.execute("SELECT max(id) FROM segments")
            _state["newest"] = cur.fetchone()[0]
            if not len(miss):
                cursor = max(cursor, int(ids[-1]) if len(ids) else cursor)
                con.rollback()
                if len(ids) == LOOKBACK + FETCH:     # stored already (e.g. after a restart): move on at once
                    _state["cursor"] = cursor
                    continue
                _state.update(cursor=cursor, phase="live")
                skip = {i for i in skip if i > cursor - LOOKBACK}
                time.sleep(POLL_SEC)
                continue
            cur.execute("""SELECT s.id, s.text, sl.language, sl.channel_slug, sl.air_time, s.start_sec
                           FROM segments s JOIN slots sl ON sl.id = s.slot_id WHERE s.id = ANY(%s)""", (miss.tolist(),))
            rows = cur.fetchall(); con.rollback()
            first = (datetime.date.today() - datetime.timedelta(days=DAYS - 1)).strftime("%Y-%m-%d")
            keep = []
            for sid, text, lang, chan, air, start in rows:
                if not text or not text.strip():
                    skip.add(sid); continue
                ts = datetime.datetime.fromisoformat(str(air)).timestamp() + float(start or 0)
                if rs.day_of(ts) < first:
                    skip.add(sid); continue
                keep.append((sid, text, lang, chan, ts))
            found = {r[0] for r in rows}
            skip.update(i for i in miss.tolist() if i not in found)      # deleted between the two queries
            if keep:
                texts = [k[1] for k in keep]
                sc = rs.scales()
                q = {m: rs.quantise(_encode(m, texts), sc[m]) for m in rs.MODELS}
                by_day = {}
                for j, (sid, text, lang, chan, ts) in enumerate(keep):
                    by_day.setdefault(rs.day_of(ts), []).append(j)
                rs.append({d: {"ids": np.array([keep[j][0] for j in js], np.int64),
                               "ts": np.array([keep[j][4] for j in js], np.float64),
                               "lang": np.array([codes.code("lang", keep[j][2]) for j in js], np.uint8),
                               "chan": np.array([codes.code("chan", keep[j][3]) for j in js], np.uint16),
                               "nw": np.array([min(65535, len(keep[j][1].split())) for j in js], np.uint16),
                               "arc": q["arc"][js], "gem": q["gem"][js]} for d, js in by_day.items()})
                recent.update(k[0] for k in keep)
                _state["embedded"] += len(keep)
            cursor = max(cursor, int(miss[-1]))
            _state["cursor"] = cursor; _state["rounds"] += 1
            if _state["rounds"] % 25 == 0:
                _log(f"embedded {_state['embedded']:,} this run; cursor {cursor}, newest {_state['newest']}")
        except Exception:
            _state["last_error"] = traceback.format_exc()[-1500:]
            _log("embed round failed: " + _state["last_error"])
            try:
                con.close()
            except Exception:
                pass
            time.sleep(30)


@app.route("/health")
def health():
    days = {}
    for d in rs.days_on_disk():
        days[d] = rs.load_day(d)[0]
    return jsonify({"ok": bool(_models), **_state, "rows": sum(days.values()), "days": days,
                    "lag_ids": (_state["newest"] or 0) - (_state["cursor"] or 0)})


@app.route("/score", methods=["POST"])
def score_route():
    t0 = time.time()
    body = request.get_json(force=True) or {}
    leaves = [(str(t), float(s)) for t, s in body.get("leaves") or [] if str(t).strip()]
    if not leaves or not _models:
        return jsonify({"leaves": {}, "meta": {}, "rows": 0, "secs": 0.0, "ready": bool(_models)})
    texts = [t for t, _ in leaves]
    q = {}
    for m in rs.MODELS:
        v = _encode(m, texts, query=True)[:, :rs.DIM]
        q[m] = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    t1 = time.time()
    got, meta, n = rs.score(q, body.get("from") or "", body.get("to") or "", body.get("channels") or (),
                            [s for _, s in leaves], cap=int(body.get("cap") or 20000))
    out = {t: [[int(i), round(float(s), 3)] for i, s in zip(ids.tolist(), sc.tolist())] for t, (ids, sc) in zip(texts, got)}
    return jsonify({"leaves": out, "meta": {str(i): list(v) for i, v in meta.items()}, "rows": n,
                    "encode_secs": round(t1 - t0, 3), "secs": round(time.time() - t0, 3), "ready": True})


@app.route("/sentence", methods=["POST"])
def sentence_route():
    """Sentence search (test, 2026-10-22): {"text", "ids": [...]} -> raw cosines of those chunks; or {"text", "from",
    "to", "channels", "top": k} -> the window's k best. Each: [id, arc, gem, said_ts, channel, language, words]."""
    t0 = time.time()
    body = request.get_json(force=True) or {}
    text = str(body.get("text") or "").strip()
    if not text or not _models:
        return jsonify({"rows": [], "ready": bool(_models)})
    q = {}
    for m in rs.MODELS:
        v = _encode(m, [text], query=True)[:, :rs.DIM]
        q[m] = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    t1 = time.time()
    if body.get("ids") is not None:
        got = rs.sentence_ids(q, [int(i) for i in body["ids"]])
    else:
        got = rs.sentence_top(q, body.get("from") or "", body.get("to") or "", body.get("channels") or (),
                              int(body.get("top") or 3000), int(body.get("per_language") or 0))
    rows = [[i, round(a, 4), round(g, 4), ts, ch, lang, nw] for i, (a, g, ts, ch, lang, nw) in got.items()]
    return jsonify({"rows": rows, "encode_secs": round(t1 - t0, 3), "secs": round(time.time() - t0, 3), "ready": True})


@app.route("/rerank", methods=["POST"])
def rerank_route():
    """Sentence search (test, 2026-10-22): {"text", "passages": [...]} -> {"scores": [logit per passage]} from
    RELATED_RERANKER; 404 when no reranker is loaded."""
    if not _rr.get("model"):
        return jsonify({"error": "no reranker loaded (RELATED_RERANKER)"}), 404
    t0 = time.time()
    body = request.get_json(force=True) or {}
    text = str(body.get("text") or "").strip()
    passages = [str(p or "") for p in body.get("passages") or []]
    scores = _rerank(text, passages) if text and passages else []
    return jsonify({"scores": [round(s, 4) for s in scores], "secs": round(time.time() - t0, 3)})


@app.route("/ner", methods=["POST"])
def ner_route():
    """Sentence search v5 (test, 2026-10-22): {"text"} -> {"spans": [[start, end, "ORG" | "PER" | "LOC", score]]} from
    RELATED_NER (character offsets into the text); 404 when no NER model is loaded."""
    if not _ner.get("pipe"):
        return jsonify({"error": "no NER model loaded (RELATED_NER)"}), 404
    text = str((request.get_json(force=True) or {}).get("text") or "")
    with _gpu:
        got = _ner["pipe"](text) if text.strip() else []
    return jsonify({"spans": [[int(g["start"]), int(g["end"]), g["entity_group"], round(float(g["score"]), 3)] for g in got]})


if __name__ == "__main__":
    logging.getLogger("werkzeug").setLevel(logging.WARNING)     # no line per /health or /score
    _load()
    # RELATED_EMBED=0: a read-only copy (tests) that scores but never writes the store
    if os.environ.get("RELATED_EMBED", "1") == "1":
        threading.Thread(target=_embed_loop, daemon=True, name="embed").start()
    app.run(host="127.0.0.1", port=PORT, threaded=True)
