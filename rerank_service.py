"""AI reranker service (test, user 2026-10-28: "at port 5019 ... make reranker 4B live there; after testing further i
will live at 5003"). Qwen3-Reranker-4B (Apache-2.0) reads the query with one candidate chunk and the 20 s before and
after it, and answers yes or no; a chunk's score is logit(yes) - logit(no), > 0 = the model says yes.

Measured 27 Oct (~/.cache/embed_eval/llmrr/rr_qrerank.py, bf16, both GPUs free, every row read blind): the meaning
search's top 30 + top 30 non-English chunks in the reranker's order had right results in the top 10 7.6 -> 8.2
(17 Oct) and 5.7 -> 6.8 (11 Oct), at ~2.9 candidates a second per GPU. Here the model shares GPU 1 with the Indic ASR
(peaks 6.6-8.2 GB), so it is loaded in 4-bit NF4 (~3 GB; bf16 needs 8.6 GB) and capped at RERANK_GPU_GB.
The prompt, the context (the chunk before / after in the same slot, 400 characters) and the 1,024-token limit are
the measured ones.

  GET  /health
  POST /rerank   {"query": text, "ids": [segment id, ...]} -> {"scores": {id: score}, "secs": s, "tokens": n}

  CUDA_VISIBLE_DEVICES=1 RERANK_SITE=~/.cache/rr4b/site python rerank_service.py   (port RERANK_PORT, default 5016)
RERANK_SITE: a folder holding bitsandbytes + accelerate, added to the path (the env itself is left as it is).
"""
import os
import sys
import threading
import time
import traceback

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
if os.environ.get("RERANK_SITE"):
    sys.path.append(os.path.expanduser(os.environ["RERANK_SITE"]))
import psycopg2  # noqa: E402
from flask import Flask, jsonify, request  # noqa: E402

PORT = int(os.environ.get("RERANK_PORT", "5016"))
MODEL = os.environ.get("RERANK_MODEL", "Qwen/Qwen3-Reranker-4B")
FOUR_BIT = os.environ.get("RERANK_4BIT", "1") == "1"
BATCH = int(os.environ.get("RERANK_BATCH", "4"))
GPU_GB = float(os.environ.get("RERANK_GPU_GB", "4.5"))
MAX_IDS = int(os.environ.get("RERANK_MAX_IDS", "120"))
HUB = os.path.expanduser("~/.cache/huggingface/hub")
INSTR = ("Search results for a TV news monitoring service. The Document is an automatic speech-recognition transcript of about "
         "20 seconds of a news broadcast, in any Indian language or English, possibly with recognition errors and misspelled "
         "names; the 20 seconds before and after it are given only as context. Is the TRANSCRIPT about what the Query is looking "
         "for (the same news story, event, person or topic)?")
PRE = ('<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. '
       'Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n')
SUF = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

app = Flask(__name__)
_gpu = threading.Lock()          # one search on the GPU at a time: the first finishes sooner than two interleaved
_m = {}
_state = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "searches": 0, "last": None, "last_error": None}


def _log(msg):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def _snapshot(repo):
    d = os.path.join(HUB, "models--" + repo.replace("/", "--"), "snapshots")
    return os.path.join(d, sorted(os.listdir(d))[-1])


def _load():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, GPU_GB * 2**30 / total), 0)
    path = _snapshot(MODEL)
    kw = {"dtype": torch.bfloat16, "local_files_only": True}
    if FOUR_BIT:                            # needs bitsandbytes + accelerate (RERANK_SITE)
        from transformers import BitsAndBytesConfig
        kw.update(device_map={"": 0}, quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True))
        model = AutoModelForCausalLM.from_pretrained(path, **kw).eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(path, **kw).to("cuda:0").eval()
    model.config.use_cache = False
    tok = AutoTokenizer.from_pretrained(path, padding_side="left", local_files_only=True)
    pre, suf = tok.encode(PRE, add_special_tokens=False), tok.encode(SUF, add_special_tokens=False)
    _m.update(model=model, tok=tok, torch=torch, pre=pre, suf=suf, maxb=1024 - len(pre) - len(suf),
              yes=tok.convert_tokens_to_ids("yes"), no=tok.convert_tokens_to_ids("no"))
    torch.cuda.empty_cache()
    _log(f"{MODEL} loaded ({'4-bit NF4' if FOUR_BIT else 'bf16'}), {torch.cuda.memory_allocated() / 2**30:.2f} GiB")


def document(text, lang, prev, nxt):
    """The measured Document: the chunk with the 20 s before and after it as context."""
    return (f"Before (context only): {prev}\nTRANSCRIPT ({(lang or '').capitalize()}): {text}\n"
            f"After (context only): {nxt}")


def score(query, docs):
    """([logit(yes) - logit(no) per document], tokens read). Length-sorted batches of BATCH, left-padded."""
    torch, tok = _m["torch"], _m["tok"]
    seqs = [_m["pre"] + tok.encode(f"<Instruct>: {INSTR}\n<Query>: {query}\n<Document>: {d}",
                                   add_special_tokens=False)[:_m["maxb"]] + _m["suf"] for d in docs]
    order = sorted(range(len(seqs)), key=lambda k: len(seqs[k]))
    out, ntok = [0.0] * len(seqs), 0
    with _gpu:
        try:
            for b in range(0, len(order), BATCH):
                ks = order[b:b + BATCH]
                n = max(len(seqs[k]) for k in ks)
                inp = torch.tensor([[tok.pad_token_id] * (n - len(seqs[k])) + seqs[k] for k in ks], device="cuda:0")
                att = torch.tensor([[0] * (n - len(seqs[k])) + [1] * len(seqs[k]) for k in ks], device="cuda:0")
                with torch.inference_mode():
                    lg = _m["model"](input_ids=inp, attention_mask=att, logits_to_keep=1, use_cache=False).logits[:, -1, :].float()
                for k, y, no in zip(ks, lg[:, _m["yes"]].tolist(), lg[:, _m["no"]].tolist()):
                    out[k] = y - no
                ntok += int(att.sum())
        finally:
            torch.cuda.empty_cache()        # hand the batch memory back: the Indic ASR shares this card
    return out, ntok


def _documents(ids):
    """{segment id: Document} from the database; the neighbours are the segments id - 1 / id + 1 of the same slot."""
    want = sorted(set(ids) | {i - 1 for i in ids} | {i + 1 for i in ids})
    con = psycopg2.connect(os.environ["PG_DSN"])
    try:
        cur = con.cursor()
        cur.execute("""SELECT s.id, s.slot_id, s.text, sl.language FROM segments s JOIN slots sl ON sl.id = s.slot_id
                       WHERE s.id = ANY(%s)""", (want,))
        rows = {r[0]: r[1:] for r in cur.fetchall()}
    finally:
        con.close()

    def near(i, j):
        r = rows.get(j)
        return (r[1] or "")[:400] if r and r[0] == rows[i][0] else "(none)"
    return {i: document(rows[i][1] or "", rows[i][2], near(i, i - 1), near(i, i + 1)) for i in ids if i in rows}


@app.route("/health")
def health():
    torch = _m.get("torch")
    return jsonify({"ok": bool(_m), "model": MODEL, "four_bit": FOUR_BIT, **_state,
                    "gpu_gib": round(torch.cuda.memory_allocated() / 2**30, 2) if torch else None})


@app.route("/rerank", methods=["POST"])
def rerank_route():
    if not _m:
        return jsonify({"error": "loading"}), 503
    d = request.get_json(force=True) or {}
    query = (d.get("query") or "").strip()
    ids = list(dict.fromkeys(int(i) for i in d.get("ids") or []))[:MAX_IDS]
    if not query or not ids:
        return jsonify({"scores": {}, "secs": 0.0, "tokens": 0})
    t0 = time.time()
    try:
        docs = _documents(ids)
        keep = [i for i in ids if i in docs]
        sc, ntok = score(query, [docs[i] for i in keep])
    except Exception as e:
        _state["last_error"] = traceback.format_exc()[-1500:]
        _log(f"rerank failed for {query!r}: {e!r}")
        return jsonify({"error": str(e)[:200]}), 500
    secs = time.time() - t0
    _state["searches"] += 1
    _state["last"] = {"query": query, "n": len(keep), "secs": round(secs, 2), "tokens": ntok,
                      "at": time.strftime("%H:%M:%S")}
    _log(f"rerank {query!r}: {len(keep)} chunks, {ntok} tokens, {secs:.2f}s, {sum(s > 0 for s in sc)} yes")
    return jsonify({"scores": {str(i): s for i, s in zip(keep, sc)}, "secs": secs, "tokens": ntok})


if __name__ == "__main__":
    _load()
    app.run(host="127.0.0.1", port=PORT, threaded=True)
