"""IndicTrans2 indic-en 1B on every sample chunk, one DB chunk at a time (sentence-level model), beam 4.
A chunk longer than the model's input limit is cut into pieces at word boundaries (never truncated) and the pieces'
translations joined. GPU 1 (beside the Indic ASR).   python run_it2.py  -> out_it2.jsonl"""
import json, os, time, torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from IndicTransToolkit.processor import IndicProcessor
B = os.path.dirname(os.path.abspath(__file__)); M = "ai4bharat/indictrans2-indic-en-1B"
CODE = {"hindi": "hin_Deva", "marathi": "mar_Deva", "bengali": "ben_Beng", "telugu": "tel_Telu", "gujarati": "guj_Gujr",
        "tamil": "tam_Taml", "malayalam": "mal_Mlym", "punjabi": "pan_Guru", "assamese": "asm_Beng", "odia": "ory_Orya", "kannada": "kan_Knda"}
LIMIT, BEAMS = 200, 4
TAG, BATCH = os.environ.get("TAG", "it2"), int(os.environ.get("BATCH", "1"))     # BATCH > 1: speed pass, chunks of one language together
torch.cuda.set_per_process_memory_fraction(float(os.environ.get("MEMFRAC", "0.37")))      # ~4.5 GiB of 12: never crowd the Indic ASR on this card
tok = AutoTokenizer.from_pretrained(M, trust_remote_code=True)
model = AutoModelForSeq2SeqLM.from_pretrained(M, trust_remote_code=True, torch_dtype=torch.float16).to("cuda").eval()
ip = IndicProcessor(inference=True)
runs = json.load(open(f"{B}/sample.json")); out = open(f"{B}/out_{TAG}.jsonl", "w")
def ntok(t, code): return len(tok(ip.preprocess_batch([t], src_lang=code, tgt_lang="eng_Latn"))["input_ids"][0])
def pieces(text, code):
    w = text.split(); parts = [w]
    while any(ntok(" ".join(p), code) > LIMIT for p in parts):
        parts = [h for p in parts for h in ((p[:len(p) // 2], p[len(p) // 2:]) if ntok(" ".join(p), code) > LIMIT else (p,))]
    return [" ".join(p) for p in parts]
def translate(texts, code):
    src = ip.preprocess_batch(texts, src_lang=code, tgt_lang="eng_Latn")
    enc = tok(src, truncation=False, padding="longest", return_tensors="pt").to("cuda")
    with torch.inference_mode():
        gen = model.generate(**enc, num_beams=BEAMS, num_return_sequences=1, max_length=512, min_length=0, use_cache=True)
    return ip.postprocess_batch(tok.batch_decode(gen, skip_special_tokens=True, clean_up_tokenization_spaces=True), lang="eng_Latn")
t_all = time.time(); n = 0
if BATCH > 1:
    by = {}
    for r in runs:
        for c in r["chunks"]: by.setdefault(r["lang"], []).append((r["run"], c))
    for lang, items in by.items():
        for b in range(0, len(items), BATCH):
            part = items[b:b + BATCH]; t = time.time(); ens = translate([c["text"] for _, c in part], CODE[lang])
            for (run, c), en in zip(part, ens):
                out.write(json.dumps({"run": run, "seg": c["seg"], "en": en, "pieces": 1, "secs": round((time.time() - t) / len(part), 2)}, ensure_ascii=False) + "\n"); n += 1
    runs = []
for r in runs:
    code = CODE[r["lang"]]
    for c in r["chunks"]:
        t = time.time(); ps = pieces(c["text"], code)
        en = " ".join(translate(ps, code))
        out.write(json.dumps({"run": r["run"], "seg": c["seg"], "en": en, "pieces": len(ps), "secs": round(time.time() - t, 2)}, ensure_ascii=False) + "\n"); out.flush(); n += 1
print(f"done {n} chunks in {time.time() - t_all:.0f} s, peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
