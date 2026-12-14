"""IndicTrans2 English -> Indic TRANSLATION microservice.

Runs in its own venv (translate_service/.venv, or pyenv 3.12.3) because
IndicTrans2's bundled modeling code is written against transformers 4.4x and
breaks on 4.5x+ — the main app's stack pins neither.

  GET /translate?word=<english>
    -> {"hindi": ["प्रधानमंत्री"], "tamil": ["பிரதம மந்திரி"], ...}
  GET /alternates?word=<english>&n=10
    -> {"bengali": ["গ্রেপ্তার", "গ্রেফতার", ...], ...}   the model's top-n, unfiltered
  GET /health
    -> {"ok": true, "loaded": bool, "device": "cuda"}

WHY THIS EXISTS, and what it is NOT
-----------------------------------
The transliteration service (:5004) spells an English word the way it SOUNDS
in each script: "prime minister" -> प्राइम मिनिस्टर. That is what search has
always had, and it finds every segment where the anchor code-switched to
English. It can never find the segment where the anchor used the actual Hindi
word, प्रधानमंत्री, because no amount of beam depth over the English letters
reaches a different word.

This service covers exactly that gap and nothing else. Its output is a SECOND,
PARALLEL variant source, merged alongside the beam's — never chained after it.
(Chaining is a real trap: /transliterate has a Latin input vocabulary, so
handed Devanagari it returns the input unchanged for the one language whose
script already matched and an empty list for every other. HTTP 200, no error,
silently useless.)

What it is worth, measured on this corpus's own vocabulary:

  - Concept phrases GAIN: "interest rate" -> ब्याज दर, "supreme court" ->
    सर्वोच्च न्यायालय, Marathi "prime minister" -> पंतप्रधान. The beam
    produces none of these.
  - Proper nouns gain NOTHING: "modi" -> मोदी, "trump" -> ट्रम्प are
    transliterations, which the beam already emits. Pure overlap.
  - Over-literal renderings of names are junk but HARMLESS: "reserve bank" ->
    Kannada ಮೀಸಲು ಬ್ಯಾಂಕ್ ("spare bank"). No broadcast says it, so the
    vocabulary probe drops it before it reaches a result page. Failure here is
    quiet, which is what makes a translation model safe on the QUERY side
    after being the wrong tool on the transcript side.

All 22 languages, including the three IndicXlit has no model for (Dogri,
Santali, Sindhi) — for those this is the only roman-query path there is.
"""
import os
import re
import threading
import time
import unicodedata

from flask import Flask, jsonify, request

# Pipeline language name -> IndicTrans2 (FLORES) code. The SCRIPT half must
# match what the ASR actually emits for that language, not the language's most
# common script elsewhere: this pipeline writes Sindhi in Devanagari and
# Manipuri in Meetei Mayek, so snd_Deva and mni_Mtei are correct here and
# snd_Arab/mni_Beng would produce variants no transcript can contain.
# GENERATED against languages.LANGUAGE_SCRIPTS — re-check it after a language
# or script change:
#   python -c "import languages; print(languages.LANGUAGE_SCRIPTS)"
LANGS = {
    "assamese": "asm_Beng", "bengali": "ben_Beng",  "bodo": "brx_Deva",
    "dogri":    "doi_Deva", "gujarati": "guj_Gujr", "hindi": "hin_Deva",
    "kannada":  "kan_Knda", "kashmiri": "kas_Arab", "konkani": "gom_Deva",
    "maithili": "mai_Deva", "malayalam": "mal_Mlym", "manipuri": "mni_Mtei",
    "marathi":  "mar_Deva", "nepali":   "npi_Deva", "odia": "ory_Orya",
    "punjabi":  "pan_Guru", "sanskrit": "san_Deva", "santali": "sat_Olck",
    "sindhi":   "snd_Deva", "tamil":    "tam_Taml", "telugu": "tel_Telu",
    "urdu":     "urd_Arab",
}
SRC = "eng_Latn"
PORT = int(os.environ.get("TRANSLATE_PORT", "5008"))    # extra copies on other ports: hybrid_search TRANSLATE_SERVICE_URLS
MODEL = os.environ.get("TRANSLATE_MODEL", "ai4bharat/indictrans2-en-indic-1B")
# GPU by default, with a memory floor below which it falls back to CPU.
#
# Know what this costs before changing it. Free VRAM is NOT the binding
# constraint — the ASR pool runs the card at 99-100% UTILISATION, and this
# model's decode is thousands of small sequential kernel launches, so they
# queue behind ASR. The same 22-language request measured 4.9 s on an idle
# card, ~34 s on CPU, and had still not returned after 6m40s on a busy one.
#
# What makes the fast case worth taking anyway is that translate.py no longer
# waits on this service: a miss returns immediately and fills the cache in the
# background. So the pathological case costs a slow background refill, not a
# hung search — and a term is translated once, ever.
#
# Set TRANSLATE_DEVICE=cpu to keep the card entirely for ASR.
DEVICE = os.environ.get("TRANSLATE_DEVICE", "cuda")
NUM_BEAMS = int(os.environ.get("TRANSLATE_BEAMS", "5"))
# A keyword translation is a few tokens. The library default (and the 64 this
# started with) only sets how far a degenerate decode can ramble before it is
# cut off, and every one of those steps is paid at full batch width.
MAX_LEN = int(os.environ.get("TRANSLATE_MAX_LEN", "32"))
# Refuse the GPU below this much free VRAM and use the CPU instead. The card
# is shared with the ASR worker pool, which is the product; this service is a
# once-per-keyword lookup whose answer is then cached forever. Taking the last
# 2 GB from a live transcriber to save four seconds on a cache miss is a bad
# trade, and an OOM here would be an outage there.
MIN_FREE_MIB = int(os.environ.get("TRANSLATE_MIN_FREE_MIB", "3500"))

# /alternates: the model's top-N per language, not only its top answer (user,
# 2026-10-20). Measured on the 39-query evaluation set: the missing Bengali news
# words are often right below the first answer -- arrest -> গ্রেপ্তার, then
# গ্রেফতার (2,259 segments, never searched); protest -> প্রতিবাদ, then
# বিক্ষোভ. The CALLER keeps only forms some transcript writes exactly; this
# endpoint returns the model's list as decoded.
ALT_N = int(os.environ.get("TRANSLATE_ALT_N", "10"))
ALT_BEAMS = int(os.environ.get("TRANSLATE_ALT_BEAMS", "10"))
# Longer outputs are clauses or degenerate repeats (Assamese "fire" came back as
# জুইত repeated 15 times); no transcript holds them as a phrase.
ALT_MAX_WORDS = 4
ALT_CACHE_MAX = 5000

app = Flask(__name__)
_model = _tok = _proc = _dev = None
# Its own IndicProcessor: the processor queues one placeholder map per input
# sentence and postprocess pops one per OUTPUT, so a top-N decode must queue
# N-1 extra maps. Kept apart from /translate's processor so a decode that fails
# halfway can only misalign this endpoint's queue, never the live one's.
_alt_proc = None
_alt_cache = {}
_err = None
_lock = threading.Lock()

# ONE translation at a time. Flask serves with threaded=True, and the caller
# fetches in the background, so several requests genuinely do arrive at once —
# and there is exactly one model and one IndicProcessor behind them. Sharing
# those across threads bought nothing (the GPU serialises the work anyway) and
# cost everything: with concurrent requests the process parked every thread in
# futex_wait at 0% CPU and 0% GPU, turning a 1.6 s translation into 400 s,
# while the same model in a standalone process on the same busy card stayed at
# 1.6 s. Requests now queue here instead of deadlocking there.
_infer_lock = threading.Lock()
# /translate requests waiting for the model. /alternates yields to them between
# languages: a search's own translation must not queue behind another term's
# ten-best decodes (live searches timed out at 25 s under the nightly warm,
# 2026-10-21).
_translate_waiting = 0
_waiting_lock = threading.Lock()


# Nukta sequences the model emits that Unicode will NOT normalise for us.
#
# Most nukta letters have a canonical decomposition, so NFC composes them and
# the exact-match tier works: Devanagari ड़ is U+095C == U+0921 U+093C, and
# Gurmukhi ਖ਼ ਗ਼ ਜ਼ ਫ਼ ਸ਼ ਲ਼ all decompose likewise.
#
# Gurmukhi ੜ (RRA, U+0A5C) is the exception: it is its own letter with NO
# decomposition, so U+0A21 U+0A3C (DDA + nukta) is a DIFFERENT string that NFC
# leaves alone. IndicTrans2 emits that form, and it cost the language its whole
# translation — "flood" came back ਹਡ਼੍ਹ while all 261 segments of ਚੰਡੀਗੜ੍ਹ and
# every other ੜ word in the corpus use U+0A5C, so the probe matched nothing.
NUKTA_FIXUPS = {"ਡ਼": "ੜ"}

# The conjunct-formers, one per script. A space touching one of these is a
# detokenizer artefact; a space touching any OTHER combining mark is a real
# word boundary. That distinction is the whole rule — see _tidy.
VIRAMAS = (
    "्"   # Devanagari  hi mr ne sa mai doi brx kok sd
    "্"   # Bengali     as bn
    "੍"   # Gurmukhi    pa
    "્"   # Gujarati    gu
    "୍"   # Odia        or
    "்"   # Tamil       ta
    "్"   # Telugu      te
    "್"   # Kannada     kn
    "്"   # Malayalam   ml
    "꯭"   # Meetei Mayek apun iyek  mni
)


def _tidy(s):
    """Undo detokenizer artefacts that would stop a good translation matching.

    Two show up in practice, both in the scripts whose postprocessing goes
    through a transliteration step:

      - a space stranded either side of a VIRAMA, which splits a single
        orthographic word into pieces (Manipuri "prime minister" comes back as
        ꯄ ꯭ ꯔꯙꯥꯟ, where ꯭ is the apun iyek that joins the conjunct);
      - sentence punctuation on what was asked for as a bare word (Santali
        ᱢᱟᱨᱟᱝ ᱢᱚᱱᱛᱨᱤ ᱾).

    Neither can appear in ASR text, so leaving them in costs a real variant
    and buys a probe that can never hit.

    Only an ISOLATED virama — one standing alone as its own space-delimited
    token — is an artefact. Two narrower rules were each tried and were each
    wrong on real output:

      - "space next to any combining mark": most Indic words end in a vowel
        sign, so this ate the space in nearly every multi-word translation
        (आम आदमी पार्टी -> आम आदमीपार्टी).
      - "space next to any virama": consonant-final words in the Dravidian
        scripts end in one as a matter of course, so this still joined
        ಆಮ್ ಆದ್ಮಿ -> ಆಮ್ಆದ್ಮಿ and ஆம் ஆத்மி -> ஆம்ஆத்மி.

    A virama that is its own token, however, can only be a detokenizer
    artefact: it is a joiner with nothing to join.
    """
    toks = s.split()
    out, i = [], 0
    while i < len(toks):
        tok = toks[i]
        if out and tok and all(c in VIRAMAS for c in tok):
            # Glue the joiner to the word before it AND the word after it —
            # both spaces are the artefact, and dropping only one would leave
            # a virama dangling at a word edge.
            out[-1] += tok
            if i + 1 < len(toks):
                out[-1] += toks[i + 1]
                i += 1
        else:
            out.append(tok)
        i += 1
    s = " ".join(out)
    while s and unicodedata.category(s[-1])[0] in "PZS":
        s = s[:-1]
    while s and unicodedata.category(s[0])[0] in "PZS":
        s = s[1:]
    # Abbreviation points. The model writes initialisms the way prose does —
    # HFCL comes back एच. एफ. सी. एल — and no ASR transcript contains a period
    # inside a word: the corpus writes एच एफ सी एल or एचएफसीएल. Dropping the
    # points turns a variant that can never match into the spaced form the
    # transcripts actually use. Kept between digits so a decimal survives.
    s = re.sub(r"(?<!\d)\.|\.(?!\d)", "", s)
    s = " ".join(s.split())
    s = unicodedata.normalize("NFC", s)
    for wrong, right in NUKTA_FIXUPS.items():
        s = s.replace(wrong, right)
    return s.strip()


# Shortest token worth offering on its own — below this a "word" is a particle
# or an inflection fragment (Hindi है, हो, का), never the head noun.
MIN_HEADWORD = 4


def _headword(form, n_src_tokens):
    """The content word inside a translation that came back as a phrase, or ''.

    IndicTrans2 is a SENTENCE model, so a bare noun can come back as a clause:
    "rain" -> बारिश हो रही है ("it is raining"). The clause matches almost
    nothing, while the head noun बारिश is in 12,983 segments — the single
    largest miss measured on this corpus.

    Only ONE-token queries are treated this way. A multi-word query genuinely
    translates to multiple words ("farmer protest" -> किसानों का विरोध
    प्रदर्शन) and splitting that would offer three common nouns that each
    match half the corpus on their own.

    The full form is kept as well, never replaced: some single words really do
    translate to two (Bodo "flood" -> दै बाना), and this must not silently
    turn a correct compound into half of one.
    """
    if n_src_tokens != 1:
        return ""
    toks = [t for t in form.split() if len(t) >= MIN_HEADWORD]
    if len(form.split()) < 2 or not toks:
        return ""
    return max(toks, key=len)


def _pick_device(torch):
    """Honour TRANSLATE_DEVICE, refusing cuda when the card lacks room.

    Free VRAM is a necessary check, not a sufficient one — the reason this
    defaults to CPU is contention for COMPUTE, which no memory reading can
    show. See DEVICE above.
    """
    want = (DEVICE or "cpu").lower()
    if want != "cuda":
        return "cpu"
    if not torch.cuda.is_available():
        print("[translate] TRANSLATE_DEVICE=cuda but no GPU is visible; "
              "using CPU", flush=True)
        return "cpu"
    try:
        free, _total = torch.cuda.mem_get_info()
    except Exception:
        return "cpu"
    free_mib = free / 2**20
    if free_mib < MIN_FREE_MIB:
        print(f"[translate] only {free_mib:.0f} MiB free on the GPU "
              f"(< {MIN_FREE_MIB}); loading on CPU so ASR keeps the card",
              flush=True)
        return "cpu"
    return "cuda"


def _load():
    """Load once, keep warm. ~2.7 s from a warm page cache."""
    global _model, _tok, _proc, _dev, _err
    with _lock:
        if _model is None and _err is None:
            try:
                import torch
                from transformers import (AutoModelForSeq2SeqLM,
                                          AutoTokenizer)
                try:
                    from IndicTransToolkit.processor import IndicProcessor
                except ImportError:
                    from IndicTransToolkit import IndicProcessor

                dev = _pick_device(torch)
                dtype = torch.float16 if dev == "cuda" else torch.float32
                _tok = AutoTokenizer.from_pretrained(MODEL,
                                                     trust_remote_code=True)
                _model = AutoModelForSeq2SeqLM.from_pretrained(
                    MODEL, trust_remote_code=True, torch_dtype=dtype
                ).to(dev).eval()
                _proc = IndicProcessor(inference=True)
                _dev = dev
            except Exception as e:
                _err = str(e)
        if _model is None:
            raise RuntimeError(_err or "model failed to load")
        return _model, _tok, _proc, _dev


def _translate_all(word, langs=None):
    """{lang: [form]} for every language (or only `langs`) — ONE generate() call
    per language; a batch builder asking for four languages waits a fifth as long.

    IndicTrans2 picks its target with a tag prepended to the SOURCE, so 22
    languages are 22 different input sequences. The obvious optimisation is to
    send them as one batch of 22 and pay a single forward pass. DON'T: that
    version never returned, and was still running after ten minutes on a card
    with room, while the same work as 22 single-sequence calls takes about
    five seconds. Beam search runs until every hypothesis in the batch is
    finished, so one rambling target holds all 110 beams (22 x NUM_BEAMS) at
    full width for the whole decode — and with use_cache=False each of those
    steps recomputes the entire decoder prefix.

    Five seconds for a term that is then cached forever is not worth chasing.
    """
    global _translate_waiting
    import torch
    model, tok, proc, dev = _load()

    with _waiting_lock:
        _translate_waiting += 1
    try:
        _infer_lock.acquire()
    finally:
        with _waiting_lock:
            _translate_waiting -= 1
    try:
        return _translate_locked(word, torch, model, tok, proc, dev, langs)
    finally:
        _infer_lock.release()


def _translate_locked(word, torch, model, tok, proc, dev, langs=None):
    out = {}
    for name, code in LANGS.items():
        if langs and name not in langs:
            continue
        try:
            src = proc.preprocess_batch([word], src_lang=SRC, tgt_lang=code)
            enc = tok(src, truncation=True, padding="longest",
                      return_tensors="pt").to(dev)
            with torch.inference_mode():
                # use_cache=False: the bundled modeling code indexes
                # past_key_values as a tuple, which newer transformers no
                # longer hands it. These inputs are a few tokens, so the cache
                # buys little and this keeps the service working across both
                # eras of the library.
                gen = model.generate(**enc, num_beams=NUM_BEAMS,
                                     num_return_sequences=1,
                                     max_length=MAX_LEN, min_length=0,
                                     use_cache=False)
            dec = tok.batch_decode(gen, skip_special_tokens=True,
                                   clean_up_tokenization_spaces=True)
            form = _tidy(proc.postprocess_batch(dec, lang=code)[0])
        except Exception as e:
            app.logger.warning("translate %s/%s failed: %s", word, name, e)
            form = ""
        # Deliberately NOT script-filtered here. The caller runs the same
        # is_clean_script/stem/conjunct rules it applies to beam output
        # (transliterate._postprocess), so filtering twice would only mean two
        # places to keep in step.
        forms = [form] if form else []
        head = _headword(form, len(word.split())) if form else ""
        if head and head != form:
            forms.append(head)
        out[name] = forms
    return out


def _alternates_all(word, langs=None, n=ALT_N):
    """{lang: [form, ...]}: the model's top-n decodes per language, tidied,
    de-duplicated, in rank order (rank 1 is the /translate answer's beam-width
    cousin and may differ from it; callers drop forms they already have)."""
    global _alt_proc
    import torch
    model, tok, _proc_unused, dev = _load()
    key = (word, tuple(sorted(langs)) if langs else None, n)
    hit = _alt_cache.get(key)
    if hit is not None:
        return hit
    out = {}
    for name, code in LANGS.items():
        if langs and name not in langs:
            continue
        forms = []
        # The model lock is taken ONE LANGUAGE at a time: a /translate request
        # arriving meanwhile waits for one decode (~1 s), not for all of them
        # (~10 s, which timed a search's own translation out, 2026-10-20), and
        # any waiting /translate goes first.
        while _translate_waiting:
            time.sleep(0.05)
        with _infer_lock:
            if _alt_proc is None:
                try:
                    from IndicTransToolkit.processor import IndicProcessor
                except ImportError:
                    from IndicTransToolkit import IndicProcessor
                _alt_proc = IndicProcessor(inference=True)
            try:
                src = _alt_proc.preprocess_batch([word], src_lang=SRC, tgt_lang=code)
                enc = tok(src, truncation=True, padding="longest",
                          return_tensors="pt").to(dev)
                with torch.inference_mode():
                    gen = model.generate(**enc, num_beams=max(n, ALT_BEAMS),
                                         num_return_sequences=n,
                                         max_length=MAX_LEN, min_length=0,
                                         use_cache=False)
                if len(gen) > 1:     # one placeholder map per decoded output
                    _alt_proc.preprocess_batch([word] * (len(gen) - 1), src_lang=SRC, tgt_lang=code)
                dec = tok.batch_decode(gen, skip_special_tokens=True,
                                       clean_up_tokenization_spaces=True)
                for f in _alt_proc.postprocess_batch(dec, lang=code):
                    f = _tidy(f)
                    ws = f.split()
                    if f and len(ws) <= ALT_MAX_WORDS and len(set(ws)) == len(ws) and f not in forms:
                        forms.append(f)
            except Exception as e:
                app.logger.warning("alternates %s/%s failed: %s", word, name, e)
                _alt_proc = None     # a half-drained queue must not misalign the next word
                forms = []
                try:
                    from IndicTransToolkit.processor import IndicProcessor
                except ImportError:
                    from IndicTransToolkit import IndicProcessor
                _alt_proc = IndicProcessor(inference=True)
            out[name] = forms
    if len(_alt_cache) >= ALT_CACHE_MAX:
        _alt_cache.clear()
    _alt_cache[key] = out
    return out


@app.route("/alternates")
def alternates():
    word = (request.args.get("word") or "").strip()
    if not word:
        return jsonify({"error": "word required"}), 400
    langs = {l.strip() for l in (request.args.get("langs") or "").split(",") if l.strip()} or None
    try:
        n = min(max(int(request.args.get("n") or ALT_N), 1), 16)
    except ValueError:
        n = ALT_N
    try:
        return jsonify(_alternates_all(word, langs, n))
    except RuntimeError as e:
        return jsonify({"error": f"model unavailable: {e}"}), 503
    except Exception as e:
        app.logger.warning("alternates %s failed: %s", word, e)
        return jsonify({"error": str(e)}), 500


@app.route("/health")
def health():
    return jsonify({"ok": True, "loaded": _model is not None,
                    "device": _dev, "error": _err, "model": MODEL})


@app.route("/translate")
def translate():
    word = (request.args.get("word") or "").strip()
    if not word:
        return jsonify({"error": "word required"}), 400
    langs = {l.strip() for l in (request.args.get("langs") or "").split(",") if l.strip()} or None
    try:
        return jsonify(_translate_all(word, langs))
    except RuntimeError as e:
        return jsonify({"error": f"model unavailable: {e}"}), 503
    except Exception as e:
        app.logger.warning("translate %s failed: %s", word, e)
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    threading.Thread(target=lambda: _load(), daemon=True).start()
    app.run(host="0.0.0.0", port=PORT, threaded=True)
