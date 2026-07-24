"""IndicXlit transliteration microservice.

Runs in its OWN venv (translit_service/.venv) because IndicXlit's fairseq
dependency is incompatible with the main app's torch/NeMo stack.

  GET /transliterate?word=<english>&topk=8
    -> {"hindi": [...], "kannada": [...], "tamil": [...], "telugu": [...]}
  GET /health
    -> {"ok": true, "loaded": bool}

The XlitEngine is loaded once at startup (takes ~30-60 s + a one-time model
download) and kept warm, so keyword creation is interactive.
"""
import itertools
import os
import sys
import threading

from flask import Flask, jsonify, request

# Letter-name tables live in the repo root, shared with the fallback path.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from translit_letters import (WORD_FORMS, acronym_forms, initialisms,
                              is_acronym, number_words)

LANGS = {"hi": "hindi", "kn": "kannada", "ta": "tamil", "te": "telugu"}
PORT = 5004
# Dictionary rescoring re-ranks beam candidates but holds ~4 GB of word
# dictionaries in RAM. Off by default; set TRANSLIT_RESCORE=1 to enable.
RESCORE = os.environ.get("TRANSLIT_RESCORE", "0") == "1"

app = Flask(__name__)
_engine = None
_engine_err = None
_lock = threading.Lock()


def get_engine():
    global _engine, _engine_err
    with _lock:
        if _engine is None and _engine_err is None:
            try:
                from ai4bharat.transliteration import XlitEngine
                try:
                    _engine = XlitEngine(list(LANGS.keys()),
                                         beam_width=10, rescore=RESCORE)
                except Exception:
                    # rescoring dictionaries can fail to load — degrade
                    _engine = XlitEngine(list(LANGS.keys()),
                                         beam_width=10, rescore=False)
            except Exception as e:
                _engine_err = str(e)
        if _engine is None:
            raise RuntimeError(_engine_err or "engine failed to load")
        return _engine


def _candidates(engine, word, code, topk):
    """Normalise the various shapes XlitEngine can return."""
    res = engine.translit_word(word, lang_code=code, topk=topk)
    if isinstance(res, dict):
        res = res.get(code, [])
    return [c for c in (res or []) if c]


@app.route("/health")
def health():
    return jsonify({"ok": True, "loaded": _engine is not None,
                    "error": _engine_err})


@app.route("/transliterate")
def transliterate():
    # Case is significant: ALL-CAPS tokens are initialisms (PM -> पीएम/पी एम);
    # everything else is lowercased before hitting the model.
    word = (request.args.get("word") or "").strip()
    topk = min(max(int(request.args.get("topk", 8)), 1), 20)
    if not word:
        return jsonify({"error": "word required"}), 400
    try:
        engine = get_engine()
    except RuntimeError as e:
        return jsonify({"error": f"engine unavailable: {e}"}), 503

    tokens = word.split()
    out = {}
    for code, lang in LANGS.items():
        try:
            per_tok = []
            for tok in tokens:
                if is_acronym(tok):
                    per_tok.append(acronym_forms(tok, lang))
                else:
                    cands = _candidates(engine, tok.lower(), code, topk)
                    if not cands and number_words(tok):
                        # a digit token the model can't handle must not
                        # silently empty the whole phrase
                        cands = [tok]
                    per_tok.append(cands)
            if any(not p for p in per_tok):
                out[lang] = _spoken_extras(engine, tokens, per_tok, lang,
                                           code, [])
                continue
            if len(per_tok) == 1:
                out[lang] = per_tok[0][:topk]
            else:
                # Cross-combine token candidates, best-ranked combinations
                # first (sum of per-token ranks), so "PM Modi" yields both
                # पीएम मोदी and पी एम मोदी near the top.
                if len(per_tok) >= 3:
                    per_tok = [p[:5] for p in per_tok]
                combos = itertools.product(*[list(enumerate(p)) for p in per_tok])
                ranked = sorted(combos, key=lambda c: sum(i for i, _ in c))
                joined = (" ".join(v for _, v in c) for c in ranked)
                best = list(dict.fromkeys(joined))[:topk]
                # ASR sometimes writes compound names joined (आदित्य नाथ ->
                # आदित्यनाथ), so add every spacing variant of the top hits;
                # and for two-word inputs also the reversed order, since
                # names get typed either way ("adityanath yogi" must still
                # catch "योगी आदित्यनाथ").
                extras = []
                for cand in best[:3]:
                    parts = cand.split(" ")
                    orders = [parts]
                    if len(parts) == 2:
                        orders.append([parts[1], parts[0]])
                    for pr in orders:
                        gaps = len(pr) - 1
                        if 1 <= gaps <= 3:
                            for mask in range(2 ** gaps):
                                s = pr[0]
                                for i, p in enumerate(pr[1:]):
                                    s += ("" if (mask >> i) & 1 else " ") + p
                                extras.append(s)
                out[lang] = list(dict.fromkeys(best + extras))[:topk + 12]
            out[lang] = _spoken_extras(engine, tokens, per_tok, lang, code,
                                       out[lang])
        except Exception as e:
            out[lang] = []
            app.logger.warning("translit %s/%s failed: %s", word, code, e)
    return jsonify(out)


def _spoken_extras(engine, tokens, per_tok, lang, code, base):
    """Append spoken-form variants AFTER the beam output, so existing
    variants and their order never change (additive by construction):

    - WORD_FORMS lexicon: conventional spellings the beam systematically
      misses ("of" -> ऑफ, "oil" -> ऑयल), substituted per token position
      with every other token at its top-ranked form.
    - number words: digit tokens as ASR writes them ("200" -> दो सौ /
      टू हंड्रेड alongside the literal).
    - auto-initialisms: broadcasts speak the short form of long names
      (Memorandum of Understanding -> एमओयू, Reserve Bank of India ->
      आरबीआई) — derived generically, never per-keyword."""
    tops = [p[0] if p else None for p in per_tok]
    extras = []

    def _subs_for(tok):
        forms = list(WORD_FORMS.get(tok.lower(), {}).get(lang, []))
        nw = number_words(tok)
        if nw:
            # spoken English digits: lexicon spelling first (टू), beam as
            # fallback for words the lexicon doesn't carry
            en_parts = []
            for w in nw["en"].split():
                wf = WORD_FORMS.get(w, {}).get(lang, [])
                en_parts.append(wf or _candidates(engine, w, code, 2))
            if all(en_parts):
                forms.append(" ".join(p[0] for p in en_parts))
            if lang == "hindi":
                forms.append(nw["hindi"])
        return forms

    if all(t is not None for t in tops):
        all_sub, any_sub = [], False
        for ti, tok in enumerate(tokens):
            forms = _subs_for(tok)
            for f in forms:
                extras.append(" ".join(f if tj == ti else tops[tj]
                                       for tj in range(len(tokens))))
            all_sub.append(forms[0] if forms else tops[ti])
            any_sub = any_sub or bool(forms)
        # every substitutable token substituted at once (Strait of Hormuz
        # with ऑफ AND a number word both applied, etc.)
        if any_sub and len(tokens) > 2:
            extras.append(" ".join(all_sub))
    for ini in initialisms(tokens):
        extras.extend(acronym_forms(ini, lang))
    return list(dict.fromkeys(base + extras))


if __name__ == "__main__":
    # Warm the engine before accepting traffic so the first keyword
    # creation doesn't hit a cold 60 s load.
    threading.Thread(target=lambda: get_engine(), daemon=True).start()
    app.run(host="0.0.0.0", port=PORT, threaded=True)
