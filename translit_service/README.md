# Transliteration service (IndicXlit)

Tiny Flask service on **port 5004** that turns an English keyword into top-k
spelling candidates in Hindi, Kannada, Tamil and Telugu scripts, using
[AI4Bharat IndicXlit](https://github.com/AI4Bharat/IndicXlit).

It lives in its **own venv** because IndicXlit depends on `fairseq`, which is
incompatible with the main app's torch 2.8 / NeMo stack.

## Setup (one-time)

```bash
./setup.sh          # creates .venv and installs pinned deps (Python 3.10)
```

## Run

```bash
.venv/bin/python app.py
```

The first start downloads the IndicXlit model (~500 MB) and takes a minute to
load; after that it stays warm.

## API

```
GET /transliterate?word=modi&topk=8
  -> {"hindi": ["मोदी", ...], "kannada": [...], "tamil": [...], "telugu": [...]}
GET /romanize?word=मोदी&word=कांग्रेस&lang=hi&topk=4&min_score=90
  -> {"roman": {"मोदी": ["modi", ...], "कांग्रेस": ["congress", ...]}, "lang": "hi"}
GET /health
```

The main dashboard calls `/transliterate` automatically when a keyword is
created (env `TRANSLIT_SERVICE_URL`, default `http://127.0.0.1:5004`). If this
service is down, the dashboard falls back to rule-based transliteration (one
canonical form per script) — degraded but functional.

`/romanize` is the reverse direction, for the Search and Reports pages: it
reads a native-script word back in English letters for an operator who does
not read the script. It runs a **different** IndicXlit checkpoint (indic→en,
~120 MB) which is loaded lazily on the first call rather than at startup, so
the first request after a restart is slow and the rest are ~80 ms per word.
`lang` is an IndicXlit source code (`hi`, `ta`, `te`, `kn`, …), and `word`
repeats — one call carries a whole page of results.

`min_score` (percent, `0` = off) keeps only readings that transliterate
**back** into something close to the word they claim to read — the sole way
to compare a roman string with a Devanagari one. It costs one en→indic beam
per candidate, so verified readings are cached in-process; the dashboard
sends 90 by default (`ROMANIZE_MIN_SCORE`).
