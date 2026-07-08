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
GET /health
```

The main dashboard calls this automatically when a keyword is created (env
`TRANSLIT_SERVICE_URL`, default `http://127.0.0.1:5004`). If this service is
down, the dashboard falls back to rule-based transliteration (one canonical
form per script) — degraded but functional.
