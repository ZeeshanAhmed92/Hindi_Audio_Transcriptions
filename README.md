# Broadcast Transcription & Keyword-Monitoring Dashboard

Continuous transcription of TV channels recorded by
[`ffmpeg_recorder_v2`](../ffmpeg_2/ffmpeg_recorder_v2), with keyword alerts,
on-demand search and video playback seeked to the matched moment.

## Components

| Component | Port | Venv | Start |
|---|---|---|---|
| Recorder (`ffmpeg_recorder_v2`) | 5005 | `recorder` | `python app.py` (its repo) |
| Transliteration service | 5004 | `translit_service/.venv` | `translit_service/.venv/bin/python translit_service/app.py` |
| English ASR service (Parakeet) | 5006 | `english_asr_service/.venv` | `english_asr_service/run.sh` |
| ByT5 correction service (Hindi) | 5007 | `byt5_correction_service/.venv` | `byt5_correction_service/run.sh` |
| Dashboard + transcription engine (this repo) | 5003 | `nemo_trans` (pyenv) | `python app.py` |

Open **http://localhost:5003/** for the dashboard (Alerts · Search ·
Transcripts · Settings). The legacy batch API (`/transcribe`, `/status/...`,
`/jobs`, …, documented in `instructions.html`) is unchanged and served by the
same process.

## How it works

1. **Channels** are created in the recorder's own UI (port 5005). Under
   *Settings → Channels* here you pick each channel's ASR language
   (hindi / kannada / tamil / telugu — the `.nemo` models in `./Models/`) and
   switch transcription on. Enabling a channel also turns on the recorder's
   per-slot 16 kHz WAV export, which the ingest prefers over demuxing the `.ts`.
2. **Ingest** (`ingest.py`) polls the recorder every `INGEST_POLL_SEC` (30 s),
   picks up newly finalized recording slots (last `INGEST_BACKFILL_DAYS`,
   default 2), downloads the audio over HTTP (`/rec/...`) and feeds it through
   the existing multiprocessing NeMo worker pool. Segments land in SQLite
   (`slots`, `segments` + FTS5 index).
3. **Keywords** (*Settings → Keywords*) are entered in English with a severity
   (High/Medium/Low). They are transliterated into all four scripts with
   top-k spelling variants via the IndicXlit service (rule-based fallback when
   it's down) and matched — retroactively on creation, and against every new
   transcript (`matcher.py`). Matches become **alerts**.
4. **Alerts page**: filterable (date/keywords/channels/severity/status) table;
   opening an alert marks it Viewed and plays the recording in the preview
   panel, seeked to the matched segment; Export builds an MP4 clip of the
   segment via the recorder. **Search page**: transliterates any English query
   at search time and does FTS/substring search across all transcripts.

## Environment variables (defaults)

```
RECORDER_BASE_URL=http://127.0.0.1:5005    # server-to-server recorder API
RECORDER_PUBLIC_URL=<RECORDER_BASE_URL>    # browser-reachable base for video URLs
TRANSLIT_SERVICE_URL=http://127.0.0.1:5004
TRANSLIT_TOPK=8
CORRECTION_SERVICE_URL=http://127.0.0.1:5007  # ByT5 Hindi ASR correction
CORRECTION_ENABLED=1                           # 0 = skip correction entirely
BYT5_DEVICE=cpu                                # cpu | cuda (service-side)
MATCHER_FUZZY_DEDUP_SEC=180                    # per channel+keyword fuzzy de-dup
INGEST_POLL_SEC=30
INGEST_BACKFILL_DAYS=2
INGEST_MAX_ATTEMPTS=3
INGEST_MAX_INFLIGHT=2                      # concurrent GPU slot transcriptions
TRANSCRIPTION_DB_PATH=./transcriptions.db
TRANSCRIPTION_BASE_PATH=./transcription_data
INPUT_RECORDINGS_PATH=...                  # legacy batch API only
```

If users browse the dashboard from another machine, set `RECORDER_PUBLIC_URL`
to a hostname/IP they can reach (video is streamed directly from the recorder).

## Transliteration service setup (one-time)

```bash
cd translit_service && ./setup.sh    # own venv — fairseq is incompatible with the NeMo stack
.venv/bin/python app.py              # first start downloads the IndicXlit model
```

## ByT5 correction service setup (one-time)

```bash
cd byt5_correction_service && ./setup.sh   # own venv — transformers 4.47 conflicts with NeMo 1.23
./run.sh                                   # model is local at Models/byt5-asr-correction
```

Defaults to CPU (`BYT5_DEVICE=cpu`); set `BYT5_DEVICE=cuda` (and install a CUDA
torch wheel) if the added per-slot lag matters. The service is optional — if
it is down, ingest simply skips correction and matches the original text.

## Notes / limitations

- Indic languages need their `.nemo` IndicConformer model in `./Models/`.
  **English** channels are transcribed by the separate Parakeet service
  (`english_asr_service/`, port 5006, own venv — the NeMo 2.x checkpoints
  can't load in the AI4Bharat-forked NeMo 1.23 this venv is pinned to).
  One-time: `english_asr_service/setup.sh`, then `english_asr_service/run.sh`.
  English keyword *matching* is not wired yet: keywords currently generate
  Indic-script variants only, so English transcripts are searchable but do
  not raise alerts until an english variant bucket is added.
- Alerts trail live air by roughly one recorder slot length (recorder setting
  `slot_length_sec`, currently 300 s) plus transcription time.
- "All spelling variations" = top-k IndicXlit candidates per language
  (`TRANSLIT_TOPK`), not an exhaustive list.
- Keyword entry practice (from the 30-keyword recall audit):
  - Names/loanwords with two plausible English spellings should be grouped:
    add the second romanization as a **related term** under the keyword
    (Settings → Keywords → expand → "+ add related term"; "rupai" scores 100%
    in Tamil but 0% in Hindi, where the convention is "rupaye"; likewise
    Maken / Makan). Each related term gets its own transliterations; alerts
    and filters roll up to the parent keyword.
  - After adding a keyword, click **Find corpus spellings** in the expanded
    row: it fuzzy-searches all transcripts for near-miss words the generator
    missed (rupai → रूपए ×45) with segment counts — accept the real ones,
    dismiss the noise. The same suggestions appear under the Search page
    ("Also in transcripts"), where each click adds an OR'd search chip.
  - When a broadcast spelling the generator missed shows up (Hindi ASR writes
    Trump as ट्रमप), add it as a custom spelling on the keyword's variant list
    (Settings → Keywords → expand → "+ add spelling") — past broadcasts are
    re-matched automatically.
  - The generator handles spoken conventions automatically: `&` in acronyms
    (S&P → एसएंडपी), common English words the beam misses (of → ऑफ,
    oil → ऑयल — extend `WORD_FORMS` in translit_letters.py as new ones are
    measured), digits as spoken numbers (200 → दो सौ / टू हंड्रेड), and
    auto-initialisms for 3+-word names (Memorandum of Understanding → एमओयू,
    Reserve Bank of India → आरबीआई).
  - A multi-word keyword only matches the full phrase. If broadcasts often
    say just one word of it ("क्रूड" alone for Crude Oil), add that word as a
    related term — deliberately, since single words carry more noise.
  - Transliteration is not translation: "varsham" (rain) will never catch the
    native Hindi synonym बारिश — monitor concepts per language.
  - "Whole word" on a keyword stops prefix collisions ("part" without पार्टी)
    but also stops suffixed forms (मोदीजी) — leave it off for names.
- Matching runs three tiers (matcher.py); the first that hits sets the
  alert's `match_type`:
  1. **exact** — substring with a left word-boundary rule; variants of ≥5
     letters also match across spaces (ASR splits compounds: दहशत गर्दी).
  2. **phonetic** — the same search in a normalized space (nukta, ऑ/ओ,
     vowel length) so ASR's free vowel swaps still match (एम ओ यु ~ एम ओ यू).
  3. **fuzzy** — Levenshtein against 1–5 token windows with a **length-scaled
     budget** (`_fuzzy_cap`: short keywords d1 → long multi-word ones up to
     d4), so garbles several edits out still match (S&P's on-air एसएनपी is
     d4 from एसएंडपी; कांस्पिरेंसी थ्यूरी, full-form एमओयू). Guards keep it
     ~99% clean at d1 and ~80% at d≥2: top beam ranks + ≥6cp anchors +
     first-letter match + exact-beats-fuzzy, and at d≥2 also a relative-
     length gap and an all-common-corpus-word reject. Fuzzy alerts show an
     **≈** badge — treat as review-worthy, not certain. Residual d≥2 junk is
     acronym collisions no string metric can separate (IARC vs IRGC — add
     the other as its own keyword to suppress via exact-beats-fuzzy). Env
     knobs: `MATCHER_FUZZY[_MAX_DIST|_MAX_RANK|_MIN_LEN|_LEN_DIFF|_FREQ]`,
     `MATCHER_FUZZY=0` to disable the tier.
- **ASR correction + dual matching (Hindi):** finished Hindi segments are
  sent to the ByT5 correction service (`byt5_correction_service/`, port 5007),
  which rewrites garbled ASR toward canonical text; the corrected copy is
  stored in `segments.corrected_text` (the raw ASR stays in `segments.text`,
  never overwritten) and every segment is matched against **both**. Hits are
  merged per keyword by tier (exact < phonetic < fuzzy; original wins ties)
  and the alert records `match_source` = `original` | `corrected`.
  - **Strictly additive:** because the original is always matched too, a bad
    rewrite can never drop an existing alert — correction can only *add*
    catches (e.g. a garble ByT5 cleans up now matches exact instead of fuzzy).
  - **Hindi only:** the byte-level ByT5 rewrites other Indic scripts toward
    Devanagari, so Kannada/Tamil/Telugu are never corrected (`corrected_text`
    stays NULL) and match the original exactly as before.
  - **Revertible:** each changed word is logged in `segment_corrections`
    (original→corrected + word/char position), and the verbatim original is
    always retained. Corrected-source alerts show a `✎` tag and the corrected
    line in the alert row; the Transcripts page has a per-segment ✎ toggle.
  - Disable with `CORRECTION_ENABLED=0`; tune the service with `BYT5_DEVICE`.
- **Fuzzy de-dup:** once a fuzzy alert fires for a keyword on a channel,
  further *fuzzy* alerts for that same keyword on that channel are suppressed
  for `MATCHER_FUZZY_DEDUP_SEC` (default 180 s) so a recurring garble doesn't
  spam the list. Exact/phonetic alerts are never de-duped; `0` disables.
- A residual known gap: a generated variant that is a prefix of a longer
  unrelated word matches at word start (मोडि inside मोडिफिकेशन) — remove
  such a variant from the chip list if it turns noisy.
- Source failover (primary/backup stream URLs) is a recorder-side feature and
  is not implemented yet.
