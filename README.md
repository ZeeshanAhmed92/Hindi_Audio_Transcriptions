# Broadcast Transcription & Keyword-Monitoring Dashboard

Continuous transcription of TV channels recorded by
[`ffmpeg_recorder_v2`](../ffmpeg_2/ffmpeg_recorder_v2), with keyword alerts,
on-demand search and video playback seeked to the matched moment.

## Components

| Component | Port | Venv | Start |
|---|---|---|---|
| Recorder (`ffmpeg_recorder_v2`) | 5005 | `recorder` | `python app.py` (its repo) |
| Transliteration service | 5004 | `translit_service/.venv` | `translit_service/.venv/bin/python translit_service/app.py` |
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

## Notes / limitations

- Only languages with a `.nemo` model in `./Models/` can be transcribed
  (currently Hindi on this machine; drop in the Kannada/Tamil/Telugu
  IndicConformer models to enable the rest).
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
  - Transliteration is not translation: "varsham" (rain) will never catch the
    native Hindi synonym बारिश — monitor concepts per language.
  - "Whole word" on a keyword stops prefix collisions ("part" without पार्टी)
    but also stops suffixed forms (मोदीजी) — leave it off for names.
- Matching is substring-based with a word-boundary rule on the left edge;
  variants of ≥5 letters also match across spaces (ASR splits compounds:
  दहशत गर्दी). A residual known gap: a generated variant that is a prefix of a
  longer unrelated word matches at word start (मोडि inside मोडिफिकेशन) —
  remove such a variant from the chip list if it turns noisy.
- Source failover (primary/backup stream URLs) is a recorder-side feature and
  is not implemented yet.
