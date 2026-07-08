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
- Source failover (primary/backup stream URLs) is a recorder-side feature and
  is not implemented yet.
