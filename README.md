# Broadcast Transcription & Keyword-Monitoring Dashboard

Continuous transcription of TV channels recorded by
[`ffmpeg_recorder_v2`](../ffmpeg_2/ffmpeg_recorder_v2), with keyword alerts,
on-demand search and video playback seeked to the matched moment.

## Components

| Component | Port | Venv | Start |
|---|---|---|---|
| Recorder (`ffmpeg_recorder_v2`) | 5005 | `recorder` | `python app.py` (its repo) |
| Transliteration service | 5004 | `translit_service/.venv`, or `~/.pyenv/versions/translit` | `translit_service/app.py` (run from the repo root) |
| English ASR service (Parakeet) | 5006 | `english_asr_service/.venv` | `english_asr_service/run.sh` |
| ByT5 correction service (Hindi) | 5007 | `byt5_correction_service/.venv` | `byt5_correction_service/run.sh` |
| Dashboard + transcription engine (this repo) | 5003 | `hindi_transcription` (pyenv) | `./run_dashboard.sh` |

### Starting everything: `./run_all.sh`

One command brings the whole stack up instead of starting each service by
hand. It is **idempotent** — a service already answering its health check is
left strictly alone, never restarted — so it is safe to run while
transcription is in flight.

```bash
./run_all.sh            # start everything that can start, then wait for health
./run_all.sh status     # health table (+ GPU use), starts nothing
./run_all.sh stop       # stop the local services
./run_all.sh restart
./run_all.sh logs       # tail every service log at once
./run_all.sh reap       # kill worker processes orphaned by an earlier run
./run_all.sh setup      # create whichever per-service venvs are missing
./run_all.sh start translit dashboard    # only these
```

The dashboard is started through `run_dashboard.sh`, so all the worker /
governor / fuzzy-matcher tuning stays in that one file. The recorder is a
different repo (usually another box, `RECORDER_BASE_URL`) — it is health-checked
and reported, never started here.

Two services start only on demand, and `status` says why when they don't:

- **English ASR** is skipped while no channel has `language=english` **and**
  `enabled=1`, since Parakeet takes a share of the contended 12 GB card for
  nothing. Force it with `./run_all.sh start english`.
- **ByT5 correction** is skipped unless the checkpoint exists at
  `Models/byt5-asr-correction`. Ingest already treats it as optional.

Each service is launched under `setsid`, so `stop` takes down the whole process
group — which is what reaps the NeMo worker pool. Workers left behind by a
dashboard killed some other way are reparented to init, hold ~0.9 GB of RAM
each and bind no port, so nothing else finds them; since the governor throttles
on free RAM (`ASR_RAM_FLOOR_MIB`), a few stale runs' worth quietly shrinks the
next run's pool. `status` warns when any exist and `reap` clears them.

Open **http://localhost:5003/** for the dashboard (Alerts · Search ·
Transcripts · **Queue** · Settings). The legacy batch API (`/transcribe`,
`/status/...`, `/jobs`, …, documented in `instructions.html`) still works
unchanged, but is **deprecated** in favour of queue jobs — it reads the SMB
mount and writes `.txt` + a JSON blob, so its output is not searchable,
alertable or playable. Its responses now carry `"deprecated": true`.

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
4. **Queue page** (`/queue`): transcribe any channels × dates × hours on
   demand. Pick them and submit; the request is resolved against the recorder
   (only finished recordings are offerable) and each matching hour is queued as
   a slot — the *same* `slots` table continuous ingest uses, so both share one
   dispatcher and never fight over the worker pool. Explicit jobs outrank the
   rolling backfill. The page shows live progress, **elapsed time and realtime
   factor per hour and a total when the job finishes**, plus an engine strip
   (workers busy, GPU, RAM, load) so overload is visible at a glance.
   Already-transcribed hours are skipped by default, or re-done on request.
5. **Alerts page**: filterable (date/keywords/channels/severity/status) table;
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
INGEST_MAX_INFLIGHT=0                      # 0 = governor decides; >0 = hard cap
TRANSCRIPTION_DB_PATH=./transcriptions.db
TRANSCRIPTION_BASE_PATH=./transcription_data
INPUT_RECORDINGS_PATH=...                  # legacy batch API only
```

### Throughput and load control

```
TRANSCRIPTION_WORKERS=4      # requested; lowered at startup to what VRAM fits
ASR_FEED=mem                 # mem = feed samples directly; file = wav per chunk
ASR_BATCH=4                  # chunks per model.transcribe call
ASR_TARGET_UTIL=1.0          # fraction of workers kept busy (1.0 = all of them)
ASR_CHUNK_SEC=20             # decode window
ASR_OVERLAP_SEC=5            # window overlap; smaller = fewer chunks = faster,
                             # at the cost of context for boundary stitching
ASR_VRAM_RESERVE_MIB=1536    # held back when sizing the pool
ASR_WORKER_VRAM_MIB=2048     # per-worker model footprint used in that sum
ASR_BATCH_VRAM_MIB=128       # extra VRAM per batch item
ASR_VRAM_FLOOR_MIB=1536      # runtime circuit breakers -> shrink concurrency
ASR_RAM_FLOOR_MIB=8192
ASR_LOAD_CEIL=0.85           # 1-min loadavg / cores
ASR_DISK_FLOOR_GIB=20
ASR_GROW_TICKS=3             # consecutive calm 5s ticks before growing back
ASR_FETCH_THREADS=2          # slot downloads, overlapped with GPU work
ASR_POST_THREADS=2           # correction + keyword matching, off the pool thread
ASR_SPOOL_TTL_SEC=7200       # stale spool audio reaped after this
```

**Worker count is what bounds VRAM, not concurrency.** Every pool worker loads
its own copy of the model on first use and holds it for the process lifetime,
so the governor sizes the pool at startup — `(VRAM - reserve) / per-worker` —
and logs the arithmetic. Its runtime checks then throttle *in-flight work*,
which absorbs stalls and protects CPU/RAM/disk, but cannot give VRAM back; that
is a deliberate limitation, not an oversight.

On a 12 GB card at batch 4 this yields 4 workers with 3 kept busy. Measured on
one RTX 3060: **~47× realtime before, ~70× after** (3 one-hour slots in 154 s).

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

The checkpoint is **not** downloaded by `setup.sh` and is not in this repo. It
is `cazzz307/BYT5-SMALL-IndicVoice-W2V-IC-byt5small` on the Hub — a ByT5-small
fine-tuned for Indic post-ASR error correction on IndicVoices, using IndicConformer
(IC) and Wav2Vec2 (W2V) hypotheses. IC is the ASR this pipeline runs, so the
correction is trained on the same error distribution we produce.

That repo is **gated (manual approval)** — as are all ~57 of the author's
sibling checkpoints, and there is no public alternative on the Hub. Request
access on the model page first, then:

```bash
HF_TOKEN=$(cat ~/.cache/huggingface/token) byt5_correction_service/.venv/bin/hf \
  download cazzz307/BYT5-SMALL-IndicVoice-W2V-IC-byt5small \
  --local-dir Models/byt5-asr-correction
```

It takes raw hypothesis text in and returns corrected text — no task prefix,
which is what `app.py` assumes. In practice it does orthographic normalisation
(nuqta restoration `तेजी`→`तेज़ी`, acronym spacing `जीपीटी`→`जी पी टी`,
spelling `पांच`→`पाँच`) rather than semantic rewriting.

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
