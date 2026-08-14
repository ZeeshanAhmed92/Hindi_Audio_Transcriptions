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
   at search time and does FTS/substring search across all transcripts. Each
   result lists the words it actually matched with their **roman reading**
   beside them (मोदी · modi), so an operator who does not read the script can
   still tell what a hit says — see below. Search is **case-insensitive**: a
   term resolves through every case it could have been typed in, so `ndf`,
   `NDF` and `Ndf` return the same rows.
6. **Reports page** (`/reports`): ASR writes names and code-switched English
   phonetically and often gets them wrong. Send a range of transcripts to a
   paid LLM, review what it flags, and bank the spellings you approve so the
   same mistake is fixed for free from then on — see below.

## Name corrections and the word bank (`/reports`)

A three-step loop, deliberately split so the paid model is only ever asked a
question once and never changes a transcript on its own:

1. **Review (paid, on demand).** Pick channels, an air-time range and a
   language, and hit *Send for review*. `llm_review.py` batches the segments to
   the configured model, which returns each segment with only its misspelled
   names fixed;
   `correct.diff_words` turns that into wrong→right pairs. Segments that have
   been reviewed once are recorded in `llm_reviewed` and never re-sent, so
   re-running an overlapping range costs nothing. One job runs at a time, and
   it can be cancelled between batches. Nothing here touches a transcript.
2. **Approve (manual).** Findings are listed grouped by pair — channel, chunk,
   date/time, the sentence, wrong word, right word — with ✓ / ✕ per row and
   *Approve all pending* per pair. Approving rewrites `segments.text` and the
   FTS index so search finds the corrected name, snapshots the original
   sentence in the finding for revert, and adds the pair to the **word bank**.
   This is the *only* way a pair enters the bank: there is exactly one
   `INSERT INTO word_bank` in the codebase and it sits inside `apply_finding`.
3. **Replay (free, forever).** Every enabled word-bank pair is applied to each
   newly transcribed slot inside `ingest._post_worker`, before keyword
   matching, so alerts see the corrected name. *Apply to past* runs the same
   pair over the whole archive on request — deliberately a button, not
   automatic, because a spelling that is wrong in one sentence can be a real
   word elsewhere. Every automatic replacement writes an audit row carrying
   the original text.

**All five languages** are supported — hindi, tamil, telugu, kannada and
english. A review job covers one language at a time, because the prompt names
that language and its script (`llm_correct.LANGUAGE_SCRIPTS`); the page offers
only the languages that actually have transcripts and shows how many segments
are still unreviewed for each, so the size of the bill is visible before you
start. Word-bank pairs are language-scoped too, so a Tamil spelling can never
fire on a Hindi transcript.

Because broadcasts code-switch, the prompt explicitly tells the model that an
English name written phonetically in the native script (`Reliance` →
`रिलायंस`) is *correct as it stands*, and that a fix must be written in the
same script. Otherwise a model asked to "correct names in Hindi" happily
transliterates them back into Latin.

### The word bank has its own page (`/wordbank`)

A review job is a batch of suggestions you work through once; the bank is
standing configuration that keeps rewriting every new transcript until someone
turns it off. They belong on different pages. `/wordbank` lists every approved
pair with its language, roman reading, how many times it has fired on new
transcripts and on past ones, and the same *Apply to past* / *Disable* /
*Remove* actions. Deleting a review job never touches it — `delete_job` only
writes to `name_findings`, `llm_reviewed` and `llm_review_jobs`, and
`word_bank.source_finding_id` has no foreign key, so no cascade can reach it
either.

### A correction shows the spelling it replaced

A corrected transcript reads जीशान where the ASR wrote जिशान and nothing says
so, which leaves an operator checking a clip against the audio unable to tell
a correction from a mistranscription. So every display of a corrected segment
carries the original in brackets:

```
...रिपोर्टर जीशान (जिशान) ने बताया...
```

**The brackets are stored, not painted on.** `wordbank.replace_word_keeping`
writes them into `segments.text`, so the FTS index carries both spellings and
**a search for either one finds the segment** — an operator who remembers the
broadcast saying "Ziishan" types that and gets the clip, and so does one who
types the right name. The tokenizer's `categories 'L* N* Co Mn Mc'` makes the
brackets separators, so the two spellings are separate tokens rather than one
odd one.

Storing it costs three things, all handled:

- **Nesting.** Re-running a sweep would otherwise bracket its own bracket
  (जीशान (जीशान (जिशान))) — `wrong` sits between `(` and `)`, neither of which
  is a word character, so it is a perfectly good whole-word match. Markers the
  pair already wrote are masked out before the search runs, which makes every
  replacement idempotent; *Apply to past* is safe to click twice.
- **The verbatim record.** `segments.text` is no longer exactly what the ASR
  emitted. `name_findings.original_text` is, on every replacement, which is
  what makes a sweep reversible.
- **Readers that need prose.** The LLM review strips the markers back out
  (`llm_review._as_prose`) or it spends the batch correcting a bracket it was
  never meant to see.

Both kinds of replacement are covered, because both write an audit row with
`status='applied'`: the ones approved by hand and the ones the bank replays
unattended (`wordbank.record_finding`). `corrections.py` survives as the
display-time fallback for anything whose stored text does not already carry its
marker, and is a no-op the moment it does.

Segments corrected **before** the marker existed cannot be reached by *Apply to
past* — retro searches for a word it has already removed. They are migrated
once, from the audit trail, by:

```bash
python wordbank.py backfill        # idempotent
```

Keyword matching now sees the misspelling as well as the fix. That is additive
(`UNIQUE(segment_id, keyword_id)` still allows one alert per keyword per
segment) and it is the point: a keyword that only ever matched the ASR's
spelling keeps matching it.

### Names only — and what that excludes

The review proposes **one** kind of edit: a misspelled proper noun. A company,
brand, person, party, place or product — something that *names* one specific
thing. Ordinary vocabulary is out of scope however oddly the ASR spelled it,
and that includes every English word a broadcast code-switches into: *majority,
actual, announce, underlying, intelligence, important, impact, idea, user*.

This is a deliberate narrowing. The prompt used to ask for misspelled English
words as a second category, and it swamped the thing the page is for — one
219-segment job returned 233 findings of which 136 were ordinary words and 28
were names. Those words are not errors; they are how the ASR writes a
code-switched word, and restyling the archive's English spelling is a
different project from getting company names right.

It is enforced in three places, not just requested:

- `llm_correct.ENTITY_TYPES` is `("proper_noun",)`, and it is the JSON-schema
  enum every provider is held to — so `english_word` cannot come back over
  the wire at all.
- `_pairs_for` drops any pair the model did not itself report as a name,
  which also catches an edit smuggled in beside a declared one.
- The findings table defaults to **Names only**. Findings from earlier jobs
  are still in the database and still reachable through *All types*; nothing
  was deleted.

Replacements are **whole-word only** (`wordbank.replace_word`), so banking
`शा → शाह` never rewrites `शाहरुख`. Guardrails in `llm_correct._pairs_for`
drop any "correction" that rewrites the sentence rather than spot-fixing a
name: word count must be preserved, sentence similarity ≥ 0.85, no insertions
or deletions, at most 5 changed words per segment, and — per pair — the two
words must sound at least `LLM_MIN_PAIR_SIMILARITY` (40%) alike on
`matcher.phon` forms.

That last one is what stops a "name correction" that is really a guess at what
the anchor meant: सिर्फ ("only") → ज़ी scores 29 and is dropped, while every
genuine fix in the same job scored 50 or more (बिस्ले → बिज़नेस, ग्रोलटो →
ग्लोबट्रॉटर, सबी → एसबीआई). There is no clean cut higher than that — सिटी → टी
at 67 is junk and डावर → डाबर at 75 is real, and only a human can tell those
apart, which is what step 2 is for.

### The word being corrected has to be wrong in the first place

The failure that survives every rule above is the model deciding that a
perfectly ordinary word is a garbled brand. A second review produced जी (the
honorific "ji") → ज़ी (Zee), सिंह (Singh) → सिंघवी, लॉस ("loss") → लॉज,
बॉस ("boss") → बॉश (Bosch). Each is a correctly transcribed word, each was
labelled a proper noun, and each — approved into the word bank — becomes a
**global find-and-replace on a real word**, running unattended on every future
transcript. जी alone appears in 10,270 Hindi segments.

So `_is_real_word` asks the corpus instead of the model: a word that already
appears in a meaningful share of that language's segments is a word, not an
ASR garble, and cannot be "corrected" into a name. Measured on Hindi, the two
classes separate with an empty band between them:

| | segments | share |
|---|---|---|
| real garbles (ऑटोकॉम, नेट्रैक्ट, डावर, निपट, सेवी, महेंद्र) | 0 – 23 | ≤ 0.020% |
| ordinary words (बॉस, मृत्यु, जीबी, लॉ, लॉस, मेरा, सिंह, जी) | 61 – 10,270 | ≥ 0.052% |

`LLM_REAL_WORD_RATE` (0.035%) sits in that band. It is a **rate**, not a
count, plus a floor (`LLM_REAL_WORD_MIN_SEGMENTS`) for archives too small to
judge — the languages here differ by orders of magnitude (111,360 Hindi
segments against 6,581 Gujarati and 137 English), and a flat count tuned on
one would be meaningless on another. A language with no corpus yet makes the
guard abstain rather than guess.

Nothing about this is per-language: no word lists, no dictionaries, no
examples in any script. Each language is judged against its own transcripts,
and adding a language needs no code change here.

The cost is a name the ASR garbles the *same way* often enough to look like a
word. That is the right trade — a missed correction is one row on a report,
while a bad word-bank pair silently rewrites the archive and cannot be undone
from the UI.

Every text rewrite — approve, ingest replay, retro sweep — goes through
`wordbank.replace_in_segment`. `segments_fts` is an external-content FTS5
table with no triggers, so an `UPDATE` that doesn't hand FTS the *old* text
first leaves the old spelling permanently MATCH-able and corrupts the index.
One helper means that discipline can't drift between the three callers; don't
add a fourth that writes `segments.text` directly.

**Configure it** in a `.env` file next to `run_all.sh` (gitignored; both
launcher scripts source it). Copy `.env.example`:

```
LLM_PROVIDER=anthropic          # anthropic | openai | gemini
LLM_MODEL=claude-opus-5         # openai: gpt-5.1  ·  gemini: gemini-2.5-pro
LLM_API_KEY=sk-...
```

The Reports page says which model it will use, or exactly which variable is
missing, before you can start a job. Switching provider is the two env vars —
`llm_correct.py` speaks all three wire formats over plain `requests` (no
vendor SDKs, which would drag conflicting deps into the NeMo venv) and asks
each for schema-constrained JSON.

## Environment variables (defaults)

```
RECORDER_BASE_URL=http://127.0.0.1:5005    # server-to-server recorder API
RECORDER_PUBLIC_URL=<RECORDER_BASE_URL>    # browser-reachable base for video URLs
TRANSLIT_SERVICE_URL=http://127.0.0.1:5004
TRANSLIT_TOPK=8
ROMANIZE_TOPK=4                            # native -> roman readings per word
ROMANIZE_MIN_SCORE=90                      # drop readings that don't map back (0 = off)
ROMANIZE_TIMEOUT=120                       # covers the lazy first-call model load
TRANSLATE_VARIANTS=0                       # 1 = also expand keywords by MEANING
TRANSLATE_SERVICE_URL=http://127.0.0.1:5008
TRANSLATE_DEVICE=                          # blank = cuda if the card has room, else cpu
TRANSLATE_MIN_FREE_MIB=3500                # below this much free VRAM, use the CPU
MATCHER_FUZZY_DEDUP_SEC=180                # per channel+keyword fuzzy de-dup
LLM_PROVIDER=anthropic                     # /reports name review: anthropic|openai|gemini
LLM_MODEL=claude-opus-5                    # put these three in .env, not here
LLM_API_KEY=                               # unset = the Reports page says so and refuses
LLM_BATCH_SEGMENTS=20                      # segments per API call
LLM_MIN_PAIR_SIMILARITY=40                 # % phonetic floor for one wrong->right pair
LLM_REAL_WORD_RATE=0.00035                 # a word in this share of a language's
LLM_REAL_WORD_MIN_SEGMENTS=20              # segments is a word, not a garble
LLM_EFFORT=low                             # anthropic only: low|medium|high|xhigh|max
LLM_COST_IN_PER_MTOK=0                     # optional, per-job cost display only
LLM_COST_OUT_PER_MTOK=0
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

### Roman readings (native script → English letters)

The same service runs IndicXlit **backwards** on `/romanize`, and
`romanize.py` wraps it for the dashboard:

| Page | What is glossed |
|---|---|
| Search | the words each result actually matched — मोदी · modi, शेयर · share |
| Reports | every finding's wrong/right word, and each word-bank pair |

It is a second, separate checkpoint (~120 MB, downloaded on the **first**
`/romanize` call, not at startup) — so a box that never opens those pages
never pays for it, and the first gloss of a session takes a few seconds
longer than the rest. Readings are cached per word in both the dashboard and
the browser tab; the pages fill them in asynchronously and never block a
table on the model.

This direction returns real English spellings where the model knows one
(कांग्रेस → congress, अमेरिका → america) and a phonetic reading otherwise
(सरकार → sarkaar). With the service down it falls back to
`indic_transliteration`, which is a mechanical letter-for-letter reading
(कांग्रेस → kangres) — still legible, visibly not a spelling.

**A spelled-out initialism is read directly, not guessed.** एन डी एफ (and the
closed-up एनडीएफ) is not a word — it is letter names — so it reads back as
**NDF** by inverting the same letter table used to spell it. No model, no
threshold, exact. The beam cannot do this: asked to romanize एन it answers
"ainn", and the check below then rejects even that. Two letters minimum, so a
lone जी stays the honorific "ji" rather than becoming the letter G.

**Only readings ≥ `ROMANIZE_MIN_SCORE` (90%) are shown.** "Close to the Hindi
word" is not measurable between scripts, so each candidate reading is
transliterated **back** with the en→indic model and compared in the source
script, where it means something: `congress` → कांग्रेस scores 100 against
कांग्रेस though the two strings share no characters. What this cuts is the
beam's confident near-misses — अंडरलाइंग → *underline* (88.9, a real English
word and the wrong one), ट्रम्प → *trumph* (83), मोदी → *modhi* (75). Measured
over this archive's names every *best* reading scored 94.7–100, so the cut
costs nothing real; a word with no reading that clears the bar shows its
native spelling alone.

Below six characters the percentage stops meaning anything — one extra
character in a two-character word is a 20–30% penalty, so एफ had *no*
candidate that could clear 90 even though every one of them was a single edit
away, and the whole phrase went blank with it. Short sources are therefore
judged on edit distance instead (`SHORT_WORD_LEN`), the same allowance
`search_resolve.SHORT_TOKEN_LEN` makes for the same reason. Verification costs one extra model call per candidate,
which is why both the service and the dashboard cache per word.

Two spellings that differ only in a mark the reading cannot carry (कनोड़िया
vs कनोडिया — a nukta) gloss identically, which is a fact about the pair, not
a bug: the Reports group header states such a reading once rather than twice
so the pair does not read as a change to nothing.

## One-token word splits (`penthouse` → पेंट हाउस)

IndicXlit cannot emit a space. Asked for `penthouse` it returns पेंटहाउस at
every beam depth and never पेंट हाउस — but the corpus writes the split form
almost exclusively:

| spelling | segments |
|---|---|
| पेंट / हाउस | 236 / 2,500 |
| पेंटहाउस | **2** |

So a single typed token is now also offered to the beam as a *phrase*. The
reverse direction already worked — a two-token input cross-combines and then
re-spaces its top hits, so `pent house` has always yielded पेंटहाउस as well.
Only one-token → split was missing.

Nothing in this knows the word "penthouse". Splits are generated positionally
(every split point leaving ≥3 characters a side, words ≥6 characters only) and
*ranked* by how many halves are real English words, with `/usr/share/dict/`
used only to rank, never to gate — "moneycontrol" and every brand a broadcast
says are absent from that list, and gating on it would refuse to split exactly
the compounds worth splitting. Whatever the corpus does not contain then dies
at the vocabulary probe.

Measured on Hindi, best single-variant reach:

| query | best split found | segments |
|---|---|---|
| blackboard | ब्लैक बोर्ड | 1,120 |
| rajnath | राज नाथ | 660 |
| whatsapp | व्हाट्स एप | 307 |
| penthouse | पेंट हाउस | 236 |
| modi, HFCL | *(unchanged — too short / acronym)* | — |

`penthouse` goes from 1 in-corpus variant to 17, and now finds *more* than
`pent house` does, since it generates the joined spellings as well as the
split ones. The cost is a wrong split that happens to be real words —
`kanodia` → कानो दिया, 24 junk segments — which lands in the distant band
rather than the top of the page.

Two splits are tried, not four: each costs two beam decodes per language
across 22 languages, so the extra two are ~8 s of first-search latency for
candidates the ranking already judged worse. A term is decoded once ever and
then served from `translit_cache`.

**`transliterate.GEN` is the cache generation.** The durable cache keys on the
CLIENT's params, which cannot see a service-side change — so a change to what
the service generates for an unchanged request must bump `GEN`, or every
already-cached term serves the old variant set forever while new terms get the
new one.

## Translation variants (`TRANSLATE_VARIANTS=1`, off by default)

A keyword is expanded into two independent kinds of variant, merged in
`transliterate.variants_for` and never chained:

| source | question it answers | example |
|---|---|---|
| IndicXlit `:5004` | how does this word **sound** in this script? | prime minister → प्राइम मिनिस्टर |
| IndicTrans2 `:5008` | what is this word **called** in this language? | prime minister → प्रधानमंत्री |

Search has only ever had the first, so it finds the anchor who code-switched
to English and misses the anchor who used the native word. Transliterated
spellings keep their beam order at the front; translations are appended, so
turning this on can only lengthen a variant list, never reorder it.

**Do not chain the two.** `/transliterate` has a Latin input vocabulary, so a
translated (already-native) word handed back to it returns *unchanged* for its
own script and empty for the other 21 — HTTP 200, no error, silently useless.

### What it is worth, measured

`tools/score_translate_variants.py` scores added variants against the corpus
vocabulary — not "is this a good translation" but "does the corpus contain
it", which is the only thing search cares about. Over six languages:

| query class | variants added | in corpus | segments reached | precision |
|---|---|---|---|---|
| concept phrase | 83 | 18 | **18,406** | **21.7%** |
| proper noun | 12 | 3 | 223 | 25.0% |
| *(transliteration baseline)* | 2,491 | 164 | 41,562 | 6.6% |

Two things follow, and they point in opposite directions:

- **Concept phrases are the win.** +18,406 segments of reach at *3.3x the
  baseline's precision* — these are not speculative spellings, they are the
  word the broadcast actually used.
- **Proper nouns gain nothing.** `modi`, `trump`, `rajnath`, `kanodia`,
  `adani` added **zero** variants — the translation is a transliteration the
  beam already produced, and dedupes away. Every keyword currently in the
  database is of this class, so enabling this changes nothing for them.

The one real risk is a brand name that is also a common noun: `reliance` →
Hindi निर्भरता ("dependence"), which exists in the corpus (223 segments) and
has nothing to do with the company. Junk that lands *in* the vocabulary is the
only junk that costs anything — a translation of a word no anchor said simply
fails the probe and disappears.

### Running it

`./run_all.sh start translate`, or `translate_service/app.py` under a venv with
`transformers<4.47` (IndicTrans2's bundled modeling code uses the old tuple
`past_key_values` API and dies inside `generate()` on 4.5x+). All 22 languages
in ~5 s per keyword, then cached forever in `translit_cache` under the model
name — including Dogri, Santali and Sindhi, which IndicXlit has no model for
and which therefore have no other roman-query path.

The service defaults to the GPU only when at least `TRANSLATE_MIN_FREE_MIB` is
free, otherwise CPU: the card is shared with the ASR worker pool, and taking
its last 2 GB to save four seconds on a once-per-keyword lookup would trade an
outage for nothing.

## Automatic ASR correction: evaluated and not shipped (removed 2026-08-13)

An inline ByT5 correction service once sat between ASR and matching. It is
gone — code, service and docs — and this note exists so the experiment is not
repeated by accident.

The checkpoint was `cazzz307/BYT5-SMALL-IndicVoice-W2V-IC-byt5small`, a
ByT5-small fine-tuned for Indic post-ASR correction on IndicVoices using
IndicConformer and Wav2Vec2 hypotheses — trained, in other words, on the same
error distribution this pipeline produces. It was the strongest available fit.

Measured on this corpus it did orthographic normalisation only: nuqta
restoration (`तेजी`→`तेज़ी`), acronym spacing (`जीपीटी`→`जी पी टी`), spelling
(`पांच`→`पाँच`). It fixed **no actual garbles**, which was the thing worth
fixing. It also never ran in production: at removal, 0 of 787,101 segments had
`corrected_text` set and `segment_corrections` was empty.

The general lesson holds for any text-only corrector, LLMs included: the audio
is the only evidence of what was said, so a text model can only replace an
unlikely-but-correct token (a name, a brand, an acronym) with a likelier wrong
one. That is why the strategy here is to **search around** garbles — the
exact/phonetic/fuzzy tiers — rather than rewrite them, and why the one
sanctioned correction path (`/reports`) is proper-nouns-only and
human-approved.

## Postgres (the database, since 2026-08-11)

Postgres is the only database. `./run_dashboard.sh` is the only command needed
— it starts the cluster first, and refuses to start the app if the database
does not come up.

The direct reason for moving: under four concurrent ASR workers SQLite was
raising `database is locked` on the ingest and `/api/dash/channels` paths.
That failure class does not exist here.

**SQLite is gone.** No module imports `sqlite3`; there is no `DB_BACKEND`
switch and no second code path. The retired files are compressed in
`~/sqlite_archive/` (see the README there) and are history, not a fallback —
everything ingested since 2026-08-11 10:11 exists only in Postgres.

Before retiring it, the copy was verified rather than assumed: every SQLite row
present in Postgres, and all 498,591 shared segment texts byte-for-byte
identical. The 131 that differ belong to one slot deliberately re-transcribed
during the cutover test, so it has new ids and new text.

```bash
./run_dashboard.sh                  # starts postgres, then the app on :5003
./scripts/pg_setup.sh status        # up? how big?
./scripts/pg_backup.sh              # manual dump (nightly one runs at 03:15)
```

`scripts/pg_setup.sh start|stop|status|psql|reset|destroy` manages the cluster.
It lives in `$HOME/pg_hindi_test`, is owned by your unix user, and listens on
**5433** (the packaged system cluster keeps 5432).

### Operational notes

**It is not a systemd service.** Installing a unit needs root, which this box
does not grant passwordlessly. Two things start it instead — `run_dashboard.sh`
and an `@reboot` crontab entry — and both are deliberate. If you later have
root, a proper unit is better than either.

**Backups changed shape.** `cp transcriptions.db` is no longer a backup: a
Postgres data directory copied while the server runs is corrupt.
`scripts/pg_backup.sh` runs `pg_dump -Fc` (consistent while ingest writes,
~51 MB, ~12 s) nightly at 03:15 into `~/pg_backups`, keeping 7. They sit on the
**same disk as the database**, so copy them off the box to survive a drive
failure. Restore with `pg_restore`.

**Auth.** The unix socket is `trust` (admin scripts use it, so no password
lives in a shell script or crontab); TCP on loopback requires `scram-sha-256`.
The application password is in `.env`, which is gitignored. The server listens
on `127.0.0.1` only — do not widen that without revisiting `pg_hba.conf`.

**Re-running a slot must go through the queue** (`/queue` or
`POST /api/dash/jobs`), which purges the old segments first. Flipping
`slots.status` to `pending` by hand skips the purge and the
`ux_segments_slot_seg` unique index will reject the re-insert — that index is
the intended backstop, on both backends.

`scripts/pg_dashboard.py` remains for running a second, read-only dashboard on
another port (no worker pool, no ingest) alongside the real one.

### How the two backends stay honest

Queries are written once, in SQLite's dialect, and `pg_dialect.py` rewrites
them on the way to Postgres (`?`→`%s`, `LIKE`→`ILIKE`, `GROUP_CONCAT`→
`string_agg`, `datetime(…)`→`to_char(… + interval)`, `INSERT OR IGNORE`→
`ON CONFLICT DO NOTHING`, FTS5 `MATCH`→`tsv @@ to_tsquery`). That module's
docstring lists everything; anything not on the list is passed through and is
meant to fail loudly rather than be half-translated.

Two structural differences are real, not translated:

- **`segments_fts` becomes a GENERATED `tsvector` column** on `segments` with a
  GIN index. The FTS5 discipline of deleting the OLD text from the index before
  the row changes does not exist here — the engine maintains the column — so
  those statements are dropped on this backend.
- **`segments_vocab` becomes a materialized view** over `ts_stat`. fts5vocab is
  free; Postgres has no equivalent. `db.refresh_vocab()` rebuilds it, and
  `suggest.py` already tolerates a vocabulary up to `VOCAB_MIN_REFRESH_SEC` old.

Tokenization was matched to FTS5 rather than assumed. `to_tsvector('hindi_fts',
fts_norm(text))` reproduces `unicode61 remove_diacritics 2 categories 'L* N* Co
Mn Mc'`: case folded, **Latin** diacritics folded (`café`→`cafe`), **Indic**
combining marks preserved (`फ़ैसला` ≠ `फैसला` — the nukta is a token character
on both backends). `fts_norm` blanks ASCII punctuation first because Postgres'
parser is otherwise cleverer than FTS5's: it reads `americangreed.cnbc.com` as
one host token and `hyper-personalization` as one compound, which alone
accounted for 4,510 terms Postgres had and SQLite did not.

Measured after that fix: **99.93%** of the combined vocabulary is shared, and
85 of 86 sampled search expressions return **identical** segment sets. The
remainder is ASR fragments that open on a combining mark (`्के`), which SQLite
indexes as their own token and Postgres folds to the real word — the same class
`suggest.py` already discards.

One approximation is flagged rather than hidden: FTS5 `NEAR(a b, 3)` maps
exactly to tsquery distances for **two** phrases, but three or more fall back to
plain conjunction, which *widens* (same segment rather than within 3 tokens).
It affects only the bottom-ranked search band.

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
- **Case in search.** Case is meaningful to the transliterator and meaningless
  to whoever is typing: an ALL-CAPS token is read as an initialism and spelled
  with letter names (NDF -> एनडीएफ, एन डी एफ), a lowercase one goes through the
  beam as a word and comes back एनबीएफ — a plausible string that is in no
  transcript. `dashboard._roman_variant_map` therefore resolves both readings
  and ORs them. The second lookup is only made when a token could be an
  initialism at all (2-6 letters), so ordinary words still cost one call and
  share a cache entry across however they were capitalised.
- **Acronyms in every language.** Hand-written letter-name tables exist for
  four languages (`translit_letters.LETTER_NAMES`). For the rest the service
  derives them from the model — the letter names are transliterated, not
  translated, so `LETTER_SPELLINGS` ("en", "dee", "ef") is one table for all of
  them. Checked against the four hand-written tables: 96% of Hindi letter names
  and 75% overall come back in the top four candidates, the misses being
  vowel-length alternates that phon() folding already bridges. A language with
  a real table keeps it; this is only ever the fallback. Before it, an acronym
  search returned nothing at all for the other eighteen languages and the
  service logged a KeyError per language per query.
- **Searching by saved keyword is the fast path**, and the code short-circuits
  to prove it. Pick a keyword from the dropdown on Search and it searches the
  keyword **together with its sub-keywords**, with the parent's own spellings
  ranked above its sub-keywords'. `keyword_variants` was filled by
  `transliterate.variants_for` when the keyword was created, so this asks the
  transliteration service **nothing** — no beam, no readings, no fuzzy tier,
  no per-spelling probes. Two FTS queries, whatever the keyword count.

  Measured: **46 ms** for a group reaching 7,713 segments, against 4–8 s for a
  word nobody has searched before. It also works with `:5004` down — the
  cleanest demonstration that it touches neither service.

  One deliberate divergence, because keyword variants are **not** run through
  `_with_inflections` (that would scan the vocabulary once per spelling, and a
  group carries hundreds): keyword-mode Search finds मोदी but not मोदीजी, while
  Alerts, matching with `whole_word` off, finds both.

- **Search latency and how it scales.** Measured on 375,288 segments:

  | | cost | scales with |
  |---|---|---|
  | FTS match | 5–16 ms | index — flat |
  | match + rank + filter + paginate | **all in SQL**, 0.05–0.5 s | matches |
  | transliteration | 2.8–5.4 s **once ever**, then 0 | nothing — cached in SQLite |
  | readings, for ranking | 0.7–1.4 s once ever, then 0 | languages ranked (capped at 2) |
  | ~~inflected forms~~ | ~~0.9 s per search~~ → **0.02 s** | ~~variants × vocabulary~~ → bisect |
  | ~~vocabulary rebuild~~ | ~~9.3 s~~ → 0.85 s | ~~corpus~~ → vocabulary |

  **A term now costs the model once, ever.** `translit_cache` (SQLite) holds
  both directions' raw answers, so a dashboard restart no longer re-pays 2.8 s
  per term — previously the only cache was a per-process dict, and the service
  caches the forward direction not at all. What is stored is the RAW service
  response, not the post-processed variant list: pruning, stemming and
  conjunct-drop are *code*, and caching their output would serve stale
  spellings after every edit to those rules. The key is case-sensitive (`NDF`
  and `ndf` are different questions with different correct answers) and the
  params string carries topk and the verification floor, so changing a
  threshold makes old rows unreachable rather than wrong.

  Measured across a restart: **1.47 s → 0.0009 s** for the same readings.

  A dead service used to cost a 60 s timeout **per uncached term per request**,
  because the rule-based fallback is deliberately never cached. A 30 s circuit
  breaker turns that into **6 ms**.

  **Nothing but the page crosses into Python.** Matching, ranking, filtering,
  ordering and paging happen in one statement: each `(band, fts_expression)`
  pair becomes a `SELECT rowid, band FROM segments_fts WHERE MATCH`, UNION-ed
  and reduced by `MIN(band)` per segment — the same best-band-wins rule, moved
  to where the rows already are. Before this, every matching id was pulled into
  a Python set and re-serialised as JSON: 365 KB for one broad query at 375k
  segments, strictly linear, so at millions of rows it becomes megabytes built
  per request per page plus a sort over the whole match set to show ten rows.

  What remains on a first-ever search is **the model itself**: `/transliterate`
  measured directly, with no dashboard involved, takes 2.8–5.4 s for one novel
  term on a box also running GPU transcription. Everything after it is now
  ~0.1–0.5 s. Warm, keyword and repeat searches are 0.05–0.5 s.

  The vocabulary was the whole problem. It counted tokens over every segment in
  Python (96% of the 9.3 s) and was invalidated by `(COUNT, MAX(id))` — so
  every slot ingest wrote invalidated it, and with fifty channels it would
  rebuild continuously, under a lock every search waits on. Projected to three
  weeks × fifty channels (~8.9M segments) that is **11.6 minutes per rebuild**.

  It now reads the counts out of the FTS index (`segments_vocab`, an
  `fts5vocab` view), which FTS5 maintains as it writes and which already stores
  exactly "how many segments contain this term". Verified identical to the old
  builder — all 75,578 Hindi and 19,103 Gujarati tokens, same counts, zero
  differences — and it grows with the vocabulary (sub-linear) rather than the
  corpus. `VOCAB_MIN_REFRESH_SEC` bounds how often it may refresh at all.

  End to end, a cold search with no exact match went 12.7 s → 3.2 s, most of
  what remains being the one-off transliteration call.

- **Exact matches sort first, then looser ones; newest-first inside each
  group.** One term resolves to many spellings and they are not equally what
  was asked for. `ITR` reaches आईटीआर — the initialism — and also इत्र, an
  unrelated Hindi word (perfume) the beam proposes for the same letters.
  Ordered by air time alone the search was 33 आईटीआर segments *behind* 30 इत्र
  ones, because the perfume happened to be on air more recently.

  The test is a **round trip**: read each matched spelling back into English
  (`romanize.py`) and compare it with what was typed.

  | band | rule | for `ITR` |
  |---|---|---|
  | exact | the model's **top** reading is the query | आईटीआर, आई टी आर → "ITR" |
  | close | any reading is, or the top one is ≥ `SEARCH_CLOSE_MIN_SCORE` | इत्र "itra", इतर "itar" (85.7) |
  | distant | neither | ईटीआर "ETR", एटीआर "ATR" (66.7) |

  Reserving *exact* for the top reading is the whole discriminator: "itr" is
  the beam's **second** reading of इत्र and its **first** of आईटीआर. Admitting
  the rest of the beam at *close* is what keeps a real hit in another language
  off the bottom — Gujarati મોદી reads "modee" first and "modi" only later, and
  it is still Modi.

  Nothing here is per-language: it asks the transliterator the question the
  operator would ask. A native-script query skips the service entirely and
  compares `matcher.phon()` forms, so a pasted बाज़ार and the corpus's बाजार
  both rank exact while the inflected बाजारों drops a band. A term the corpus
  writes exactly one way is its own order and costs no model call at all.

  The reading that decides the order is the one already printed on the row
  under *Matched:*, so the ranking is visible rather than mysterious — and
  because air time only sorts *within* a group, the table labels the seam
  (`CLOSE SPELLINGS OF "ITR"`) where the dates would otherwise appear to jump
  backwards. With the service down nothing is ranked and the page falls back to
  newest-first.

- **Boolean queries: `AND` / `OR` / `NOT`, parentheses, `"quoted phrases"`.**
  Each Search chip is a full expression, and chips still OR together.

  ```
  Tech Mahindra                     one phrase — unchanged from before
  Tech Mahindra OR "Tech M"         either
  Tech Mahindra AND "CP Gurnani"    both, in the same segment
  reliance NOT jio                  reliance, minus the segments about jio
  ```

  Three rules, each answering a real failure. **Adjacent words glue into one
  phrase** — there is no implicit AND, so every search that worked before
  returns exactly what it returned before (verified: variant lists and FTS
  expressions are byte-identical for plain terms). **Operators must be
  UPPERCASE**, because broadcast Hindi code-switches constantly and thousands
  of segments contain the bare word "and"; `modi and sarkar` is a phrase.
  **Parsing is lenient when reading**, because the filter bar submits half-typed
  input on a 350 ms debounce — `tech AND` and `(modi OR` arrive as a matter of
  routine and resolve to `tech` and `modi` rather than erroring.

  `query_parse.py` is a hand-written recursive-descent parser holding no
  database handle: leaf expansion is injected, so the grammar is testable
  without a corpus. FTS5's `NOT` is a **binary infix** operator — `a AND NOT b`
  and a bare `NOT b` are syntax errors on SQLite 3.31.1 — so `to_fts` pushes
  every NOT down onto a leaf (De Morgan) and emits each AND as
  `(positives) NOT (negatives)`. A branch that is nothing but exclusions is
  **refused**, not silently widened: *a search must say what to find, not only
  what to exclude.*

  Spellings a NOT removed are reported in `excluded_variants` and kept OUT of
  `variants`, or the page would highlight, tag and romanize the very word the
  query asked to leave out.

  **On Alerts** the free-text box was a raw `LIKE '%q%'` — no FTS, so `modi`
  never reached मोदी, and `100%` matched everything. It now runs the same
  parser through `a.segment_id IN (SELECT rowid FROM segments_fts WHERE
  segments_fts MATCH ?)`. `IN`, not `EXISTS`: measured on this archive, EXISTS
  builds a CORRELATED SCALAR SUBQUERY and re-runs the MATCH per alert row
  (0.369 s), while IN evaluates it once as a LIST SUBQUERY and drives into
  `sqlite_autoindex_alerts_1` (0.009 s). The keyword-name half stays, now with
  `ESCAPE`.

  **Mark-all-read parses strictly and returns 400** on any partial expression.
  It shares `_alert_filters` with the list, so a lenient recovery that dropped
  a NOT would let an operator see N alerts and mark rather more than N. It also
  returns the row count, so the toast says how many.

- **The results table is sequenced** (`loadSeq` in search.js) so a slow answer
  can never overwrite a newer one; before that, overlapping searches landed out
  of order and the page appeared to lose results at random until the operator
  retyped.
- **Severity chips start OFF on Search, ON on Alerts.** Severity belongs to an
  *alert*, and a search hit is a line of transcript that usually raised none —
  so on Search "all three severities" is not the same set as "no filter". While
  the chips defaulted to all-on and all-on meant unfiltered, the control was
  non-monotonic: all three showed 2,372 hits for `modi`, and un-picking one
  dropped it to **0**, because two chips is a real filter admitting only
  alerted segments. Starting off makes every step monotonic — nothing picked is
  unfiltered, each chip only adds rows — and an empty result now says whether
  the severity pick is what emptied it. Alerts keeps the all-on convention,
  where it is correct: every row there has a severity.
- Keyword entry practice (from the 30-keyword recall audit):
  - Names/loanwords with two plausible English spellings should be grouped:
    add the second romanization as a **sub-keyword** under the keyword
    (Settings → Keywords → expand → "+ add sub-keyword"; "rupai" scores 100%
    in Tamil but 0% in Hindi, where the convention is "rupaye"; likewise
    Maken / Makan). Each sub-keyword gets its own transliterations; alerts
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
    sub-keyword — deliberately, since single words carry more noise.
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
- **Dual matching (original + corrected):** where a segment has a corrected
  copy in `segments.corrected_text`, it is matched against **both** that and
  the raw ASR in `segments.text` (which is never overwritten). Hits are merged
  per keyword by tier (exact < phonetic < fuzzy; original wins ties) and the
  alert records `match_source` = `original` | `corrected`.
  - **Who writes `corrected_text`:** the word bank (`wordbank.py`) and the
    human-approved `/reports` name-correction loop. Nothing writes it
    automatically — see the removed-ByT5 note above for why.
  - **Strictly additive:** because the original is always matched too, a bad
    rewrite can never drop an existing alert — correction can only *add*
    catches (a fixed name now matching exact instead of fuzzy).
  - **Revertible:** the verbatim original is always retained in
    `segments.text`. Corrected-source alerts show a `✎` tag and the corrected
    line in the alert row; the Transcripts page has a per-segment ✎ toggle.
- **Fuzzy de-dup:** once a fuzzy alert fires for a keyword on a channel,
  further *fuzzy* alerts for that same keyword on that channel are suppressed
  for `MATCHER_FUZZY_DEDUP_SEC` (default 180 s) so a recurring garble doesn't
  spam the list. Exact/phonetic alerts are never de-duped; `0` disables.
- A residual known gap: a generated variant that is a prefix of a longer
  unrelated word matches at word start (मोडि inside मोडिफिकेशन) — remove
  such a variant from the chip list if it turns noisy.
- Source failover (primary/backup stream URLs) is a recorder-side feature and
  is not implemented yet.
