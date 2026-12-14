# :5019 story search and alerts (test server), code saved 2026-12-14

This folder holds the code of the :5019 test server and the pipelines that built its data. Until 2026-12-14 the code
lived only under `~/.cache/` and was not in git. The folder names below are the original `~/.cache/<folder>`
paths. The scripts still use those absolute paths.

## What :5019 is

- **:5019 page**: `five_min_cards/ui_test/server.py`. It serves a test copy of the dashboard's Search page and a
  story Alerts page (`/alerts`). Searches go to the story engine on :5014. Every other request (player,
  channel list, other pages) goes to the live dashboard on :5003, read-only.
- **:5014 story engine**: `translate_bakeoff/story_engine.py`, with `story_query.py` and `story_alerts.py`, plus
  `five_min_cards/sentq/cardsearch.py`, which it imports. It searches 11,113 translated news stories
  (14 Nov 2026, 39 channels): Arctic-embed-L v2 and EmbeddingGemma-300m vectors, then mxbai-rerank-large-v1.
- **Live settings at the time of saving**: `translate_bakeoff/start_story_engine.sh`, the only correct way to start
  :5014, run with `setsid`. Index `clips_nov14/stories/index_ctx_31b_ctx_fix15`, STORY_PARTS=1, alerts DB
  `story_alerts_31b_ctx.sqlite`. The `.bak_before_*` launchers next to it are the earlier rollback points.
- The :5019 page itself starts with `cd ~/.cache/five_min_cards/ui_test && setsid nohup <intelli_search python>
  server.py`. Example: `five_min_cards/after_reboot.sh`. Neither :5019 nor :5014 is started by `boot_start.sh`.

## Folders

| Folder | What it holds |
|---|---|
| `five_min_cards/` | the 5-minute card pipeline (ASR ticks, windows, card prompts v4-v13), card search (`sentq/`), the embedding benchmark scripts (`embbench` code), and the :5019 UI (`ui_test/`: server, templates, JS/CSS with dated `.bak` copies) |
| `translate_bakeoff/` | translation bake-off (Sarvam / bodhan / hex-1 on 14 Nov clips), story split and context lines (Gemma 4 12B), the story engine and alerts, and `up_check/`: recall checks, reranker and word-gate tests, developer-plan and Dhir tests |
| `wtpsplit_test/` | story split model tests (SaT, L3Cube, SeLeCT, Gemma 4 12B/26B/31B, Qwen3.5-9B, gpt-oss-20b), the 31B live index build (window12/13), and the parts plus loop re-translation fix (align15, parts15, loops15, retrans15) |
| `nov28/` | the 28 Nov 8-11 PM pipeline run (units, ASR, edges, split, context) |
| `story_bnd/` | boundary-model splitters (xlmr / muril checkpoints, PLAN14), IndicSBERT tests (PLAN15/16), the 31B cascade (PLAN17) |
| `v2_test/` | the v2 developer spec test (`engine_v2.py`, ingest, UI copy) |

Saved: code (`.py .sh .js .html .css .md`), their dated `.bak_*` copies, and plans, question lists, labels and
configs up to 100 KB. Not saved, still under `~/.cache/<folder>` when this was written: the indexes and vectors
(`clips_nov14/stories/index_*`, `sentq/*.npz`), per-slot story, context and tag JSON, the alerts SQLite DBs,
audio (`five_min_cards/audio`, 20 GB), logs, and the llama.cpp source copies (`llama_src`, `tools_conv`).

## Models

Deleted on 2026-12-14 (used only by this work; re-download to run it again):

| Model | Used for | Source |
|---|---|---|
| mixedbread-ai/mxbai-rerank-large-v1 | the :5014 reranker (live) | Hugging Face |
| mixedbread-ai/mxbai-rerank-base-v1 | the earlier :5014 reranker (rollback launchers) | Hugging Face |
| gemma-4-31B_q4_0-it.gguf | story split, context lines and tone for the 31B hours | google/gemma-4-31B-it-qat-q4_0-gguf |
| gemma-4-12b-it-qat-q4_0.gguf | story split and context lines for the other hours | google/gemma-4-12B-it-qat-q4_0-gguf |
| gemma-4-26B_q4_0-it.gguf, gemma-4-E4B_q4_0-it.gguf | story model trials, cards | google/gemma-4-26B-A4B-it-qat-q4_0-gguf, google/gemma-4-E4B-it-qat-q4_0-gguf |
| gpt-oss-20b-MXFP4.gguf, Qwen3.5-9B-Q4_K_M.gguf | story model trials | ggml-org/gpt-oss-20b-GGUF; a Qwen3.5-9B GGUF |
| sarvam-translate.Q8_0.gguf | English translation of the 14 Nov clips, loop fix | mradermacher/sarvam-translate-GGUF |
| bodhan-indic-translate-Q8_0.gguf, hex-1.Q6_K.gguf | translation bake-off | GGUF builds on Hugging Face |
| mxbai-embed-large-v1, bge-large-en-v1.5, Qwen3-Embedding-0.6B, nomic-embed-text-v1.5 | card embedding benchmark | Hugging Face |
| segment-any-text/sat-12l-sm, sat-3l-sm, FacebookAI/xlm-roberta-base | story split tests (wtpsplit, xlmr boundary model) | Hugging Face |
| story_bnd/ck_xlmr.pt, ck_muril.pt | our own boundary-model checkpoints (PLAN14), not adopted | retrain with `story_bnd/bnd.py` |

Kept because production also uses them: Snowflake/snowflake-arctic-embed-l-v2.0 and google/embeddinggemma-300m
(Related search, :5011), BAAI/bge-reranker-v2-m3 (hsearch / related), and ai4bharat/IndicNER with google/muril-base-cased
(the nightly name fix).

The :5014 engine still running on 2026-12-14 keeps working, because its models are already loaded in memory. It will
not start again until mxbai-rerank-large-v1 is downloaded again (its launcher sets HF_HUB_OFFLINE=1).
