"""Multistage cross-script search: understand -> parallel retrieval -> rerank.

    English query
       -> query understanding   exact form, controlled spelling variants,
                                phoneme readings, transliterations, translations,
                                curated aliases (search_aliases)
       -> candidate WORDS       exact | trigram spelling | phonetic key |
                                phonetic key2 | phonetic prefix (inflection) |
                                phonetic near (edit distance on keys) |
                                learned ASR confusions (asr_confusions)
       -> candidate SEGMENTS    phrase | all words | partial -- OR across
                                channels, never one strict AND
       -> weighted rerank       exact / spelling / phoneme / context / semantic
       -> bands                 exact > close > partial > distant: a weak
                                variant never outranks an exact match

Transcripts are never modified or romanized. Every key lives in search_vocab
(one row per distinct archive word, tools/build_search_vocab.py); where a word
occurs is answered by segments.tsv's existing GIN index, and word positions for
phrase scoring come from the same tsvector, so the rerank reads exactly the
words the index matched.

Failures are LOUD: if transliteration or translation is unavailable the answer
carries a warning and is not cached. Measured 2026-09-23: with the GPU loaded
the live search silently lost its translations (earthquake 305 -> 65 results)
and cached the thin answer.
"""
import collections
import copy
import functools
import hashlib
import itertools
import json
import os
import pickle
import re
import threading
import time
import types
import unicodedata
import zlib
from concurrent.futures import ThreadPoolExecutor

import psycopg2
import psycopg2.extras
import psycopg2.pool
import requests
import numpy as np
from rapidfuzz import fuzz
from rapidfuzz import process as rf_process
from rapidfuzz.distance import Levenshtein

import math
import operator

import phoneme
import synonyms
import translit_letters

TRANSLIT_URL = os.environ.get("TRANSLIT_SERVICE_URL", "http://127.0.0.1:5004").rstrip("/")
TRANSLATE_URL = os.environ.get("TRANSLATE_SERVICE_URL", "http://127.0.0.1:5008").rstrip("/")
# Copies of each service, comma-separated (2026-10-30, ask mode on dedicated search GPUs; empty = the one above, as
# before). Each service decodes one language after another (~110 ms a word a language for transliteration, ~0.3 s a
# language for translation) and one request at a time, so a new name's 3-5 calls queued for 7-12 s; a request's
# languages are now split across the copies and asked at once, the answers merged (the same {language: forms}).
TRANSLIT_URLS = [u.strip().rstrip("/") for u in os.environ.get("TRANSLIT_SERVICE_URLS", "").split(",") if u.strip()] or [TRANSLIT_URL]
TRANSLATE_URLS = [u.strip().rstrip("/") for u in os.environ.get("TRANSLATE_SERVICE_URLS", "").split(",") if u.strip()] or [TRANSLATE_URL]
SERVICE_TIMEOUT = float(os.environ.get("HSEARCH_SERVICE_TIMEOUT", "25"))
TRANSLIT_TOPK = int(os.environ.get("HSEARCH_TRANSLIT_TOPK", "5"))
# Operator decisions, 2026-09-23. This is a WORD search: the term, its
# spellings and sound in any language -- never related meaning.
#   translation ON   the term in each language (शेयर बाजार, భూకంపం): measured
#                    mAP 0.768 -> 0.929 on the 7-language pool
#   synonyms OFF     other words for similar things; measured 0.929 -> 0.921
#                    (stock market 0.85 -> 0.76) and slower
#   acronyms as typed -- no letter names or spoken word (rk -> "aar ke",
#                    MRAI -> "maai")
#   word bank OFF    no aliases, learned garbles or learned sound costs from it
#   meaning (semantic) search OFF
USE_TRANSLATE = os.environ.get("HSEARCH_TRANSLATE", "1") == "1"
# The translator is asked only for the languages the archive transcribes (11 of
# its 22): search never used Nepali, Sanskrit, Konkani ... and each language is
# one serial model run (user, 2026-10-09: "in translation also keep only those
# languages which search is using"). 0 = all 22, as before.
TRANSLATE_ARCHIVE_ONLY = os.environ.get("HSEARCH_TRANSLATE_ARCHIVE_ONLY", "1") == "1"
# Every query translated into every language, an abbreviation excepted (user,
# 2026-10-09: "not only chief minister into every language, all queries except
# abbreviations"). Each 0 = as before.
#   DICT_WORDS     a name-like word the dictionary lists in lower case (minister,
#                  court, fort) is a word: its translation need not sound like it.
#                  "chief minister" kept 1 of 11 (मुख्यमंत्री failed the name
#                  check). Names stay checked: infosys -> जानकारी ("information"),
#                  som nath -> किसी दिन ("some day"), gemini -> मिथुन राशि.
#   ADDED_PHRASES  an added language's translation of another length (মুখ্যমন্ত্রী,
#                  one word for two) is searched as a phrase in its own language,
#                  held under Exact like its other translations.
#   ADDED_NUKTA    every added-language spelling in both nukta forms: the
#                  translator writes ବନ୍ଯ଼ା, the archive ବନ୍ୟା (176 segments).
TRANSLATE_DICT_WORDS = os.environ.get("HSEARCH_TRANSLATE_DICT_WORDS", "1") == "1"
# The translator's top-N per language, not only its top answer (user, 2026-10-20,
# step 1 of the Bengali/Assamese fix): each alternate is searched ONLY if that
# exact form is written in some transcript -- one word: segments_vocab; several:
# the words side by side in one segment. The missing news words sit right under
# the first answer: arrest -> গ্রেপ্তার, then গ্রেফতার (2,259 segments); protest
# -> প্রতিবাদ, then বিক্ষোভ. Evaluation set: ~/.cache/embed_eval/evalset.
# On by default since 2026-10-21 (measured, then approved): asked only for a
# query a person types (_search_one: never for a full form's plan or the
# nightly warm) of up to TRANSLATE_ALT_MAX_WORDS words. Rollback: =0.
TRANSLATE_ALTERNATES = os.environ.get("HSEARCH_TRANSLATE_ALTERNATES", "1") == "1"
TRANSLATE_ALT_N = int(os.environ.get("HSEARCH_TRANSLATE_ALT_N", "10"))
TRANSLATE_ALT_EXACTNESS = float(os.environ.get("HSEARCH_TRANSLATE_ALT_EXACTNESS", "0.88"))   # Exact tab, under the top answer
# Only for queries this short: on the 39-query set the event and question queries
# (4-10 words) gained no row -- no transcript holds their alternate sentences --
# while asking cost ~10 s and once timed the query's own translation out.
TRANSLATE_ALT_MAX_WORDS = int(os.environ.get("HSEARCH_TRANSLATE_ALT_MAX_WORDS", "3"))
# How long a search waits for them. A miss is not lost: the service finishes and
# keeps the answer, and a search that went without them is never cached, so the
# next search of the term has them (a 3-word query once took > 25 s cold).
TRANSLATE_ALT_WAIT = float(os.environ.get("HSEARCH_TRANSLATE_ALT_WAIT", "8"))
# Step 2 (user, 2026-10-20): a separate, versioned list of the Bengali/Assamese
# words the channels say for common event terms and the translator never gives
# (আটক, ধৃত, হেফাজত, আন্দোলন, জমায়েত, খুন্দা, জালত ...), searched beside the
# translations when the query IS the term. search_lists/channel_words.json; kept
# apart from the translator's output and from the word bank. Each entry may also
# list not_words: forms never matched for the term, nor their endings (v3:
# ধস্তাধস্তি "scuffle" for stampede, ধৃতা/ধৃতি/ধৃতম for arrest). On by default
# since 2026-10-21 (v2 words measured 96.8% genuine on other days). Rollback: =0.
CHANNEL_WORDS = os.environ.get("HSEARCH_CHANNEL_WORDS", "1") == "1"
CHANNEL_WORDS_PATH = os.environ.get("HSEARCH_CHANNEL_WORDS_PATH") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "search_lists", "channel_words.json")
CHANNEL_WORDS_EXACTNESS = float(os.environ.get("HSEARCH_CHANNEL_WORDS_EXACTNESS", "0.88"))
ADDED_PHRASES = os.environ.get("HSEARCH_ADDED_PHRASES", "1") == "1"
ADDED_NUKTA = os.environ.get("HSEARCH_ADDED_NUKTA", "1") == "1"
#   APPROVED_TRANSLATIONS  a query that IS an approved full form ("prime
#                  minister") is translated as the approval sheet translates it,
#                  and a translator answer the sheet gives to ANOTHER full form
#                  is dropped: Punjabi ਮੁੱਖ ਮੰਤਰੀ is CM's, not PM's (2,316 Punjabi
#                  chief-minister rows in Exact for "prime minister").
APPROVED_TRANSLATIONS = os.environ.get("HSEARCH_APPROVED_TRANSLATIONS", "1") == "1"
#   NAME_AGREE     a name's translation that does not sound like it is kept when
#                  NAME_AGREE_MIN+ languages give it the same word: India -> भारत /
#                  ভারত / ભારત / ಭಾರತ (7 of 11), Indian -> भारतीय (7). A mistranslation
#                  differs language to language: infosys -> जानकारी / তথ্য / માહિતી /
#                  தகவல் (2 at most), gemini -> मिथुन (2), apple -> सेब (3).
#   TRIM_GUARD     a word reached only by trimming a translation's ending (a
#                  translation can come back inflected: వరదలు -> వరద) is not taken
#                  when it is a function word of its language (TRIM_STOP_SHARE+ of
#                  its segments): Tamil இந்திய -> இந்த "this", 23% of Tamil, put
#                  "இந்த ரயில்" ("this train") in Close for "indian railway".
NAME_AGREE = os.environ.get("HSEARCH_NAME_AGREE", "1") == "1"
NAME_AGREE_MIN = int(os.environ.get("HSEARCH_NAME_AGREE_MIN", "5"))
TRIM_GUARD = os.environ.get("HSEARCH_TRIM_GUARD", "1") == "1"
TRIM_STOP_SHARE = float(os.environ.get("HSEARCH_TRIM_STOP_SHARE", "0.05"))   # இந்த 23%; இந்திய "Indian" 2.1% stays
#   NEW_PLAN       the words only these rules admit are fetched as a match set of
#                  their own, under their own cap, like the added languages: भारत
#                  took "india" from 131,390 to 224,055 matches, and the newest-
#                  30,000 cap then reached back one day instead of two weeks.
NEW_PLAN = os.environ.get("HSEARCH_NEW_TRANSLATION_PLAN", "1") == "1"
# English sound-alikes by English spelling rules (user, 2026-10-10: "fix sound
# alike matching in english"). phoneme reads a Latin word letter by letter, so
# the ASR's "Aditya Piazzi" for Aditya Pyasi is 74% like it (under the 84% a
# five-letter word needs) and no key or outline joins them -- yet Double
# Metaphone codes both PS. A Latin word sharing a code with the typed word
# (search_vocab_mp), written as a name (capitalized, or too rare to say), and
# ENGLISH_SOUND_MIN+ alike by phoneme is an English sound-alike: graded
# ENGLISH_SOUND_GRADE (Close, never Exact), on top of the budgets, in the new
# words' own plan; the guard still judges it (pass / peace / moody are words).
# A code alone is weak (modi -> medi 300 segments, owaisi -> wes, neta -> neda),
# so it counts only in a several-word query, beside the other words matched as
# written, together: "aditya piazzi" (_english_sound_rows).
ENGLISH_SOUND = os.environ.get("HSEARCH_ENGLISH_SOUND", "1") == "1"
ENGLISH_SOUND_MIN = float(os.environ.get("HSEARCH_ENGLISH_SOUND_MIN", "0.70"))
# ...and English words get the other languages' rules (user, 2026-10-10: "use
# same for english, first exact matching, then sound alike, other variants"):
# a code-sharing word at its length's sound bar (phon_threshold, Close at 0.78)
# is an ordinary sound-alike in any query; only one below the bar needs the
# phrase. 0 = codes only in several-word queries, as first built.
ENGLISH_SOUND_WORD = os.environ.get("HSEARCH_ENGLISH_SOUND_WORD", "0") == "1"
# A single word's English sound-alike scores like junk does (kajirwal 82% for
# kejriwal; batika 95% for patika, medi 85% for modi), so its row needs the
# query's own company: English words the query's Exact rows keep using beside it
# ("Arvind Kajirwal's AP"; not "Minister Medi Regev"), ENGLISH_CTX_MIN+ of the
# profile's weight. No profile (under CTX_MIN_EXACT Exact rows): no such rows.
ENGLISH_CTX_MIN = float(os.environ.get("HSEARCH_ENGLISH_CTX_MIN", "0.50"))   # calibrated: junk medi/adana reach 0.56/0.68
ENGLISH_CTX_SIZE = 150
ENGLISH_SOUND_GRADE = 0.80
ENGLISH_SOUND_ROWS = 2000            # "PS" has 468 name-like words; Piazzi (3 segments) was past 300
ENGLISH_SOUND_WORDS = 200            # rows need the phrase anyway; 40 cut Piazzi (PS has 468 names)
try:
    from metaphone import doublemetaphone as _doublemetaphone
except ImportError:
    _doublemetaphone = None
USE_SYNONYMS = os.environ.get("HSEARCH_SYNONYMS", "0") == "1"
EXPAND_ACRONYMS = os.environ.get("HSEARCH_ACRONYM_EXPAND", "0") == "1"
USE_WORDBANK = os.environ.get("HSEARCH_WORDBANK", "0") == "1"
USE_SEMANTIC = os.environ.get("HSEARCH_SEMANTIC", "0") == "1"

# The plan's reranking weights.
WEIGHTS = {"exact": 0.35, "spelling": 0.20, "phoneme": 0.25, "context": 0.10, "semantic": 0.10}
BANDS = ("exact", "close", "partial", "related", "distant")
SEM_K = int(os.environ.get("HSEARCH_SEM_K", "500"))
# bge-m3 cosines are compressed: measured, the real finds sit at 0.40-0.50
# (stock market: 186/377 real at >= 0.45, nothing above 0.5).
SEM_MIN = float(os.environ.get("HSEARCH_SEM_MIN", "0.45"))

WORDS_PER_SLOT = int(os.environ.get("HSEARCH_WORDS_PER_SLOT", "150"))      # sound/spelling matches
VETTED_PER_SLOT = int(os.environ.get("HSEARCH_VETTED_PER_SLOT", "400"))    # known spellings + inflections
PHONETIC_ROWS = int(os.environ.get("HSEARCH_PHONETIC_ROWS", "20000"))
DP_CANDIDATES = int(os.environ.get("HSEARCH_DP_CANDIDATES", "1500"))
# Near sound keys (slot words' edit-distance channel): each long key of a reading against every key in search_vocab
# (2.0M). One rapidfuzz cdist pass on all cores instead of one single-core extract per key (2026-10-21: 40 keys
# 9.0 s -> 0.65 s, the same keys). HSEARCH_NEAR_CDIST=0 is the per-key loop.
NEAR_CDIST = os.environ.get("HSEARCH_NEAR_CDIST", "1") == "1"
NEAR_WORKERS = int(os.environ.get("HSEARCH_NEAR_WORKERS", "-1"))
NEAR_LIMIT, NEAR_BATCH = 400, 16
# Each word's spellings (slot_words) kept for SLOT_CACHE_SEC seconds: the same word searched again over another
# window, other channels or inside AND / OR skips the work (10-20 s a word on 2026-10-21). Keyed by everything the
# slot carries into the work, so another reading, language set or flag is another entry; the answer and every
# attribute the work set on the slot come back as they were. New corpus words appear once an entry expires. 0 = off.
# Both on since 2026-10-21 17:30: 6 searches x 4 word tabs, identical rows in identical order on 7-20 Oct.
SLOT_CACHE_SEC = float(os.environ.get("HSEARCH_SLOT_CACHE_SEC", "1800"))
SLOT_CACHE_MAX = 1000                # about 40 KB an entry (pickled), measured 2026-10-21
# The search's match sets come without transcript text (2026-10-21, user: "Do not fetch full transcript text for all
# 60,000 matched rows"): scoring reads the word index (tsv) only, and the few steps that read text (Partial "who"
# groups, split words, an abbreviation's capitals check) fetch it for their own rows. 0 = text with every row.
# On since 2026-10-21 19:10: broad searches 0.5-1.2 s faster, peak memory 3.13 -> 2.97 GiB, rows identical.
LAZY_TEXT = os.environ.get("HSEARCH_LAZY_TEXT", "1") == "1"
# The anchor step (_anchor: spellings written beside a name) reads its 20,000 rows' text without their word index,
# and keeps what it found for SLOT_CACHE_SEC per word, neighbour and search window. 0 = as before.
# On since 2026-10-21 19:10: the same search again 9.6 -> 6.0 s ("Jantar mantar protest in delhi"), rows identical.
ANCHOR_LEAN = os.environ.get("HSEARCH_ANCHOR_LEAN", "1") == "1"
# A big OR lookup (a word's hundreds of spellings, "protest" 550) split into SPLIT_WAYS groups searched at once on
# separate connections, their matches merged; then the newest-N and their rows, exactly as one query would give
# them. Each group filters the search window through a hash join to its matches' slots, and a slot that starts
# inside the window skips the said-time arithmetic. At most SPLIT_CONNS group queries run at a time. 0 = one query.
# On since 2026-10-21 21:30: protest's 550-spelling lookup 4.4-4.9 -> 1.9-2.1 s, rows identical (6/6 searches).
SPLIT_FETCH = os.environ.get("HSEARCH_SPLIT_FETCH", "1") == "1"
SPLIT_MIN_TERMS = int(os.environ.get("HSEARCH_SPLIT_MIN_TERMS", "64"))
# _context (option C, 2026-10-21): the word counts it reads from segments_vocab are kept between searches while
# vocab_state.max_segment_id says the vocabulary is the one they were read from (ingest refreshes both in one
# transaction); the per-row sums run in C. The same numbers, added in the same order. 0 = as before.
CTX_CACHE = os.environ.get("HSEARCH_CTX_CACHE", "0") == "1"
CTX_FAST = os.environ.get("HSEARCH_CTX_FAST", "0") == "1"
SPLIT_WAYS = int(os.environ.get("HSEARCH_SPLIT_WAYS", "4"))
_split_gate = threading.BoundedSemaphore(int(os.environ.get("HSEARCH_SPLIT_CONNS", "8")))
_CANON_TIME = re.compile(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}")
# The newest N segments a plan scores. 60000 since 2026-10-21 (user approved,
# measured on test copies): English topic-word recall 81% -> 90%, all languages
# 69% -> 74% at slightly higher precision on the 39-query labelled set; on 14
# days +0.6-1.5 s on the broadest words and about +25% on broad AND/OR searches.
# 30000 per language was as good on the labelled days but up to +27 s. History:
# 30000 from 2026-09-27 (50000 took 11-15 s on boolean searches then); 8000
# before, which cut "modi" to its last 4 days of 59,624 matches.
CAP = {"phrase": 60000, "all": 60000, "partial": 2500, "single": 60000,
       "new_single": 60000, "new_all": 60000, "new_phrase": 60000}
# Scoring is pure Python on one core: 8.9 of 11.4 s for "modi" at 60k segments.
# A pool of SCORE_WORKERS processes splits it, results identical (all 25 searches).
# Only a set of SCORE_POOL_MIN_ROWS or more goes to the pool; below that it costs
# more than it saves. 8 workers: 12 were no faster, 4 slower.
SCORE_WORKERS = int(os.environ.get("HSEARCH_SCORE_WORKERS", "8"))
SCORE_POOL_MIN_ROWS = 3000
SCORE_POOL_TIMEOUT = 120
# A slot may retrieve on its own ("Trump" said without "Donald") only if its
# words are not everyday vocabulary: at most this share of all segments.
PARTIAL_MAX_SHARE = float(os.environ.get("HSEARCH_PARTIAL_MAX_SHARE", "0.02"))
ATTESTED_SPELL = float(os.environ.get("HSEARCH_ATTESTED_SPELL", "0.75"))
# A typed spelling the archive holds fewer times than this is the operator's
# guess, not evidence of how the word is written ("naredco": once), so a
# sound-alike found by its skeleton need not look like it.
ATTESTED_MIN_DOC = 3
# Same consonants, any vowels (phoneme.skeleton, table search_vocab_sk):
# "naredco" reaches नरेटको, નરેટકો and the English "Noretco", which differ
# from it in vowels and voicing where key1/key2 cannot follow (user,
# 2026-10-05). Only for 4+ consonants -- at 3 the skeleton is shared with
# everyday words (putin = पतन, credai = cred, nitish = नितेश; measured on 35
# words) -- and a word found ONLY this way must score >= SKELETON_SCORE by
# sound: निरोधक 0.71, nordic 0.70, narco 0.79 stay out, and so do सिंधारी
# (0.865, a police station, for sindoor) and Bhanushali (0.859, for bansal);
# every real NAREDCO spelling is 0.89+. Close, never Exact.
USE_SKELETON = os.environ.get("HSEARCH_SKELETON", "1") == "1"
SKELETON_MIN = int(os.environ.get("HSEARCH_SKELETON_MIN", "4"))
SKELETON_SCORE = float(os.environ.get("HSEARCH_SKELETON_SCORE", "0.87"))
SKELETON_WORDS = 40                  # words only the skeleton admits, over WORDS_PER_SLOT
NEW_TRANSLATION_WORDS = 80           # ...and a word's translations only DICT_WORDS admits
# A word the ASR wrote in two ("नरेट को" for NAREDCO, ZeeBusinessYT
# 2026-10-05 16:00): a known spelling split where both halves are archive
# words. Close, never Exact.
SPLIT_WORD_EXACTNESS = 0.8
SPLIT_WORD_SOURCES = 40              # known spellings tried split, most-used first
# ...and one half must be a rare fragment, as an unfamiliar word's pieces are
# (नरेट: 25 segments). Two everyday words side by side are just that: करो ना,
# का रोना (corona), को चीन (cochin), पे टी (paytm) all came in without it.
SPLIT_RARE_DOC = 50
# A did-you-mean must sound like what was typed, and a name may not become an
# ordinary English word (see _did_you_mean). HSEARCH_DYM_GUARD=0 rolls back.
DYM_GUARD = os.environ.get("HSEARCH_DYM_GUARD", "1") == "1"
DYM_SOUND = 0.80
ARCHIVE_LANG_SHARE = float(os.environ.get("HSEARCH_ARCHIVE_LANG_SHARE", "0.002"))
# Every language an enabled channel is transcribed in is searched, however small
# its share: Bengali, Odia, Malayalam and Assamese were all under 0.2% when their
# channels came on (2026-10-08) and "modi" missed their 614 মোদী/ମୋଦୀ/മോദി. The
# share rule still keeps a language whose channels were switched off. A script
# phoneme cannot read (Urdu) stays out.
#   HSEARCH_TRANSCRIBED_LANGS  0 (default): the share rule only, as before
#                              all: every enabled channel's language
#                              bengali,odia: only those of them (staged rollout)
_TL = os.environ.get("HSEARCH_TRANSCRIBED_LANGS", "0").strip().lower()
TRANSCRIBED_LANGS = (None if _TL in ("", "0", "off") else "all" if _TL in ("1", "all", "on")
                     else {l.strip() for l in _TL.split(",") if l.strip()})
# The languages that share one spelling budget, one match set and one context
# profile -- the ones searched before 2026-10-09. Every other searched language
# is an ADDED language: searched in a pass of its own (own spellings, budget,
# match set and cap), so it can add rows but never displace a word or a row of
# these. Adding all four in the shared pass cost "darkness" 89 correct Hindi
# अंधकार rows to the shared 400-word budget. A language leaves isolation by
# being listed here. A language written in a core language's script (Nepali in
# Devanagari) is not searched on its own: that script's spellings reach it.
CORE_LANGS = {l.strip() for l in os.environ.get(
    "HSEARCH_CORE_LANGS", "english,gujarati,hindi,kannada,marathi,punjabi,tamil,telugu").split(",") if l.strip()}
# Where an added language's archive is too small for the frequency checks
# (G3 everyday word, M2 word of its own: 100+ segments) to see anything:
#   - an everyday word is one in ADDED_EVERYDAY_SHARE of the language's segments,
#     at least ADDED_EVERYDAY_MIN_DOC -- the rate Tamil, the smallest language
#     searched before, is held to by the 100 floor (100 of ~48k segments);
#   - a translation is not trimmed to a stem (ফুটো "leak" -> ফুট -> ফুটেজ, ফুটছে);
#   - a sound-alike is never promoted to "archive spelling" (tatya -> ତଥ୍ୟ, "fact");
#   - a translation matches only transcripts of the language it was made for
#     (Bengali অসম "unequal" is Assamese অসম, "Assam"), and is Close at best:
#     a translated word can carry another meaning, a transliteration cannot.
ADDED_EVERYDAY_SHARE = 0.002
ADDED_EVERYDAY_MIN_DOC = 10
ADDED_TRANSLATION_MAX = 0.84          # under the Exact bar (0.85)
#   - a translation that sounds like the typed word (NAME_TRANSLATION_SOUND) is
#     its spelling, not its meaning: দিল্লি 0.75, ഡൽഹി 0.87 for delhi, against
#     <= 0.47 for every meaning measured (বন্যা 0.15 for flood) -- not held to Close;
#   - a translation said in ADDED_TRANSLATION_STOP_SHARE+ of its script's segments
#     is a function word of the language, not the query's meaning: "itni" ->
#     Malayalam അത് "that" (18% of segments, 1,002 rows), "debuted" -> Bengali
#     হয়েছে "has been" (11%); a topic word stays under it (বন্যা "flood" ~1%).
ADDED_TRANSLATION_STOP_SHARE = 0.02

# How a matched word was generated, strongest first: the row order inside a band
# for added languages, and the "source" of every matched word (all languages).
SOURCE_TIER = {"exact": 0, "transliteration": 1, "phonetic": 2, "translation": 3}
# a listed full form's source, by how the list made it (FullForms "kind")
_FORM_SOURCE = {"english": "exact", "transliteration": "transliteration", "translation": "translation",
                "override": "translation"}
# English transcripts capitalize names mid-sentence and not common words:
# trump 0.87, gandhi 0.95, sindoor 0.95 vs market 0.03, flood 0.006, operation 0.33.
NAME_CAP_RATIO = float(os.environ.get("HSEARCH_NAME_CAP_RATIO", "0.6"))
ACRONYM_UPPER_RATIO = float(os.environ.get("HSEARCH_ACRONYM_UPPER_RATIO", "0.5"))
# English endings a Latin word may carry and still be the same word (floods,
# flooded, flooding). An arbitrary suffix makes another word: shah -> shahrukh.
LATIN_SUFFIXES = ("s", "es", "'s", "d", "ed", "ing", "ings", "er", "ers")
# An Indic stem shorter than this is a syllable, not a word: शाह + ी is शाही
# ("royal"), सीस + ी is सीसी (memory: MIN_INFLECT_LEN, same cliff).
MIN_INFLECT_STEM = 4
# Letter names sound alike, so for an acronym near-sound is weak evidence: one
# letter off is another organisation (NHM, NSI for NHAI). Garbles of the right
# letters differ in a vowel and score ~0.97 (एनएचईआई).
ACRONYM_PHON = 0.95
# Context (pseudo-relevance feedback): Partial / Close results must share the
# vocabulary of the Exact results -- Trump comes with अमेरिका, राष्ट्रपति, टैरिफ;
# "puram" alone in a Thiruvananthapuram story does not.
CTX_PROFILE_SIZE = 300
CTX_MIN_EXACT = 5
# Space variants: the archive writes a name joined AND split (चंद्रप्रकाश 19,
# चंद्र प्रकाश 45 segments), and each typed form found only its own half.
# A name's translation must still sound like the name (see _name_translation_ok)
NAME_TRANSLATION_SOUND = float(os.environ.get("HSEARCH_NAME_TRANSLATION_SOUND", "0.6"))
NAME_TRANSLATION_COVER = 0.6            # ...and cover most of it: రాహుల్ is not "rahulgandhi"
SPLIT_CLOSE_JOINED = 0.95               # a split's Close row, words read together ~ the typed word
SPLIT_MIN_LEN = 7          # letters, before a single word is tried split (somnath, ramnath)
SPLIT_MIN_DOC = int(os.environ.get("HSEARCH_SPLIT_MIN_DOC", "300"))   # each half a common word (Indic, by sound)
SPLIT_LATIN_DOC = int(os.environ.get("HSEARCH_SPLIT_LATIN_DOC", "20"))  # ...and written in the English transcripts
PHRASE_GAP = 3                       # "राहुल जी गांधी": up to 2 words between

STOP = {"of", "the", "and", "in", "on", "for", "to", "a", "an", "at", "by",
        "ka", "ki", "ke", "se", "me", "mein", "aur", "ko"}
LETTER_NAMES = {"a": "e", "b": "bee", "c": "see", "d": "dee", "e": "ee", "f": "ef",
                "g": "jee", "h": "ech", "i": "aai", "j": "je", "k": "ke", "l": "el",
                "m": "em", "n": "en", "o": "o", "p": "pee", "q": "kyu", "r": "aar",
                "s": "es", "t": "tee", "u": "yu", "v": "vee", "w": "dablyu",
                "x": "eks", "y": "vaai", "z": "zed"}
_ORD = "ORDER BY sv.doc DESC NULLS LAST, v.term "     # deterministic candidate order (see slot_words)
_TOKEN = re.compile(r"[\wऀ-෿‌‍]+")
_TSV = re.compile(r"'((?:[^']|'')+)':([0-9A-D,]+)")


def _lex(w):
    return "'" + w.replace("'", "''") + "'"


def _or_terms(expr):
    """The top-level alternatives of an _or() expression, "(a | b | (c <-> d))" -> ["a", "b", "(c <-> d)"]; None when
    the expression is not one OR (an AND, a single term). Quoted lexemes ('it''s') are read as quoted."""
    if not expr or expr[0] != "(" or expr[-1] != ")":
        return None
    depth, quoted, i, cut, out = 0, False, 0, 1, []
    while i < len(expr):
        ch = expr[i]
        if quoted:
            if ch == "'":
                if i + 1 < len(expr) and expr[i + 1] == "'":
                    i += 1
                else:
                    quoted = False
        elif ch == "'":
            quoted = True
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0 and i != len(expr) - 1:
                return None                  # the first group closes before the end: "(a) & (b)"
        elif ch == "|" and depth == 1:
            out.append(expr[cut:i].strip())
            cut = i + 1
        i += 1
    out.append(expr[cut:-1].strip())
    return out if len(out) > 1 and all(out) else None


def _or(parts):
    parts = [p for p in dict.fromkeys(parts) if p]
    return "" if not parts else parts[0] if len(parts) == 1 else "(" + " | ".join(parts) + ")"


# Letters with a nukta are written two ways and the archive is not consistent:
# Odia ୟ is mostly the single character, the translator writes ଯ଼; Bengali য় is
# mostly two. NFC does not settle it (composition exclusions), so an added
# language's spelling is searched in both (tools/build_abbreviations_added.py).
_NUKTA = {"\u09dc": "\u09a1\u09bc", "\u09dd": "\u09a2\u09bc", "\u09df": "\u09af\u09bc",
          "\u0b5c": "\u0b21\u0b3c", "\u0b5d": "\u0b22\u0b3c", "\u0b5f": "\u0b2f\u0b3c"}


def _nukta_variants(w):
    """[w, ...] with every nukta letter in the joined and in the split form."""
    split = w
    for one, two in _NUKTA.items():
        split = split.replace(one, two)
    joined = split
    for one, two in _NUKTA.items():
        joined = joined.replace(two, one)
    return list(dict.fromkeys([w, joined, split]))


def _phrase_in(pos, groups):
    """Do the groups' words (any spelling of each) stand in a row, in order, in
    a segment's positions {lexeme: [position]}?"""
    ends = {p for v in groups[0] for p in pos.get(v, ())}
    for g in groups[1:]:
        ends = {q for v in g for q in pos.get(v, ()) if q - 1 in ends}
    return bool(ends)


# -- abbreviations -------------------------------------------------------------------
# An abbreviation typed as the whole query (MRAI, NHAI, RK, M R A I, M.R.A.I., gst)
# is searched as its LETTERS, in order and touching, in every script: the ASR writes
# a spoken abbreviation as letter names, spaced (एम आर ए आई), joined (एनएचएआई) or
# part-joined, and the English channels as MRAI / M.R.A.I. MRI (एम आर आई) and
# MRAP (एम आर ए पी) are other abbreviations, not near misses of MRAI.
# Measured 2026-09-24: typed MRAI found 0 (matched as typed only); "M R A I" made
# the letters separate words with "a" optional, so MRI and MRAP were Exact and the
# real एम आर ए आई was Distant "[words apart]".
ACRONYM_MAX = 6
# Partial (user, 2026-09-27: "IRDAI came in ET Now as IRDA"): the letters with ONE
# dropped from either end, at least this many left -- IRDAI -> IRDA, RDAI; HFCL ->
# HFC, FCL; nothing for GST or BJP. Measured over 14 days: IRDA +183, all the
# regulator; but a shorter run is often another name -- HFC is "HFC Bank" (HDFC
# misheard), BMC for BMCL is Mumbai's corporation, UPS for UPSC. Kept anyway
# (user's choice over "only when the full one is said nearby", which lost half of
# IRDA: ETNowSwadesh says आई आर डी ए and hardly ever IRDAI).
ACRONYM_PARTIAL_MIN = 3
# Who a Partial row is about (label_partials): a word in more than this share of
# all segments is an ordinary word (और, के, the, मंत्री, Mr), never part of a
# name; a matched word scoring under WHO_SPELLING is only a sound-alike (जोश).
WHO_COMMON_SHARE = 0.005
WHO_SPELLING = 0.9
WHO_LETTER_WORD_DOC = 300000     # a letter name more common than this is a word too (जी, के)
# Letter names per SCRIPT. Devanagari/Kannada/Tamil/Telugu are the hand-checked
# tables in translit_letters; Gujarati and Gurmukhi are the Devanagari names moved
# letter for letter (the Unicode blocks are parallel). The translit service's own
# tables for those languages are not used: its Marathi table names A "आय" and I
# "एआय", which would read one abbreviation as another.
_ACR_SCRIPTS = {"hindi": "devanagari", "marathi": "devanagari", "gujarati": "gujarati",
                "punjabi": "gurmukhi", "kannada": "kannada", "tamil": "tamil", "telugu": "telugu"}
# ...and the added languages' (translit_letters' own tables), searched in their
# own pass like every other added-language spelling (_acr_scripts)
_ACR_SCRIPTS_ALL = {**_ACR_SCRIPTS, "bengali": "bengali", "assamese": "bengali", "odia": "oriya",
                    "malayalam": "malayalam"}
_ACR_TABLE_LANGS = {"bengali": ("bengali", "assamese"), "oriya": ("odia",)}   # script -> its tables
_ACR_FROM_DEVANAGARI = {"gujarati": 0x0A80, "gurmukhi": 0x0A00}
_ACR_EXTRA = {"devanagari": {"i": ["आय"], "y": ["वाय"]}}      # Marathi spellings of I, Y
_ACR_SEP = r"[\s.\-/'’]*"


def _from_devanagari(word, base):
    out = []
    for ch in word:
        o = ord(ch)
        if 0x0900 <= o <= 0x097F:
            c = chr(base + o - 0x0900)
            if unicodedata.name(c, None) is None:
                return None
            ch = c
        out.append(ch)
    return "".join(out)


_VIRAMAS = "\u094d\u09cd\u0a4d\u0acd\u0b4d\u0bcd\u0c4d\u0ccd\u0d4d"
_CHILLU = {"\u0d7a": "\u0d23", "\u0d7b": "\u0d28", "\u0d7c": "\u0d30", "\u0d7d": "\u0d32",
           "\u0d7e": "\u0d33", "\u0d7f": "\u0d15"}     # Malayalam final letters -> their consonant


def _stems_of(w):
    """w, and w as an ending finds it: without its final virama (കോൺഗ്രസ് ->
    കോൺഗ്രസിൽ), a final chillu as its consonant (ജനതാദൾ -> ജനതാദളിൽ)."""
    out = [w]
    if w and w[-1] in _VIRAMAS:
        out.append(w[:-1])
    if w and w[-1] in _CHILLU:
        out.append(w[:-1] + _CHILLU[w[-1]])
    return out


def _acronym_table(script):
    """{letter: [name, ...]} for one script, or None."""
    base = translit_letters.LETTER_NAMES
    if script == "devanagari":
        t = {k: list(v) for k, v in base["hindi"].items()}
    elif script in _ACR_FROM_DEVANAGARI:
        t = {}
        for k, v in base["hindi"].items():
            conv = [c for c in (_from_devanagari(x, _ACR_FROM_DEVANAGARI[script]) for x in v) if c]
            if conv:
                t[k] = conv
    elif script in _ACR_TABLE_LANGS:
        t = {}
        for lang in _ACR_TABLE_LANGS[script]:
            for k, v in base.get(lang, {}).items():
                t[k] = list(dict.fromkeys(t.get(k, []) + list(v)))
        if not t:
            return None
    elif script in base:
        t = {k: list(v) for k, v in base[script].items()}
    else:
        return None
    for k, v in _ACR_EXTRA.get(script, {}).items():
        t[k] = list(dict.fromkeys(t.get(k, []) + v))
    return t


def _groupings(n):
    """Every split of n letters into consecutive runs: spaced, joined and between."""
    for mask in range(1 << (n - 1)):
        cuts, start = [], 0
        for i in range(1, n):
            if mask >> (i - 1) & 1:
                cuts.append((start, i))
                start = i
        cuts.append((start, n))
        yield cuts


def _acronym_shorter(letters):
    """The Partial runs of an abbreviation: one letter off either end."""
    if len(letters) - 1 < ACRONYM_PARTIAL_MIN:
        return []
    return list(dict.fromkeys([letters[:-1], letters[1:]]))


def _word_edge(text, a, b):
    """True if text[a:b] is not glued to a letter, mark or digit on either side."""
    def glued(ch):
        return unicodedata.category(ch)[0] in "LMN"
    return not (a > 0 and glued(text[a - 1])) and not (b < len(text) and glued(text[b]))


_LAST_WORD = re.compile(r"[\wऀ-෿‌‍]+$")
_FIRST_WORD = re.compile(r"^[\wऀ-෿‌‍]+")


def _neighbours(text, a, b):
    """The words either side of text[a:b], past spaces and dots."""
    left = _LAST_WORD.search(text[:a].rstrip(" .-/'’"))
    right = _FIRST_WORD.search(text[b:].lstrip(" .-/'’"))
    return (left.group(0) if left else "", right.group(0) if right else "")


# -- abbreviation full forms ------------------------------------------------------------
# The user's approved list (search_lists/abbreviations.json, built from the Yes rows of
# their sheet by tools/build_abbreviations.py; a search-only list, never the word bank):
# an abbreviation in the query also searches its full forms -- CM finds मुख्यमंत्री,
# चीफ मिनिस्टर, chief minister and the other languages' translations -- for EVERY
# meaning the list gives it (user, 2026-10-04: "if abbreviations stands for multiple
# forms then it is correct"). Only the forms the sheet showed and counted: never the
# abbreviation translated (MP -> सांसद only, AAP -> AIADMK). A full form is the term
# itself, so it ranks like a translation: Exact when typed alone; beside other words
# ("cm yogi") it must sit next to them, like any phrase. Rows marked "Both ways" also
# work in reverse: the full form (two words or more) typed as the whole query finds the
# abbreviation's letters. One way where the abbreviation has another meaning (CM = centimeter) or is
# a word (IT, US) -- and "in" typed in lower case is the word, never Indian Navy.
USE_FULL_FORMS = os.environ.get("HSEARCH_FULL_FORMS", "1") == "1"
# Every approved row works both ways, whatever the sheet's direction column says
# (user, 2026-10-10: "we can keep both ways for all abbreviations and full
# forms"): a full form of two or more words, typed whole, also finds its
# abbreviation's letters (india mobile congress -> IMC). 0 = the sheet's column
# (2,307 of 3,265 both ways). With the AND / OR / NOT switch on, a full form
# holding and / or / not is read as operators, as before.
FULL_FORMS_BOTH_WAYS = os.environ.get("HSEARCH_FULL_FORMS_BOTH_WAYS", "0") == "1"
# 0: a full form typed whole never searches its abbreviation (short form ->
# full form only). 1 = the sheet's "both ways" rows do, as since 2026-10-05.
FULL_FORMS_REVERSE = os.environ.get("HSEARCH_FULL_FORMS_REVERSE", "1") == "1"
# An abbreviation searched alone also searches each listed full form AS IF TYPED
# (every spelling, inflection, translation, sound-alike -- the full pipeline),
# so it finds at least what its full form does (user, 2026-10-10: IMC 926 vs
# India Mobile Congress 1,038 -- "in case of IMC we should have more results").
# The sheet's own forms are searched as before, on top. Up to FULL_FORM_TYPED_MAX
# meanings (CM: Chief Minister, Centimeter). 0 = the sheet's forms only.
FULL_FORM_AS_TYPED = os.environ.get("HSEARCH_FULL_FORM_AS_TYPED", "0") == "1"
FULL_FORM_TYPED_MAX = 3
# Only the Exact and Close rows of a full form searched as typed: its words
# apart (Distant) were mostly not the full form -- SC's "sub centre" brought
# 1,063 rows of सब ... केंद्र (सब = "all"), CM 1,008 of chief ... minister apart
# (user, 2026-10-12: "Exact + Close only").
FULL_FORM_TYPED_BANDS = ("exact", "close")
# A full form's plan -- its words understood (the services' answers) and the
# spellings and sound-alikes the vocabulary holds for each -- is kept on disk,
# one file per full form, so an abbreviation search runs only the match set:
# "waiting list" spent 6.5 s understanding and 7.75 s finding words, on every
# search (user, 2026-10-12: "build a speed cache first"). tools/
# warm_full_form_plans.py builds them nightly; a form without a plan, or with
# one older than FULL_FORM_PLAN_SEC, is planned on its search and kept.
FULL_FORM_PLANS = os.environ.get("HSEARCH_FULL_FORM_PLANS", "1") == "1"
FULL_FORM_PLAN_DIR = os.environ.get("HSEARCH_FULL_FORM_PLAN_DIR") or os.path.expanduser("~/.cache/hsearch/full_form_plans")
FULL_FORM_PLAN_SEC = float(os.environ.get("HSEARCH_FULL_FORM_PLAN_SEC", str(3 * 86400)))
FULL_FORM_PLAN_MEM = 512             # plans held in memory (the rest are read from disk)
# a service that did not answer, while the plan was made
_PLAN_DEGRADED = ("unavailable", "returned nothing")
# The code a plan was made by: pickled Slots are this module's (and phoneme's)
_PLAN_CODE = hashlib.sha1(b"".join(
    open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f), "rb").read()
    for f in ("hybrid_search.py", "phoneme.py"))).hexdigest()[:12]
# Switches that change what a plan holds without changing the code: a plan made
# with them on must not be served with them off, or the other way round.
_PLAN_FLAGS = f"alt{int(TRANSLATE_ALTERNATES)}:{TRANSLATE_ALT_N}:{TRANSLATE_ALT_EXACTNESS}:{TRANSLATE_ALT_MAX_WORDS}:cw{int(CHANNEL_WORDS)}"
FULL_FORMS_PATH = os.environ.get("HSEARCH_FULL_FORMS_PATH") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "search_lists", "abbreviations.json")
FULL_FORM_MAX_TOKENS = 3            # the longest abbreviation, in words: Dy. Speaker, Maj Gen
FULL_FORMS_RECHECK_SEC = 5
# The approved rows' full forms in the added languages (tools/build_abbreviations_added.py):
# kept apart from the approved list and searched only in the added pass.
FULL_FORMS_ADDED_PATH = os.environ.get("HSEARCH_FULL_FORMS_ADDED_PATH") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "search_lists", "abbreviations_added.json")

# -- Google-like search (user, 2026-10-07: "same results in capitals or small
# letters, understand the intent, no garbage -- police never shows policies";
# preview ~/Downloads/google_like_search_preview_2026-10-07.xlsx, 130 queries + 10
# boolean: Close 101,878 -> 12,437 rows, CAPS = small 47/47 (41/47 differed),
# Exact +1,014 words / +4,185 abbreviations / +6,166 multi-word names). Each part
# has its own switch; 0 rolls it back.
#   CASE_BLIND  typing never decides: the query is lower-cased and whether a word
#               is an abbreviation is read from the archive (search_vocab
#               upper_ratio -- how often the English channels write it in CAPITALS)
#   SPOKEN_ABBR an abbreviation said as a WORD is searched too (सेबी, नासा, इसरो)
#   GUARD       a spelling found by sound / near-spelling / low-ranked
#               transliteration counts only if the query is its best explanation
#   PER_WORD    each word of a multi-word query gets its own transliterations
#               (mad -> मैड), and any adjacent pair of spellings makes the phrase
#   ANCHOR      a multi-word name's spellings read off the transcripts beside a
#               trusted spelling of its other word (मैट / मैथ / मैडी संधु)
CASE_BLIND = os.environ.get("HSEARCH_CASE_BLIND", "1") == "1"
SPOKEN_ABBR = os.environ.get("HSEARCH_SPOKEN", "1") == "1"
GUARD = os.environ.get("HSEARCH_GUARD", "1") == "1"
PER_WORD = os.environ.get("HSEARCH_PERWORD", "1") == "1"
ANCHOR = os.environ.get("HSEARCH_ANCHOR", "1") == "1"
# No Partial tab for a multi-word query (user, 2026-10-07: "drop partial for
# multiword queries as it adds junk; the other tabs cover the query"). Measured
# on 92 multi-word queries: 146,982 Partial rows -- 80,106 the word beside ANOTHER
# name (other Sandhus, Vivek Joshi, Indira Gandhi, मध्य प्रदेश, Tata Sons), 48,985
# the word alone in another story, 8,973 not its spelling; only ~8,900 about the
# name itself. A word is no longer searched on its own; single-word searches keep
# Partial (IRDA for IRDAI). HSEARCH_MULTI_PARTIAL=1 brings it back.
MULTI_WORD_PARTIAL = os.environ.get("HSEARCH_MULTI_PARTIAL", "0") == "1"
# Word family inside a phrase (user, 2026-10-07: "india mobile congress" did not show
# the "indian mobile congress" row, nor the reverse; "I want once and for all
# solution -- each new day there will be new words"). In a multi-word query every
# word also matches its own family in the archive, no list: English the word +- a
# common ending (india <-> indian, korea <-> korean, market <-> markets, bengal <->
# bengali, japan <-> japanese); other scripts the same stem with a different short
# ending (इंडिया <-> इंडियन, भारत <-> भारतीय, कांग्रेस <-> कांग्रेसी). A family word
# counts only where the phrase stands TOGETHER -- Close, never Exact -- and never
# makes a Distant row ("Indian National Congress ... mobile" apart is junk).
WORD_FAMILY = os.environ.get("HSEARCH_WORD_FAMILY", "1") == "1"
FAMILY_EXACTNESS = 0.8
FAMILY_PER_SLOT = 30
# Plural, possessive and nationality endings only: -er / -ed / -ing make another
# thing (commission -> commissioner, 855 Close rows of the CEC in a test), and the
# family of a word under 4 letters is noise (mad -> madi). Other scripts get the
# family words' own transliterations (indian -> इंडियन): matching stems letter by
# letter let स्टॉप ("stop"), मार्ग, स्टाफ in under "stock market".
FAMILY_LATIN_ENDINGS = ("s", "es", "'s", "n", "an", "ian", "ns", "ans", "ians", "i", "is", "ese")
FAMILY_MIN_BASE = 4
FAMILY_TRANSLIT_RANKS = 2
# Only family words the English channels really write (ASR garbles like "westi",
# "southan" exist too), the most-used few per word; and all of a query's family
# words go to the transliterator in ONE call -- it costs per call (1-6 s), not per
# word: one family call each was +10-20 s on a first search.
FAMILY_MIN_DOC = 50
FAMILY_LATIN_PER_SLOT = 2
# Close holds what the operator MEANT, never a word that only sounds near it
# (user, 2026-10-07: "kapil dev" showed कमलदेव / कुलदेव / ಕಾಪಿದೆ / kiltivi,
# "barakhambe" 263 Close rows of प्रकारे, "matches of barakhambe should be
# Exact"). General rules, no word lists; HSEARCH_MEANT=0 rolls them back.
# A word found by SOUND is only ever a mishearing of a spelling the archive
# really writes for the word (its "own spelling" in that script: the typed word,
# its transliteration or translation, held ATTESTED_MIN_DOC+ times):
#   OWN SPELLING  a script with no own spelling (barakhambe: none in any script)
#                 -- what the archive writes there that sounds MEANT_SOUND+ like
#                 the typed word IS the word: Exact (बाराखंबा, barakamba, బారాఖంబా)
#   M1 LOOK-ALIKE a mishearing looks like an own spelling (ATTESTED_SPELL):
#                 प्रकारे is 43% like बाराखंबा
#   M2 OWN WORD   a mishearing (under MEANT_SOUND) is rarer than the real spelling -- under
#                 OWN_WORD_SHARE of it: kedriwal 26 / kejriwal 448, padnavis 42 /
#                 fadnavis 218 stay; रामनगर 723 / जामनगर 553, कपल ("couple") 1,276 /
#                 कपिल 4,018, प्रकारे 1,907 / बाराखंबा 26 are words of their own. Only
#                 OWN_WORD_MIN_DOC+ uses: at small counts garbles of a glued name are as
#                 common as each other (akhileshada 46, akhileshyadav 39)
#   M3 NO ANCHOR  in a script with no own spelling, a weaker sound-alike has
#                 nothing to be a mishearing of (कमलदेव, कुलदेव for "kapildev");
#                 a skeleton find (same consonants, see USE_SKELETON) still counts,
#                 and so does a joined word whose every piece sounds JOIN_PART_SOUND+
#                 like its typed word or that word's spelling in the script
#                 (உத்தர|ப்பிரதேச; not कमल|देव 0.77, राम|नगर 0.77, சந்தி|ப்பு 0.78)
# Same sound, other letters (MEANT_SAME_SOUND: sitaraman for sitharaman) is a
# spelling, never judged. One-word searches and the joined / split forms of a
# multi-word query; inside a phrase the other word is the evidence.
#   APART         words apart (Distant) never rest on a sound-alike: कपल
#                 ("couple") ... देव is not Kapil Dev; a one-word search has no
#                 Distant (its "distant" rows are sound-alikes under the Close bar)
#   NAMES         a name searched alone: its translation is never trimmed
#                 (सीतारामन -> सीताराम, a different name, 339 Close rows; tata ->
#                 తాత "grandfather"). In a phrase it is, as before: அருணாச்சல
#                 பிரதேச is பிரதேசம் in a compound. An anchored spelling in the
#                 typed script is a garble of it (Kapal Dev): Close, not Exact
MEANT = os.environ.get("HSEARCH_MEANT", "1") == "1"
MEANT_SOUND = 0.9
MEANT_MIN_LEN = 5
OWN_WORD_MIN_DOC = 100              # as GUARD_EVERYDAY_MIN_DOC: counts this small are noise
JOIN_PART_SOUND = 0.8
OWN_WORD_SHARE = 0.25
MEANT_SAME_SOUND = 0.97
# OWN SPELLING is Exact only in the OTHER scripts (user, 2026-10-10: "searched
# kajirwal and got khajarwal, kejirwal in exact"). In the typed script the typed
# spelling is the only exact one: an archive spelling there is still the word's
# own (the spelling its other sound-alikes are judged against) but Close; in
# another script it is the word written there, as a transliteration is
# (बाराखंबा for barakhambe). 0 = Exact in every script, as built on 2026-10-08.
MEANT_OTHER_SCRIPTS = os.environ.get("HSEARCH_MEANT_OTHER_SCRIPTS", "0") == "1"
MEANT_TYPED_GRADE = 0.84             # under the 0.85 Exact bar
# A single typed word this common (1% of all segments) is never what an operator
# monitors as a WORD: who, us, it, aap (= आप). If the archive says its
# abbreviation (डब्ल्यू एच ओ, यू एस, आम आदमी पार्टी) in ABBR_ATTESTED_MIN+ rows or
# has a listed full form, it is read as that abbreviation. Never a name (modi).
EVERYDAY_QUERY_SHARE = 0.01
ABBR_ATTESTED_MIN = 20
# Spoken-word abbreviations: 4+ letters that can be said as one word (no rb / nh /
# mr start -- RBI is never रबी, the rabi crop), the top transliteration held by
# the archive 20+ times, under 0.2% of its language's segments, and said as a
# word at least as often as letter by letter in that script. SEBI 1,007 -> 1,738.
SPOKEN_MIN_DOC = 20
SPOKEN_MAX_SHARE = 0.002
SPOKEN_MIN_LEN = 4
PRONOUNCEABLE_ONSETS = {"bl", "br", "cl", "cr", "dr", "fl", "fr", "gl", "gr", "pl", "pr", "sc", "sk", "sl", "sm",
                        "sn", "sp", "st", "sw", "tr", "tw", "th", "sh", "ch", "ph", "wh", "kr", "kh", "gh", "bh",
                        "dh", "qu"}
# The guard (see _guard). Measured traps, 2026-10-07:
#  - likeness must be judged against the query's TRUSTED spellings in that script
#    (typed, translation, top transliteration): against the English spelling
#    alone ("police" has a silent e) पोलीस and ಪೊಲೀಸ್ lost to "polish" (332 Exact);
#  - in a multi-word query the name's own transliterations are not judged -- the
#    other word is the evidence: judged, आंध्र ("everyday"), बंगाल ("bangal"),
#    ਮੈਡ ("maid") went, andhra pradesh Exact 1,551 -> 692.
GUARD_RIVAL_MIN_DOC = 50          # a rival English word the English channels use this often...
GUARD_RIVAL_RATIO = 0.01          # ...and at least 1% as often as the query
GUARD_RIVAL_SCORE = 0.85          # it must sound this much like the found spelling...
GUARD_RIVAL_MARGIN = 0.03         # ...and this much more than the query does
GUARD_SAME_SOUND = 0.95           # sitaraman / sitharaman: one name, not rivals
GUARD_EVERYDAY_SHARE = 0.0005     # a language's own everyday word: 0.05% of its segments
GUARD_EVERYDAY_MIN_DOC = 100      # ...and 100+ uses (Tamil is small: 0.05% is 12)
# Hindi postpositions / honorific the English channels glue onto a word when they
# write Hindi in Latin letters (modiji, policeko) -- like LATIN_SUFFIXES for English.
# Not -rs (tatars) or -ie (goldie): those make other words.
HINGLISH_ENDINGS = ("ji", "jee", "ka", "ke", "ki", "ko", "ne", "se", "me", "mein", "par", "pe",
                    "wala", "wale", "wali")
ENDINGS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "search_lists", "endings.json")
# Corpus-anchored spellings of a multi-word name: beside a trusted spelling of
# the other word ANCHOR_MIN_COUNT+ times and in ANCHOR_MIN_SHARE+ of all its uses,
# with the typed word's consonants (phoneme.skeleton). mad sandhu 61 -> 669 Exact.
ANCHOR_MIN_COUNT = 2
ANCHOR_MIN_SHARE = 0.01
ANCHOR_ROWS = 20000
_SCRIPT_LANGS = {"devanagari": ("hindi", "marathi"), "gujarati": ("gujarati",), "gurmukhi": ("punjabi",),
                 "telugu": ("telugu",), "kannada": ("kannada",), "tamil": ("tamil",), "latin": ("english",),
                 "bengali": ("bengali",), "oriya": ("odia",)}
# ...and every script phoneme reads, for the languages searched in their own pass
_SCRIPT_LANGS_ALL = {**_SCRIPT_LANGS, "bengali": ("bengali", "assamese"), "malayalam": ("malayalam",)}
_LANG_SCRIPT = {l: sc for sc, ls in _SCRIPT_LANGS_ALL.items() for l in ls}


def _row_key(r):
    """Result order: band; inside a band the core rows exactly as before (score,
    newest first), then an added language's rows, the strongest kind of
    variant first -- a row ranks by its weakest matched word."""
    added = r.get("group") == "added"
    tier = max((SOURCE_TIER.get(m.get("source"), 2) for m in r.get("matched") or []), default=0) if added else 0
    return (BANDS.index(r["band"]), 1 if added else 0, tier, -r["score"], -r["id"])


def _source(kind):
    """exact / transliteration / phonetic / translation, from a word's kind."""
    base = (kind or "").split("+")[0]
    if base in ("exact", "alias", "spoken as a word", "letters", "letters_joined"):
        return "exact"
    if base in ("transliteration", "anchored"):
        return "transliteration"
    if base in ("translation", "synonym", "family") or base.startswith("full form"):
        return "translation"
    return "phonetic"
_SOUND_KINDS = {"phonetic", "phonetic+inflection", "spelling", "asr_confusion"}
_english_words = None
_endings = None


def _english_dict():
    """Lower-case English dictionary words (the list translate.translatable uses)."""
    global _english_words
    if _english_words is None:
        found = set()
        for path in ("/usr/share/dict/american-english", "/usr/share/dict/british-english"):
            try:
                with open(path, encoding="utf-8", errors="ignore") as fh:
                    found.update(w.strip() for w in fh if w.strip().islower())
            except OSError:
                pass
        _english_words = found
    return _english_words


def _pronounceable(tok):
    """Can the letters be said as one word (SEBI, NASA, ISRO), not only spelled
    out (RBI, NHAI, MRAI, UPSC, SWFI)?"""
    t = tok.lower()
    if not re.search(r"[aeiou]", t):
        return False
    onset = re.match(r"[^aeiouy]*", t).group(0)
    if len(onset) >= 2 and onset[:2] not in PRONOUNCEABLE_ONSETS:
        return False
    return not re.search(r"[^aeiouy]{3,}", t)


def _case_ending(script, x, single_vowel=False):
    """Is x a productive ending in this script (search_lists/endings.json: Gujarati
    ની / માં, Telugu లో, Marathi च्या), not just a letter making another word?
    single_vowel: also one independent vowel letter (Gujarati ergative એ in
    મોદીએ) -- never a bare vowel sign (गोल्ड + ी is Goldy)."""
    global _endings
    if _endings is None:
        try:
            with open(ENDINGS_PATH, encoding="utf-8") as fh:
                _endings = json.load(fh)
        except (OSError, ValueError) as e:
            print(f"search endings unavailable ({e}); run tools/build_search_endings.py", flush=True)
            _endings = {}
    sc = _endings.get(script) or {}
    table = sc.get("endings") or {}
    if not table or not x:
        return False
    if len(x) == 1:
        name = unicodedata.name(x, "")
        return single_vowel and unicodedata.category(x) == "Lo" and "LETTER" in name and any(
            v in name for v in (" A", " E", " I", " O", " U", " AI", " AU")) and table.get(x, 0) >= 30
    return table.get(x, 0) >= max(30, 0.002 * sc.get("_n_words", 20000))


class _LazyPositions(dict):
    """{lexeme: [positions]} from a tsvector's text, each list parsed on first
    use: a row has ~100 lexemes and a match looks at two or three of them."""

    def __init__(self, pairs):
        super().__init__((lex.replace("''", "'"), p) for lex, p in pairs)

    def __getitem__(self, w):
        v = dict.__getitem__(self, w)
        if isinstance(v, str):
            v = [int(x.rstrip("ABCD")) for x in v.split(",")]
            dict.__setitem__(self, w, v)
        return v

    def get(self, w, default=None):
        return self[w] if w in self else default


class ChannelWords:
    """search_lists/channel_words.json in memory, reloaded when the file changes:
    {query key: {language: [word, ...]}} and the list's version; not_by_term the
    same for each entry's not_words (forms never matched for the term)."""

    def __init__(self, path):
        self.path, self.mtime, self.checked = path, None, 0.0
        self.by_term, self.version, self.not_by_term = {}, None, {}
        self.lock = threading.Lock()

    def get(self):
        now = time.time()
        if now - self.checked >= FULL_FORMS_RECHECK_SEC:
            self.checked = now
            try:
                mtime = os.path.getmtime(self.path)
            except OSError:
                mtime = None
            if mtime != self.mtime:
                with self.lock:
                    if mtime != self.mtime:
                        self._load(mtime)
        return self.by_term, self.version

    def _load(self, mtime):
        by_term, not_by_term = collections.defaultdict(dict), collections.defaultdict(dict)
        version = None
        if mtime is not None:
            try:
                with open(self.path, encoding="utf-8") as fh:
                    data = json.load(fh)
                version = data.get("version")
                for e in data.get("entries") or []:
                    key = FullForms.key(e.get("term"))
                    words = [unicodedata.normalize("NFC", w).strip() for w in e.get("words") or [] if w and w.strip()]
                    nots = [unicodedata.normalize("NFC", w).strip() for w in e.get("not_words") or [] if w and w.strip()]
                    if key and e.get("lang") and words:
                        by_term[key].setdefault(e["lang"], []).extend(words)
                    if key and e.get("lang") and nots:
                        not_by_term[key].setdefault(e["lang"], []).extend(nots)
            except Exception as ex:          # keep the list already loaded; retried on the next change
                print(f"[hsearch] channel words not loaded: {ex}", flush=True)
                self.mtime = mtime
                return
        self.by_term, self.version, self.mtime = dict(by_term), version, mtime
        self.not_by_term = dict(not_by_term)


class FullForms:
    """The list in memory, reloaded when its file changes."""

    def __init__(self, path, added_path=None):
        self.path, self.mtime, self.checked, self.n = path, None, 0.0, 0
        self.added_path = added_path
        self.by_abbr, self.by_form = {}, {}
        self.by_full, self.owner = {}, {}   # full form -> entries; (lang, translation) -> full forms
        self.lock = threading.Lock()

    def get(self):
        now = time.time()
        if now - self.checked >= FULL_FORMS_RECHECK_SEC:
            self.checked = now
            try:
                mtime = os.path.getmtime(self.path)
            except OSError:
                mtime = None
            try:                             # either file changing reloads both
                mtime = (mtime, os.path.getmtime(self.added_path)) if self.added_path else mtime
            except OSError:
                mtime = (mtime, None)
            if mtime != self.mtime:
                with self.lock:
                    if mtime != self.mtime:
                        self._load(mtime)
        return self.by_abbr, self.by_form

    @staticmethod
    def key(text):
        return tuple(t.lower() if t.isascii() else t for t in _TOKEN.findall(unicodedata.normalize("NFC", text or "")))

    def _load(self, mtime):
        by_abbr, by_form, n = collections.defaultdict(list), collections.defaultdict(list), 0
        by_full, owner = collections.defaultdict(list), collections.defaultdict(set)
        added = self._load_added()
        if (mtime[0] if isinstance(mtime, tuple) else mtime) is not None:
            try:
                with open(self.path, encoding="utf-8") as fh:
                    data = json.load(fh)
            except Exception as e:           # keep the list already loaded; retried on the next change
                print(f"full forms: cannot read {self.path}: {e!r}", flush=True)
                return
            for e in data.get("entries", []):
                forms = [{"kind": f["kind"], "lang": f["lang"], "text": f["text"],
                          "groups": [tuple(g) for g in f["words"]]}
                         for f in e.get("forms", []) if f.get("words") and all(f["words"])]
                key = self.key(e.get("abbr"))
                if not forms or not key:
                    continue
                phrases = [" <-> ".join(_or([_lex(w) for w in g]) for g in f["groups"]) for f in forms]
                entry = {"abbr": e["abbr"], "full": e["full"], "both_ways": bool(e.get("both_ways")) or FULL_FORMS_BOTH_WAYS,
                         "forms": forms, "expr": _or(["(" + p + ")" for p in phrases])}
                # the added languages' forms: searched only by their own pass
                fa = added.get((e["abbr"], e["full"]), [])
                if fa:
                    entry["forms_added"] = fa
                    entry["expr_added"] = _or(["(" + " <-> ".join(_or([_lex(w) for w in g]) for g in f["groups"]) + ")"
                                               for f in fa])
                n += 1
                by_abbr[key].append(entry)
                by_full[self.key(e["full"])].append(entry)
                for f in forms + fa:
                    if f["kind"] in ("translation", "override"):
                        owner[(f["lang"], f["text"])].add(e["full"].lower())
                if len(key) > 1 and all(len(t) == 1 for t in key):
                    by_abbr[("".join(key),)].append(entry)          # A&N typed as AN
                if entry["both_ways"]:
                    # Two words or more: "junior" or मुख्यालय typed alone is the
                    # word, and its letters (J R) are mostly someone's initials.
                    for f in forms:
                        fk = tuple(g[0] for g in f["groups"])
                        if len(fk) >= 2 and entry not in by_form[fk]:
                            by_form[fk].append(entry)
        self.by_abbr, self.by_form, self.n, self.mtime = dict(by_abbr), dict(by_form), n, mtime
        self.by_full, self.owner = dict(by_full), dict(owner)
        n_added = sum(1 for es in by_abbr.values() for e in es if e.get("forms_added"))
        print(f"full forms: {n} loaded from {self.path}"
              + (f"; added languages for {n_added} ({self.added_path})" if added else ""), flush=True)

    def _load_added(self):
        """{(abbr, full): [form]} from the added languages' file, or {}."""
        if not self.added_path:
            return {}
        try:
            with open(self.added_path, encoding="utf-8") as fh:
                data = json.load(fh)
        except OSError:
            return {}
        except ValueError as e:
            print(f"full forms: cannot read {self.added_path}: {e!r}", flush=True)
            return {}
        out = {}
        for e in data.get("entries", []):
            forms = [{"kind": f["kind"], "lang": f["lang"], "text": f["text"], "groups": [tuple(g) for g in f["words"]]}
                     for f in e.get("forms", []) if f.get("words") and all(f["words"])]
            if forms:
                out[(e["abbr"], e["full"])] = forms
        return out

    @staticmethod
    def in_tsv(tsv, forms):
        """(entry, form, words) of the first full form whose every word is in the
        segment; cheap, for highlighting rows the tsquery already matched."""
        for e, f in forms:
            got = []
            for g in f["groups"]:
                w = next((w for w in g if "'" + w.replace("'", "''") + "':" in tsv), None)
                if w is None:
                    break
                got.append(w)
            else:
                return e, f, got
        return None

    @staticmethod
    def spans(pos, forms):
        """Every place a full form is said: (entry, form, words, first, last position)."""
        out = []
        for e, f in forms:
            g0 = f["groups"][0]
            for p in sorted({p for w in g0 for p in pos.get(w, ())}):
                got = []
                for k, g in enumerate(f["groups"]):
                    w = next((w for w in g if p + k in pos.get(w, ())), None)
                    if w is None:
                        break
                    got.append(w)
                else:
                    out.append((e, f, got, p, p + len(got) - 1))
        return out

    @staticmethod
    def said(text, tsv, forms):
        """(entry, form, words) of the full form as this row SAYS it: its words
        touching, in order. in_tsv alone named the first form whose words are
        anywhere in the row, so an IMC row saying इंडिया मोबाइल कांग्रेस with a
        भारत later in it was labelled भारत मोबाइल कांग्रेस -- not on the page,
        which then marked the words one by one as "found apart" (user,
        2026-10-08; 1,360 rows in 14 days, SC 896: "supreme court of india"
        for "supreme court"). Positions for every row cost CM 0.24 -> 2.6 s,
        so in_tsv's reading stands when the row has it as a whole phrase, and
        only the others are read by position."""
        hit = FullForms.in_tsv(tsv, forms)
        if hit and _phrase_re(tuple(hit[2])).search(text or ""):
            return hit
        sp = FullForms.spans(_LazyPositions(_TSV.findall(tsv)), forms)
        return sp[0][:3] if sp else hit


@functools.lru_cache(maxsize=4096)
def _phrase_re(words):
    """The words one after another as whole words, any case: a reading the page
    finds as written (hsearch_app._row_highlight allows these separators and
    more)."""
    edge = r"[\wऀ-෿\u200c\u200d]"
    return re.compile(rf"(?<!{edge})" + r"\s+".join(re.escape(w) for w in words) + rf"(?!{edge})", re.I)


def phon_threshold(ph):
    """Adaptive acceptance: short readings must match almost exactly (plan:
    'a 50% match means something different for 5 characters and 20')."""
    w = phoneme.weight(ph)
    return 0.92 if w <= 3 else 0.84 if w <= 5 else 0.78 if w <= 8 else 0.72


def trgm_threshold(tok):
    n = len(tok)
    return 1.0 if n <= 3 else 0.6 if n <= 6 else 0.5


def near_budget(k):
    n = len(k)
    return 0 if n <= 3 else 1 if n <= 6 else 2


class Slot:
    """One query token and everything understanding produced for it."""

    def __init__(self, token, latin, optional=False):
        self.token, self.latin, self.optional = token, latin, optional
        self.readings = []            # (phon, conf, kind, source form)
        self.forms = {}               # exact spelling -> (conf, kind)
        self.words = {}               # accepted corpus word -> info
        self.attested = {}            # script -> known forms the corpus holds
        self.name_like = not latin    # set from English capitalization in understand()
        self.corrected = None         # "did you mean" spelling, when one was used
        self.acronym = False          # written ALL CAPS in English transcripts (NHAI, NDTV)
        self.typed_acronym = False    # typed in capitals / without a vowel
        self.sound_only = False       # an alternative spacing: no translation, no did-you-mean
        self.added = {}               # an ADDED language's spelling -> (conf, kind, {language})
        self.added_words = {}         # ...and the corpus words its own pass accepted
        self.new_forms = set()        # translations only DICT_WORDS admits (on top of the budget)
        self.new_cands = {}
        self.added_new, self.added_old = set(), set()   # the same, for an added language's pass
        self.blocked = ()             # the channel-words list's not_words for this query: never matched, nor their endings

    def add_added(self, form, conf, kind, lang):
        """A spelling in an added language: kept apart, searched in its own pass
        (in both nukta forms, ADDED_NUKTA)."""
        for f in (_nukta_variants(form) if ADDED_NUKTA else [form]):
            old = self.added.get(f)
            langs = (old[2] if old else set()) | {lang}
            if not old or old[0] < conf:
                self.added[f] = (conf, kind, langs)
            else:
                self.added[f] = (old[0], old[1], langs)

    def add_form(self, form, conf, kind):
        form = form.lower() if phoneme.script_of(form) == "latin" else form
        if form and (form not in self.forms or self.forms[form][0] < conf):
            self.forms[form] = (conf, kind)
        ph = phoneme.phones(form)
        if ph and not any(r[0] == ph for r in self.readings):
            self.readings.append((ph, conf, kind, form))


# The scoring pool. Only the search service starts it (start_score_pool), so
# nothing else that imports this module starts processes. Spawned, not forked:
# the engine holds a DB connection pool and threads, and a forked child can
# inherit a lock some other thread was holding.
_score_pool = None
_score_pool_on = False
_score_pool_lock = threading.Lock()


def start_score_pool():
    global _score_pool_on
    _score_pool_on = SCORE_WORKERS > 1
    _get_score_pool()


def _get_score_pool():
    global _score_pool
    with _score_pool_lock:
        if _score_pool is None and _score_pool_on:
            import multiprocessing
            _score_pool = multiprocessing.get_context("spawn").Pool(SCORE_WORKERS)
        return _score_pool


def _drop_score_pool():
    global _score_pool
    with _score_pool_lock:
        if _score_pool is not None:
            _score_pool.terminate()
            _score_pool = None


def _score_chunk(args):
    """One worker's share: (result, the segment's lexemes) per row, in order."""
    items, req = args
    out = []
    score = Engine._chain_segment if PER_WORD else Engine._score_segment
    for r, lvl in items:
        pos = Engine._positions(r[2])
        out.append((score(r, lvl, req, pos), list(pos)))
    return out


class Engine:
    def __init__(self, dsn=None, minconn=2, maxconn=24):
        self.pool = psycopg2.pool.ThreadedConnectionPool(minconn, maxconn, dsn or os.environ["PG_DSN"])
        self._svc_cache, self._lock = {}, threading.Lock()
        self._attest_cache = {}              # translator alternate -> written in some transcript?
        self._plans = collections.OrderedDict()       # plan file -> (mtime, pickled plan)
        with self.conn() as con:
            cur = con.cursor()
            if USE_WORDBANK:                 # costs learned from word-bank pairs
                cur.execute("SELECT a, b, cost FROM asr_phoneme_costs")
                phoneme.learn({(a, b): c for a, b, c in cur.fetchall()})
            cur.execute("SELECT count(*) FROM segments")
            self.n_segments = cur.fetchone()[0]
            cur.execute("SELECT sl.language, count(*) FROM segments s JOIN slots sl ON sl.id = s.slot_id GROUP BY 1")
            self.lang_segments = {l: n for l, n in cur.fetchall() if l}
        self.transcribed = set()
        self.reload_languages()
        self.reload_keys()
        self.full_forms = FullForms(FULL_FORMS_PATH, FULL_FORMS_ADDED_PATH)
        self.channel_words = ChannelWords(CHANNEL_WORDS_PATH)
        if USE_FULL_FORMS:
            self.full_forms.get()
        self.sem = None
        if USE_SEMANTIC:            # off (user: no meaning search); loaded only if switched on
            try:
                import semantic_index
                self.sem = semantic_index.SemanticIndex.load()
            except Exception as e:          # the lexical/phonetic engine works without it
                self.sem_error = str(e)

    # -- infrastructure -------------------------------------------------------
    class _Con:
        def __init__(self, pool):
            self.pool = pool

        def __enter__(self):
            self.con = self.pool.getconn()
            self.con.set_session(readonly=True, autocommit=True)
            return self.con

        def __exit__(self, *exc):
            self.pool.putconn(self.con)

    def conn(self):
        return Engine._Con(self.pool)

    def reload_keys(self):
        """Distinct coarse keys in memory for the edit-distance channel."""
        t = time.time()
        with self.conn() as con:
            cur = con.cursor()
            cur.execute("SELECT DISTINCT k1 FROM search_vocab WHERE length(k1) >= 3")
            self.k1_list = [r[0] for r in cur.fetchall()]
            # How common each sound key is in the Indic archive: decides whether
            # both halves of a split ("chandra" + "prakash") are real words.
            cur.execute("SELECT v.k1, max(sv.doc) FROM search_vocab v JOIN segments_vocab sv ON sv.term = v.term "
                        "WHERE v.script <> 'latin' AND length(v.k1) >= 2 GROUP BY v.k1")
            self.k1_doc = dict(cur.fetchall())
            # Name parts the English transcripts write, CAPITALIZED: a split is
            # only real when both halves are ("Chandra"+"Prakash", "Som"+"Nath"),
            # not fragments whose sound key happens to match ("chandr"+"aprakash")
            # and not ordinary words ("pas"+"sport" found पास सपोर्ट, "luck"+"now").
            cur.execute("SELECT v.term FROM search_vocab v JOIN segments_vocab sv ON sv.term = v.term "
                        "WHERE v.script = 'latin' AND sv.doc >= %s AND v.cap_n >= 5 AND v.cap_ratio >= %s",
                        (SPLIT_LATIN_DOC, NAME_CAP_RATIO))
            self.latin_names = {r[0] for r in cur.fetchall()}
            # The guard's rivals: every Latin word the English channels use
            # GUARD_RIVAL_MIN_DOC+ times, by sound key (30,787 words, 0.3 s).
            cur.execute("SELECT v.term, v.phon, v.k1, v.k2, sv.doc FROM search_vocab v "
                        "JOIN segments_vocab sv ON sv.term = v.term "
                        "WHERE v.script = 'latin' AND sv.doc >= %s AND length(v.term) >= 3",
                        (GUARD_RIVAL_MIN_DOC,))
            by_k1, by_k2, latin_doc = collections.defaultdict(list), collections.defaultdict(list), {}
            for term, phon, k1, k2, doc in cur.fetchall():
                latin_doc[term] = doc
                if phon:
                    by_k1[k1].append((term, phon, doc))
                    by_k2[k2].append((term, phon, doc))
            self.rivals_k1, self.rivals_k2, self.latin_doc = by_k1, by_k2, latin_doc
        self._case_cache = {}
        self.keys_loaded = time.time() - t

    def _share_languages(self):
        """Languages holding at least ARCHIVE_LANG_SHARE of the segments. A
        translation into a language the archive barely has is how 'ola' became
        Bodo अला and matched 260 Hindi segments (memory); here बाना/हाड़ for
        "flood" came the same way."""
        return {l for l, n in self.lang_segments.items() if n >= ARCHIVE_LANG_SHARE * self.n_segments}

    def added_languages(self):
        """The languages searched in a pass of their own (see CORE_LANGS): every
        enabled channel's language outside CORE_LANGS. None with the switch off."""
        if TRANSCRIBED_LANGS is None:
            return []
        core_scripts = {_LANG_SCRIPT.get(l) for l in CORE_LANGS}
        return sorted(l for l in self._share_languages() | self.transcribed
                      if l not in CORE_LANGS and _LANG_SCRIPT.get(l) not in core_scripts | {None})

    def archive_languages(self):
        """Every language searched: the share rule's, and the added ones. No
        channel is Bodo or Maithili, so neither comes back."""
        added = set(self.added_languages())
        return sorted(self._share_languages() | added)

    def reload_languages(self):
        """Languages of the enabled channels -> self.transcribed. True when the
        set changed, so the caller can drop answers built on the old one."""
        if TRANSCRIBED_LANGS is None:
            return False
        with self.conn() as con:
            cur = con.cursor()
            cur.execute("SELECT DISTINCT language FROM channel_config WHERE enabled = 1")
            got = {r[0] for r in cur.fetchall() if r[0] in _LANG_SCRIPT
                   and (TRANSCRIBED_LANGS == "all" or r[0] in TRANSCRIBED_LANGS)}
        changed, self.transcribed = got != self.transcribed, got
        if changed:
            self._added_letters = None           # their letter names follow the languages
        return changed

    def translit_languages(self):
        """The core languages' transliterations -- what every caller gets by
        default. An added language is asked for separately (added=True), so no
        core rule can see its spellings: _pieces_ok kept Malayalam ഉത്തർപ്രദേശ്
        in the core pass of "uttarpradesh" once Malayalam came in one response."""
        added = set(self.added_languages())
        return [l for l in self.archive_languages() if l != "english" and l not in added]

    def _service(self, kind, word, added=False):
        langs = (self.added_languages() if added else self.translit_languages()) if kind == "translit" else None
        if kind == "translit" and not langs:
            return {}, None
        if kind in ("translate", "alternates") and TRANSLATE_ARCHIVE_ONLY:
            langs = [l for l in self.archive_languages() if l != "english"]
            if not langs:
                return {}, None
        key = (kind, word, tuple(langs)) if langs else (kind, word)
        with self._lock:
            if key in self._svc_cache:
                return self._svc_cache[key], None
        urls = TRANSLIT_URLS if kind == "translit" else TRANSLATE_URLS

        def ask(url, part):
            if kind == "translit":
                r = requests.get(f"{url}/transliterate", timeout=SERVICE_TIMEOUT,
                                 params={"word": word, "topk": TRANSLIT_TOPK, "langs": ",".join(part)})
            elif kind == "alternates":
                r = requests.get(f"{url}/alternates", timeout=TRANSLATE_ALT_WAIT,
                                 params={"word": word, "n": TRANSLATE_ALT_N, **({"langs": ",".join(part)} if part else {})})
            else:
                r = requests.get(f"{url}/translate", timeout=SERVICE_TIMEOUT,
                                 params={"word": word, **({"langs": ",".join(part)} if part else {})})
            r.raise_for_status()
            return r.json() or {}
        try:
            k = min(len(urls), len(langs)) if langs else 1
            if k > 1:                                # the languages split across the copies, asked at once
                with ThreadPoolExecutor(k) as ex:
                    parts = list(ex.map(ask, urls[:k], [langs[i::k] for i in range(k)]))
                data = {}
                for part in parts:
                    data.update(part)
            else:
                data = ask(urls[0], langs)
        except Exception as e:                       # loud, and never cached
            if kind == "alternates" and isinstance(e, requests.exceptions.Timeout):
                return {}, "translation alternates unavailable: still being prepared, the next search has them"
            name = {"translit": "transliteration", "alternates": "translation alternates"}.get(kind, "translation")
            return {}, f"{name} unavailable: {str(e)[:120]}"
        if not data:
            return {}, f"{kind} returned nothing"
        with self._lock:
            self._svc_cache[key] = data
        return data, None

    def _attested_alternates(self, alternates, translation, added_translation, langs):
        """{lang: [form, ...]}: the translator's lower-ranked answers that some
        transcript writes EXACTLY, in rank order, minus the forms the top answer
        already gave. One word: in segments_vocab. Several words: each in
        segments_vocab and, side by side in that order, in one segment (the
        phrase tsquery on the archive's GIN index). Nothing else is searched:
        an unattested alternate is a guess no broadcast made."""
        have = {l: set(f for f in (translation or {}).get(l, []) + (added_translation or {}).get(l, []))
                for l in langs}
        cand = {}
        for lang, forms in (alternates or {}).items():
            if lang not in langs:
                continue
            for f in forms or []:
                f = unicodedata.normalize("NFC", f).strip()
                if f and f not in have[lang] and _TOKEN.findall(f):
                    cand.setdefault(lang, []).append(f)
        todo = sorted({f for fs in cand.values() for f in fs} - set(self._attest_cache))
        if todo:
            toks = {f: _TOKEN.findall(f) for f in todo}
            found = {}
            with self.conn() as con:
                cur = con.cursor()
                cur.execute("SELECT term FROM segments_vocab WHERE term = ANY(%s) AND doc > 0",
                            (sorted({t for ts in toks.values() for t in ts}),))
                words = {r[0] for r in cur.fetchall()}
                cur.execute("SET enable_seqscan = off")
                cur.execute("SET statement_timeout = 3000")
                try:
                    for f, ts in toks.items():
                        ok = all(t in words for t in ts)
                        if ok and len(ts) > 1:
                            try:
                                cur.execute("SELECT 1 FROM segments s WHERE s.tsv @@ to_tsquery('hindi_fts', %s) LIMIT 1",
                                            (" <-> ".join(_lex(t) for t in ts),))
                                ok = cur.fetchone() is not None
                            except psycopg2.Error:    # a phrase too slow to prove is not attested
                                ok = False
                        found[f] = ok
                finally:
                    cur.execute("RESET statement_timeout")
                    cur.execute("RESET enable_seqscan")
            with self._lock:
                if len(self._attest_cache) > 50000:
                    self._attest_cache.clear()
                self._attest_cache.update(found)
        return {l: [f for f in fs if self._attest_cache.get(f)] for l, fs in cand.items()
                if any(self._attest_cache.get(f) for f in fs)}

    # -- 1. query understanding ------------------------------------------------
    def understand(self, query, sound_only=False, filters=None, alternates=True):
        """filters: the search window, for the corpus-anchored spellings (ANCHOR);
        without it (initials / full-form helpers) nothing is anchored."""
        q = unicodedata.normalize("NFC", query or "").strip()
        raw_tokens = _TOKEN.findall(q)
        latin_q = all(phoneme.script_of(t) in ("latin", "other") for t in raw_tokens)
        slots = []
        for t in raw_tokens:
            is_latin = phoneme.script_of(t) == "latin"
            tok = t.lower() if is_latin else t
            s = Slot(tok, is_latin, optional=(tok in STOP and len(raw_tokens) > 1))
            s.sound_only = sound_only
            # Typed in capitals (MRAI, RK) or no vowel at all (gst): an acronym,
            # whatever the English transcripts say -- MRAI is too rare there to
            # have statistics, and was read as the word मरई.
            s.typed_acronym = is_latin and len(t) >= 2 and (t.isupper() or not re.search(r"[aeiouy]", tok))
            s.add_form(tok, 1.0, "exact")
            for r in phoneme.readings(tok)[1:]:
                s.readings.append((r, 0.97, "reading", tok))
            if EXPAND_ACRONYMS and is_latin and 2 <= len(tok) <= 6 and (t.isupper() or not re.search(r"[aeiou]", tok)):
                letters = "".join(LETTER_NAMES.get(c, "") for c in tok)
                s.readings.append((phoneme.phones(letters), 0.95, "letters", tok.upper()))
            slots.append(s)
        phrases, warnings = [], []
        if not slots:
            return slots, phrases, warnings
        if latin_q:
            with self.conn() as con:
                cur = con.cursor()
                aliases = []
                if USE_WORDBANK:             # english_spelling -> word-bank forms
                    cur.execute("SELECT form, kind FROM search_aliases WHERE alias = %s",
                                (" ".join(s.token for s in slots),))
                    aliases = cur.fetchall()
                cur.execute("SELECT term, cap_n, cap_ratio, upper_ratio FROM search_vocab WHERE term = ANY(%s)",
                            ([s.token for s in slots],))
                case = {t: (n or 0, r or 0.0, u or 0.0) for t, n, r, u in cur.fetchall()}
            for s in slots:
                n, r, u = case.get(s.token, (0, 0.0, 0.0))
                # a word the English channels never wrote is most likely a name
                s.name_like = r >= NAME_CAP_RATIO if n >= 5 else True
                s.acronym = s.typed_acronym or (n >= 5 and u >= ACRONYM_UPPER_RATIO) \
                    or any(x[2] == "letters" for x in s.readings)
            # A query holding an abbreviation is never translated (below), so it
            # does not wait for the translator either: the service is serial,
            # and "cm fadnavis" queued behind its own discarded translation.
            with ThreadPoolExecutor(4) as ex:
                ft = ex.submit(self._service, "translit", " ".join(s.token for s in slots))
                fa = ex.submit(self._service, "translit", " ".join(s.token for s in slots), True)
                fl = ex.submit(self._service, "translate", " ".join(s.token for s in slots)) \
                    if USE_TRANSLATE and not sound_only and not any(s.acronym for s in slots) else None
                fx = ex.submit(self._service, "alternates", " ".join(s.token for s in slots)) \
                    if fl is not None and TRANSLATE_ALTERNATES and alternates and len(slots) <= TRANSLATE_ALT_MAX_WORDS else None
                translit, w1 = ft.result()
                added_translit, w3 = fa.result()
                translation, w2 = fl.result() if fl else ({}, None)
                alternates, w4 = fx.result() if fx else ({}, None)
            translit = {**(translit or {}), **(added_translit or {})}     # parted by language below
            warnings += list(dict.fromkeys(w for w in (w1, w2, w3, w4) if w))
            for s in slots:
                if EXPAND_ACRONYMS and s.acronym and not any(x[2] == "letters" for x in s.readings):
                    letters = "".join(LETTER_NAMES.get(c, "") for c in s.token)
                    s.readings.append((phoneme.phones(letters), 1.0, "letters", s.token.upper()))
            keep = set(self.archive_languages())
            added_translation = {l: f for l, f in (translation or {}).items() if l in self.added_languages()}
            keep -= set(self.added_languages())
            translation = {l: f for l, f in (translation or {}).items() if l in keep}
            if any(s.acronym for s in slots):
                translation = {}            # NDTV "translated" to व्हील: acronyms have no meaning to translate
                added_translation = {}
                alternates = {}
            elif APPROVED_TRANSLATIONS and USE_FULL_FORMS and (translation or added_translation):
                translation, added_translation = self._approved_translations(
                    " ".join(s.token for s in slots), translation, keep, added_translation)
            # the translator's lower-ranked answers, only those a transcript writes exactly
            alternates = self._attested_alternates(alternates, translation, added_translation,
                                                   keep | set(self.added_languages())) if alternates else {}
            variants = []
            if USE_SYNONYMS and translation and not any(s.name_like for s in slots if not s.optional):
                # Synonyms only for words, never names ("modi" -> ગાંધી by the
                # wrong sense, memory). Below exactness 0.85, so they can reach
                # Close but never Exact.
                try:
                    for lang, forms in synonyms.expand(translation).items():
                        if lang in keep:
                            for f in forms[:6]:
                                variants.append((f.replace("_", " "), 0.8, "synonym"))
                except Exception as e:
                    warnings.append(f"synonyms unavailable: {str(e)[:80]}")
            # An added language's spellings go to slot.added, searched in a pass
            # of their own; every other language's exactly as before.
            added = set(self.added_languages())
            variants = [v + (None,) for v in variants]
            for lang, cands in (translit or {}).items():
                for rank, c in enumerate(cands[:TRANSLIT_TOPK]):
                    variants.append((c, 1.0 - 0.04 * rank, "transliteration", lang))
            # (the translator gives at most two a language; an approved full form's
            # translation comes third, _approved_translations)
            for lang, forms in (translation or {}).items():
                for rank, f in enumerate(forms[:3]):
                    variants.append((f, 0.95 - 0.05 * rank, "translation", lang))
            for lang, forms in (added_translation or {}).items():
                for rank, f in enumerate(forms[:3]):
                    variants.append((f, 0.95 - 0.05 * rank, "translation", lang))
            for lang, forms in alternates.items():
                for f in forms:
                    variants.append((f, TRANSLATE_ALT_EXACTNESS, "translation", lang))
            channel_forms, channel_version = set(), None
            if CHANNEL_WORDS and not any(s.acronym for s in slots):
                by_term, channel_version = self.channel_words.get()
                for lang, words in by_term.get(tuple(s.token for s in slots), {}).items():
                    if lang in keep or lang in added:
                        for w in words:
                            variants.append((w, CHANNEL_WORDS_EXACTNESS, "translation", lang))
                            channel_forms.add(w)
                # the list's not_words: out of the translations here, out of every pass's words (_slot_words)
                nots = self.channel_words.not_by_term.get(tuple(s.token for s in slots), {})
                if nots:
                    variants = [v for v in variants if not (v[3] in nots and any(v[0].startswith(b) for b in nots[v[3]]))]
                    for s in slots:
                        s.blocked = tuple(sorted({b for bs in nots.values() for b in bs}))
            for form, kind in aliases:
                variants.append((form, 1.0 if kind == "correct" else 0.95,
                                 "alias" if kind == "correct" else "asr_alias", None))
            required = [s for s in slots if not s.optional]
            agreed = self._agreed_names(required, {**(translation or {}), **(added_translation or {})}) \
                if NAME_AGREE and (translation or added_translation) else {}
            used = []                        # what the query is searched as (query_variants)
            added_phrases = []               # an added language's translation of another length
            for form, conf, kind, lang in variants:
                toks = _TOKEN.findall(form)
                if kind == "translation" and not self._name_translation_ok(required, toks, agreed=agreed):
                    continue
                if len(toks) in (len(slots), len(required)):
                    pairs = self._align(required, toks, agreed=agreed) if kind == "translation" \
                        else zip(slots if len(toks) == len(slots) else required, toks)
                    pairs = list(pairs)
                    # what the rules before DICT_WORDS / NAME_AGREE made of it: those
                    # pairs compete for the budgets as ever, the rest come on top
                    newer = kind == "translation" and (TRANSLATE_DICT_WORDS or NAME_AGREE)
                    old = set()
                    if newer and self._name_translation_ok(required, toks, dict_words=False):
                        old = {(s.token, t) for s, t in self._align(required, toks, dict_words=False)}
                    for s, t in pairs:
                        if lang in added:
                            s.add_added(t, conf, kind, lang)
                            if newer:
                                (s.added_old if (s.token, t) in old else s.added_new).update(
                                    _nukta_variants(t) if ADDED_NUKTA else [t])
                        elif newer and (s.token, t) not in old:
                            # only DICT_WORDS / NAME_AGREE admits it: searched on top
                            # of the spelling budget and without a reading (slot_words)
                            if conf > s.new_cands.get(t, (0.0, kind))[0]:
                                s.new_cands[t] = (conf, kind)
                        else:
                            s.add_form(t, conf, kind)
                    used.append({"form": form, "kind": kind, "lang": lang})
                elif lang not in added:
                    phrases.append((form, conf, kind))
                    used.append({"form": form, "kind": kind, "lang": lang})
                elif ADDED_PHRASES and kind == "translation" and toks:
                    # searched as a phrase in the added pass, in its own language
                    # only (মুখ্যমন্ত্রী for "chief minister")
                    added_phrases.append((form, conf, kind, lang))
                    used.append({"form": form, "kind": kind, "lang": lang})
            for u in used:
                if u["form"] in channel_forms:
                    u["list"] = f"channel words v{channel_version}"
            for s in slots:
                s.query_variants = used
                s.added_phrases = added_phrases
                for t, v in s.new_cands.items():
                    if t not in s.forms:             # (a form the old rules made stays theirs)
                        s.forms[t] = v
                        s.new_forms.add(t)
        for s in slots:
            if s.acronym and EXPAND_ACRONYMS:
                phrases += self._acronym_letters(s, single=len(slots) == 1)
                self._acronym_forms(s)
            elif s.acronym:
                # As typed only: no transliteration (MRAI read as "maai"), no
                # letter names (rk as "aar ke"), no sound-alikes.
                s.forms = {f: v for f, v in s.forms.items() if v[1] == "exact"}
                s.readings = [r for r in s.readings if r[2] == "exact"]
            if s.acronym:
                s.added = {}                # its letters are the abbreviation path's (_added_abbr)
        req = [s for s in slots if not s.optional]
        latin = bool(req) and all(s.latin for s in req)
        if latin and (GUARD or PER_WORD or ANCHOR):
            # each word's own transliterations: the guard trusts each word's top
            # spelling; PER_WORD adds them all (mad -> मैड, cut from the phrase's
            # top 5 by the other word's spellings)
            with ThreadPoolExecutor(min(8, 2 * len(req))) as ex:
                got = list(ex.map(lambda s: self._service("translit", s.token), req))
                got_added = list(ex.map(lambda s: self._service("translit", s.token, True), req))
            added = set(self.added_languages())
            for s, (data, w), (adata, aw) in zip(req, got, got_added):
                for x in (w, aw):
                    if x and x not in warnings:
                        warnings.append(x)
                s.translit_rank0 = {c[0] for c in (data or {}).values() if c}
                s.added_rank0 = {c[0] for c in (adata or {}).values() if c}
                if PER_WORD and len(req) > 1 and not s.acronym:
                    for lang, cands in {**(data or {}), **(adata or {})}.items():
                        for rank, c in enumerate(cands[:TRANSLIT_TOPK]):
                            if _TOKEN.fullmatch(c):
                                if lang in added:
                                    s.add_added(c, 1.0 - 0.04 * rank, "transliteration", lang)
                                else:
                                    s.add_form(c, 1.0 - 0.04 * rank, "transliteration")
        for s in slots:
            s.multi = len(req) > 1
        if ANCHOR and latin and len(req) > 1 and not sound_only and filters is not None:
            self._anchor(req, filters)
        return slots, phrases, warnings

    def _anchor(self, req, filters):
        """Spellings the transcripts write right beside a trusted spelling of a
        name-like word of the query: मैट / मैथ / मैडी संधु for "mad sandhu" (Mad
        Sandhu, Amritsar, 3-4 Oct). Kept when it has the typed word's consonants
        (phoneme.skeleton, nasals kept), stands there ANCHOR_MIN_COUNT+ times and
        in ANCHOR_MIN_SHARE+ of all its archive uses -- an ordinary word that
        happens to stand beside the name (सात, में) never reaches 1%. Only
        name-like, uncommon words anchor, so "stock market" is unchanged."""
        for i, a in enumerate(req):
            if not a.name_like or a.acronym:
                continue
            # (not a translation only DICT_WORDS admits: मंत्री beside "minister"
            # filled the ANCHOR_ROWS sample and फ़िनेंस मिनिस्टर fell out of it)
            trusted = [f for f, (cf, k) in a.forms.items()
                       if cf >= 0.92 and k in ("exact", "transliteration", "translation") and _TOKEN.fullmatch(f)
                       and f not in a.new_forms]
            if not trusted:
                continue
            with self.conn() as con:
                cur = con.cursor()
                cur.execute("SELECT term, doc FROM segments_vocab WHERE term = ANY(%s)", (trusted,))
                tdoc = dict(cur.fetchall())
            trusted = [f for f in trusted if 3 <= tdoc.get(f, 0) <= PARTIAL_MAX_SHARE * self.n_segments]
            if not trusted:
                continue
            rows = None
            for j in (i - 1, i + 1):
                if not 0 <= j < len(req) or req[j].acronym:
                    continue
                b = req[j]
                target = {phoneme.skeleton(r[0]) for r in b.readings if r[2] in ("exact", "reading")}
                target = {t for t in target if len(t) >= 2}
                if not target:
                    continue
                key = None
                if ANCHOR_LEAN and SLOT_CACHE_SEC > 0:
                    key = hashlib.sha1(pickle.dumps((sorted(trusted), j < i, sorted(target), sorted(b.forms),
                                                     json.dumps(filters, sort_keys=True, default=str)))).hexdigest()
                    with Engine._slot_cache_lock:
                        hit = Engine._anchor_cache.get(key)
                    if hit and time.time() - hit[0] < SLOT_CACHE_SEC:
                        count, cands, wdoc = copy.deepcopy(hit[1])
                        key = None
                    else:
                        hit = None
                else:
                    hit = None
                if hit is None:
                    if rows is None:
                        rows, _n = self._fetch(_or([_lex(f) for f in trusted]), ANCHOR_ROWS, None, filters,
                                               tsv=not ANCHOR_LEAN)
                    tset = set(trusted)
                    count = collections.Counter()
                    for row in rows:
                        toks = [t.lower() if t.isascii() else t for t in _TOKEN.findall(row[1] or "")]
                        for k, t in enumerate(toks):
                            if t in tset:
                                n = k - 1 if j < i else k + 1
                                if 0 <= n < len(toks):
                                    w = toks[n]
                                    if w not in tset and w not in STOP and w not in b.forms:
                                        count[w] += 1
                    cands = [w for w, c in count.items() if c >= ANCHOR_MIN_COUNT
                             and phoneme.skeleton(phoneme.phones(w)) in target]
                    wdoc = {}
                    if cands:
                        with self.conn() as con:
                            cur = con.cursor()
                            cur.execute("SELECT term, doc FROM segments_vocab WHERE term = ANY(%s)", (cands,))
                            wdoc = dict(cur.fetchall())
                    if key:
                        with Engine._slot_cache_lock:
                            Engine._anchor_cache[key] = (time.time(), copy.deepcopy((count, cands, wdoc)))
                            while len(Engine._anchor_cache) > SLOT_CACHE_MAX:
                                Engine._anchor_cache.popitem(last=False)
                if not cands:
                    continue
                for w in cands:
                    share = count[w] / max(1, wdoc.get(w, count[w]))
                    if share >= ANCHOR_MIN_SHARE:
                        b.add_form(w, 0.8 if MEANT and b.latin and w.isascii() else 0.9, "anchored")
                        b.anchored = getattr(b, "anchored", []) + [
                            {"spelling": w, "beside": a.token, "times": count[w], "share": round(share, 3)}]

    @staticmethod
    def _agree_key(t):
        """A translated word's sound skeleton for NAME_AGREE. Assamese ৰ / ৱ read
        as Bengali র / ব first: phoneme reads neither (ভাৰত came out "bht")."""
        ph = phoneme.phones(t.replace("\u09f0", "\u09b0").replace("\u09f1", "\u09ac"))
        return phoneme.skeleton(ph) if ph else ""

    @staticmethod
    def _agree_match(sk, agreed):
        """The agreed word, or a longer / shorter form of it (ਭਾਰਤੀ for भारतीय,
        భారతదేశం for भारत), three consonants at least."""
        return any(sk == a or (min(len(sk), len(a)) >= 3 and (sk.startswith(a) or a.startswith(sk)))
                   for a in agreed) if sk else False

    def _agreed_names(self, required, tr):
        """{name word: {sound skeleton}} -- the words NAME_AGREE_MIN+ languages
        translate a name to, for each name some language's translation does not
        spell. One word alone is the query's own translation; in a longer query
        the name is translated by itself (cached), so "indian railway" counts
        भारतीय, not रेलवे."""
        out = {}
        for s in required:
            if not self._is_name(s):
                continue
            firsts = [forms[0] for forms in tr.values() if forms]
            if all(any(self._sounds_like(s, t) for t in _TOKEN.findall(f)) for f in firsts):
                continue                      # every language spelled it: nothing to settle
            src = tr if len(required) == 1 else (self._service("translate", s.token)[0] or {})
            langs = collections.defaultdict(set)
            for lang, forms in src.items():
                for t in _TOKEN.findall((forms or [""])[0]):
                    if sk := self._agree_key(t):
                        langs[sk].add(lang)
            # a word another query word sounds like is that word's (रेलवे is "railway")
            others = [o for o in required if o is not s]
            got = {sk for sk, ls in langs.items() if len(ls) >= NAME_AGREE_MIN}
            got = {sk for sk in got if not any(self._sounds_like(o, t) for o in others
                                               for lang, forms in src.items()
                                               for t in _TOKEN.findall((forms or [""])[0])
                                               if self._agree_key(t) == sk)}
            if got:
                out[s.token] = got
        return out

    @classmethod
    def _name_token(cls, s, t, agreed=None):
        """How well translated token t stands for name slot s: its sound, or (an
        agreed translation, NAME_AGREE) 0.5."""
        sc = cls._sounds_like(s, t)
        if not sc and agreed and s.token in agreed and cls._agree_match(cls._agree_key(t), agreed[s.token]):
            return 0.5
        return sc

    @staticmethod
    def _sounds_like(s, t):
        """Does translated token t sound like (and cover) name slot s?"""
        own = [r[0] for r in s.readings if r[2] in ("exact", "reading")] or [phoneme.phones(s.token)]
        ph = phoneme.phones(t)
        if len(ph) < NAME_TRANSLATION_COVER * len(own[0]):
            return 0.0
        sc = max(phoneme.score(q, ph) for q in own)
        return sc if sc >= NAME_TRANSLATION_SOUND else 0.0

    def _approved_translations(self, query, translation, keep, added_translation):
        """A query that is an approved full form ("prime minister" of PM) is
        also searched as the approval sheet translates it (a Hindi override
        first), and loses only a translator answer the sheet gives another full
        form: ਮੁੱਖ ਮੰਤਰੀ is "chief minister" (CM), so "prime minister" has no
        Punjabi -- as on the sheet."""
        self.full_forms.get()
        ents = self.full_forms.by_full.get(FullForms.key(query))
        if not ents:
            return translation, added_translation
        mine = {e["full"].lower() for e in ents}
        approved = {}
        for e in ents:
            for f in sorted(e["forms"] + (e.get("forms_added") or []), key=lambda f: f["kind"] != "override"):
                if f["kind"] in ("override", "translation"):
                    approved.setdefault(f["lang"], f["text"])
        owner = self.full_forms.owner
        added_l = set(self.added_languages())

        def settle(tr, langs):
            # the translator's own first, as before (its head word too: "trillion"
            # -> Kannada ಲಕ್ಷ ಕೋಟಿ ರೂ + ಲಕ್ಷ), then the sheet's -- only an answer
            # the sheet gives another full form is left out
            out = {}
            for lang in sorted(set(tr) | {l for l in approved if l in langs}):
                kept = [f for f in tr.get(lang) or [] if not (owner.get((lang, f), mine) - mine)]
                forms = list(dict.fromkeys(kept + ([approved[lang]] if lang in approved else [])))
                if forms:
                    out[lang] = forms
            return out
        return settle(translation, keep), settle(added_translation, added_l)

    @classmethod
    def _align(cls, required, toks, dict_words=None, agreed=None):
        """Pair a translation's tokens with the query's words. Translation
        reorders: "flood in assam" -> असम में बाढ़, and pairing by position
        gave "flood" the form असम -- 13 of 53 Exact rows were Assam news with
        no flood. A token that sounds like a name goes to that name; the rest
        go in order to the ordinary words, shortest (postpositions: में, के)
        dropped when there are more tokens than words."""
        pairs, used = [], set()
        for s in required:
            if cls._is_name(s, dict_words):
                best = max(((cls._name_token(s, t, agreed), i) for i, t in enumerate(toks) if i not in used),
                           default=(0.0, None))
                if best[0]:
                    pairs.append((s, toks[best[1]])); used.add(best[1])
        words = [s for s in required if not cls._is_name(s, dict_words)]
        rest = [i for i in range(len(toks)) if i not in used]
        while len(rest) > len(words):
            rest.remove(min(rest, key=lambda i: len(toks[i])))
        pairs += list(zip(words, (toks[i] for i in rest)))
        return pairs

    @classmethod
    def _name_translation_ok(cls, required, toks, dict_words=None, agreed=None):
        """A translation of a NAME is kept only if it still sounds like the
        name: एशिया for "asia" (0.69), सीतारमण (0.91). Names have no meaning to
        translate, and the translator reads them as words -- "som nath" came
        back किसी दिन ("some day"), "modi" ગાંધી, and "rahulgandhi" Telugu
        రాహుల్ alone, which put 2,794 segments of any Rahul in Exact. Words
        (flood -> बाढ़) are not checked, nor (DICT_WORDS) a capitalized word the
        dictionary lists in lower case: Minister, Court, Fort are titles, not
        names (मुख्यमंत्री, लाल किला). Word order may change, so each name
        needs SOME token of the form that sounds like it and covers it."""
        return all(any(cls._name_token(s, t, agreed) for t in toks) for s in required if cls._is_name(s, dict_words))

    @staticmethod
    def _is_name(s, dict_words=None):
        """A query word whose translation must sound like it: name-like, not an
        abbreviation, and (DICT_WORDS) not a word the dictionary lists in lower
        case -- "fort" of "red fort" is a word, so लाल किला pairs red -> लाल and
        fort -> किला (as a name it left red the longer token, किला)."""
        dict_words = TRANSLATE_DICT_WORDS if dict_words is None else dict_words
        return s.name_like and not s.acronym and not (
            dict_words and s.latin and s.token in _english_dict())

    def _acronym_letters(self, s, single):
        """Letter-name spellings from translit_letters: joined (एनएचएआई) become
        slot forms, spaced (एन एच ए आई) become phrase variants -- the ASR writes
        both, and NHAI mostly spaced (memory: acronym_index)."""
        out = []
        tok = s.token
        if not tok.isalpha() or len(tok) > 6:
            return out
        added = set(self.added_languages())
        for lang, table in translit_letters.LETTER_NAMES.items():
            if lang in added:
                continue                     # an added language's letters are its own pass's
            names = [table.get(c) for c in tok]
            if not all(names):
                continue
            combos = list(itertools.islice(itertools.product(*[n[:2] for n in names]), 4))
            for rank, combo in enumerate(combos):
                conf = 1.0 - 0.03 * rank
                s.add_form("".join(combo), conf, "letters_joined")
                if single and len(combo) > 1:
                    out.append((" ".join(combo), conf, "letters_spaced"))
        return out

    def _acronym_forms(self, s):
        """An acronym is spoken as letters (एनडीटीवी) or as a word (नासा). When
        letter-reading spellings exist, the word-reading ones are dropped: NHAI
        read as a word is नहाई ("bathed") and ನಾಯಿ ("dog")."""
        letters = [r[0] for r in s.readings if r[2] == "letters"]
        if not letters:
            return
        def lettery(f):
            ph = phoneme.phones(f)
            return bool(ph) and max(phoneme.score(l, ph) for l in letters) >= 0.75
        lf = [f for f, (c, k) in s.forms.items() if k != "exact" and (k == "letters_joined" or lettery(f))]
        with self.conn() as con:           # keep only letter forms the archive actually holds
            cur = con.cursor()
            cur.execute("SELECT term FROM segments_vocab WHERE term = ANY(%s)", (lf,))
            lf = [r[0] for r in cur.fetchall()]
        if lf:
            s.forms = {f: v for f, v in s.forms.items() if v[1] == "exact" or f in lf}
            s.readings = [r for r in s.readings if r[2] in ("exact", "letters") or r[3] in s.forms]
            s.readings = [r for r in s.readings if r[2] != "exact" or len(s.readings) == 1] or s.readings

    # -- 2. candidate words per slot ---------------------------------------------
    def _near_keys(self, keys):
        """search_vocab sound keys within near_budget(k) edits of each key, at most NEAR_LIMIT per key: the closest,
        then the first in k1_list (rapidfuzz extract's own order, which the per-key loop keeps)."""
        keys = [k for k in keys if near_budget(k)]
        near, lst = set(), self.k1_list
        if not keys:
            return near
        if not NEAR_CDIST:
            for k in keys:
                for key, _d, _i in rf_process.extract(k, lst, scorer=Levenshtein.distance,
                                                      score_cutoff=near_budget(k), limit=NEAR_LIMIT):
                    near.add(key)
            return near
        for i in range(0, len(keys), NEAR_BATCH):
            part = keys[i:i + NEAR_BATCH]
            # distances over 2 (the largest budget) come back as 3; uint8 keeps a batch at 16 x 2.0M bytes
            m = rf_process.cdist(part, lst, scorer=Levenshtein.distance, score_cutoff=2, dtype=np.uint8,
                                 workers=NEAR_WORKERS)
            for row, k in zip(m, part):
                idx = np.flatnonzero(row <= near_budget(k))
                if len(idx) > NEAR_LIMIT:
                    idx = idx[np.argsort(row[idx], kind="stable")[:NEAR_LIMIT]]
                near.update(lst[j] for j in idx)
        return near

    _slot_cache = collections.OrderedDict()
    _anchor_cache = collections.OrderedDict()
    _slot_cache_lock = threading.Lock()

    def slot_words(self, slot, con):
        """The corpus words a slot matches (_slot_words), from SLOT_CACHE when this exact slot was worked out within
        SLOT_CACHE_SEC."""
        if SLOT_CACHE_SEC <= 0:
            return self._slot_words_uncached(slot, con)
        try:
            key = hashlib.sha1(pickle.dumps(slot.__dict__, protocol=pickle.HIGHEST_PROTOCOL)).hexdigest()
        except Exception:
            return self._slot_words_uncached(slot, con)
        with Engine._slot_cache_lock:
            hit = Engine._slot_cache.get(key)
            if hit and time.time() - hit[0] < SLOT_CACHE_SEC:
                Engine._slot_cache.move_to_end(key)
                after = hit[1]
            else:
                after = None
        if after is not None:
            slot.__dict__.clear()
            slot.__dict__.update(copy.deepcopy(after))
            return slot.words
        out = self._slot_words_uncached(slot, con)
        snap = copy.deepcopy(slot.__dict__)
        now = time.time()
        with Engine._slot_cache_lock:
            Engine._slot_cache[key] = (now, snap)
            Engine._slot_cache.move_to_end(key)
            # least recently used first: drop it while it has expired or the cache is over its size
            while Engine._slot_cache and (len(Engine._slot_cache) > SLOT_CACHE_MAX
                                          or now - next(iter(Engine._slot_cache.values()))[0] >= SLOT_CACHE_SEC):
                Engine._slot_cache.popitem(last=False)
        return out

    def _slot_words_uncached(self, slot, con):
        # A translation only DICT_WORDS admits takes no place in the budgets
        # below: they are spent on the forms as before, and its words come on
        # top (_new_translation_words). Competing, "finance minister" lost four
        # Exact फ़िनेंस मिनिस्टर rows and "supreme court" Kannada ಸುಪ್ರೀಂ ಕೋರ್ಟಿನ.
        new = sorted(t for t in getattr(slot, "new_forms", ()) if slot.forms.get(t, (0, ""))[1] == "translation")
        all_forms = slot.forms
        if new:
            slot.forms = {f: v for f, v in all_forms.items() if f not in set(new)}
        try:
            return self._slot_words(slot, con, new, all_forms)
        finally:
            if slot.forms is not all_forms:  # forms found on the way (did you mean) are kept
                for f, v in slot.forms.items():
                    all_forms.setdefault(f, v)
            slot.forms = all_forms

    def _slot_words(self, slot, con, new, all_forms):
        cur = con.cursor()
        short = slot.latin and len(slot.token) <= 3 and not any(r[2] == "letters" for r in slot.readings)
        if slot.acronym and not EXPAND_ACRONYMS:
            short = True                     # exact form (and its English inflections) only
        cand = {}                                   # term -> row

        def take(rows, channel):
            for term, script, phon, k1, doc in rows:
                c = cand.setdefault(term, {"script": script, "phon": phon, "k1": k1,
                                           "doc": doc or 0, "channels": set()})
                c["channels"].add(channel)

        base = ("SELECT v.term, v.script, v.phon, v.k1, sv.doc FROM search_vocab v "
                "LEFT JOIN segments_vocab sv ON sv.term = v.term WHERE ")
        # an added language's pass looks only at its own scripts: its readings
        # must not bring Gujarati કાયદા ("law") in for qaeda through Bengali কায়দা
        scope = getattr(slot, "scripts", None)
        isolated = scope is not None
        scope_sql = cur.mogrify("v.script = ANY(%s) AND ", (sorted(scope),)).decode() if isolated else ""
        base += scope_sql
        forms = list(slot.forms)
        cur.execute(base + "v.term = ANY(%s)", (forms,))
        rows = cur.fetchall()
        take(rows, "exact")
        slot.attested, slot.attested_doc = {}, {}
        for term, script, _ph, _k, d in rows:
            slot.attested.setdefault(script, []).append(term)
            slot.attested_doc[term] = d or 0
        # Inflections of every KNOWN spelling, in its own script: भूकंप ->
        # भूकंपाचे, ಪ್ರವಾಹ -> ಪ್ರವಾಹಕ್ಕೆ, flood -> flooding. Also the stem with a
        # short ending removed, because a translation may come back inflected
        # itself (వరదలు, plural) while the archive also says వరద.
        stems, trimmed = set(), set()
        for f, (conf, kind) in slot.forms.items():
            if kind in ("reading", "letters", "letters_joined") or len(f) < MIN_INFLECT_STEM or f not in {r[0] for r in rows}:
                continue
            if slot.acronym and kind != "exact":
                continue
            stems.add(f)
            # only a TRANSLATION may be trimmed: it can come back inflected
            # (వరదలు). A name may not -- निर्मला minus its matra is निर्मल, "pure".
            if kind in ("translation", "synonym") and phoneme.script_of(f) != "latin" and not slot.acronym \
                    and not isolated \
                    and not (MEANT and slot.name_like and not getattr(slot, "multi", False)):
                for cut in (1, 2):
                    if len(f) - cut >= 3:
                        stems.add(f[:-cut])
                        trimmed.add(f[:-cut])
        if stems and not short:
            take(self._prefix(cur, base, "v.term", sorted(stems), 8), "inflection")
            self._trim_stop(cand, trimmed - set(slot.forms), stems - trimmed)
        if slot.latin and not short and len(slot.token) > 3 and not isolated:
            cur.execute("SET pg_trgm.similarity_threshold = %s", (trgm_threshold(slot.token),))
            # Every capped candidate query is ORDERED (closest spelling, then the
            # most-used, then alphabetical): a bare LIMIT took whichever rows lay
            # first on disk, so rewriting search_vocab (the nightly case stats)
            # changed results -- "chandra prakash" gained 13 Close "chatra prakar".
            cur.execute(base + "v.script = 'latin' AND v.term %% %s "
                        "ORDER BY similarity(v.term, %s) DESC, sv.doc DESC NULLS LAST, v.term LIMIT 60",
                        (slot.token, slot.token))
            take(cur.fetchall(), "spelling")
            cur.execute(base + "v.script = 'latin' AND v.term LIKE %s AND length(v.term) <= %s " + _ORD + "LIMIT 60",
                        (slot.token.replace("%", "") + "%", len(slot.token) + 4))
            take(cur.fetchall(), "spelling")
        if slot.latin and not short and len(slot.token) >= 5 and not slot.sound_only and not isolated:
            self._did_you_mean(slot, cur)
        k1s = {phoneme.key1(r[0]) for r in slot.readings}
        k1s = {k for k in k1s if len(k) >= 2}
        k2s = {phoneme.key2(r[0]) for r in slot.readings if len(phoneme.key1(r[0])) >= 3}
        if slot.acronym and not EXPAND_ACRONYMS:
            k1s, k2s = set(), set()          # matched as typed: no sound-alikes at all
        if k1s:
            cur.execute(base + "v.k1 = ANY(%s) " + _ORD + "LIMIT %s", (list(k1s), PHONETIC_ROWS))
            take(cur.fetchall(), "phonetic")
        if not short:
            long_keys = [k for k in k1s if len(k) >= 3]
            if k2s:
                cur.execute(base + "v.k2 = ANY(%s) " + _ORD + "LIMIT %s", (list(k2s), PHONETIC_ROWS))
                take(cur.fetchall(), "phonetic_k2")
            if long_keys:
                take(self._prefix(cur, base, "v.k1", sorted(long_keys), 5), "phonetic_prefix")
                near = self._near_keys(long_keys) - k1s
                if near:
                    cur.execute(base + "v.k1 = ANY(%s) " + _ORD + "LIMIT %s", (list(near), PHONETIC_ROWS))
                    take(cur.fetchall(), "phonetic_near")
        sks = self._skeletons(slot) if not short and not (slot.acronym and not EXPAND_ACRONYMS) else []
        if sks:
            # An English candidate must be written as a name too (capitalized
            # mid-sentence, or too rare to say): "Noretco", "Sundoor", not
            # "Guyanese" for gyanesh or "Mohindru" for mahindra.
            cur.execute("SELECT v.term, v.script, v.phon, v.k1, sv.doc FROM search_vocab_sk k "
                        "JOIN search_vocab v ON v.term = k.term "
                        "LEFT JOIN segments_vocab sv ON sv.term = v.term "
                        "WHERE " + scope_sql + "k.sk = ANY(%s) AND (v.script <> 'latin' OR coalesce(v.cap_n, 0) < 5 "
                        "OR v.cap_ratio >= %s) " + _ORD + "LIMIT %s", (sks, NAME_CAP_RATIO, PHONETIC_ROWS))
            take(cur.fetchall(), "skeleton")
        codes = [c for c in (_doublemetaphone(slot.token) if _doublemetaphone else ()) if c] \
            if ENGLISH_SOUND and slot.latin and (ENGLISH_SOUND_WORD or getattr(slot, "multi", False)) \
            and not short and not slot.acronym and not isolated else []
        if codes:
            cur.execute("SELECT v.term, v.script, v.phon, v.k1, sv.doc FROM search_vocab_mp m "
                        "JOIN search_vocab v ON v.term = m.term "
                        "JOIN segments_vocab sv ON sv.term = v.term "
                        "WHERE m.code = ANY(%s) AND sv.doc > 0 AND (coalesce(v.cap_n, 0) < 5 OR v.cap_ratio >= %s) "
                        + _ORD + "LIMIT %s", (sorted(set(codes)), NAME_CAP_RATIO, ENGLISH_SOUND_ROWS))
            take(cur.fetchall(), "english_sound")
        # score: cheap key similarity first, weighted phoneme distance for the best
        # The budget is decided and spent exactly as without the skeleton
        # channel; what it brought that the budget leaves out comes on top, so
        # every candidate scored before is still scored and nothing is displaced.
        # (So does the English sound channel's.)
        sk_only = {t for t, c in cand.items() if c["channels"] <= {"skeleton", "english_sound"}}
        chosen = {t: c for t, c in cand.items() if t not in sk_only}
        if len(chosen) > DP_CANDIDATES:
            keep = {t: c for t, c in chosen.items() if c["channels"] & {"exact", "spelling", "inflection"}}
            qk = [phoneme.key1(r[0]) for r in slot.readings]
            rest = sorted(((t, c) for t, c in chosen.items() if t not in keep),
                          key=lambda kv: -max(fuzz.ratio(k, kv[1]["k1"]) for k in qk))
            chosen = {**keep, **dict(rest[:max(0, DP_CANDIDATES - len(keep))])}
        topped = {t: c for t, c in cand.items() if t not in chosen and "skeleton" in c["channels"]}
        # scored for the English rule alone: a candidate the budget above left
        # out must not come back as an ordinary sound-alike
        eng = {t: dict(c, channels={"english_sound"}) for t, c in cand.items()
               if t not in chosen and t not in topped and "english_sound" in c["channels"]}
        cand = {**chosen, **topped, **eng}
        words = {}
        for term, c in cand.items():
            info = self._score_word(slot, term, c, short)
            if info:
                if term in topped:
                    info["skeleton"] = True
                words[term] = info
        if USE_WORDBANK and not isolated:
            self._add_confusions(slot, words, cur)
        if isolated:
            self._added_grade(slot, words)
            # an added language's budget goes to the strongest kind of variant
            # first: a name's transliteration before a sound-alike, a sound-alike
            # before a translation (one word can mean another thing)
            best = sorted(words.items(), key=lambda kv: (SOURCE_TIER[kv[1]["source"]], -kv[1]["exactness"],
                                                         -kv[1]["score"], -kv[1]["doc"]))
        else:
            best = sorted(words.items(), key=lambda kv: (-kv[1]["exactness"], -kv[1]["score"], -kv[1]["doc"]))
        # Words only the skeleton rule admits come on top of the caps: taking a
        # place among the 150 cost "sitharaman" its real garbles (Theraman,
        # Thuraman) and let Siddaramaiah's (sitramaya, 121 rows) in.
        # So do a multi-word name's anchored spellings in the typed script (MEANT:
        # graded 0.8, below the 0.85 case forms that fill VETTED_PER_SLOT -- "mantri"
        # has 574 -- they lost "Pradhan Mandri" outright instead of moving to Close).
        def on_top(i):
            return i.get("skeleton") or (MEANT and i["kind"] == "anchored" and i["exactness"] < 0.85)
        english = [kv for kv in best if kv[1].get("english_sound")]      # ENGLISH_SOUND, on top too
        best = [kv for kv in best if not kv[1].get("english_sound")]
        added = [kv for kv in best if on_top(kv[1])]
        best = [kv for kv in best if not on_top(kv[1])]
        vetted = [kv for kv in best if kv[1]["exactness"] >= 0.75]
        others = [kv for kv in best if kv[1]["exactness"] < 0.75]
        slot.words = dict(vetted[:VETTED_PER_SLOT] + others[:WORDS_PER_SLOT] + added[:SKELETON_WORDS]
                          + english[:ENGLISH_SOUND_WORDS])
        if GUARD and slot.latin and not slot.acronym:
            drop = self._guard(slot, slot.words)
            slot.dropped = drop
            for w in drop:
                slot.words.pop(w, None)
        if getattr(slot, "blocked", ()):
            # ruled out for this query by the channel-words list (not_words): ধস্তাধস্তি for "stampede",
            # whatever brought it -- a translator alternate, an ending, a sound-alike
            for w in list(slot.words):
                b = next((b for b in slot.blocked if w.startswith(b)), None)
                if b:
                    slot.words.pop(w)
                    slot.dropped = {**getattr(slot, "dropped", {}), w: ("ruled out by the channel-words list", b)}
        if MEANT and slot.latin and not slot.acronym:
            gone = self._meant(slot)
            slot.dropped = {**getattr(slot, "dropped", {}), **gone}
            for w in gone:
                slot.words.pop(w, None)
        if new:
            slot.forms = all_forms
            self._new_translation_words(slot, cur, base, new, short, isolated)
        if WORD_FAMILY and getattr(slot, "multi", False) and slot.latin and not slot.acronym and not isolated:
            fam = self._family(slot, cur)
            slot.family = sorted(fam)
            for w, info in fam.items():
                slot.words.setdefault(w, info)
        return slot.words

    def _trim_stop(self, cand, trimmed, full):
        """TRIM_GUARD: drop a candidate only a trimmed translation reached (it
        starts with the trimmed stem, not with any whole form) when it is a
        function word of its language -- Tamil இந்த "this" (23% of Tamil) from
        இந்திய. A trimmed stem's real words (ரயில் "rail", 0.6%) stay."""
        if not TRIM_GUARD or not trimmed:
            return
        for t, c in list(cand.items()):
            if c["channels"] != {"inflection"} or not any(t.startswith(x) for x in trimmed) \
                    or any(t.startswith(x) for x in full):
                continue
            n = sum(self.lang_segments.get(l, 0) for l in _SCRIPT_LANGS_ALL.get(c["script"], ())) or self.n_segments
            if (c["doc"] or 0) >= TRIM_STOP_SHARE * n:
                del cand[t]

    def _new_translation_words(self, slot, cur, base, new, short, isolated=False):
        """The translations only DICT_WORDS admits (मंत्री for "minister"), and
        their inflections, added after the budgets were spent: no word the
        search had loses its place. Exact spellings and inflections only -- no
        sound-alikes of a translation, which has no reading here."""
        cand = {}

        def take(rows, channel):
            for term, script, phon, k1, doc in rows:
                c = cand.setdefault(term, {"script": script, "phon": phon, "k1": k1,
                                           "doc": doc or 0, "channels": set()})
                c["channels"].add(channel)

        cur.execute(base + "v.term = ANY(%s)", (new,))
        rows = cur.fetchall()
        take(rows, "exact")
        have = {r[0] for r in rows}
        stems, trimmed = set(), set()
        for f in new:
            if len(f) < MIN_INFLECT_STEM or f not in have:
                continue
            stems.add(f)
            if phoneme.script_of(f) != "latin" and not slot.acronym and not isolated \
                    and not (MEANT and slot.name_like and not getattr(slot, "multi", False)):
                for cut in (1, 2):
                    if len(f) - cut >= 3:
                        stems.add(f[:-cut])
                        trimmed.add(f[:-cut])
        if stems and not short:
            take(self._prefix(cur, base, "v.term", sorted(stems), 8), "inflection")
            self._trim_stop(cand, trimmed - set(slot.forms), stems - trimmed)
        words = {}
        for term, c in cand.items():
            if term not in slot.words:
                info = self._score_word(slot, term, c, short)
                if info:
                    words[term] = info
        if isolated:
            # an added language's own rules: its languages only, under Exact, A1
            stopped = getattr(slot, "stopped", {})
            self._added_grade(slot, words)
            slot.stopped = {**stopped, **getattr(slot, "stopped", {})}
        best = sorted(words.items(), key=lambda kv: (-kv[1]["exactness"], -kv[1]["score"], -kv[1]["doc"]))
        for w, info in best[:NEW_TRANSLATION_WORDS]:
            info["new"] = True                 # fetched by a plan of its own (NEW_PLAN)
            slot.words[w] = info

    def _added_grade(self, sub, words):
        """In an added language's pass: each word's source (how it was made),
        the languages it may match (a translation's own), and a translation's
        grade held under Exact. A sound-alike reached through a translation is
        that translation's: অসমৰ, heard from Bengali অসম, is not Assamese."""
        letters = self._added_letter_names()
        typed = [r[0] for r in sub.readings if r[2] in ("exact", "reading")]
        spelled = {f for f, (_c, k) in sub.forms.items() if _source(k) == "translation" and typed
                   and (ph := phoneme.phones(f)) and max(phoneme.score(r, ph) for r in typed) >= NAME_TRANSLATION_SOUND}
        stop = []
        for w, i in words.items():
            # the variant it came from: itself, the form it inflects, or the
            # form whose reading it sounds like
            src = w if w in sub.forms else (i.get("stem") or i.get("via"))
            source = _source(i["kind"])
            if source == "phonetic" and src in sub.forms and _source(sub.forms[src][1]) == "translation":
                source = "translation"
            if source == "translation" and src in spelled:
                source = "transliteration"        # দিল্লি: the name's spelling, come back as a translation
            if source == "phonetic" and w in letters:
                # a letter's name is no word's sound-alike: Assamese চি is C (চি পি আৰ,
                # CPR), not "sir" -- 220 rows, where Assamese has no spelling of sir
                stop.append(w)
                continue
            i["source"] = source
            if source == "translation":
                n = sum(self.lang_segments.get(l, 0) for l in _SCRIPT_LANGS_ALL.get(i["script"], ())) or self.n_segments
                if i["doc"] >= ADDED_TRANSLATION_STOP_SHARE * n:
                    stop.append(w)
                    continue
                i["langs"] = sorted(sub.form_langs.get(src) or ())
                i["exactness"] = min(i["exactness"], ADDED_TRANSLATION_MAX)
            i["added"] = True
        sub.stopped = {w: ("A2 a letter's name, not a word", "letter table") if w in letters else
                          ("A1 a translation that is a function word of its language", f"in {words[w]['doc']:,} segments")
                       for w in stop}
        for w in stop:
            words.pop(w)

    def added_slot(self, slot):
        """The added languages' pass for one slot, as a slot of its own: the
        typed word's readings and slot.added's spellings, searched by
        slot_words only in those languages' scripts, with its own budget, guard
        and small-language rules. Built before either pass runs (the core pass
        adds did-you-mean spellings to `slot` as it goes). None if it has none."""
        if not slot.added or not self.added_languages():
            return None
        sub = Slot(slot.token, slot.latin, slot.optional)
        for a in ("name_like", "acronym", "typed_acronym", "sound_only", "multi"):
            setattr(sub, a, getattr(slot, a, False))
        sub.blocked = getattr(slot, "blocked", ())
        sub.translit_rank0 = getattr(slot, "added_rank0", set())
        sub.readings = [r for r in slot.readings if r[2] in ("exact", "reading")]
        sub.forms = {f: v for f, v in slot.forms.items() if v[1] == "exact"}
        sub.form_langs = {}
        new = getattr(slot, "added_new", set()) - getattr(slot, "added_old", set())
        for f, (conf, kind, langs) in slot.added.items():
            if f in new and kind == "translation" and f not in sub.forms:
                sub.forms[f] = (conf, kind)          # on top of the budget, no reading (slot_words)
                sub.new_forms.add(f)
            else:
                sub.add_form(f, conf, kind)
            sub.form_langs[f] = langs
        sub.scripts = {_LANG_SCRIPT[l] for l in self.added_languages() if l in _LANG_SCRIPT}
        return sub

    def _meant(self, slot):
        """OWN SPELLING / LOOK-ALIKE / OWN WORD (see MEANT). Promotes in place;
        returns the spellings to drop, {word: (rule, why)}."""
        words = slot.words
        isolated = getattr(slot, "scripts", None) is not None
        sound = {w for w, i in words.items() if i["kind"].split("+")[0] in _SOUND_KINDS and i["exactness"] < 0.85}
        own = collections.defaultdict(dict)              # script -> {spelling: doc} the archive writes for the word
        for w, i in words.items():
            if w not in sound and i["exactness"] >= 0.85 and i["doc"] >= ATTESTED_MIN_DOC:
                own[i["script"]][w] = i["doc"]
        if len(slot.token) >= MEANT_MIN_LEN and not isolated:
            # (not in an added language: there the archive's nearest word is too
            # often another one -- tatya -> Odia ତଥ୍ୟ, "fact", as Exact)
            # judged against the typed word and that script's own transliterations
            # only: read back, Tamil பரகாம்பா is "parakaampaa", and Telugu ప్రకాప
            # ("prakaapa") sounded 0.90 like barakhamba through it. From the forms,
            # not slot.readings: a reading is kept once, under the first script
            # that spells it (बाराखम्बे reads as Gujarati બારાખંબે)
            mine = collections.defaultdict(list)
            for ph, conf, kind, src in slot.readings:
                if kind in ("exact", "reading", "did_you_mean"):
                    mine["*"].append((ph, conf))
            for f, (conf, kind) in slot.forms.items():
                if kind not in ("reading", "letters", "letters_joined") and (ph := phoneme.phones(f)):
                    mine[phoneme.script_of(f)].append((ph, conf))
            typed_script = "latin" if slot.latin else phoneme.script_of(slot.token)
            for w in sorted(sound):
                i = words[w]
                if i["script"] in own or i["kind"] not in ("phonetic", "spelling") or i.get("skeleton"):
                    continue
                if i["phoneme"] < MEANT_SOUND:
                    continue
                ph = phoneme.phones(w)
                if ph and max((c * phoneme.score(r, ph) for r, c in mine["*"] + mine.get(i["script"], [])),
                              default=0.0) >= MEANT_SOUND:
                    typed_here = MEANT_OTHER_SCRIPTS and i["script"] == typed_script
                    i.update(exactness=MEANT_TYPED_GRADE if typed_here else MEANT_SOUND, kind="archive spelling")
                    slot.promoted = getattr(slot, "promoted", []) + [w]
            for w in getattr(slot, "promoted", []):
                sound.discard(w)
            for w in getattr(slot, "promoted", []):
                own.setdefault(words[w]["script"], {})[w] = words[w]["doc"]
        if getattr(slot, "multi", False):
            return {}                                    # in a phrase the other word is the evidence
        drop = {}
        for w in sound:
            i = words[w]
            if i["phoneme"] >= MEANT_SAME_SOUND:
                continue
            mine = own.get(i["script"], {})
            # what it may look like: the spellings the archive holds for the word,
            # and every typed form it holds at all (the rule _score_word applies)
            looks = set(mine) | set(slot.attested.get(i["script"]) or ())
            if not mine:
                # a skeleton find already passed a stricter test (same consonants,
                # SKELETON_SCORE, _skeleton_looks_ok): Noretco for naredco
                if not i.get("skeleton") and not self._pieces_ok(slot, w, i["script"]):
                    drop[w] = ("M3 nothing in that script it could be a mishearing of", i["script"])
                continue
            f = max(looks, key=lambda f: fuzz.ratio(f, w))
            top = max(mine, key=mine.get)
            if fuzz.ratio(f, w) / 100 < ATTESTED_SPELL:
                drop[w] = ("M1 does not look like the word's own spelling", f"{f} ({fuzz.ratio(f, w):.0f}%)")
            elif i["phoneme"] < MEANT_SOUND and i["doc"] >= (
                    self._everyday_floor(i["script"], True) if isolated else OWN_WORD_MIN_DOC) \
                    and i["doc"] > OWN_WORD_SHARE * mine[top]:
                drop[w] = ("M2 a word of its own", f"in {i['doc']:,} segments vs {top} {mine[top]:,}")
        return drop

    def _pieces_ok(self, slot, w, script):
        """A joined word of a multi-word query ("kapil dev" searched as
        "kapildev"): does every piece of `w` sound JOIN_PART_SOUND+ like its
        typed word, or like that word's transliteration / translation in the
        script? From the services' cache -- the typed query fetched them."""
        parts = getattr(slot, "parts", None)
        if not parts or not 2 <= len(parts) <= 3:
            return False
        rd = getattr(slot, "_part_readings", None)
        if rd is None:
            rd = [collections.defaultdict(list) for _ in parts]
            for k, part in enumerate(parts):
                rd[k]["*"] = list(phoneme.readings(part))
                data, _w = self._service("translit", part)
                for forms in (data or {}).values():
                    for f in forms[:TRANSLIT_TOPK]:
                        if _TOKEN.fullmatch(f) and (ph := phoneme.phones(f)):
                            rd[k][phoneme.script_of(f)].append(ph)
            data, _w = self._service("translate", " ".join(parts)) if USE_TRANSLATE else ({}, None)
            for forms in (data or {}).values():
                for f in forms[:2]:
                    toks = _TOKEN.findall(f)
                    if len(toks) == len(parts):
                        for k, t in enumerate(toks):
                            if ph := phoneme.phones(t):
                                rd[k][phoneme.script_of(t)].append(ph)
            slot._part_readings = rd

        def cuts(x):
            for k in range(1, len(x)):
                a, b = x[:k], x[k:]
                if not (unicodedata.category(b[0]).startswith("M") or "VIRAMA" in unicodedata.name(a[-1], "")):
                    yield a, b

        def like(piece, k):
            # a short piece must match as a short word must (phon_threshold):
            # ದೆ is no evidence of "dev" -- ಕಾಪಿ|ದೆ is Kannada "copy is"
            ph = phoneme.phones(piece)
            if not ph:
                return False
            sc = max((phoneme.score(r, ph) for r in rd[k]["*"] + rd[k].get(script, [])), default=0.0)
            return sc >= max(JOIN_PART_SOUND, phon_threshold(ph))

        def ok(x, k):
            if k == len(parts) - 1:
                return like(x, k)
            return any(like(a, k) and ok(b, k + 1) for a, b in cuts(x))
        return ok(w, 0)

    def _family(self, slot, cur):
        """{word: info}: the slot's word family in English (WORD_FAMILY) -- the
        typed word +- a plural / possessive / nationality ending that the English
        channels write FAMILY_MIN_DOC+ times (india <-> indian, korea <->
        korean, game <-> games). Their spellings in other scripts are added for
        the whole query at once (_family_native)."""
        tok = slot.token
        if not tok.isascii() or not tok.isalpha():
            return {}
        cands = set()
        for x in FAMILY_LATIN_ENDINGS:
            if len(tok) >= FAMILY_MIN_BASE:
                cands.add(tok + x)
            if tok.endswith(x) and len(tok) - len(x) >= FAMILY_MIN_BASE:
                cands.add(tok[:-len(x)])
        cands -= {tok}
        if not cands:
            return {}
        cur.execute("SELECT v.term, v.script, sv.doc FROM search_vocab v "
                    "JOIN segments_vocab sv ON sv.term = v.term WHERE v.term = ANY(%s) AND sv.doc >= %s "
                    "ORDER BY sv.doc DESC LIMIT %s", (sorted(cands), FAMILY_MIN_DOC, FAMILY_LATIN_PER_SLOT))
        return {term: {"score": 0.85, "exactness": FAMILY_EXACTNESS, "phoneme": 0.85, "spelling": 0.85,
                       "kind": "family", "doc": doc or 0, "script": script, "via": tok}
                for term, script, doc in cur.fetchall() if term not in slot.words}

    def _family_native(self, req):
        """The family words' own spellings in every other script (इंडियन for
        indian), from ONE transliteration call for the whole query: each
        language's candidate phrases are split back into words by position."""
        owner = []
        for s in req:
            for w, i in list(s.words.items()):
                if i.get("kind") == "family" and w.isascii():
                    owner.append((s, w))
        if not owner:
            return
        data, _w = self._service("translit", " ".join(w for _s, w in owner))
        native = {}
        for lang, phrases in (data or {}).items():
            per = [[] for _ in owner]
            for ph in phrases or []:
                toks = _TOKEN.findall(ph)
                if len(toks) != len(owner):
                    continue
                for i, t in enumerate(toks):
                    if t not in per[i] and len(per[i]) < FAMILY_TRANSLIT_RANKS:
                        per[i].append(t)
            for i, ts in enumerate(per):
                for t in ts:
                    native.setdefault(t, owner[i])
        if not native:
            return
        with self.conn() as con:
            cur = con.cursor()
            cur.execute("SELECT v.term, v.script, sv.doc FROM search_vocab v JOIN segments_vocab sv "
                        "ON sv.term = v.term WHERE v.term = ANY(%s) AND sv.doc > 0", (sorted(native),))
            for term, script, doc in cur.fetchall():
                s, via = native[term]
                if term not in s.words and term not in STOP:
                    s.words[term] = {"score": 0.85, "exactness": FAMILY_EXACTNESS, "phoneme": 0.85,
                                     "spelling": 0.85, "kind": "family", "doc": doc or 0, "script": script,
                                     "via": via}
                    s.family = getattr(s, "family", []) + [term]

    # -- the guard: is the query the best explanation of a found spelling? --------
    def _case_stats(self, tok):
        """(cap_n, cap_ratio, upper_ratio, doc) of a lower-case Latin word."""
        hit = self._case_cache.get(tok)
        if hit is None:
            with self.conn() as con:
                cur = con.cursor()
                cur.execute("SELECT v.cap_n, v.cap_ratio, v.upper_ratio, sv.doc FROM search_vocab v "
                            "LEFT JOIN segments_vocab sv ON sv.term = v.term WHERE v.term = %s", (tok,))
                r = cur.fetchone()
            hit = (r[0] or 0, r[1] or 0.0, r[2] or 0.0, r[3] or 0) if r else (0, 0.0, 0.0, 0)
            self._case_cache[tok] = hit
        return hit

    def _lang_segments(self, script):
        return sum(self.lang_segments.get(l, 0) for l in _SCRIPT_LANGS.get(script, ())) or self.n_segments

    def _everyday_floor(self, script, isolated=False):
        """Segments a word must be in to count as an everyday word of the
        script's language. An added language's archive is too small for the
        100 floor: Odia ତଥ୍ୟ ("fact") is in 78 of 8.6k segments (ADDED_EVERYDAY_*)."""
        if not isolated:
            return max(GUARD_EVERYDAY_MIN_DOC, GUARD_EVERYDAY_SHARE * self._lang_segments(script))
        n = sum(self.lang_segments.get(l, 0) for l in _SCRIPT_LANGS_ALL.get(script, ())) or self.n_segments
        return max(GUARD_EVERYDAY_SHARE * n,
                   min(GUARD_EVERYDAY_MIN_DOC, max(ADDED_EVERYDAY_MIN_DOC, ADDED_EVERYDAY_SHARE * n)))

    def _other_word(self, tok, term, tdoc, typed):
        """G1: is the Latin word `term` a word of its own (policy, golden,
        trumpet, josh, sindhu, goldie), not a spelling of `tok`?"""
        if term == tok or (term.startswith(tok) and term[len(tok):] in LATIN_SUFFIXES):
            return False
        rest = term[len(tok):] if term.startswith(tok) else None
        dic = _english_dict()
        if rest and rest in HINGLISH_ENDINGS and term not in dic:
            return False                         # modiji, sandhuji, policeko
        if term in dic:
            return True
        d = self.latin_doc.get(term, 0)
        like = max(phoneme.score(r, phoneme.phones(term)) for r in typed)
        return like < GUARD_SAME_SOUND and d >= GUARD_RIVAL_MIN_DOC and d >= GUARD_RIVAL_RATIO * max(tdoc, 1)

    def _guard(self, slot, words):
        """The spellings to drop, {word: (rule, why)}. Only spellings found by
        sound, near-spelling, a trimmed translation or a low-ranked
        transliteration are judged -- never the typed word, its translation, its
        top transliteration, an anchored or spoken form, or their case endings.
          G1 a Latin word that is an English word of its own (policy, policies,
             golden, trumpet, josh, sindhu, goldie); not the query + s/ed/ing or a
             glued Hinglish ending (modiji)
          G2 sounds GUARD_RIVAL_MARGIN more like such a word than like the query
             (पोलिसी/પોલિસી = policy, पॉलिश = polish, गोल्डी = Goldie, जोश = josh,
             सिंधु = Sindhu, ट्राप = trap, ಮೋಡಿಫೈ = modify)
          G3 an everyday word of that language reached only by sound, or a
             transliteration ranked 4th or lower (ಮಾಡಿ, Kannada "do", for modi;
             దాని, Telugu "its", for adani; साधु for sandhu; सुना for gold)
          G4 a translation cut to a 3-letter stem grown into another word (सेना ->
             सेनेटरी, తాత -> తాత్కాలిక); same-length variants and their case
             endings stay (સોનું -> સોના, સોનાની)
          G5 the case forms of a dropped spelling (ಮಾಡಿ -> ಮಾಡಿದ್ದಾರೆ)
        In a multi-word query only words found by sound are judged: there the
        other word is the evidence (आंध्र प्रदेश, ਮੈਡ ਸੰਧੂ)."""
        tok = slot.token
        tdoc = self._case_stats(tok)[3] or self.latin_doc.get(tok, 0)
        typed = [r[0] for r in slot.readings if r[2] in ("exact", "reading")] or [phoneme.phones(tok)]
        trans = [r[0] for r in slot.readings if r[2] in ("translation", "synonym")]
        rank0 = getattr(slot, "translit_rank0", set())
        multi = getattr(slot, "multi", False)
        anchors = collections.defaultdict(list)
        tr_full = collections.defaultdict(list)
        for f, (cf, k) in slot.forms.items():
            sc = phoneme.script_of(f)
            if k in ("exact", "translation", "synonym", "anchored", "spoken") or f in rank0:
                anchors[sc].append((f, phoneme.phones(f)))
            if k in ("translation", "synonym"):
                tr_full[sc].append(f)
        variants = set()
        for w, info in words.items():
            if info["kind"] == "translation+inflection":
                full = tr_full.get(info.get("script") or phoneme.script_of(w), [])
                if any(not w.startswith(f) and (w in (f[:-1], f[:-2]) or (
                        len(f) - 1 <= len(w) <= len(f) + 1 and w[:len(f) - 2] == f[:len(f) - 2])) for f in full):
                    variants.add(w)
        rival_ok, drop = {}, {}
        for w, info in words.items():
            kind = info["kind"]
            base_kind = kind.split("+")[0]
            form = slot.forms.get(w)
            low_rank = base_kind == "transliteration" and w not in rank0
            sound = base_kind in _SOUND_KINDS or bool(info.get("skeleton"))
            inflected = kind.endswith("+inflection") and not sound
            script = info.get("script") or phoneme.script_of(w)
            ph = phoneme.phones(w)
            if not ph:
                continue
            if kind == "translation+inflection":
                full = tr_full.get(script, [])
                if full and not any(w.startswith(f) for f in full) and w not in variants:
                    stems = [f[:-k] for f in full for k in (1, 2) if w.startswith(f[:-k])]
                    if stems and max(len(x) for x in stems) < MIN_INFLECT_STEM and not any(
                            w.startswith(v) and _case_ending(script, w[len(v):]) for v in variants):
                        drop[w] = ("G4 a translation cut short became another word", "/".join(full[:2]))
                        continue
                sound = sound or bool(full and not any(w.startswith(f) for f in full))
            elif base_kind in ("exact", "translation", "synonym", "alias", "letters", "spoken", "anchored"):
                continue
            if multi and not sound:
                continue
            if not (sound or low_rank):
                continue
            if inflected and any(w.startswith(f) and w != f and _case_ending(script, w[len(f):], True)
                                 for f, _p in anchors.get(script, [])):
                continue                         # पोलिस + ांनी, મોદી + એ: a trusted spelling's case form
            q_typed = max(phoneme.score(r, ph) for r in typed)
            if script == "latin":
                if self._other_word(tok, w, tdoc, typed):
                    drop[w] = ("G1 a different English word" if w in _english_dict()
                               else "G1 a word of its own in English", w)
                continue
            q_anchor = max((phoneme.score(a, ph) for _f, a in anchors.get(script, []) if a), default=0.0)
            # a low-ranked transliteration's own confidence is the model's rank,
            # and an "inflection" whose ending is no case ending (एम्स + ्टर्डैम) is
            # judged by whole-word likeness, not its prefix
            qs = max(q_typed, q_anchor, 0.0 if (low_rank or inflected) else info.get("phoneme", 0.0))
            if w in variants and any(w in (f[:-1], f[:-2]) for f in tr_full.get(script, [])):
                continue                         # వరద: the translation's own stem (వరదలు)
            rival, seen = None, set()
            for term, rph, _rdoc in self.rivals_k2.get(phoneme.key2(ph), []) + self.rivals_k1.get(phoneme.key1(ph), []):
                if term in seen:
                    continue
                seen.add(term)
                if term not in rival_ok:
                    rival_ok[term] = self._other_word(tok, term, tdoc, typed) and not (
                        trans and max(phoneme.score(r, rph) for r in trans) >= 0.93)   # bhuchal = भूचाल itself
                if not rival_ok[term]:
                    continue
                sc = phoneme.score(rph, ph)
                if sc >= GUARD_RIVAL_SCORE and sc >= qs + GUARD_RIVAL_MARGIN and (rival is None or sc > rival[1]):
                    rival = (term, sc)
            if rival:
                drop[w] = ("G2 sounds more like another word", f"{rival[0]} ({rival[1]:.2f} vs {qs:.2f})")
                continue
            deep = low_rank and form is not None and form[0] < 0.9
            if not inflected and ((sound and qs < 0.96) or (deep and qs < 0.9)):
                d = info.get("doc", 0)
                if d >= self._everyday_floor(script, getattr(slot, "scripts", None) is not None):
                    drop[w] = ("G3 an everyday word of that language", f"in {d:,} segments")
        gone = [d for d in drop if len(d) >= 3]
        kept = [w for w in words if w not in drop and (slot.forms.get(w) or words[w]["exactness"] >= 0.85)]
        for w, info in words.items():
            if w in drop or not info["kind"].endswith("+inflection"):
                continue
            src = [d for d in gone if w.startswith(d) and w != d]
            if src and not any(w.startswith(k) and len(k) >= max(len(x) for x in src) for k in kept if k != w):
                drop[w] = ("G5 a case form of a dropped spelling", max(src, key=len))
        return drop

    @staticmethod
    def _skeletons(slot):
        """The typed word's consonant skeletons worth a lookup (SKELETON_MIN+).
        Names only: for an ordinary word the same consonants are other ordinary
        words -- "market" brought 278 rows of "marked", "budget" "budged"."""
        if not USE_SKELETON or not slot.latin or not slot.name_like:
            return []
        sks = {phoneme.skeleton(r[0]) for r in slot.readings if r[2] in ("exact", "reading")}
        return sorted(k for k in sks if len(k) >= SKELETON_MIN)

    @staticmethod
    def _skeleton_looks_ok(slot, term, script, ph):
        """The attested-spelling rule for a skeleton match, counting only the
        spellings the archive holds ATTESTED_MIN_DOC+ times. Kept for Indic:
        Tamil திரும்ப ("again") sounds 0.89 like trump, more than the real
        டிரம்ப் (0.85), and only looking unlike டிரம்ப் keeps it out."""
        docs = getattr(slot, "attested_doc", {})
        strong = [f for f in slot.attested.get(script) or () if docs.get(f, 0) >= ATTESTED_MIN_DOC]
        return not strong or ph >= 0.97 or max(fuzz.ratio(f, term) / 100 for f in strong) >= ATTESTED_SPELL

    def _split_words(self, slot):
        """{(first, second): the spelling they read as} -- a word the ASR wrote
        in two, NAREDCO as "नरेट को" (ZeeBusinessYT 2026-10-05 16:00). Each
        Indic spelling the slot accepted as the typed word (Exact, or by sound
        >= SKELETON_SCORE), split at an akshara boundary where BOTH halves are
        archive words of 2+ characters and one is a rare fragment
        (SPLIT_RARE_DOC). Read together the halves ARE that spelling, so nothing
        new is guessed. Names only, Indic only: in English text two words are
        two words ("mark it" is not "market")."""
        if not USE_SKELETON or not slot.words or slot.acronym or not slot.name_like:
            return {}
        srcs = [w for w, i in sorted(slot.words.items(), key=lambda kv: -kv[1]["doc"])
                if i["script"] not in ("latin", "other") and len(w) >= 4
                and (i["exactness"] >= 0.85 or i["phoneme"] >= SKELETON_SCORE)][:SPLIT_WORD_SOURCES]
        cand = {}
        for w in srcs:
            for k in range(2, len(w) - 1):
                a, b = w[:k], w[k:]
                # not inside an akshara: b may not open on a vowel sign, virama
                # or nukta, a may not close on a virama (half a conjunct)
                if unicodedata.category(b[0]).startswith("M") or "VIRAMA" in unicodedata.name(a[-1], ""):
                    continue
                cand.setdefault((a, b), w)
        if not cand:
            return {}
        with self.conn() as con:
            cur = con.cursor()
            cur.execute("SELECT term, doc FROM segments_vocab WHERE term = ANY(%s)",
                        (sorted({x for ab in cand for x in ab}),))
            doc = dict(cur.fetchall())
        return {(a, b): w for (a, b), w in cand.items()
                if doc.get(a) and doc.get(b) and min(doc[a], doc[b]) <= SPLIT_RARE_DOC}

    @staticmethod
    def _label_splits(results, splits, slot):
        """A split-word row matched no single word: name the pair it holds, so
        the page highlights it and lists it among the spellings."""
        pats = [(re.compile(rf"(?<![\wऀ-෿]){re.escape(a)}\s+{re.escape(b)}(?![\wऀ-෿])"), f"{a} {b}", w)
                for (a, b), w in splits.items()]
        for r in results:
            if r["matched"]:
                continue
            for pat, said, w in pats:
                if pat.search(r["text"] or ""):
                    r["matched"] = [{"slot": slot.token, "word": said, "kind": "split_word",
                                     "score": SPLIT_WORD_EXACTNESS}]
                    r["highlight"] = [said]
                    r["reason"] = f"{slot.token} → {said} (one word written as two: {w})"
                    break

    def _did_you_mean(self, slot, cur):
        """Noisy channel for typos: if the typed word is rare and an English-
        channel spelling a few edits away is far commoner (fadnavsi -> fadnavis,
        190 segments), read the query as that word too, at its spelling
        similarity. A transposition costs two phoneme edits, so without this the
        cross-script spellings of the intended name are out of reach.

        The correction must also SOUND like the typed word (DYM_SOUND) and a
        name may not become an ordinary English word: "naredco" read as
        "nared" (0.79, a Narendra garble) turned its whole Close tab into
        Narendra Modi, "sindoor" as "indoor" brought 94 rows of "indoors"
        (user, 2026-10-05). A real typo or garble keeps its sound and stays a
        name: fadnavsi 0.88, kejriwaal 0.98, sitharaman -> "tharaman" 0.83
        ("Nirmala Tharaman"), whose garbles Theraman/Thuraman it reaches."""
        cur.execute("SELECT v.term, sv.doc, similarity(v.term, %s), v.cap_n, v.cap_ratio FROM search_vocab v "
                    "JOIN segments_vocab sv ON sv.term = v.term "
                    "WHERE v.script = 'latin' AND v.term %% %s ORDER BY 3 DESC LIMIT 20",
                    (slot.token, slot.token))
        rows = cur.fetchall()
        own = next((d for t, d, *_ in rows if t == slot.token), 0) or 0
        for term, doc, _sim, cap_n, cap_ratio in rows:
            if term == slot.token or not doc or doc < max(10, 10 * own):
                continue
            if DYM_GUARD and slot.name_like and (cap_n or 0) >= 5 and (cap_ratio or 0.0) < NAME_CAP_RATIO:
                continue                    # a name is not a typo of an ordinary word
            spell = fuzz.ratio(slot.token, term) / 100
            if spell >= 0.8 and Levenshtein.distance(slot.token, term, weights=(1, 1, 1)) <= 2:
                ph = phoneme.phones(term)
                if ph and not any(r[0] == ph for r in slot.readings) and (not DYM_GUARD or max(
                        phoneme.score(r[0], ph) for r in slot.readings if r[2] in ("exact", "reading")) >= DYM_SOUND):
                    slot.readings.append((ph, 1.0, "did_you_mean", term))
                    slot.corrected = term

    def _prefix(self, cur, base, col, prefixes, extra):
        """Prefix lookups as one UNION ALL of indexed range scans. A single
        `LIKE ANY(array)` cannot use the btree and scanned all 2.8M words."""
        if not prefixes:
            return []
        parts, args = [], []
        for p in prefixes[:120]:
            parts.append(f"({base}{col} LIKE %s AND length({col}) <= %s {_ORD}LIMIT 400)")
            args += [p.replace("\\", "").replace("%", r"\%").replace("_", r"\_") + "%", len(p) + extra]
        cur.execute(" UNION ALL ".join(parts), args)
        return cur.fetchall()

    def _score_word(self, slot, term, c, short):
        form = slot.forms.get(term)
        exactness, kind = 0.0, None
        if form:
            exactness, kind = form[0], form[1]
        best_ph, best_r, prefix_gain = 0.0, None, False
        if c["phon"]:
            readings = slot.readings
            if len(readings) > 4:
                # A term like "earthquake" carries ~60 readings (translations,
                # synonyms, scripts). Pick the few that can win with a C-speed
                # ratio, then run the weighted distance only on those: this
                # stage was 7-8 s of a 10 s search.
                ph_list = [r[0] for r in readings]
                top = rf_process.extract(c["phon"], ph_list, scorer=fuzz.partial_ratio, limit=3)
                readings = [readings[i] for _p, _s, i in top] + [r for r in readings[:1] if r[2] == "exact"]
            for ph, conf, rkind, src in readings:
                full = phoneme.score(ph, c["phon"])
                pre = phoneme.score(ph, c["phon"], prefix=True) if not short and len(ph) >= 4 else 0.0
                s = conf * max(full, pre)
                if s > best_ph:
                    best_ph, best_r, prefix_gain = s, (ph, rkind, src), pre > full + 0.05
        # inflection of a known spelling in the same script: फडणवीसांनी from
        # फडणवीस, भूकंपाचे from भूकंप, flooding from flood, వరద from వరదలు
        # (PER_WORD: also when a low-ranked spelling's own confidence is lower --
        # प्रदेशे 0.84 < 0.90 as प्रदेश's case form; take the higher)
        stem = None
        if "inflection" in c["channels"] and (not exactness or (PER_WORD and exactness < 0.9)):
            for f, (conf, fkind) in slot.forms.items():
                if fkind in ("reading", "letters") or phoneme.script_of(f) != c["script"]:
                    continue
                trim = fkind in ("translation", "synonym") and c["script"] != "latin" \
                    and getattr(slot, "scripts", None) is None      # an added language: no trimmed stems
                stem_ok = term.startswith(f) or (trim and (
                    (len(f) - len(term) in (1, 2) and f.startswith(term))
                    or any(term.startswith(f[:-k]) for k in (1, 2) if len(f) - k >= 3)))
                if c["script"] == "latin":
                    stem_ok = term.startswith(f) and term[len(f):] in LATIN_SUFFIXES
                elif len(f) < MIN_INFLECT_STEM and term != f:
                    stem_ok = False
                if stem_ok and len(term) - len(f) <= 8 and len(term) >= 3:
                    e = (0.9 if fkind == "exact" else 0.85) * conf
                    if e > exactness:
                        exactness, kind, stem = e, fkind + "+inflection", f
        same = slot.attested.get(c["script"]) or [f for f in slot.forms if phoneme.script_of(f) == c["script"]]
        spell = max((fuzz.ratio(f, term) / 100 for f in same), default=0.0)
        # In a script where this slot already has an ATTESTED spelling (a known
        # form the corpus holds), a sound-alike must also LOOK like it: that keeps
        # inflections and garbles (ट्रंपों, दडणवीस) and drops unrelated words that
        # merely sound close to a short name (trap/troops/तरपाल for "trump").
        # Sound alone decides only where no spelling is known.
        attested = slot.attested.get(c["script"])
        need = ACRONYM_PHON if slot.acronym else phon_threshold(best_r[0]) if best_r else 1.0
        by_skeleton = by_english = english_phrase = False
        if exactness:
            pass
        elif "spelling" in c["channels"] and spell >= max(0.75, trgm_threshold(slot.token)) and not short:
            kind = "spelling"
        elif c["channels"] - {"skeleton", "english_sound"} and best_r and best_ph >= need \
                and not (short and best_ph < 0.97) \
                and (not attested or spell >= ATTESTED_SPELL or best_ph >= 0.97):
            kind = "phonetic+inflection" if prefix_gain else "phonetic"
        elif "skeleton" in c["channels"] and best_r and best_ph >= max(need, SKELETON_SCORE) \
                and self._skeleton_looks_ok(slot, term, c["script"], best_ph):
            # Same consonants and close by sound. A typed spelling the archive
            # barely holds ("naredco", once) is not one it must look like:
            # "Noretco" is only 71% like it.
            kind, by_skeleton = "phonetic", True
        elif "english_sound" in c["channels"] and c["script"] == "latin" and best_r \
                and (not attested or spell >= ATTESTED_SPELL) and not (short and best_ph < 0.97) \
                and ((ENGLISH_SOUND_WORD and best_ph >= need)
                     or (getattr(slot, "multi", False) and best_ph >= ENGLISH_SOUND_MIN)):
            # The same sound by English rules (ENGLISH_SOUND). At the bar any
            # language's sound-alike clears, it is one; below it (Piazzi for
            # pyasi, 0.74 of 0.84) only beside the query's other words.
            kind, by_english = "phonetic", True
            english_phrase = not (ENGLISH_SOUND_WORD and best_ph >= need)
        else:
            return None
        score = max(exactness, best_ph, spell if kind == "spelling" else 0.0)
        info = {"score": round(score, 3), "exactness": round(exactness, 3), "phoneme": round(best_ph, 3),
                "spelling": round(spell, 3), "kind": kind, "doc": c["doc"], "script": c["script"],
                "via": best_r[2] if best_r else None}
        if by_skeleton:
            info["skeleton"] = True
        if by_english:
            # on top of the budgets and fetched as a match set of its own
            # (NEW_PLAN): nothing found before moves
            info.update(english_sound=True, new=True)
        if english_phrase:
            # below the bar: graded as a Close sound-alike, valid only in the
            # phrase (_english_sound_rows). The band reads `phoneme`; the score
            # stays the sound's, so a row's ordinary spelling still wins.
            info.update(english_phrase=True, phoneme=max(info["phoneme"], ENGLISH_SOUND_GRADE))
        if stem and kind.endswith("+inflection"):
            info["stem"] = stem
        return info

    def _add_confusions(self, slot, words, cur):
        """Observed ASR garbles of a word we already trust (asr_confusions)."""
        trusted = [t for t, w in words.items() if w["exactness"] >= 0.85 or w["phoneme"] >= 0.9]
        if not trusted:
            return
        cur.execute("SELECT c.observed_form, c.expected_form, c.probability, v.script, v.phon, sv.doc "
                    "FROM asr_confusions c JOIN search_vocab v ON v.term = c.observed_form "
                    "LEFT JOIN segments_vocab sv ON sv.term = c.observed_form "
                    "WHERE c.expected_form = ANY(%s)", (trusted,))
        for obs, exp, prob, script, phon, doc in cur.fetchall():
            if obs in words:
                continue
            parent = words[exp]
            words[obs] = {"score": round(parent["score"] * 0.9, 3), "exactness": round(0.75 * parent["score"], 3),
                          "phoneme": parent["phoneme"], "spelling": 0.0, "kind": "asr_confusion",
                          "doc": doc or 0, "script": script, "via": exp}

    # -- 3. candidate segments ------------------------------------------------------
    def _fetch(self, expr, cap, restrict, filters=None, text=True, tsv=True):
        if SPLIT_FETCH and restrict is None:
            terms = _or_terms(expr)
            if terms and len(terms) >= SPLIT_MIN_TERMS:
                return self._fetch_split(terms, cap, filters or {}, text, tsv)
        return self._fetch_one(expr, cap, restrict, filters, text, tsv)

    def _fetch_split(self, terms, cap, f, text, tsv):
        """_fetch for one big OR (SPLIT_FETCH): the same rows, in the same order, with the same total."""
        k = max(2, min(SPLIT_WAYS, len(terms) // max(1, SPLIT_MIN_TERMS // 2)))
        groups = [terms[i::k] for i in range(k)]
        where = "s.tsv @@ to_tsquery('hindi_fts', %s)"
        if f.get("min_id"):
            where += f" AND s.id >= {int(f['min_id'])}"
        said = ("to_char((fl.air_time)::timestamp + make_interval(secs => trunc((h.start_sec)::numeric)::int), "
                "'YYYY-MM-DD HH24:MI:SS')")
        conds, cargs = [], []
        if f.get("channels"):
            conds.append("fl.channel_slug = ANY(%s)")
            cargs.append(list(f["channels"]))
        if f.get("from"):
            if _CANON_TIME.fullmatch(f["from"]):
                # a slot that starts inside the window says everything inside it: no arithmetic for its rows
                conds.append(f"((fl.air_time)::timestamp >= %s::timestamp AND h.start_sec >= 0 OR {said} >= %s)")
                cargs += [f["from"], f["from"]]
            else:
                conds.append(f"{said} >= %s")
                cargs.append(f["from"])
        if f.get("to"):
            conds.append(f"{said} <= %s")
            cargs.append(f["to"])
        if conds:
            sql = ("WITH hits AS MATERIALIZED (SELECT s.id, s.slot_id, s.start_sec FROM segments s WHERE " + where + "), "
                   "fl AS MATERIALIZED (SELECT id, air_time, channel_slug FROM slots "
                   "WHERE id IN (SELECT DISTINCT slot_id FROM hits)) "
                   "SELECT h.id FROM hits h JOIN fl ON fl.id = h.slot_id WHERE " + " AND ".join(conds))
        else:
            sql = "SELECT s.id FROM segments s WHERE " + where

        def ids_of(group):
            q = group[0] if len(group) == 1 else "(" + " | ".join(group) + ")"
            with _split_gate, self.conn() as con:
                cur = con.cursor()
                cur.execute("SET enable_seqscan = off")
                if f.get("min_id"):
                    cur.execute("SET enable_indexscan = off")
                cur.execute(sql, [q] + cargs)
                got = [r[0] for r in cur.fetchall()]
                cur.execute("RESET enable_seqscan")
                cur.execute("RESET enable_indexscan")
            return got

        with ThreadPoolExecutor(k) as ex:
            parts = list(ex.map(ids_of, groups))
        ids = set()
        for part in parts:
            ids.update(part)
        top = sorted(ids, reverse=True)[:cap]
        if not top:
            return [], len(ids)
        with self.conn() as con:
            cur = con.cursor()
            cur.execute("SET enable_seqscan = off")
            cur.execute(f"SELECT s.id, {'s.text' if text else 'NULL::text'}, {'s.tsv::text' if tsv else 'NULL::text'}, "
                        "s.start_sec, sl.language, sl.channel_slug, sl.air_time "
                        "FROM segments s JOIN slots sl ON sl.id = s.slot_id WHERE s.id = ANY(%s) ORDER BY s.id DESC", (top,))
            rows = cur.fetchall()
            cur.execute("RESET enable_seqscan")
        return rows, len(ids)

    def _fetch_one(self, expr, cap, restrict, filters=None, text=True, tsv=True):
        """Match set via the GIN bitmap, THEN newest-first. A plain ORDER BY id
        DESC LIMIT makes the planner walk the primary key backwards filtering
        every row (4.7 s for one phrase, against 0.3 s to count the same set).

        filters: {"channels": [...], "from": "...", "to": "..."} -- the
        dashboard filter bar. Times are the moment the words were SAID (slot
        air_time + segment offset), exactly as the dashboard's own search."""
        where, args = "s.tsv @@ to_tsquery('hindi_fts', %s)", [expr]
        if restrict is not None:
            where += " AND s.id = ANY(%s)"
            args.append(restrict)
        f = filters or {}
        if f.get("min_id"):
            # Lets the planner use the partial GIN index over recent segments
            # (idx_segments_tsv_recent, "WHERE id >= N"): the literal must imply
            # the index predicate, so it is inlined, never a server-side param.
            where += f" AND s.id >= {int(f['min_id'])}"
        conds = []
        said = ("to_char((fl.air_time)::timestamp + make_interval(secs => trunc((h.start_sec)::numeric)::int), "
                "'YYYY-MM-DD HH24:MI:SS')")
        if f.get("channels"):
            conds.append("fl.channel_slug = ANY(%s)")
            args.append(list(f["channels"]))
        if f.get("from"):
            conds.append(f"{said} >= %s")
            args.append(f["from"])
        if f.get("to"):
            conds.append(f"{said} <= %s")
            args.append(f["to"])
        if conds:
            # The word match FIRST, through the GIN index and fenced off by
            # MATERIALIZED; the filters after, on that set. Joined into one
            # query the planner misjudges the tsquery (2.28M rows expected, 30k
            # real), walks all 37k slots and reads every segment of each: 42 s
            # for "kishan reddy" against 0.3 s (2026-09-27, 6.5M segments, the
            # 14-day search floor on).
            m = ("hits AS MATERIALIZED (SELECT s.id, s.slot_id, s.start_sec FROM segments s WHERE " + where + "), "
                 "m AS MATERIALIZED (SELECT h.id FROM hits h JOIN slots fl ON fl.id = h.slot_id WHERE "
                 + " AND ".join(conds) + ")")
        else:
            m = f"m AS MATERIALIZED (SELECT s.id FROM segments s WHERE {where})"
        sql = (f"WITH {m}, "
               "top AS (SELECT id FROM m ORDER BY id DESC LIMIT %s) "
               f"SELECT s.id, {'s.text' if text else 'NULL::text'}, {'s.tsv::text' if tsv else 'NULL::text'}, "
               "s.start_sec, sl.language, sl.channel_slug, sl.air_time, "
               "(SELECT count(*) FROM m) "
               "FROM top JOIN segments s USING (id) JOIN slots sl ON sl.id = s.slot_id "
               # in a fixed order: _context breaks score ties by list order, and
               # a join's output order moved with concurrent load (a second
               # match set fetched alongside reordered "rebellion"'s tied rows)
               "ORDER BY s.id DESC")
        with self.conn() as con:
            cur = con.cursor()
            # A big OR of spellings makes the planner expect most of the table
            # and seq-scan 6.2M rows: "modi" counted in 33.4 s that way and in
            # 1.9 s through the GIN index.
            cur.execute("SET enable_seqscan = off")
            if f.get("min_id"):
                # With an id range the planner walks the primary key and checks
                # every row's words (48-56 s); bitmap scans only make it read the
                # recent partial GIN index instead: modi 3.0 -> 1.0 s, stock
                # market 7.0 -> 1.5 s, identical rows (2026-09-27).
                cur.execute("SET enable_indexscan = off")
            cur.execute(sql, args + [cap])
            rows = cur.fetchall()
            cur.execute("RESET enable_seqscan")
            cur.execute("RESET enable_indexscan")
        total = rows[0][-1] if rows else 0
        return [r[:-1] for r in rows], total

    _vocab_doc_cache = {"stamp": None, "doc": {}}
    _vocab_doc_lock = threading.Lock()

    def _vocab_docs(self, terms):
        """{term: doc} from segments_vocab for _context (CTX_CACHE): the counts already read for this vocabulary
        (vocab_state.max_segment_id), and one query for the rest. None when the vocabulary changed during the read,
        so the caller asks the table itself."""
        c = Engine._vocab_doc_cache
        with self.conn() as con:
            cur = con.cursor()
            cur.execute("SELECT max_segment_id FROM vocab_state")
            stamp = (cur.fetchone() or [None])[0]
            with Engine._vocab_doc_lock:
                if c["stamp"] != stamp:
                    c["stamp"], c["doc"] = stamp, {}
                known = c["doc"]
                need = [t for t in terms if t not in known]
            got = {}
            if need:
                cur.execute("SELECT term, doc FROM segments_vocab WHERE term = ANY(%s)", (need,))
                got = dict(cur.fetchall())
            cur.execute("SELECT max_segment_id FROM vocab_state")
            if (cur.fetchone() or [None])[0] != stamp:
                return None
        with Engine._vocab_doc_lock:
            if c["stamp"] != stamp:
                return None
            for t in need:
                c["doc"][t] = got.get(t)         # None: the term is not in segments_vocab
            if len(c["doc"]) > 400000:
                c["doc"] = {}
            known = c["doc"]
            return {t: known[t] for t in terms if known.get(t) is not None}

    def _fill_texts(self, results):
        """Transcript text for result rows fetched without it (LAZY_TEXT), in one query."""
        need = [r for r in results if r.get("text") is None]
        if not need:
            return
        with self.conn() as con:
            cur = con.cursor()
            cur.execute("SELECT id, text FROM segments WHERE id = ANY(%s)", ([r["id"] for r in need],))
            got = dict(cur.fetchall())
        for r in need:
            r["text"] = got.get(r["id"])

    def _count(self, cur, expr, restrict):
        sql = "SELECT count(*) FROM segments s WHERE s.tsv @@ to_tsquery('hindi_fts', %s)"
        args = [expr]
        if restrict is not None:
            sql += " AND s.id = ANY(%s)"
            args.append(restrict)
        cur.execute(sql, args)
        return cur.fetchone()[0]

    # -- 4. rerank ------------------------------------------------------------------
    @staticmethod
    def _positions(tsv):
        pos = {}
        for lexeme, p in _TSV.findall(tsv):
            pos[lexeme.replace("''", "'")] = [int(re.sub(r"[A-D]", "", x)) for x in p.split(",")]
        return pos

    def _score_all(self, rows, req):
        """Score every fetched segment. Returns (results, {id: lexemes}) for
        _context. A big set goes to the pool in contiguous chunks and comes back
        in order: _context takes the top 500 Exact by score, and a stable sort
        breaks score ties by list order."""
        items = list(rows.values())
        pool = _get_score_pool() if len(items) >= SCORE_POOL_MIN_ROWS else None
        if pool is not None:
            size = -(-len(items) // (SCORE_WORKERS * 3))
            try:
                parts = pool.map_async(_score_chunk, [(items[i:i + size], req)
                                                      for i in range(0, len(items), size)]).get(SCORE_POOL_TIMEOUT)
            except Exception as e:
                # A worker that died takes its tasks with it and every later map
                # would wait forever; start a fresh pool next time, score here now.
                print(f"scoring pool failed ({e!r}); scored in-process", flush=True)
                _drop_score_pool()
            else:
                results, parsed = [], {}
                for part in parts:
                    for res, lex in part:
                        results.append(res)
                        parsed[res["id"]] = lex
                return results, parsed
        parsed = {r[0]: self._positions(r[2]) for r, _l in items}
        score = self._chain_segment if PER_WORD else self._score_segment
        return [score(r, lvl, req, parsed[r[0]]) for r, lvl in items], parsed

    def _score_rows(self, rows, req):
        """_score_all for a few slots over many rows, the other way round: each
        row's words (~100) are looked up in the slots' word lists (up to 550)
        instead of every listed word in the row. The same best match per slot
        (ties in list order), the same bands -- "pm modi"'s 14,386 full-form
        rows scored in ~1 s instead of 5 s on the pool."""
        rank = [{w: i for i, w in enumerate(s.words)} for s in req]
        level = "single" if len(req) == 1 else "all"
        results, parsed = [], {}
        for row in rows:
            pos = parsed[row[0]] = _LazyPositions(_TSV.findall(row[2]))
            lite = [types.SimpleNamespace(token=s.token, latin=s.latin,
                                          words={w: s.words[w] for w in sorted((w for w in pos if w in rk),
                                                                               key=rk.get)})
                    for s, rk in zip(req, rank)]
            results.append(self._score_segment(row, level, lite, pos))
        return results, parsed

    @staticmethod
    def _chain_segment(row, level, req, pos):
        """_score_segment, but a phrase is Exact when ANY spelling of each word
        stands in order and together, not only each word's single best one:
        नई दिल्ली was missed when नेव (also in the row) out-ranked नई for "new"."""
        base = Engine._score_segment(row, level, req, pos)
        if len(req) < 2 or base["band"] == "exact":
            return base
        cands = [[(w, i) for w, i in s.words.items() if w in pos and (not i.get("langs") or row[4] in i["langs"])]
                 for s in req]
        if not all(cands):
            return base
        gap = 1 if any(len(s.token) <= 2 and s.latin for s in req) else PHRASE_GAP
        best = {}
        for w, i in cands[0]:
            for p in pos[w]:
                v = (i["exactness"], i["score"], ((w, i),))
                if p not in best or v[:2] > best[p][:2]:
                    best[p] = v
        for lst in cands[1:]:
            nb = {}
            for w, i in lst:
                for q in pos[w]:
                    for p, (mx, sc, ch) in best.items():
                        if 0 < q - p <= gap:
                            v = (min(mx, i["exactness"]), sc + i["score"], ch + ((w, i),))
                            if q not in nb or v[:2] > nb[q][:2]:
                                nb[q] = v
            best = nb
            if not best:
                return base
        _mx, _sc, chain = max(best.values(), key=lambda v: v[:2])
        lite = [types.SimpleNamespace(token=s.token, latin=s.latin, words={w: i}) for s, (w, i) in zip(req, chain)]
        alt = Engine._score_segment(row, level, lite, pos)
        if BANDS.index(alt["band"]) < BANDS.index(base["band"]):
            alt["highlight"] = base["highlight"]
            alt["reason"] += " [adjacent pair]"
            return alt
        return base

    @staticmethod
    def _score_segment(row, level, req, pos):
        sid, text, tsv, start, lang, channel, air = row
        matched = []
        for i, s in enumerate(req):
            best = None
            for w, info in s.words.items():
                # an added language's translation counts only in its own language
                if w in pos and (not info.get("langs") or lang in info["langs"]) and (
                        best is None or (info["exactness"], info["score"]) > (best[1]["exactness"], best[1]["score"])):
                    best = (w, info)
            matched.append(best)
        hit = [m for m in matched if m]
        coverage = len(hit) / len(req) if req else 0.0
        phrase_hit = level in ("phrase_variant", "split_word")
        if len(req) > 1 and len(hit) == len(req):
            # in order, each within PHRASE_GAP of the previous (touching, for 1-2 letter words)
            gap = 1 if any(len(s.token) <= 2 and s.latin for s in req) else PHRASE_GAP
            chains = [sorted(pos[m[0]]) for m in matched]
            ends = set(chains[0])
            for nxt in chains[1:]:
                ends = {q for q in nxt for p in ends if 0 < q - p <= gap}
            phrase_hit = phrase_hit or bool(ends)
            spread = max(min(c) for c in chains) - min(min(c) for c in chains)
            context = 1.0 if phrase_hit else 0.7 if spread <= 8 else 0.5
        elif len(req) == 1:
            context = 1.0 if hit else 0.0
        else:
            context = 0.3 * coverage
        if level in ("phrase_variant", "split_word") and not hit:
            coverage, context = 1.0, 1.0
        if level == "semantic" and not hit:
            coverage, context = 0.0, 0.0
        # a split word ("नरेट को") reads as a known spelling: Close, never Exact
        ex = [m[1]["exactness"] for m in hit] or ([1.0] if level == "phrase_variant"
                                                 else [SPLIT_WORD_EXACTNESS] if level == "split_word" else [0.0])
        ph = [m[1]["phoneme"] for m in hit] or [1.0 if level in ("phrase_variant", "split_word") else 0.0]
        sp = [m[1]["spelling"] for m in hit] or [0.0]
        exact = (sum(ex) / len(req)) * (1.0 if phrase_hit or len(req) == 1 else 0.6)
        spelling = sum(sp) / len(req)
        phon = sum(ph) / len(req)
        scores = {"exact": exact, "spelling": spelling, "phoneme": phon, "context": context, "semantic": 0.0}
        final = sum(WEIGHTS[k] * v for k, v in scores.items())
        together = phrase_hit or len(req) == 1
        if coverage == 1.0 and together and min(ex) >= 0.85:
            band = "exact"
        elif coverage == 1.0 and together and min(max(m[1]["exactness"], m[1]["phoneme"]) for m in hit or [(0, {"exactness": 1, "phoneme": 1})]) >= 0.78:
            band = "close"
        elif coverage == 1.0 and not together:
            # A word search: "stock" and "market" in one segment but apart is
            # not the term stock market (user, 2026-09-23).
            band = "distant"
        elif coverage < 1.0 and any(m and (m[1]["exactness"] >= 0.85 or m[1]["phoneme"] >= 0.88) for m in matched):
            band = "partial"
        else:
            band = "distant"
        reason = "; ".join(f"{req[i].token} → {m[0]} ({m[1]['kind']}, {m[1]['score']:.2f})"
                           for i, m in enumerate(matched) if m) or "phrase variant"
        if coverage == 1.0 and not together:
            reason += " [words apart]"
        return {"id": sid, "band": band, "score": round(final, 4), "scores": {k: round(v, 3) for k, v in scores.items()},
                "phrase_context": round(context, 3),
                "language": lang, "channel": channel, "air_time": air, "start_sec": start, "text": text,
                "matched": [{"slot": req[i].token, "word": m[0], "kind": m[1]["kind"], "score": m[1]["score"],
                             "source": m[1].get("source") or _source(m[1]["kind"]),
                             **({"lang": m[1]["langs"]} if m[1].get("langs") else {})}
                            for i, m in enumerate(matched) if m],
                "highlight": sorted({w for sl in req for w, i in sl.words.items()
                                     if w in pos and (not i.get("langs") or lang in i["langs"])}),
                "reason": reason}

    # -- the whole pipeline --------------------------------------------------------
    def segmentations(self, query):
        """Alternative spacings of a Latin query: a long word split into two
        common words (chandraprakash -> chandra prakash, mahaveer -> maha veer)
        and a 2-3 word query joined, if the joined sound exists in the archive
        (chandra prakash -> chandraprakash) or the transcripts write the joined
        word itself (smart works -> smartworks, pay tm -> paytm)."""
        toks = _TOKEN.findall(unicodedata.normalize("NFC", query or ""))
        if not toks or len(toks) > 3 or not all(phoneme.script_of(t) == "latin" for t in toks):
            return []
        low = [t.lower() for t in toks]
        typed_acr = [t.isupper() and len(t) >= 2 for t in toks]
        alts = []
        if 2 <= len(low) <= 3 and all(len(t) >= 2 and t not in STOP for t in low) and not any(typed_acr):
            joined = "".join(low)
            if self._sound_join(low):
                alts.append(joined)
            elif self._written(joined):
                # k1_doc holds only Indic sounds, so a name the English channels
                # write as one word was never joined: "smart works" missed all
                # 42 SmartWorks chunks, "pay tm" 879 paytm (user, 2026-09-30).
                # Written attests the spelling itself, so a 2-letter part is fine.
                alts.append(joined)
        best = None
        for i, t in enumerate(low):
            if len(t) < SPLIT_MIN_LEN or typed_acr[i] or not t.isalpha():
                continue
            for cut in range(3, len(t) - 2):
                a, b = t[:cut], t[cut:]
                if a not in self.latin_names or b not in self.latin_names:
                    continue
                ka, kb = phoneme.key1(phoneme.phones(a)), phoneme.key1(phoneme.phones(b))
                if len(ka) < 2 or len(kb) < 2:
                    continue
                d = min(self.k1_doc.get(ka, 0), self.k1_doc.get(kb, 0))
                if d >= SPLIT_MIN_DOC and (best is None or d > best[0]):
                    best = (d, " ".join(low[:i] + [a, b] + low[i + 1:]))
        if best:
            alts.append(best[1])
        return [a for a in dict.fromkeys(alts) if a != " ".join(low)][:2]

    def _sound_join(self, parts):
        """Joined by SOUND: every part 3+ letters and the joined sound an Indic word."""
        return all(len(t) >= 3 for t in parts) and \
            bool(self.k1_doc.get(phoneme.key1(phoneme.phones("".join(parts)))))

    def _written(self, term):
        """Is `term` a word some transcript writes (segments_vocab)?"""
        with self.conn() as con:
            cur = con.cursor()
            cur.execute("SELECT 1 FROM segments_vocab WHERE term = %s AND doc > 0", (term,))
            return cur.fetchone() is not None

    @staticmethod
    def acronym_letters(query):
        """Letters of an abbreviation typed as the WHOLE query, else None: one word
        of 2-6 letters in capitals (MRAI, RK) or with no vowel (gst), or 2-6
        single letters (M R A I, M.R.A.I.)."""
        toks = _TOKEN.findall(unicodedata.normalize("NFC", query or ""))
        if not toks or not all(t.isascii() and t.isalpha() for t in toks):
            return None
        if len(toks) == 1:
            t = toks[0]
            if 2 <= len(t) <= ACRONYM_MAX and (t.isupper() or not re.search(r"[aeiouy]", t, re.I)):
                return t.lower()
            return None
        if 2 <= len(toks) <= ACRONYM_MAX and all(len(t) == 1 for t in toks):
            return "".join(toks).lower()
        return None

    def _acronym_forms(self, letters, added=False):
        """(tsquery, [compiled pattern per script]) for the letter sequence; added:
        in the added languages' scripts only, without the English letters (the
        core pass has those). tsquery None when no script can spell it."""
        scripts = self._acr_scripts(added)
        tables = {sc: t for sc in scripts if (t := _acronym_table(sc)) and all(c in t for c in letters)}
        plans, want = [], set()
        for sc, t in tables.items():
            for cuts in _groupings(len(letters)):
                groups = [["".join(p) for p in itertools.islice(itertools.product(*[t[c] for c in letters[a:b]]), 16)]
                          for a, b in cuts]
                plans.append(groups)
                want.update(w for g in groups for w in g)
        with self.conn() as con:
            cur = con.cursor()
            cur.execute("SELECT term FROM segments_vocab WHERE term = ANY(%s)", (sorted(want),))
            have = {r[0] for r in cur.fetchall()}
        # English channels: MRAI, and M.R.A.I. / M R A I (punctuation is blanked
        # before indexing, so both are the letters in a row).
        clauses = [] if added else [_lex(letters), " <-> ".join(_lex(c) for c in letters)]
        for groups in plans:
            kept = [[w for w in g if w in have] for g in groups]
            if all(kept):
                clauses.append(" <-> ".join(_or([_lex(w) for w in g]) for g in kept))
        pats = [] if added else [re.compile(_ACR_SEP.join(re.escape(c) for c in letters), re.I)]
        for t in tables.values():
            pats.append(re.compile(_ACR_SEP.join("(?:" + "|".join(sorted(map(re.escape, t[c]), key=len, reverse=True)) + ")"
                                                 for c in letters)))
        return (_or(clauses) if clauses else None), pats, len(clauses)

    # -- who a Partial row is about -------------------------------------------------
    def label_partials(self, res, query):
        """r["who"] = {"key", "label"} on every Partial result: the name the
        transcript writes next to the matched word. A Partial row of a name
        matched only part of it, and that is mostly OTHER people: "dk joshi"
        found Vivek Joshi 801 times and Pralhad Joshi 55 (user, 2026-10-04:
        group them, offline, nothing hidden). The ONE rare word next to the
        match -- or a run of letter names, डी के -- is the group, merged across
        scripts by sound (विवेक = Vivek); a match that only sounds like the
        query word (जोश for joshi) is grouped by that word. Transcripts and
        word counts only. Rows it cannot place get no "who" (shown as Others)."""
        part = [r for r in res.get("results", []) if r.get("band") == "partial"]
        self._fill_texts(part)
        slots = _TOKEN.findall(unicodedata.normalize("NFC", query or "").lower())
        if not part or not slots:
            return
        letters = self._letter_names_once()
        placed, need = [], set()
        for r in part:
            m = max(r.get("matched") or [], key=lambda x: x["score"], default=None)
            toks = _TOKEN.findall(r.get("text") or "")
            pos = None
            if m:
                w = m["word"].lower()
                pos = next((i for i, t in enumerate(toks) if t.lower() == w), None)
            if pos is not None:
                placed.append((r, m, toks, pos))
                need.update(t.lower() for t in toks[max(0, pos - 2):pos + 3])
        docs = self._word_docs(need)
        common = WHO_COMMON_SHARE * max(1, self.n_segments)
        # One group per name across scripts: the sound key without h or a final y,
        # so सोनिया (suniy) meets Sonia (suni) and प्रहलाद (prhld) Pralhad (prlhd).
        sound = lambda w: re.sub("h", "", phoneme.key1(phoneme.phones(w.lower()))).rstrip("y") or w.lower()
        for r, m, toks, pos in placed:
            if m["score"] < WHO_SPELLING:
                r["who"] = {"key": "~" + sound(m["word"]), "label": f"Only sounds like it: {m['word']}"}
                continue
            # the surname looks left for a first name, a first name right for a surname
            step = -1 if (m["slot"] == slots[-1] or m["slot"] not in slots[:1]) else 1
            run, j = [], pos + step
            while 0 <= j < len(toks) and len(run) < 2 and toks[j] in letters:
                run.append(toks[j])
                j += step
            near = []
            # Two letter names are initials (डी के जोशी) unless both are everyday
            # words: जी के after राहुल is "ji's", not G.K. (डी 122k segments,
            # जी 460k, के 2.5M).
            if len(run) == 2 and min(docs.get(w.lower(), 0) for w in run) < WHO_LETTER_WORD_DOC:
                near = run[::-1] if step < 0 else run
            elif 0 <= pos + step < len(toks) and not toks[pos + step].isdigit() \
                    and docs.get(toks[pos + step].lower(), 0) <= common:
                near = [toks[pos + step]]
            if near:
                words = near + [toks[pos]] if step < 0 else [toks[pos]] + near
                r["who"] = {"key": "|".join(sound(w) for w in near), "label": " ".join(words)}
            else:
                r["who"] = {"key": "-" + m["slot"],
                            "label": f"{toks[pos]} (no {'first' if step < 0 else 'other'} name)"}

    def _letter_names_once(self):
        if getattr(self, "_letters_cache", None) is None:
            self._letters_cache = self._letter_names()
        return self._letters_cache

    def _word_docs(self, words):
        """{word: segments holding it}, from segments_vocab, remembered."""
        cache = self.__dict__.setdefault("_doc_cache", {})
        need = [w for w in words if w not in cache]
        if need:
            with self.conn() as con:
                cur = con.cursor()
                cur.execute("SELECT term, doc FROM segments_vocab WHERE term = ANY(%s)", (need,))
                got = dict(cur.fetchall())
            if len(cache) > 500000:
                cache.clear()
            for w in need:
                cache[w] = got.get(w) or 0
        return {w: cache.get(w, 0) for w in words}

    def _acr_scripts(self, added=False):
        """Scripts with letter tables: the core languages' -- exactly as before
        with the switch off -- or (added) the added languages' alone."""
        added_l = set(self.added_languages())
        if added:
            return sorted({_ACR_SCRIPTS_ALL[l] for l in added_l if l in _ACR_SCRIPTS_ALL})
        table = _ACR_SCRIPTS if TRANSCRIBED_LANGS is None else _ACR_SCRIPTS_ALL
        return sorted({table[l] for l in self.archive_languages() if l in table and l not in added_l})

    def _added_letter_names(self):
        if getattr(self, "_added_letters", None) is None:
            self._added_letters = self._letter_names(True)
        return self._added_letters

    def _letter_names(self, added=False):
        """Every letter name in the archive's scripts (core, or the added ones)."""
        return {n for sc in self._acr_scripts(added) for v in (_acronym_table(sc) or {}).values() for n in v}

    @staticmethod
    def _acronym_span(text, pats, strict, names, alone=False):
        """The letters as written in text, or None. strict (a Partial run): in
        English only in capitals -- "Rai" and "hai" are words, not R-A-I, H-A-I --
        and not running on into another letter: आई आर डी ए followed by आई is
        IRDAI, and पी एस सी after यू is UPSC, not PSC. alone: only the last
        (an added language's Exact run: Malayalam spaces every abbreviation, so
        പി എം stood inside സി പി എം, CPM, in 9 of 10 "PM" rows)."""
        for i, pat in enumerate(pats):
            for m in pat.finditer(text):
                if not _word_edge(text, m.start(), m.end()):
                    continue
                span = m.group(0).strip(" .-/'’")
                if alone and not strict and any(w in names for w in _neighbours(text, m.start(), m.end()) if w):
                    continue
                if strict:
                    if i == 0 and not re.sub(r"[\s.\-/'’]", "", span).isupper():
                        continue
                    if any(w in names or (len(w) == 1 and w.isupper())
                           for w in _neighbours(text, m.start(), m.end()) if w):
                        continue
                return span
        return None

    def _search_acronym(self, letters, restrict=None, limit=None, filters=None, added=False):
        """An abbreviation: its letters in order and touching, in any script, is
        Exact. The same with one letter off either end (_acronym_shorter) is
        Partial. added: the same in the added languages' scripts (their own
        tables, match set and cap), rows marked group "added"."""
        t0 = time.time()
        runs = [letters] + _acronym_shorter(letters)

        def fetch(run):
            expr, pats, n = self._acronym_forms(run, added)
            if expr is None:
                return pats, n, [], 0
            rows, total = self._fetch(expr, CAP["all"], restrict, filters)
            return pats, n, rows, total

        with ThreadPoolExecutor(len(runs)) as ex:
            fetched = list(ex.map(fetch, runs))
        name = letters.upper()
        names = (self._letter_names(True) if added else self._letter_names()) if len(runs) > 1 or added else set()
        results, seen, spans = [], set(), collections.Counter()
        n_forms, by_plan = 0, {}
        for run, (pats, n, rows, total) in zip(runs, fetched):
            partial = run != letters
            n_forms += n
            by_plan[run.upper() if partial else "abbreviation"] = total
            band, kind = ("partial", "shorter letters") if partial else ("exact", "letters")
            score = round(len(run) / len(letters), 2)
            for sid, text, tsv, start, lang, channel, air in rows:
                if sid in seen:
                    continue
                span = self._acronym_span(text, pats, partial, names, alone=added)
                if span is None:
                    if partial or added:
                        continue                 # (added: its letters only inside a longer run)
                    span = name
                seen.add(sid)
                spans[(span, kind)] += 1
                results.append({"id": sid, "band": band, "score": score,
                                "scores": {"exact": score, "spelling": score, "phoneme": score, "context": 1.0,
                                           "semantic": 0.0},
                                "phrase_context": 1.0, "language": lang, "channel": channel, "air_time": air,
                                "start_sec": start, "text": text,
                                "matched": [{"slot": name, "word": span, "kind": kind, "score": score,
                                             "letters": run.upper(), "source": "exact"}],
                                "highlight": [span],
                                "reason": f"{name} → {span} (one letter short)" if partial
                                          else f"{name} → {span} (letters in order)",
                                **({"group": "added"} if added else {})})
        order = {b: i for i, b in enumerate(BANDS)}
        results.sort(key=lambda r: (order[r["band"]], -r["id"]))
        counts = collections.Counter(r["band"] for r in results)
        return {"query": name, "took_ms": round(1000 * (time.time() - t0)), "timing_ms": {},
                "warnings": [], "total": len(results), "matched_by_plan": by_plan,
                "semantic": False, "counts": {b: counts.get(b, 0) for b in BANDS},
                "understanding": [{"token": name, "optional": False, "did_you_mean": None, "name_like": False,
                                   "acronym": True,
                                   "forms": [w for (w, k), _ in spans.most_common() if k == "letters"][:12],
                                   "words": [{"word": w, "kind": k, "doc": n} for (w, k), n in spans.most_common(25)],
                                   "n_words": len(spans)}],
                "phrase_variants": [], "abbreviation_forms": n_forms,
                "results": results[:limit] if limit else results}

    # -- case-blind entry (CASE_BLIND) ----------------------------------------------------
    def search(self, query, restrict=None, limit=None, filters=None):
        """Typing never decides (user, 2026-10-07: "POLICE gave only English").
        The query is lower-cased; a single word's reading comes from the archive
        (_reading): an abbreviation (GST, NHAI, SEBI = सेबी), a word (police,
        joshi, modi), or both kept apart (SIT, AIIMS: each row's read_as). A
        single everyday word whose abbreviation the archive says (who, us, it,
        aap) is that abbreviation. Everything else is _search_typed on the
        lower-cased query -- and so is every side of an and / or / not."""
        if not CASE_BLIND:
            return self._no_multi_partial(self._search_typed(query, restrict, limit, filters), query)
        q = " ".join(t.lower() if t.isascii() else t for t in unicodedata.normalize("NFC", query or "").split())
        toks = _TOKEN.findall(q)
        single = len(toks) == 1 and toks[0].isascii() and toks[0].isalpha() and 2 <= len(toks[0]) <= ACRONYM_MAX
        rd = self._reading(toks[0]) if single else None
        info = {"typed": query, "searched": q, "reading": rd}
        if single and rd in ("word", "both") and self._everyday(toks[0]):
            abbr = self._abbr_search(toks[0], restrict, filters, caps_only=True, spoken=False)
            if len(abbr["results"]) >= ABBR_ATTESTED_MIN or (abbr.get("full_forms") or {}).get("found"):
                abbr["case_info"] = dict(info, reading="abbreviation (an everyday word alone)")
                return self._limited(abbr, limit)
        if single and rd == "both":
            word = self._search_typed(q, restrict, None, filters)
            abbr = self._abbr_search(toks[0], restrict, filters, caps_only=True)
            res = self._merge_readings(word, abbr)
            res["case_info"] = info
            return self._limited(res, limit)
        if single and rd == "abbr":
            res = self._abbr_search(toks[0], restrict, filters, caps_only=False)
            res["case_info"] = info
            return self._limited(res, limit)
        res = self._no_multi_partial(self._search_typed(q, restrict, limit, filters), q)
        res["case_info"] = info
        return res

    def _no_multi_partial(self, res, query):
        """MULTI_WORD_PARTIAL off: a query of two or more words (not counting
        "of", "the" ...) has no Partial rows -- from no plan, initials or full
        forms either. Letters typed apart (M R A I) are one abbreviation."""
        if MULTI_WORD_PARTIAL:
            return res
        words = [t for t in _TOKEN.findall((query or "").lower()) if t not in STOP]
        if len(words) < 2 or self._abbr_letters(query):
            return res
        if any(r["band"] == "partial" for r in res["results"]):
            res["results"] = [r for r in res["results"] if r["band"] != "partial"]
            self._recount(res)
        return res

    def _reading(self, tok):
        """'abbr' | 'word' | 'both' for one lower-case Latin word, from how the
        English channels write it: in CAPITALS >= ACRONYM_UPPER_RATIO (GST 1.00,
        NHAI 1.00, ED 0.75, SEBI 0.93) an abbreviation; 10-50% (US 0.25, SIT 0.19,
        AAP 0.17) both; less (police 0.00, joshi 0.00) a word. Never written:
        letters if it cannot be said as a word (SWFI, MRAI), else both. No vowel
        (gst, bjp, cm): letters."""
        if not re.search(r"[aeiouy]", tok):
            return "abbr"
        n, _r, u, _d = self._case_stats(tok)
        if n >= 5:
            return "abbr" if u >= ACRONYM_UPPER_RATIO else "both" if u >= 0.1 else "word"
        if len(tok) > ACRONYM_MAX:
            return "word"
        return "both" if _pronounceable(tok) else "abbr"

    def _abbr_letters(self, query):
        """acronym_letters, but the reading comes from the archive (_reading),
        not from the capitals typed."""
        if not CASE_BLIND:
            return self.acronym_letters(query)
        toks = _TOKEN.findall(unicodedata.normalize("NFC", query or ""))
        if not toks or not all(t.isascii() and t.isalpha() for t in toks):
            return None
        if len(toks) == 1:
            t = toks[0].lower()
            return t if 2 <= len(t) <= ACRONYM_MAX and self._reading(t) == "abbr" else None
        if 2 <= len(toks) <= ACRONYM_MAX and all(len(t) == 1 for t in toks):
            return "".join(toks).lower()
        return None

    def _everyday(self, tok):
        """Is the typed word, read as a word, everyday vocabulary somewhere -- who,
        us, it in English, aap = आप in Hindi (>= EVERYDAY_QUERY_SHARE of all
        segments)? Never a name: modi is capitalized 0.95 by the English channels."""
        n, r, _u, best = self._case_stats(tok)
        if n >= 5 and r >= NAME_CAP_RATIO:
            return False
        data, _w = self._service("translit", tok)
        forms = [c[0] for c in (data or {}).values() if c]
        if forms:
            with self.conn() as con:
                cur = con.cursor()
                cur.execute("SELECT max(doc) FROM segments_vocab WHERE term = ANY(%s)", (forms,))
                best = max(best, cur.fetchone()[0] or 0)
        return best >= EVERYDAY_QUERY_SHARE * self.n_segments

    def _abbr_search(self, tok, restrict, filters, caps_only, spoken=True):
        """The abbreviation reading: its letters in any script plus its listed full
        forms (the typed-abbreviation path), plus the spoken-word form
        (SPOKEN_ABBR). caps_only: the word is also an ordinary word, so an
        English row counts only where it writes the letters in CAPITALS (WHO,
        US, U.S. -- not who, us)."""
        ff = self._full_form_query(tok.upper()) if USE_FULL_FORMS else None
        side = ThreadPoolExecutor(1) if self.added_languages() else None
        added_fut = side.submit(self._added_abbr, tok, ff, restrict, filters,
                                SPOKEN_ABBR and spoken) if side else None
        fulls = list(dict.fromkeys(e["full"].lower() for e in (ff or {}).get("entries") or []))[:FULL_FORM_TYPED_MAX] \
            if FULL_FORM_AS_TYPED and ff and ff.get("mode") == "abbr" and not ff.get("rest") else []
        typed_ex = ThreadPoolExecutor(len(fulls)) if fulls else None
        typed_futs = [typed_ex.submit(lambda q: self._no_multi_partial(
            self._search_typed(q, restrict, None, filters, "use"), q), f) for f in fulls] if typed_ex else []
        res = self._search_acronym(tok.lower(), restrict, None, filters)
        if ff:
            extra = self._search_full_forms(ff, restrict, filters, None)
            self._merge_into(res, extra["results"])
            res["warnings"] = list(dict.fromkeys(res["warnings"] + extra["warnings"]))
            res["full_forms"] = dict(extra["info"], found=len(extra["results"]))
        if typed_futs:
            # each full form as the operator would have typed it (FULL_FORM_AS_TYPED)
            n0 = len(res["results"])
            for fut, full in zip(typed_futs, fulls):
                got = fut.result()
                rows = [r for r in got["results"] if r["band"] in FULL_FORM_TYPED_BANDS]
                for r in rows:
                    r.setdefault("read_as", f"full form: {full}")
                self._merge_into(res, rows)
                res["warnings"] = list(dict.fromkeys(res["warnings"] + (got.get("warnings") or [])))
            typed_ex.shutdown(wait=False)
            res.setdefault("full_forms", {})["as_typed"] = {"forms": fulls, "added": len(res["results"]) - n0}
        if caps_only:
            self._fill_texts([r for r in res["results"] if r["language"] == "english" and any(
                m.get("kind") in ("letters", "shorter letters") for m in r.get("matched") or [])])
            pat = re.compile(r"(?<![A-Za-z])" + r"[.\s]?".join(re.escape(c) for c in tok.upper()) + r"\.?(?![A-Za-z])")
            res["results"] = [r for r in res["results"] if not (
                r["language"] == "english" and any(m.get("kind") in ("letters", "shorter letters")
                                                    for m in r.get("matched") or [])
                and not pat.search(r["text"] or ""))]
        if SPOKEN_ABBR and spoken:
            sp = self._spoken(tok, restrict, filters)
            if sp:
                self._merge_into(res, sp["results"])
                res["spoken"] = sp["info"]
        if added_fut is not None:
            rows, warns = added_fut.result()
            side.shutdown(wait=False)
            n0 = len(res["results"])
            self._append_added(res, rows)
            res["warnings"] = list(dict.fromkeys(res["warnings"] + warns))
            res["added_languages"] = {"rows": len(res["results"]) - n0}
        for r in res["results"]:
            r.setdefault("read_as", "abbreviation")
        self._recount(res)
        return res

    def _added_abbr(self, tok, ff, restrict, filters, spoken=True):
        """An abbreviation in the added languages, the way the core languages
        get it: its letters (_search_acronym on their letter tables: বিজেপি,
        ബി ജെ പി), its listed full forms (_search_full_forms on the approved
        rows' added-language forms: ইন্ডিয়া মোবাইল কংগ্রেস) and the word it is
        said as (_spoken: ଇସ୍ରୋ). The same kinds, bands and reasons as the core
        rows. -> (rows marked group "added", warnings)."""
        jobs = ["letters"] + (["full"] if ff and not ff["rest"] else []) + (["spoken"] if spoken else [])

        def run(what):
            if what == "letters":
                return self._search_acronym(tok.lower(), restrict, None, filters, added=True)
            if what == "spoken":
                return self._spoken(tok, restrict, filters, added=True) or {"results": []}
            return self._search_full_forms(ff, restrict, filters, None, added=True)

        with ThreadPoolExecutor(len(jobs)) as ex:
            got = list(ex.map(run, jobs))
        by_id, warns = {}, []
        for res in got:
            warns += res.get("warnings") or []
            for r in res["results"]:
                if r.get("group") != "added":
                    continue
                cur = by_id.get(r["id"])
                if cur is None or BANDS.index(r["band"]) < BANDS.index(cur["band"]):
                    by_id[r["id"]] = r
        return list(by_id.values()), list(dict.fromkeys(warns))

    def _spoken(self, tok, restrict, filters, added=False):
        """The abbreviation said as a word: SEBI = सेबी / સેબી, NASA = नासा, ISRO =
        इसरो, COVID = कोविड, with its case endings (સેબીની, कोविडના). See
        SPOKEN_MIN_DOC for when. added: the same for the added languages (নাসা),
        rows marked group "added"."""
        if len(tok) < SPOKEN_MIN_LEN or not _pronounceable(tok):
            return None
        data, _w = self._service("translit", tok, added)
        segs = (lambda sc: sum(self.lang_segments.get(l, 0) for l in _SCRIPT_LANGS_ALL.get(sc, ())) or self.n_segments) \
            if added else self._lang_segments
        cands = {forms[0]: lang for lang, forms in (data or {}).items() if forms}
        if not cands:
            return None
        letter_doc = collections.Counter()
        with self.conn() as con:
            cur = con.cursor()
            cur.execute("SELECT term, doc FROM segments_vocab WHERE term = ANY(%s)", (list(cands),))
            doc = dict(cur.fetchall())
            want = set()
            for sc in {phoneme.script_of(f) for f in cands}:
                t = _acronym_table(sc)
                if t and all(c in t for c in tok.lower()):
                    for combo in itertools.islice(itertools.product(*[t[c] for c in tok.lower()]), 32):
                        want.add("".join(combo))
            if want:
                cur.execute("SELECT term, doc FROM segments_vocab WHERE term = ANY(%s)", (sorted(want),))
                for term, d in cur.fetchall():
                    sc = phoneme.script_of(term)
                    letter_doc[sc] = max(letter_doc[sc], d or 0)
        # an added language's archive is too small for 20 (ISRO is ଇସ୍ରୋ 16 times in
        # Odia): there the attested-spelling floor; the share cap and the letters
        # test still keep everyday words out (নিট "net" for NEET, 182)
        min_doc = ATTESTED_MIN_DOC if added else SPOKEN_MIN_DOC
        keep = [f for f in cands if min_doc <= doc.get(f, 0) <= SPOKEN_MAX_SHARE * segs(
            phoneme.script_of(f)) and doc.get(f, 0) >= letter_doc.get(phoneme.script_of(f), 0)]
        info = {"forms": keep, "letter_doc": dict(letter_doc)}
        if not keep:
            return {"results": [], "info": info}
        slot = Slot(tok, True)
        words = {f: {"score": 1.0, "exactness": 1.0, "phoneme": 1.0, "spelling": 1.0, "kind": "spoken as a word",
                     "doc": doc.get(f, 0), "script": phoneme.script_of(f), "via": None} for f in keep}
        with self.conn() as con:
            base = ("SELECT v.term, v.script, v.phon, v.k1, sv.doc FROM search_vocab v "
                    "LEFT JOIN segments_vocab sv ON sv.term = v.term WHERE ")
            rows = self._prefix(con.cursor(), base, "v.term", sorted(keep), 6)
        for term, script, _ph, _k, d in rows:
            if term not in words and any(term.startswith(f) and len(f) >= MIN_INFLECT_STEM
                                         and _case_ending(script, term[len(f):], True) for f in keep):
                words[term] = {"score": 0.95, "exactness": 0.9, "phoneme": 0.95, "spelling": 0.9,
                               "kind": "spoken as a word+inflection", "doc": d or 0, "script": script, "via": None}
        slot.words = words
        info["inflections"] = len(words) - len(keep)
        rows, _total = self._fetch(_or([_lex(w) for w in words]), CAP["single"], restrict, filters)
        results, _parsed = self._score_all({r[0]: (r, "single") for r in rows}, [slot])
        for r in results:
            r["read_as"] = "abbreviation (said as a word)"
            if added:
                r["group"] = "added"
        return {"results": results, "info": info}

    def _append_added(self, res, rows):
        """An added pass's rows into res: a segment res does not hold, or one in
        an added language that res holds at a worse band. A core language's row
        is never touched."""
        added_l = set(self.added_languages())
        at = {r["id"]: i for i, r in enumerate(res["results"])}
        for r in rows:
            i = at.get(r["id"])
            if i is None:
                at[r["id"]] = len(res["results"])
                res["results"].append(r)
            elif res["results"][i]["language"] in added_l and BANDS.index(r["band"]) < BANDS.index(res["results"][i]["band"]):
                res["results"][i] = r
        self._recount(res)

    @staticmethod
    def _merge_into(res, rows):
        """Add rows to res["results"], each segment at its best band."""
        by_id = {r["id"]: r for r in res["results"]}
        for r in rows:
            cur = by_id.get(r["id"])
            if cur is None or BANDS.index(r["band"]) < BANDS.index(cur["band"]):
                by_id[r["id"]] = r
        res["results"] = list(by_id.values())

    def _merge_readings(self, word, abbr):
        """Both readings of a word the archive writes either way (SIT, AIIMS):
        one answer, each row labelled with the reading that found it."""
        for r in word["results"]:
            r["read_as"] = "word"
        res = dict(word, results=list(word["results"]))
        self._merge_into(res, abbr["results"])
        res["warnings"] = list(dict.fromkeys(word["warnings"] + abbr["warnings"]))
        res["readings"] = {"word": len(word["results"]), "abbreviation": len(abbr["results"])}
        self._recount(res)
        return res

    @staticmethod
    def _recount(res):
        order = {b: i for i, b in enumerate(BANDS)}
        res["results"].sort(key=_row_key)
        c = collections.Counter(r["band"] for r in res["results"])
        res["counts"] = {b: c.get(b, 0) for b in BANDS}
        res["total"] = len(res["results"])

    @staticmethod
    def _limited(res, limit):
        if limit:
            res["results"] = res["results"][:limit]
        return res

    def _search_typed(self, query, restrict=None, limit=None, filters=None, plan=None):
        """The query as typed and its alternative spacings (_search_spacings).
        A query that starts with initials (DK Joshi, R K Puram, CM Yogi) also
        gets those initials written as letters right before the rest, in any
        script (_search_initials): डी के जोशी, ડીકે જોશી, D.K. Joshi. A query
        holding an abbreviation of the approved list also gets its full forms
        (_search_full_forms): cm yogi -> मुख्यमंत्री योगी. Both only ADD rows or
        raise their band; nothing the typed query finds is lost."""
        letters = self._abbr_letters(query)
        init = None if letters else self._initials(query)
        ff = self._full_form_query(query) if USE_FULL_FORMS else None
        added_on = bool(self.added_languages())
        if init is None and ff is None:
            if not letters:
                return self._search_spacings(query, restrict, limit, filters, plan)
            res = self._search_acronym(letters, restrict, None, filters)
            if added_on:
                self._append_added(res, self._search_acronym(letters, restrict, None, filters, added=True)["results"])
            return self._limited(res, limit)
        # The words beside the initials or the abbreviation are understood ONCE:
        # "cm yogi" needs "yogi" for both, and the translate service is serial.
        rests = list(dict.fromkeys(x for x in (init and init[1], ff and ff.get("rest")) if x))
        with ThreadPoolExecutor(3 + len(rests)) as ex:
            prepared = {rest: ex.submit(self._rest_slots, rest) for rest in rests}
            fb = ex.submit(self._search_acronym, letters, restrict, None, filters) if letters \
                else ex.submit(self._search_spacings, query, restrict, None, filters, plan)
            fi = ex.submit(self._search_initials, init[0], init[1], restrict, filters,
                           prepared[init[1]]) if init else None
            ffut = ex.submit(self._search_full_forms, ff, restrict, filters,
                             prepared.get(ff.get("rest"))) if ff else None
            fia = ex.submit(self._search_initials, init[0], init[1], restrict, filters,
                            prepared[init[1]], True) if init and added_on else None
            fla = ex.submit(self._search_acronym, letters, restrict, None, filters, True) \
                if letters and added_on else None
            ffa = ex.submit(self._search_full_forms, ff, restrict, filters,
                            prepared.get(ff.get("rest")), True) if ff and added_on else None
            base = fb.result()
            extras = [("initials", fi.result() if fi else None), ("full_forms", ffut.result() if ffut else None)]
            added_rows = (fia.result()["results"] if fia else []) + (fla.result()["results"] if fla else []) \
                + (ffa.result()["results"] if ffa else [])
        order = {b: i for i, b in enumerate(BANDS)}
        by_id = {r["id"]: r for r in base["results"]}
        took = [base["took_ms"]]
        for what, extra in extras:
            if extra is None:
                continue
            added = 0
            for r in extra["results"]:
                cur = by_id.get(r["id"])
                if cur is None or order[r["band"]] < order[cur["band"]]:
                    by_id[r["id"]] = r
                    added += 1
            base["warnings"] = list(dict.fromkeys(base["warnings"] + extra["warnings"]))
            took.append(extra["took_ms"])
            if what == "initials":
                base["initials"] = {"letters": init[0].upper(), "found": len(extra["results"]), "added": added,
                                    "took_ms": extra["took_ms"]}
            else:
                base["full_forms"] = dict(extra["info"], found=len(extra["results"]), added=added,
                                          took_ms=extra["took_ms"])
        added_l = set(self.added_languages())
        for r in added_rows:                     # the added languages' own rows: never a core language's row
            cur = by_id.get(r["id"])
            if cur is None or (cur["language"] in added_l and BANDS.index(r["band"]) < BANDS.index(cur["band"])):
                by_id[r["id"]] = r
        results = sorted(by_id.values(), key=_row_key)
        counts = collections.Counter(r["band"] for r in results)
        base.update(results=results[:limit] if limit else results, total=len(results),
                    counts={b: counts.get(b, 0) for b in BANDS}, took_ms=max(took))
        return base

    def _rest_slots(self, rest):
        """(required slots with their words, warnings) for the words beside
        initials or an abbreviation."""
        slots, _phrases, warnings = self.understand(rest)
        req = [s for s in slots if not s.optional]
        if req:
            with ThreadPoolExecutor(min(4, len(req))) as ex:
                list(ex.map(self._slot_words_con, req))
        return req, warnings

    # -- abbreviation full forms (the approved list, FullForms) ------------------------
    def _abbr_typed_ok(self, tok):
        """May a typed word be read as a listed abbreviation? Not when it is an
        everyday English word typed as one: "in" is the word, IN the Indian Navy.
        The test understand() uses: capitals or no vowel is an abbreviation; else
        it is one unless the English channels write it in lower case."""
        if not tok.isascii() or tok.isupper() or not re.search(r"[aeiouy]", tok, re.I):
            return True
        with self.conn() as con:
            cur = con.cursor()
            cur.execute("SELECT cap_n, upper_ratio FROM search_vocab WHERE term = %s", (tok.lower(),))
            row = cur.fetchone()
        return not (row and (row[0] or 0) >= 5 and (row[1] or 0.0) < ACRONYM_UPPER_RATIO)

    def _full_form_query(self, query):
        """What the approved list says about a query, or None:
          {"mode": "abbr", "entries", "name", "rest"} -- it holds a listed
            abbreviation (the first one; rest = the other words, "" if none);
          {"mode": "reverse", "entries", "name"} -- the whole query is the full
            form of a "both ways" abbreviation."""
        by_abbr, by_form = self.full_forms.get()
        raw = _TOKEN.findall(unicodedata.normalize("NFC", query or ""))
        if not by_abbr or not raw:
            return None
        low = FullForms.key(query)
        if FULL_FORMS_REVERSE and low in by_form:
            ents = by_form[low]
            return {"mode": "reverse", "entries": ents, "name": " ".join(raw),
                    "rest": "", "abbr": "/".join(dict.fromkeys(e["abbr"] for e in ents))}
        if 2 <= len(low) <= ACRONYM_MAX and all(len(t) == 1 and t.isascii() and t.isalpha() for t in low):
            ents = by_abbr.get(("".join(low),))           # C M, C.M.
            if ents:
                return {"mode": "abbr", "entries": ents, "name": ents[0]["abbr"], "rest": ""}
        for i in range(len(low)):
            for n in range(min(FULL_FORM_MAX_TOKENS, len(low) - i), 0, -1):
                ents = by_abbr.get(low[i:i + n])
                if not ents or (n == 1 and not self._abbr_typed_ok(raw[i])):
                    continue
                rest = raw[:i] + raw[i + n:]
                # a word of one or two letters beside it: see _search_full_forms
                if any(t.isascii() and len(t) <= 2 and t.lower() not in STOP for t in rest):
                    return None
                return {"mode": "abbr", "entries": ents, "name": ents[0]["abbr"], "rest": " ".join(rest),
                        "at": "start" if i == 0 else "end" if i + n == len(raw) else "middle"}
        return None

    def query_variants(self, query, reading=None):
        """What a query is searched as, for the page's expanded query (user,
        2026-10-09: "transliteration variants and translation variants for
        query, not matched results"): [{"form", "kind", "lang", "of"}], kind
          transliteration / translation / synonym / alias -- understand()'s, the
            ones it kept (each service answer is the search's own, cached);
          letters -- an abbreviation as its letters are said, per script
            (the first name of each letter: सीएम; the search tries them all);
          full form / abbreviation -- the approved list's, with the full
            form's translations and spellings ("of": the full form).
        reading: the search's case_info reading, so the path described is the
        one the search took (search)."""
        q = " ".join(t.lower() if t.isascii() else t for t in unicodedata.normalize("NFC", query or "").split())
        toks = _TOKEN.findall(q)
        if not toks:
            return []
        reading = str(reading or "")
        as_abbr = reading in ("abbr", "both") or reading.startswith("abbreviation")
        as_word = not (reading == "abbr" or reading.startswith("abbreviation"))
        out = []
        if as_word:
            slots, _p, _w = self.understand(q)
            out += [dict(v, of=None) for v in (getattr(slots[0], "query_variants", None) or [])] if slots else []
        if as_abbr:
            have = set(self.archive_languages())
            letters = toks[0]
            for sc in sorted(set(self._acr_scripts()) | set(self._acr_scripts(added=True))):
                t = _acronym_table(sc)
                if t and all(c in t for c in letters):
                    out.append({"form": "".join(t[c][0] for c in letters), "kind": "letters", "of": letters.upper(),
                                "lang": "/".join(l for l in _SCRIPT_LANGS_ALL.get(sc, ()) if l in have) or sc})
        ff = (self._full_form_query(toks[0].upper()) if as_abbr else self._full_form_query(q)) \
            if USE_FULL_FORMS else None
        for e in (ff or {}).get("entries") or []:
            if ff["mode"] == "reverse":
                out.append({"form": e["abbr"], "kind": "abbreviation", "lang": "english", "of": e["full"]})
                continue
            out.append({"form": e["full"], "kind": "full form", "lang": "english", "of": e["abbr"]})
            for f in e["forms"] + (e.get("forms_added") or [] if self.added_languages() else []):
                if f["kind"] != "english":
                    out.append({"form": f["text"], "lang": f["lang"], "of": e["full"],
                                "kind": "transliteration" if f["kind"] == "transliteration" else "translation"})
        seen, uniq = set(), []
        for v in out:
            k = (v["form"], v["kind"], v["lang"])
            if k not in seen:
                seen.add(k)
                uniq.append(v)
        return uniq

    def _search_full_forms(self, ff, restrict=None, filters=None, prepared=None, added=False):
        """Segments that say a full form of the abbreviation (ff from
        _full_form_query). Alone: every one is Exact. With other words: one
        query, the full forms AND the words, banded by how well the words
        matched where the full form touches them in the order typed
        (मुख्यमंत्री योगी for "cm yogi"); anywhere else in the segment is
        Distant. Reverse (a both-ways full form typed alone): the
        abbreviation's letters, as if typed (_search_acronym's Exact). added: the
        same with the added languages' forms (abbreviations_added.json), the last
        word also with its case endings (কংগ্রেসের, കോൺഗ്രസ്സിലാണ്), the words beside
        it in their added-language spellings; rows marked group "added"."""
        t0 = time.time()
        entries, name = ff["entries"], ff["name"]
        info = {"abbreviation": ff.get("abbr") or name, "mode": ff["mode"],
                "meanings": [e["full"] for e in entries]}
        if added:
            forms = self._inflected_forms([(e, f) for e in entries for f in e.get("forms_added", [])])
            if not forms:
                return {"results": [], "warnings": [], "info": info, "took_ms": round(1000 * (time.time() - t0))}
            expr = _or(["(" + " <-> ".join(_or([_lex(w) for w in g]) for g in f["groups"]) + ")" for _e, f in forms])
        else:
            forms = [(e, f) for e in entries for f in e["forms"]]
            expr = _or([e["expr"] for e in entries])
        out, warnings = [], []
        mark = {"group": "added"} if added else {}
        if ff["mode"] == "reverse" and not added:   # (the core call runs the added letters too)
            for e in entries:
                letters = e["abbr"].lower()
                if letters.isascii() and letters.isalpha() and 2 <= len(letters) <= ACRONYM_MAX:
                    for added in ((False, True) if self.added_languages() else (False,)):
                        res = self._search_acronym(letters, restrict, None, filters, added=added)
                        for r in res["results"]:
                            if r["band"] == "exact":
                                out.append(dict(r, reason=f"{name} = {e['abbr']}: " + r["reason"]))
        if not ff["rest"]:
            rows, _total = self._fetch(expr, CAP["all"], restrict, filters)
            for sid, text, tsv, start, lang, channel, air in rows:
                hit = FullForms.said(text, tsv, forms)
                e, f, words = hit if hit else (entries[0], entries[0]["forms"][0], [])
                said = " ".join(words) or f["text"]
                out.append({"id": sid, "band": "exact", "score": 1.0,
                            "scores": {"exact": 1.0, "spelling": 1.0, "phoneme": 1.0, "context": 1.0,
                                       "semantic": 0.0},
                            "phrase_context": 1.0, "language": lang, "channel": channel, "air_time": air,
                            "start_sec": start, "text": text,
                            "matched": [{"slot": name, "word": said, "kind": f"full form of {e['abbr']}: {e['full']}",
                                         "score": 1.0, "source": _FORM_SOURCE.get(f["kind"], "translation")}],
                            "highlight": [said],         # the full form, not "chief" and "minister" anywhere
                            "reason": f"{e['abbr']} = {e['full']} → {said} ({f['kind']})", **mark})
            return {"results": out, "warnings": warnings, "info": info,
                    "took_ms": round(1000 * (time.time() - t0))}
        req, warnings = prepared.result() if prepared is not None else self._rest_slots(ff["rest"])
        if added and req:
            subs = [self.added_slot(s) for s in req]
            if not all(subs):
                return {"results": [], "warnings": warnings, "info": info, "took_ms": round(1000 * (time.time() - t0))}
            with ThreadPoolExecutor(min(4, len(subs))) as ex:
                list(ex.map(self._slot_words_con, subs))
            req = [types.SimpleNamespace(token=s.token, latin=s.latin, words=x.words) for s, x in zip(req, subs)]
        exprs = [_or([_lex(w) for w in s.words]) for s in req]
        # A word of one or two letters beside it is anything: "up cm" paired
        # chief minister with every English "up" (11 -> 659 Exact) and उप
        # मुख्यमंत्री (deputy CM). Such a query keeps what it found before.
        if not req or not all(exprs) or any(s.latin and len(s.token) <= 2 for s in req):
            return {"results": [], "warnings": warnings, "info": info, "took_ms": round(1000 * (time.time() - t0))}
        rows, _total = self._fetch("(" + expr + ") & " + " & ".join("(" + x + ")" for x in exprs),
                                   CAP["all"], restrict, filters)
        scored, parsed = self._score_rows(rows, req)
        at = ff.get("at", "start")
        for r in scored:
            if r["band"] not in ("exact", "close"):
                continue                     # the other words are not said (together) here
            pos = parsed[r["id"]]
            spans = FullForms.spans(pos, forms)
            if not spans:
                continue
            # Exact / Close only as the phrase typed, touching and in order: "CM
            # yogi" is मुख्यमंत्री योगी, chief minister Yogi (user, 2026-10-05:
            # "CM yogi complete exact matching and its translation"). Anything
            # looser -- a word between, the other order -- is Distant.
            first = pos.get(r["matched"][0]["word"], ())
            last = pos.get(r["matched"][-1]["word"], ())
            touching = [s for s in spans
                        if (at != "end" and s[4] + 1 in first) or (at != "start" and s[3] - 1 in last)]
            e, f, words, _a, _b = (touching or spans)[0]
            said = " ".join(words)
            entry = {"slot": name, "word": said, "kind": f"full form of {e['abbr']}: {e['full']}", "score": 1.0,
                     "source": _FORM_SOURCE.get(f["kind"], "translation")}
            out.append(dict(r, band=r["band"] if touching else "distant",
                            matched=r["matched"] + [entry] if at == "end" else [entry] + r["matched"],
                            highlight=list(dict.fromkeys([said] + r["highlight"])),
                            reason=f"{e['abbr']} = {e['full']} → {said} ({f['kind']}) + " + r["reason"]
                                   + ("" if touching else " [words apart]"), **mark))
        return {"results": out, "warnings": warnings, "info": info, "took_ms": round(1000 * (time.time() - t0))}

    def _inflected_forms(self, forms):
        """Added-language full forms with the case forms the archive holds: these
        languages put the case on the word (ବିଜୁ ଜନତା ଦଳର, ভারতীয় জনতা পার্টির,
        ഇന്ത്യൻ മൊബൈൽ കോൺഗ്രസ്സിൽ), where Hindi's list needs none (कांग्रेस का).
        In a form of two words or more the words before anchor the phrase, so
        the last word may run on by up to 8 letters and the others by up to 2,
        counted from the word with or without its final virama or chillu (ദൾ ->
        ദളിൽ). A one-word form takes only endings.json's case endings (stem 4+).
        Cached per form."""
        cache = self.__dict__.setdefault("_ff_inflected", {})
        out, todo = [], []
        for e, f in forms:
            key = (e["abbr"], e["full"], f["lang"], f["kind"], tuple(f["groups"]))   # the spellings: a rebuilt
            if key not in cache:                                               # file can change them
                todo.append((key, f))
            out.append((e, key))
        if todo:
            stems = sorted({st for _k, f in todo for g in f["groups"] for w in g for st in _stems_of(w)
                            if len(st) >= 2})
            terms = []
            base = ("SELECT v.term, v.script, v.phon, v.k1, sv.doc FROM search_vocab v "
                    "LEFT JOIN segments_vocab sv ON sv.term = v.term WHERE ")
            with self.conn() as con:
                cur = con.cursor()
                for i in range(0, len(stems), 120):
                    terms += [(t, sc, d or 0) for t, sc, _p, _k, d in self._prefix(cur, base, "v.term", stems[i:i + 120], 8)]
            for key, f in todo:
                groups, n = [], len(f["groups"])
                for k, g in enumerate(f["groups"]):
                    last, grown = k == n - 1, {}
                    for w in g:
                        for st in _stems_of(w):
                            for t, sc, d in terms:
                                if t in g or not t.startswith(st) or t == st:
                                    continue
                                if n == 1:
                                    ok = len(st) >= MIN_INFLECT_STEM and _case_ending(sc, t[len(st):], True)
                                else:
                                    ok = len(t) - len(st) <= (8 if last else 2)
                                if ok:
                                    grown[t] = d
                    # the most-used first: കോൺഗ്രസ് has more case forms than any cap,
                    # and alphabetical order cut കോൺഗ്രസ്സിൽ (9 segments) at 16
                    more = sorted((t for t in grown if t not in g), key=lambda t: (-grown[t], t))[:48]
                    groups.append(tuple(g) + tuple(more))
                cache[key] = dict(f, groups=tuple(groups))
        return [(e, cache[key]) for e, key in out]

    def _initials(self, query):
        """(letters, rest) when a Latin query STARTS with initials and goes on
        with words: two or more single letters (D K Joshi, D.K. Joshi) or one
        2-3 letter abbreviation (DK, RK, CM -- typed in capitals, without a
        vowel, or written in capitals by the English channels, the same test
        understand() uses). Else None."""
        toks = _TOKEN.findall(unicodedata.normalize("NFC", query or ""))
        if len(toks) < 2 or not all(t.isascii() and t.isalpha() for t in toks):
            return None
        i = 0
        while i < len(toks) and len(toks[i]) == 1:
            i += 1
        if 2 <= i <= ACRONYM_MAX:
            letters = "".join(toks[:i]).lower()
        elif i == 0 and len(toks[0]) in (2, 3) and self._acronym_token(toks[0]):
            letters, i = toks[0].lower(), 1
        else:
            return None
        rest = toks[i:]
        if not rest or any(len(t) < 3 or t.lower() in STOP for t in rest):
            return None
        return letters, " ".join(rest)

    def _acronym_token(self, tok):
        if tok.isupper() or not re.search(r"[aeiouy]", tok, re.I):
            return True
        with self.conn() as con:
            cur = con.cursor()
            cur.execute("SELECT cap_n, upper_ratio FROM search_vocab WHERE term = %s", (tok.lower(),))
            row = cur.fetchone()
        return bool(row) and (row[0] or 0) >= 5 and (row[1] or 0.0) >= ACRONYM_UPPER_RATIO

    def _search_initials(self, letters, rest, restrict=None, filters=None, prepared=None, added=False):
        """Segments where `letters` are written as letters -- joined, spaced or
        dotted, in any script (_acronym_forms) -- immediately before a spelling
        of `rest`, its band being how well `rest` matched. The ASR writes DK
        Joshi as डी के जोशी / डीके जोशी (Hindi), ડી કે જોશી (Gujarati), DK Joshi
        (English); the typed query matched only the last. Also the letters
        written onto the word in English (RKPuram, MKSTALIN), as Exact.

        One query: the letter forms AND every word of `rest`, through the GIN
        index, then the adjacency is checked in the text. added: the letters in
        the added languages' scripts before the rest's added-language spellings
        (ডি কে যোশী), rows marked group "added"."""
        t0 = time.time()
        req, warnings = prepared.result() if prepared is not None else self._rest_slots(rest)
        empty = {"results": [], "warnings": warnings, "took_ms": round(1000 * (time.time() - t0))}
        if not req:
            return empty
        if added:
            subs = [self.added_slot(s) for s in req]
            if not all(subs):
                return empty
            with ThreadPoolExecutor(min(4, len(subs))) as ex:
                list(ex.map(self._slot_words_con, subs))
            req = [types.SimpleNamespace(token=s.token, latin=s.latin, words=x.words) for s, x in zip(req, subs)]
        exprs = [_or([_lex(w) for w in s.words]) for s in req]
        if not all(exprs):
            return empty
        l_expr, pats, _n = self._acronym_forms(letters, added)
        if l_expr is None:
            return empty
        expr = "(" + l_expr + ") & " + " & ".join("(" + e + ")" for e in exprs)
        glued = letters + req[0].token if req[0].latin and len(req) == 1 and not added else None
        if glued and self._written(glued):
            expr = "(" + expr + ") | " + _lex(glued)
        else:
            glued = None
        rows, _total = self._fetch(expr, CAP["all"], restrict, filters)
        if not rows:
            return empty
        scored, parsed = self._score_rows(rows, req)   # same rows as _score_all, faster for one or two slots
        name, out = letters.upper(), []
        for r in scored:
            text, span = r["text"], None
            if glued and glued in parsed.get(r["id"], {}):
                span, band = glued, "exact"
            elif r["band"] in ("exact", "close"):
                words = {m["word"].lower() for m in r["matched"]} | {w.lower() for w in r["highlight"]}
                for pat in pats:
                    for m in pat.finditer(text):
                        nxt = re.match(r"[\s.\-]*([\wऀ-෿‌‍]+)", text[m.end():])
                        if _word_edge(text, m.start(), m.end()) and nxt and nxt.group(1).lower() in words:
                            span = m.group(0).strip(" .-/'’")
                            break
                    if span:
                        break
                band = r["band"]
            if not span:
                continue
            out.append(dict(r, band=band,
                            matched=[{"slot": name, "word": span, "kind": "letters", "score": 1.0,
                                      "letters": name, "source": "exact"}] + r["matched"],
                            highlight=[span] + [w for w in r["highlight"] if w != span],
                            reason=f"{name} → {span} (letters) + " + r["reason"],
                            **({"group": "added"} if added else {})))
        return {"results": out, "warnings": warnings, "took_ms": round(1000 * (time.time() - t0))}

    def _search_spacings(self, query, restrict=None, limit=None, filters=None, plan=None):
        """The query as typed, plus its alternative spacings. From an
        alternative only Exact and Close matches are kept -- all its words,
        together -- so a split can never add "prakash" on its own. And by SOUND
        only: translated, "som nath" found किसी दिन and "luck now" found अब."""
        alts = self.segmentations(query)
        if not alts:
            return self._search_one(query, restrict, limit, filters, plan=plan)
        with ThreadPoolExecutor(1 + len(alts)) as ex:
            futs = [ex.submit(self._search_one, query, restrict, None, filters, plan=plan)]
            low = [t.lower() for t in _TOKEN.findall(query)]
            futs += [ex.submit(self._search_one, q, restrict, None, filters, True,
                               low if len(_TOKEN.findall(q)) == 1 < len(low) else None, plan) for q in alts]
            base, *others = [f.result() for f in futs]
        order = {b: i for i, b in enumerate(BANDS)}
        by_id = {r["id"]: r for r in base["results"]}
        n_typed = len(_TOKEN.findall(query))
        typed = phoneme.readings("".join(_TOKEN.findall(query.lower())))
        for alt, res in zip(alts, others):
            base["warnings"] = list(dict.fromkeys(base["warnings"] + res["warnings"]))
            split = len(_TOKEN.findall(alt)) > n_typed
            # A join taken because the transcripts WRITE the joined word (not
            # because its sound is an Indic word) gets the split's check too:
            # without it the joined word's sound-alikes filled Close -- "sun
            # pharma" +2,161 (फार्मा, ಸಂಪರ್ಕ), "power grid" +207 ప్రకృతి.
            checked = split or not self._sound_join([t.lower() for t in _TOKEN.findall(query)])
            for r in res["results"]:
                if r["band"] not in ("exact", "close"):
                    continue
                # A split's Close is kept only when its words, read together,
                # are the typed word: चन्द्र प्रकाश 0.99 for "chandraprakash".
                # Each half's sound-alikes side by side are not: बाकी स्थान
                # 0.88 for "pakistan", चंद्रबाबू प्रकाशम 0.76.
                if checked and r["band"] == "close" and self._joined_score(r, alt, typed) < SPLIT_CLOSE_JOINED:
                    continue
                r = dict(r, reason=r["reason"] + f" [as \u201c{alt}\u201d]")
                cur = by_id.get(r["id"])
                if cur is None or (order[r["band"]], -r["score"]) < (order[cur["band"]], -cur["score"]):
                    by_id[r["id"]] = r
        results = sorted(by_id.values(), key=_row_key)
        counts = collections.Counter(r["band"] for r in results)
        base.update(results=results[:limit] if limit else results, total=len(results),
                    counts={b: counts.get(b, 0) for b in BANDS}, alternatives=alts,
                    took_ms=max(o["took_ms"] for o in [base] + others))
        return base

    @staticmethod
    def _joined_score(r, alt, typed):
        first = {}
        for m in r.get("matched", []):
            first.setdefault(m["slot"], m["word"])
        ph = phoneme.phones("".join(first.get(t, "") for t in _TOKEN.findall(alt)))
        return max((phoneme.score(q, ph) for q in typed), default=0.0) if ph else 0.0

    def _plan_path(self, query, sound_only, parts):
        """(file, key) of a full form's plan. The key holds the code it was made
        by (_PLAN_CODE): a plan is pickled Slots, and a Slot of other code may
        lack what this code reads."""
        key = json.dumps([_PLAN_CODE, _PLAN_FLAGS, query, bool(sound_only), list(parts) if parts else None], ensure_ascii=False)
        return os.path.join(FULL_FORM_PLAN_DIR, hashlib.sha1(key.encode()).hexdigest() + ".pkl"), key

    def _plan_load(self, query, sound_only, parts):
        """(slots, phrases, warnings, added_on) of a kept plan younger than
        FULL_FORM_PLAN_SEC -- fresh objects on every call, as the rest of a
        search writes into its slots -- or None."""
        if not FULL_FORM_PLANS:
            return None
        path, key = self._plan_path(query, sound_only, parts)
        try:
            mtime = os.stat(path).st_mtime
        except OSError:
            return None
        if time.time() - mtime > FULL_FORM_PLAN_SEC:
            return None
        with self._lock:
            hit = self._plans.get(path)
        if hit is None or hit[0] != mtime:         # first use, or rebuilt overnight
            try:
                with open(path, "rb") as fh:
                    k, blob = pickle.load(fh)
            except Exception:
                return None
            if k != key:
                return None
            hit = (mtime, blob)
            with self._lock:
                self._plans[path] = hit
                self._plans.move_to_end(path)
                while len(self._plans) > FULL_FORM_PLAN_MEM:
                    self._plans.popitem(last=False)
        try:
            return pickle.loads(zlib.decompress(hit[1]))
        except Exception:
            return None

    def _plan_keep(self, query, sound_only, parts, payload):
        """Keep a plan on disk, unless a service failed while it was made (a
        thin plan would stand for days)."""
        if not FULL_FORM_PLANS or any(any(m in w for m in _PLAN_DEGRADED) for w in payload[2]):
            return
        path, key = self._plan_path(query, sound_only, parts)
        try:
            blob = zlib.compress(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))   # ~130 KB -> ~20 KB a plan
            os.makedirs(FULL_FORM_PLAN_DIR, exist_ok=True)
            tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
            with open(tmp, "wb") as fh:
                pickle.dump((key, blob), fh, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, path)
            mtime = os.stat(path).st_mtime
        except Exception as e:
            print(f"full form plan not kept for {query!r}: {e!r}", flush=True)
            return
        with self._lock:
            self._plans[path] = (mtime, blob)
            self._plans.move_to_end(path)
            while len(self._plans) > FULL_FORM_PLAN_MEM:
                self._plans.popitem(last=False)

    def _search_one(self, query, restrict=None, limit=None, filters=None, sound_only=False, parts=None,
                    plan=None):
        """plan: None = the query understood and its words found now; "use" = a
        full form's kept plan when there is one (_plan_load), else made now and
        kept; "build" = made now and kept (tools/warm_full_form_plans.py)."""
        t0 = time.time()
        timing = {}
        qvec, sem_ex = None, None
        if self.sem is not None:
            import semantic_index
            sem_ex = ThreadPoolExecutor(1)
            qfut = sem_ex.submit(lambda: semantic_index.encode([query])[0])
        kept = self._plan_load(query, sound_only, parts) if plan == "use" else None
        if kept is not None:
            slots, phrases, warnings, added_on = kept
            req = [s for s in slots if not s.optional]
            timing["plan"] = time.time() - t0
        else:
            # an abbreviation's full forms (plan use/build, incl. the nightly warm of 3,265
            # forms) never ask for translator alternates: ~10 s of model time each, and the
            # warm swamped the translator under live searches (2026-10-21 00:40)
            slots, phrases, warnings = self.understand(query, sound_only, filters, alternates=plan is None)
            timing["understand"] = time.time() - t0
            req = [s for s in slots if not s.optional]
            if parts and len(req) == 1:
                req[0].parts = parts             # a joined form of the typed words (_pieces_ok)
            if not req:
                return {"query": query, "results": [], "counts": {}, "warnings": warnings or ["nothing to search"]}
            t1 = time.time()
            subs = [self.added_slot(s) for s in req]
            added_on = any(subs)
            with ThreadPoolExecutor(min(8, len(req) + sum(1 for x in subs if x))) as ex:
                futs = [ex.submit(self._slot_words_con, s) for s in req]
                futs += [ex.submit(self._slot_words_con, x) for x in subs if x]
                for f in futs:
                    f.result()
            for s, x in zip(req, subs):
                s.added_words = x.words if x else {}
                s.added_dropped = {**getattr(x, "dropped", {}), **getattr(x, "stopped", {})} if x else {}
            if WORD_FAMILY and len(req) > 1:
                self._family_native(req)
            timing["words"] = time.time() - t1
            if plan:
                self._plan_keep(query, sound_only, parts, (slots, phrases, warnings, added_on))
        apart = (lambda i: bool(i.get("new"))) if NEW_PLAN else (lambda i: False)
        slot_expr = [_or([_lex(w) for w, i in s.words.items() if i.get("kind") != "family" and not apart(i)]) for s in req]
        # NEW_PLAN: the words only DICT_WORDS / NAME_AGREE admit, as plans of their own
        new_expr = [_or([_lex(w) for w, i in s.words.items() if apart(i)]) for s in req]
        fam_words = [w for s in req for w, i in s.words.items() if i.get("kind") == "family"]
        phrase_exprs = []
        for form, conf, kind in phrases:
            toks = _TOKEN.findall(form.lower() if phoneme.script_of(form) == "latin" else form)
            if toks:
                phrase_exprs.append("(" + " <-> ".join(_lex(t) for t in toks) + ")")
        splits = self._split_words(req[0]) if len(req) == 1 and not sound_only else {}
        # an added language's translations of another length: (form, [[spelling,
        # ...] per word], {languages}), searched as phrases in the added pass
        added_phrase_groups = {}
        for form, _c, _k, lang in (getattr(req[0], "added_phrases", None) or [] if added_on else []):
            groups = [_nukta_variants(t) if ADDED_NUKTA else [t] for t in _TOKEN.findall(form)]
            added_phrase_groups.setdefault(form, (form, groups, set()))[2].add(lang)
        added_phrase_groups = list(added_phrase_groups.values())
        t2 = time.time()
        rows, matched_total = {}, {}
        if True:
            plans = []
            if len(req) == 1:
                if slot_expr[0]:
                    plans.append(("single", slot_expr[0]))
            else:
                if all(slot_expr):
                    tiny = any(len(s.token) <= 2 and s.latin for s in req)   # "gen z": z must touch gen
                    if tiny:
                        plans.append(("phrase", "(" + " <-> ".join(slot_expr) + ")"))
                    else:
                        # One AND query; adjacency is judged in the rerank from
                        # tsvector positions. A tsquery phrase makes Postgres
                        # re-read every row holding both words: "stock market"
                        # spent 9.6 s per gap size on that, 34 s in all.
                        plans.append(("all", "(" + " & ".join(slot_expr) + ")"))
                for s, e in zip(req, slot_expr):
                    if e and MULTI_WORD_PARTIAL and self._distinctive(s):
                        plans.append(("partial", e))
            if fam_words and len(req) > 1:
                # a family word's rows, apart: they can only be Close (the phrase
                # together) and must not push real rows out of the newest-N cap
                plans.append(("family", "(" + " & ".join(_or([_lex(w) for w, i in s.words.items() if not apart(i)])
                                                         for s in req)
                              + ") & " + _or([_lex(w) for w in fam_words])))
            if any(new_expr):
                # rows with a new word: every word of the query, at least one new
                if len(req) == 1:
                    plans.append(("new_single", new_expr[0]))
                else:
                    both = [_or([a, b]) for a, b in zip(slot_expr, new_expr)]
                    if all(both):
                        tiny = any(len(s.token) <= 2 and s.latin for s in req)
                        plans.append(("new_phrase" if tiny else "new_all",
                                      "(" + (" <-> " if tiny else " & ").join(both) + ") & "
                                      + _or([e for e in new_expr if e])))
            if phrase_exprs:
                plans.append(("phrase_variant", _or(phrase_exprs)))
            if splits:
                plans.append(("split_word", _or([f"({_lex(a)} <-> {_lex(b)})" for a, b in splits])))
            # The added languages' words are a match set of their own, under
            # their own cap: they never push a core row out of the newest-N.
            added_plans = []
            if added_on:
                added_expr = [_or([_lex(w) for w, i in s.added_words.items() if not apart(i)]) for s in req]
                added_new = [_or([_lex(w) for w, i in s.added_words.items() if apart(i)]) for s in req]
                if len(req) == 1 and added_expr[0]:
                    added_plans.append(("single", added_expr[0]))
                elif len(req) > 1 and all(added_expr):
                    tiny = any(len(s.token) <= 2 and s.latin for s in req)
                    added_plans.append(("phrase", "(" + " <-> ".join(added_expr) + ")") if tiny
                                       else ("all", "(" + " & ".join(added_expr) + ")"))
                if any(added_new):
                    if len(req) == 1:
                        added_plans.append(("new_single", added_new[0]))
                    else:
                        both = [_or([a, b]) for a, b in zip(added_expr, added_new)]
                        if all(both):
                            added_plans.append(("new_all", "(" + " & ".join(both) + ") & "
                                                + _or([e for e in added_new if e])))
                if added_phrase_groups:
                    added_plans.append(("phrase_variant", _or(
                        ["(" + " <-> ".join(_or([_lex(v) for v in g]) for g in groups) + ")"
                         for _f, groups, _l in added_phrase_groups])))
            every = plans + added_plans
            with ThreadPoolExecutor(max(1, min(6, len(every)))) as ex:
                fetched = list(ex.map(lambda p: self._fetch(p[1], CAP.get(p[0], 3000), restrict, filters,
                                                            text=not LAZY_TEXT), every))
            added_rows = {}
            for i, ((level, _e), (frows, total)) in enumerate(zip(every, fetched)):
                core = i < len(plans)
                key = level if core else "added_" + level
                matched_total[key] = matched_total.get(key, 0) + total
                for row in frows:
                    if core and row[0] not in rows:
                        rows[row[0]] = (row, level)
                    elif not core and row[0] not in added_rows:
                        added_rows[row[0]] = (row, level)
            # A row both passes found: a core language's is the core pass's alone.
            # One in an added language is scored by both, and the better reading
            # wins after scoring (below) -- the core pass reaches it only by sound
            # across scripts (Bengali সির for "sir", Close), its own pass as the
            # transliteration (Exact). Core scoring is untouched either way.
            added_l = set(self.added_languages())
            for rid in rows:
                if rid in added_rows and rows[rid][0][4] not in added_l:
                    del added_rows[rid]
        timing["segments"] = time.time() - t2
        t3 = time.time()
        sem_hits = []
        if sem_ex is not None:
            try:
                qvec = qfut.result()
                # Semantic-only results only for WORD queries. Measured on the
                # pool: for names the spelled+sounded channels miss 0-1 real
                # mentions per query and every semantic addition was noise
                # (trump 0/1,050); for "stock market" it is the only way to
                # reach निफ्टी/सेंसेक्स.
                concept = not any((s.name_like and s.latin) or s.acronym for s in req)
                if concept:
                    sem_hits = [(i, c) for i, c in self.sem.search(qvec, SEM_K, restrict) if c >= SEM_MIN]
                extra = [i for i, _c in sem_hits if i not in rows]
                if extra:
                    with self.conn() as con:
                        cur = con.cursor()
                        cur.execute("SELECT s.id, s.text, s.tsv::text, s.start_sec, sl.language, sl.channel_slug, "
                                    "sl.air_time FROM segments s JOIN slots sl ON sl.id = s.slot_id "
                                    "WHERE s.id = ANY(%s)", (extra,))
                        for row in cur.fetchall():
                            rows[row[0]] = (row, "semantic")
            except Exception as e:
                warnings.append(f"semantic channel unavailable: {str(e)[:100]}")
            finally:
                sem_ex.shutdown(wait=False)
        timing["semantic"] = time.time() - t2 - timing.get("segments", 0)
        results, parsed = self._score_all(rows, req)
        if splits:
            self._fill_texts([r for r in results if not r["matched"]])
            self._label_splits(results, splits, req[0])
        self._context(results, parsed, req)
        if qvec is not None:
            sims = self.sem.similarity(qvec, [r["id"] for r in results])
            for r in results:
                c = sims.get(r["id"], 0.0)
                r["cosine"] = round(c, 3)
                r["scores"]["semantic"] = round(min(1.0, max(0.0, (c - 0.3) / 0.4)), 3)
                r["score"] = round(sum(WEIGHTS[k] * v for k, v in r["scores"].items()), 4)
                if r["band"] == "distant" and not r["matched"] and c >= SEM_MIN and sem_hits:
                    r["band"], r["reason"] = "related", f"semantic (cosine {c:.2f})"
        if WORD_FAMILY and len(req) > 1:
            # family words count only where the phrase stands together (Close)
            results = [r for r in results if r["band"] in ("exact", "close")
                       or not any(m.get("kind") == "family" for m in r.get("matched") or [])]
        if MEANT:
            # words apart are weak evidence already: never resting on a sound-alike
            # (one word: a "distant" row is a sound-alike under the Close bar)
            snd = {s.token: {w for w, i in s.words.items() if i["exactness"] < 0.85 and (
                i["kind"].split("+")[0] in _SOUND_KINDS or i.get("skeleton"))} for s in req}
            results = [r for r in results if r["band"] != "distant" or (len(req) > 1 and r.get("matched") and not any(
                m["word"] in snd.get(m["slot"], ()) for m in r["matched"]))]
        if added_rows:
            # scored against the added words only, with a context profile of
            # their own: the core rows' scores and order are untouched
            areq = [types.SimpleNamespace(token=s.token, latin=s.latin, words=s.added_words) for s in req]
            added_res, added_parsed = self._score_all(added_rows, areq)
            self._context(added_res, added_parsed, areq)
            snd = {s.token: {w for w, i in s.added_words.items() if i["exactness"] < 0.85 and (
                i["kind"].split("+")[0] in _SOUND_KINDS or i.get("skeleton"))} for s in req}
            at = {r["id"]: i for i, r in enumerate(results)}
            for r in added_res:
                if not r["matched"] and added_phrase_groups and added_rows[r["id"]][1] == "phrase_variant":
                    self._added_phrase_row(r, self._positions(added_rows[r["id"]][0][2]), added_phrase_groups, req)
                if not r["matched"]:
                    continue                     # only another language's translation was in it
                if r["band"] == "distant" and (len(req) == 1 or any(
                        m["word"] in snd.get(m["slot"], ()) for m in r["matched"])):
                    continue
                r["group"] = "added"
                i = at.get(r["id"])
                if i is None:
                    results.append(r)
                elif BANDS.index(r["band"]) < BANDS.index(results[i]["band"]):
                    results[i] = r               # an added-language row the core pass only heard
        if phrases:
            self._label_phrase_rows(results, rows, phrases, query)
        if ENGLISH_SOUND:
            results = self._english_sound_rows(results, req)
            if ENGLISH_SOUND_WORD and len(req) == 1:
                results = self._english_word_rows(results, parsed, req)
        order = {b: i for i, b in enumerate(BANDS)}
        # an added language's rows after the core rows of their band, the
        # strongest kind of variant first (a row ranks by its weakest word)
        results.sort(key=_row_key)
        timing["rerank"] = time.time() - t3
        counts = collections.Counter(r["band"] for r in results)
        out = {"query": query, "took_ms": round(1000 * (time.time() - t0)),
                "timing_ms": {k: round(1000 * v) for k, v in timing.items()},
                "warnings": warnings, "total": len(results), "matched_by_plan": matched_total,
                "semantic": self.sem is not None,
                "counts": {b: counts.get(b, 0) for b in BANDS},
                "understanding": [{"token": s.token, "optional": s.optional, "did_you_mean": s.corrected,
                                   "name_like": s.name_like, "acronym": s.acronym,
                                   "forms": sorted(s.forms, key=lambda f: -s.forms[f][0])[:12],
                                   "words": [{"word": w, **{k: v for k, v in i.items() if k in ("kind", "score", "doc")}}
                                             for w, i in list(s.words.items())[:25]],
                                   "n_words": len(s.words),
                                   "dropped": {w: list(v) for w, v in list(getattr(s, "dropped", {}).items())[:60]},
                                   "anchored": getattr(s, "anchored", []),
                                   "promoted": getattr(s, "promoted", []),
                                   **({"added": {
                                       "languages": self.added_languages(),
                                       "forms": [{"form": f, "kind": k, "languages": sorted(ls)} for f, (c, k, ls)
                                                 in sorted(s.added.items(), key=lambda kv: -kv[1][0])[:24]],
                                       "words": [{"word": w, **{k: v for k, v in i.items()
                                                                if k in ("kind", "source", "langs", "score", "doc")}}
                                                 for w, i in list(s.added_words.items())[:25]],
                                       "n_words": len(s.added_words),
                                       "dropped": {w: list(v) for w, v in list(s.added_dropped.items())[:60]}}}
                                      if getattr(s, "added_words", None) else {})} for s in slots],
                "phrase_variants": [p[0] for p in phrases][:20],
                "results": results[:limit] if limit else results}
        return out

    @staticmethod
    def _added_phrase_row(r, pos, groups, req):
        """An added-language row found only by a translation of another length
        (মুখ্যমন্ত্রী for "chief minister"): matched when that phrase is in it
        and the row is in the phrase's own language; then Close at best, as the
        added languages' other translations (ADDED_TRANSLATION_MAX)."""
        for form, g, langs in groups:
            if r["language"] in langs and _phrase_in(pos, g):
                said = [next(v for v in grp if v in pos) for grp in g]
                r["matched"] = [{"slot": " ".join(s.token for s in req), "word": " ".join(said),
                                 "kind": "translation", "score": ADDED_TRANSLATION_MAX,
                                 "source": "translation", "lang": sorted(langs)}]
                r["highlight"] = sorted(set(said))
                r["scores"]["exact"] = ADDED_TRANSLATION_MAX
                r["score"] = round(sum(WEIGHTS[k] * v for k, v in r["scores"].items()), 4)
                if r["band"] == "exact":
                    r["band"] = "close"
                r["reason"] = f"translation {form} ({', '.join(sorted(langs))})"
                return

    def _english_profile(self, results, parsed, req):
        """{English word: weight}: the query's company in English, as _context
        builds it (its Exact rows' distinctive words) but from the ENGLISH Exact
        rows that matched the word itself: from every language, a Marathi-heavy
        name (Shinde) left almost no English words to judge by, and the English
        sound-alikes' own Exact rows ("pyas") vouched for themselves."""
        eng = {w for s in req for w, i in s.words.items() if i.get("english_sound")}
        exact = sorted((r for r in results if r["band"] == "exact" and r["language"] == "english"
                        and not any(m["word"] in eng for m in r.get("matched") or [])),
                       key=lambda r: -r["score"])[:500]
        if len(exact) < CTX_MIN_EXACT:
            return {}
        own = set()
        for s in req:
            own.update(s.words)
        df = collections.Counter()
        for r in exact:
            df.update(l for l in set(parsed.get(r["id"]) or ()) if l.isascii() and l.isalpha() and len(l) > 2
                      and l not in own and l not in STOP)
        cand = [l for l, n in df.most_common(3000) if n >= 2]
        if not cand:
            return {}
        with self.conn() as con:
            cur = con.cursor()
            cur.execute("SELECT term, doc FROM segments_vocab WHERE term = ANY(%s)", (cand,))
            doc = dict(cur.fetchall())
        N = self.n_segments
        w = {l: (df[l] / len(exact)) * math.log(N / (1 + doc.get(l, 1))) for l in cand}
        return dict(sorted(w.items(), key=lambda kv: -kv[1])[:ENGLISH_CTX_SIZE])

    def _english_word_rows(self, results, parsed, req):
        """ENGLISH_SOUND_WORD: a one-word query's row resting on an English
        sound-alike (not the phrase kind) stays only when it shares the query's
        English company (_english_profile, ENGLISH_CTX_MIN+ of the weight of
        its 10 strongest words)."""
        eng = {s.token: {w for w, i in s.words.items() if i.get("english_sound") and not i.get("english_phrase")}
               for s in req}
        if not any(eng.values()):
            return results
        prof = self._english_profile(results, parsed, req)
        norm = sum(sorted(prof.values(), reverse=True)[:10]) or 1.0
        out = []
        for r in results:
            ms = r.get("matched") or []
            if not any(m["word"] in eng.get(m["slot"], ()) for m in ms):
                out.append(r)
                continue
            c = sum(prof.get(l, 0.0) for l in set(parsed.get(r["id"]) or ())) / norm if prof else 0.0
            r["english_context"] = round(c, 3)
            if c >= ENGLISH_CTX_MIN:
                out.append(r)
        return out

    @staticmethod
    def _english_sound_rows(results, req):
        """ENGLISH_SOUND: a row resting on an English sound-alike BELOW the sound
        bar stays only when it is ONE word of a several-word query, beside the
        others -- each matched as written, transliterated or translated, not by
        sound -- together (Exact / Close): "Aditya Piazzi" for aditya pyasi. One
        at the bar is an ordinary sound-alike and is not judged here."""
        eng = {s.token: {w for w, i in s.words.items() if i.get("english_phrase")} for s in req}
        if not any(eng.values()):
            return results
        out = []
        for r in results:
            ms = r.get("matched") or []
            hit = [m for m in ms if m["word"] in eng.get(m["slot"], ())]
            if not hit:
                out.append(r)
                continue
            others = [m for m in ms if m not in hit]
            if len(req) >= 2 and len(hit) == 1 and r["band"] in ("exact", "close") and len(others) == len(req) - 1 \
                    and all(_source(m["kind"]) in ("exact", "transliteration", "translation") for m in others):
                out.append(r)
        return out

    @staticmethod
    def _label_phrase_rows(results, rows, phrases, query):
        """A core row found only by a phrase variant (मुख्यमंत्री, one word for
        "chief minister") says which one it matched, and highlights it: it had
        no matched word, so the page showed nothing lit and no "Matched:".
        Labels only -- band, score and order stay as scored."""
        forms = []
        for form, _c, kind in phrases:
            toks = _TOKEN.findall(form.lower() if phoneme.script_of(form) == "latin" else form)
            if toks:
                forms.append((toks, kind))
        for r in results:
            if r.get("matched") or (rows.get(r["id"]) or (None, None))[1] != "phrase_variant":
                continue
            pos = Engine._positions(rows[r["id"]][0][2])    # (the pool returns lexemes without positions)
            for toks, kind in forms:
                if _phrase_in(pos, [[t] for t in toks]):
                    r["matched"] = [{"slot": query, "word": " ".join(toks), "kind": kind, "score": 1.0,
                                     "source": _source(kind)}]
                    r["highlight"] = sorted(set(r.get("highlight") or []) | set(toks))
                    break

    def _context(self, results, parsed, req):
        """Pseudo-relevance feedback: the distinctive vocabulary of the Exact
        results is the query's context, and every result gets its overlap with
        it as half of context_score (the other half is phrase adjacency)."""
        exact = [r for r in results if r["band"] == "exact"]
        exact.sort(key=lambda r: -r["score"])
        exact = exact[:500]
        if len(exact) < CTX_MIN_EXACT:
            return
        own = set()
        for s in req:
            own.update(s.words)
        df = collections.Counter()
        for r in exact:
            df.update(l for l in parsed[r["id"]] if l not in own and len(l) > 1)
        cand = [l for l, n in df.most_common(4000) if n >= 2]
        doc = self._vocab_docs(cand) if CTX_CACHE else None
        if doc is None:
            with self.conn() as con:
                cur = con.cursor()
                cur.execute("SELECT term, doc FROM segments_vocab WHERE term = ANY(%s)", (cand,))
                doc = dict(cur.fetchall())
        N = self.n_segments
        w = {l: (df[l] / len(exact)) * math.log(N / (1 + doc.get(l, 1))) for l in cand}
        prof = dict(sorted(w.items(), key=lambda kv: -kv[1])[:CTX_PROFILE_SIZE])
        norm = sum(sorted(prof.values(), reverse=True)[:40]) or 1.0
        if CTX_FAST:
            # the same values added in the same order (a word not in prof added 0.0, which changes no sum)
            has, get, weight = prof.__contains__, prof.__getitem__, WEIGHTS.__getitem__
            for r in results:
                c = min(1.0, sum(map(get, filter(has, parsed[r["id"]]))) / norm)
                r["context"] = round(c, 3)
                sc = r["scores"]
                sc["context"] = round(0.5 * r["phrase_context"] + 0.5 * c, 3)
                r["score"] = round(sum(map(operator.mul, map(weight, sc.keys()), sc.values())), 4)
            return
        for r in results:
            c = min(1.0, sum(prof.get(l, 0.0) for l in parsed[r["id"]]) / norm)
            r["context"] = round(c, 3)
            r["scores"]["context"] = round(0.5 * r["phrase_context"] + 0.5 * c, 3)
            r["score"] = round(sum(WEIGHTS[k] * v for k, v in r["scores"].items()), 4)
            # A ranking signal only. Measured 2026-09-23 as a band GATE it cut
            # Close precision 51.7% -> 37.7%: the cross-language matches that
            # live in Close (Marathi inflections, Telugu spellings) share no
            # WORDS with a mostly Hindi/English Exact profile. Judging them
            # across languages is the semantic channel's job.

    def _slot_words_con(self, slot):
        with self.conn() as con:
            return self.slot_words(slot, con)

    def _distinctive(self, slot):
        """May this slot retrieve on its own? Not a short or everyday word."""
        if slot.optional or (slot.latin and len(slot.token) < 4) or not slot.words:
            return False
        if slot.latin and not slot.name_like:
            return False                    # "operation" alone is not "operation sindoor"
        strong = [w for w in slot.words.values() if w["exactness"] >= 0.85 or w["phoneme"] >= 0.88]
        if not strong:
            return False
        top_doc = max(w["doc"] for w in strong)
        return top_doc <= PARTIAL_MAX_SHARE * self.n_segments


_engine = None
_engine_lock = threading.Lock()


def engine():
    global _engine
    with _engine_lock:
        if _engine is None:
            _engine = Engine()
        return _engine


if __name__ == "__main__":
    import json
    import sys
    e = engine()
    for q in sys.argv[1:]:
        r = e.search(q, limit=8)
        print(f"\n=== {q!r}  {r['took_ms']} ms  {r['timing_ms']}  counts {r['counts']}  warnings {r['warnings']}")
        for s in r["understanding"]:
            print(f"  slot {s['token']!r}: {s['n_words']} words: " +
                  ", ".join(f"{w['word']}({w['kind'][:5]},{w['score']})" for w in s["words"][:14]))
        for x in r["results"]:
            print(f"  [{x['band']:7}] {x['score']:.3f} {x['language']:8} {x['reason'][:90]} | {x['text'][:80]}")
