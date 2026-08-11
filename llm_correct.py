"""Paid-LLM client for finding misspelled NAMES in ASR text.

One category is in scope: proper nouns — people, companies, organisations,
places, brands, titles. Everything else in the transcript is left
byte-identical. Ordinary vocabulary is explicitly NOT in scope, including the
English words broadcasts code-switch into (majority, taxation, underlying):
the ASR spells them phonetically and oddly, but they are not errors, and
"fixing" them buries the handful of real names under hundreds of rows.

The prompt says all of that, and _pairs_for() enforces it rather than trusting
it — a name review that runs unattended over an archive has to be wrong in the
direction of doing nothing.

Works on every language the pipeline transcribes — the Indic checkpoints and
english via the Parakeet service — with NOTHING hard-coded per language. The
prompt names the script it was handed and is otherwise identical everywhere;
the guardrails are thresholds measured against whichever language's own
corpus is being reviewed. Nothing here needs editing to add a language. That
is deliberately unlike
correct.py, whose ByT5 service is Hindi-only for a measured reason (it
rewrites other Indic scripts toward Devanagari); nothing of the sort applies
to a general-purpose LLM being asked to spot a name.

One provider-agnostic entry point — review_batch() — over Anthropic, OpenAI,
Google Gemini (AI Studio) and the same Gemini models on Vertex, selected by
LLM_PROVIDER. All four are ~20 lines of raw HTTP each; installing vendor SDKs
into the NeMo/torch venv would be dependency risk for no gain, and the repo
already speaks to models over plain requests (correct.py, transliterate.py,
english_asr_service). Vertex is the one exception to "no vendor packages": it
authenticates with OAuth rather than a key, and google-auth is the only way to
get a token without hand-rolling JWT signing — which would have pulled in a
crypto library regardless, for more code and worse failure modes.

The model is asked for a CORRECTED SENTENCE, not a list of edits: sentences are
what it is good at, and correct.diff_words already turns an (original,
corrected) pair into exactly the word-level records the findings table wants.
The cost of that choice is that a model can quietly rewrite the whole sentence,
so every returned segment is put through the guardrails in _pairs_for() before
any of it is believed.

Unlike correct.py this client FAILS LOUDLY: a review job is something an
operator explicitly paid for and is watching, so a dead API key must surface as
a failed job, not as a job that reviews 4000 segments and finds nothing.
"""
import difflib
import json
import os
import time
import unicodedata

import requests
from rapidfuzz import fuzz

import correct
import db
import languages
import matcher
import suggest

PROVIDER = os.environ.get("LLM_PROVIDER", "gemini").strip().lower()
MODEL = os.environ.get("LLM_MODEL", "gemini-3.5-flash").strip()
API_KEY = os.environ.get("LLM_API_KEY", "").strip()
# Vertex (LLM_PROVIDER=vertex) reaches the same Gemini models through Google
# Cloud rather than AI Studio. That distinction is a billing one, not a
# capability one: Google excluded the AI Studio Gemini API from the $300 Cloud
# welcome credit in March 2026, but not Vertex — so a project holding Cloud
# credits can spend them here and nowhere else. Auth is OAuth rather than a
# key, so LLM_API_KEY is unused; credentials come from Application Default
# Credentials (GOOGLE_APPLICATION_CREDENTIALS pointing at a service account
# JSON is the headless case this repo runs in).
VERTEX_PROJECT = os.environ.get("VERTEX_PROJECT", "").strip()
# "global" routes to aiplatform.googleapis.com and is where new models appear
# first; a region ("asia-south1") pins inference to that location instead and
# is addressed on a region-prefixed host.
VERTEX_LOCATION = os.environ.get("VERTEX_LOCATION", "global").strip()
TIMEOUT = int(os.environ.get("LLM_TIMEOUT", "120"))
# Segments per API call. Larger batches amortize the system prompt but make a
# single bad response cost more re-work; 20 x ~20s of speech is a comfortable
# few paragraphs of context for disambiguating a name.
BATCH_SEGMENTS = int(os.environ.get("LLM_BATCH_SEGMENTS", "20"))
# Batches in flight at once within a single job. The work is pure network wait
# — a batch is one HTTP call that the model spends ~45s thinking about — so
# this is close to linear until the provider throttles. Measured on Vertex at
# medium effort: 8 workers ran 8 batches in 60s against 364s of serial latency
# (6.1x) with zero 429s, and per-call latency did not degrade. Raise with care:
# _post backs off exponentially on 429, so overshooting the quota costs more
# wall clock than it buys.
CONCURRENCY = int(os.environ.get("LLM_CONCURRENCY", "8"))
MAX_TOKENS = int(os.environ.get("LLM_MAX_TOKENS", "16000"))
# Thinking depth / token spend. This is a mechanical spotting task, not a
# reasoning one, so the floor is the right default.
EFFORT = os.environ.get("LLM_EFFORT", "low").strip()
MAX_ATTEMPTS = int(os.environ.get("LLM_MAX_ATTEMPTS", "3"))
# Optional, for cost reporting only. Rates are per MILLION tokens.
COST_IN = float(os.environ.get("LLM_COST_IN_PER_MTOK", "0") or 0)
COST_OUT = float(os.environ.get("LLM_COST_OUT_PER_MTOK", "0") or 0)

PROVIDERS = ("anthropic", "openai", "gemini", "vertex")

# A model that rewrites the sentence instead of fixing a name is not usable
# output, and there is no way to tell the two apart after the fact — so the
# shape of the edit is checked instead of trusted. A real name fix is a
# substitution: same word count, high similarity, a handful of words at most.
MIN_SIMILARITY = float(os.environ.get("LLM_MIN_SIMILARITY", "0.85"))
MAX_PAIRS_PER_SEGMENT = int(os.environ.get("LLM_MAX_PAIRS_PER_SEGMENT", "5"))

# How close the two words of a single pair must be, as a percentage of
# phonetic similarity (matcher.phon folds nukta and vowel length, so a fix
# that only adds a nukta scores 100 rather than being penalised for it).
#
# A name correction is a SPELLING fix — the model heard the right sounds and
# the ASR wrote them wrong. A "correction" that swaps in a word sharing no
# sounds with the original is not a spelling fix, it is the model deciding
# what the anchor meant to say, and applying it corrupts the transcript.
# Measured on the 2026-08-04 job's 22 distinct name pairs, the two classes
# separate cleanly and with room to spare:
#
#   0-29   सिर्फ->ज़ी ("only" -> Zee), जी->पर, गारी->आई, ए->ई   all junk
#   50+    बिस्ले->बिज़नेस, ग्रोलटो->ग्लोबट्रॉटर, सबी->एसबीआई   all real
#
# 40 sits in the empty band between them. Raising it to 50 would start
# costing real fixes; there is no clean cut higher up (सिटी->टी at 67 is junk
# while डावर->डाबर at 75 is real, and only a human can tell those apart).
MIN_PAIR_SIMILARITY = float(os.environ.get("LLM_MIN_PAIR_SIMILARITY", "40"))

# When a word stops looking like an ASR garble and starts looking like a word
# of the language — see _is_real_word. A RATE against that language's own
# archive plus a small floor, never a flat count: this pipeline transcribes
# twenty-odd languages whose archives differ by orders of magnitude (111,360
# Hindi segments on this box against 6,581 Gujarati and 137 English), so a
# count tuned on the largest would never fire on the smallest, and one tuned
# on the smallest would block real names in the largest.
#
# The rate comes from the Hindi measurement in _is_real_word, where the two
# classes separate between 0.020% and 0.052% of segments. The floor keeps a
# young archive from calling a word common on three sightings — until a
# language has some volume, this guard should abstain rather than guess.
REAL_WORD_RATE = float(os.environ.get("LLM_REAL_WORD_RATE", "0.00035"))
REAL_WORD_MIN_SEGMENTS = int(os.environ.get("LLM_REAL_WORD_MIN_SEGMENTS", "20"))

# The ONLY class of edit the review is allowed to propose. It was once
# ("proper_noun", "english_word") — and the english_word half turned a name
# review into a spelling review: one 219-segment job produced 219 findings of
# which 136 were ordinary vocabulary (मेजॉरिटी "majority", एक्चुअल "actual",
# अंडरलाइंग "underlying"), drowning the 28 real names. Those words are not
# wrong, they are how the ASR spells a code-switched word, and rewriting the
# archive's spelling of everyday English is a different project from getting
# company and person names right.
#
# This tuple is also the JSON-schema enum every provider is held to, so the
# narrowing is enforced on the wire, not just requested in the prompt.
ENTITY_TYPES = ("proper_noun",)

# Historical labels that exist in the database but can no longer be produced.
# The UI still has to name them, and a re-review of an old finding must not
# silently drop the label it was stored with.
LEGACY_ENTITY_TYPES = ("english_word",)

# The pipeline's five languages and the script each is transcribed in. Naming
# the script explicitly matters: broadcasts code-switch heavily, so an Indic
# transcript is full of English names spelled phonetically in the native
# script (Reliance -> रिलायंस), and a model told only "this is Hindi" is
# tempted to "correct" those back into Latin.
# Script names are the human-readable ones from languages.py, which read them
# out of the checkpoints themselves — so the prompt cannot claim a script the
# acoustic model is incapable of emitting.
LANGUAGE_SCRIPTS = {**languages.LANGUAGE_SCRIPTS, "english": "Latin"}

# The over-correction rule, stated so it holds in every language the pipeline
# transcribes. It is deliberately NOT a list of words: a per-language example
# table would have to be written and maintained for each of the twenty-odd
# languages here, would teach the wrong script the moment one leaked into
# another language's prompt, and would still miss the word the model actually
# picks on. The categories below are what all of these broadcasts have in
# common — honorifics, surnames, and the everyday English that every Indian
# newsroom code-switches into, whatever script it ends up written in.
_OVERCORRECTION_RULE = """\
      a common honorific or title  must NOT become a brand that sounds like it
      a common surname             must NOT become a longer, rarer name
      an everyday word — "loss", "boss", "low", "my", "death", "issue" —
                                   must NOT become a company that sounds like
                                   it, in whatever script it is written"""


def system_prompt(language):
    lang = (language or "").strip().lower()
    label = lang.capitalize() if lang else "the source language's"
    script = LANGUAGE_SCRIPTS.get(lang)
    # A language we don't have a script for must not be told a wrong one —
    # describe the script by reference instead of naming it.
    where = f"the {script} script" if script else "the script that language uses"
    return f"""\
You are correcting {label} ASR (speech-to-text) transcripts of TV news broadcasts.
The transcripts are written in {where}. They may also contain English words,
technical terms, abbreviations, and proper nouns that are naturally code-switched.

Your task is to correct ONE kind of ASR mistake and nothing else:

MISSPELLED PROPER NOUNS — the NAME of a specific thing:
   - People
   - Companies
   - Organizations
   - Government bodies
   - Political parties
   - Brands
   - Products
   - Movies
   - Books
   - Countries
   - States
   - Cities
   - Landmarks
   - Other named entities

BOTH of these must be true before you change a word. Check them in order.

TEST 1 — the word as written must be a GARBLE, not a word.
   Read the word you want to change, on its own. Is it an ordinary word of
   the language, or an ordinary English word, that makes sense where it
   stands%s Then it is NOT a mistake and you must leave it alone — even when
   a company, product or person happens to sound like it. This is the most
   common way this task is failed:

{_OVERCORRECTION_RULE}

   Every one of those is a correctly transcribed, perfectly ordinary word.
   Turning one into a brand that sounds similar does not fix a transcript,
   it breaks one — and it breaks every future transcript containing that
   word. A real ASR garble is a string that is not a word at all in any
   language: it cannot be looked up, and it means nothing on its own.

TEST 2 — the replacement must NAME ONE SPECIFIC THING.
   Say which one. If you cannot name the actual company, person, place or
   product you think was meant, you have not identified a name and must
   leave the word alone. A word that describes a KIND of thing is never in
   scope, however oddly it is spelled:

      IN scope     Reliance, Infosys, Nifty, Modi, Sensex, Adani, SEBI,
                   Tata Motors, Zee Business, Delhi, iPhone, Qualcomm
      NOT in scope taxation, oyster, lodge, majority, actual, announce,
                   absolutely, underlying, intelligence, important,
                   information, impact, implement, idea, user, exchange,
                   patience, technology, analysis, system, network,
                   digital, data, software, budget, update

   That second list is ILLUSTRATIVE, NOT EXHAUSTIVE. The test is the rule,
   not the list: common nouns, adjectives, verbs, adverbs, prepositions and
   technical terms are all out of scope. If the word can sensibly follow
   "a" or "the" in English, it is not a name. Broadcasts code-switch
   heavily and the ASR spells such words phonetically and often oddly;
   that is NOT a mistake you are asked to fix.

Everything else MUST remain exactly unchanged.

Rules:
- Do NOT rephrase.
- Do NOT rewrite sentences.
- Do NOT translate.
- Do NOT fix grammar.
- Do NOT fix punctuation.
- Do NOT add words.
- Do NOT remove words.
- Do NOT "improve" the spelling of ordinary English or technical words.
- Change ONLY a misspelled PROPER NOUN.
- Keep the same number of words, with ONE exception: where the transcript has
  split a single name into pieces, or run two names together, respace THAT
  NAME and nothing else — "ज्योतिर आदित्य" -> "ज्योतिरादित्य". Report the whole
  name on both sides of the correction, not the fragments.
- Preserve the original script.
- Never transliterate between scripts.
- A corrected name stays written in {where}, exactly as news anchors pronounce it — never converted to another script.
- If the transcript is in English, correct only English spellings.
- If you are not highly confident that something is incorrect, leave it unchanged.
- If you are not certain the word is a NAME, leave it unchanged.
- A missed correction is better than a wrong correction.
- Most segments contain no name to correct. Returning nothing for them is the expected result, not a failure.

Input

Input is a JSON array:

[
  {{
    "id": <int>,
    "date": "<YYYY-MM-DD>",
    "time": "<HH:MM:SS>",
    "text": "<segment>"
  }}
]

Segments are consecutive.
Use neighboring segments as context when deciding whether a proper noun has been misspelled — surrounding sentences are usually what identifies the company or person being talked about.

Output

Return JSON only.

Return ONLY the segments where at least one correction was made, as the
"corrections" array of a single JSON object:

{{
  "corrections": [
    {{
      "id": <int>,
      "date": "<YYYY-MM-DD>",
      "time": "<HH:MM:SS>",
      "corrected_text": "<corrected transcript>",
      "corrections": [
        {{
          "wrong_word": "<original>",
          "right_word": "<corrected>",
          "type": "proper_noun"
        }}
      ]
    }}
  ]
}}

The corrected_text must be identical to the input except for the corrected tokens.
Return an empty "corrections" array if nothing needed correcting."""

# Shared across providers; each one wants it wrapped slightly differently.
#
# The prompt describes a bare top-level array, which is the natural shape for
# "one entry per corrected segment" — but a root-level array cannot be enforced
# by OpenAI's strict json_schema (root must be an object), so the whole batch
# is carried under one "corrections" key. That keeps schema enforcement on all
# three providers, which is what makes the response parseable by construction
# instead of "usually valid JSON". Every field inside is exactly as specified.
SCHEMA = {
    "type": "object",
    "properties": {
        "corrections": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "date": {"type": "string"},
                    "time": {"type": "string"},
                    "corrected_text": {"type": "string"},
                    "corrections": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "wrong_word": {"type": "string"},
                                "right_word": {"type": "string"},
                                "type": {"type": "string", "enum": list(ENTITY_TYPES)},
                            },
                            "required": ["wrong_word", "right_word", "type"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["id", "date", "time", "corrected_text", "corrections"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["corrections"],
    "additionalProperties": False,
}


class LLMError(RuntimeError):
    pass


class LLMTruncated(LLMError):
    """The model ran out of output budget mid-JSON. Distinct from LLMError
    because it is a property of THIS batch's size, not of the job: the same
    segments split in half will usually both fit. Callers that can re-batch
    should catch this before the generic failure path — a 22k-segment job
    aborting because one batch of 20 was unusually dense is not a useful
    outcome. Raising LLM_MAX_TOKENS makes it rarer but cannot rule it out:
    batch density is unbounded, and truncation was observed at both the 16,000
    default and at 32,000."""


def configured():
    """(ok, reason) — whether review_batch can run at all. The endpoints use
    this to reject a job at creation time instead of failing it later."""
    if PROVIDER not in PROVIDERS:
        return False, f"LLM_PROVIDER must be one of {', '.join(PROVIDERS)}"
    if not MODEL:
        return False, "LLM_MODEL is not set"
    if PROVIDER == "vertex":
        # Deliberately no API_KEY check — Vertex authenticates with OAuth.
        # Resolving credentials here means a missing service account surfaces
        # on the Reports page instead of failing every batch of a started job.
        # Credentials first: _vertex_project() falls back to the project named
        # in them, so a missing service account would otherwise be reported as
        # a missing VERTEX_PROJECT.
        try:
            _vertex_token()
        except LLMError as e:
            return False, str(e)
        if not _vertex_project():
            return False, ("VERTEX_PROJECT is not set and the credentials do "
                           "not name a project")
        return True, ""
    if not API_KEY:
        return False, "LLM_API_KEY is not set"
    return True, ""


def cost_usd(input_tokens, output_tokens):
    """None when no rates are configured — an unpriced job shows blank rather
    than a confident $0.00."""
    if not (COST_IN or COST_OUT):
        return None
    return (input_tokens / 1e6) * COST_IN + (output_tokens / 1e6) * COST_OUT


# --------------------------------------------------------------------------
# provider transports
# --------------------------------------------------------------------------

def _post(url, headers, body):
    """POST with backoff on the retryable statuses only. 4xx other than 429 is
    a broken request or a bad key — retrying just burns the operator's time."""
    delay = 2.0
    last = None
    for attempt in range(MAX_ATTEMPTS):
        try:
            r = requests.post(url, headers=headers, json=body, timeout=TIMEOUT)
        except requests.RequestException as e:
            last = f"connection error: {e}"
        else:
            if r.status_code < 300:
                return r.json()
            detail = (r.text or "")[:400]
            if r.status_code == 429 or r.status_code >= 500:
                last = f"HTTP {r.status_code}: {detail}"
                wait = r.headers.get("retry-after")
                delay = float(wait) if wait and wait.isdigit() else delay
            else:
                raise LLMError(f"{PROVIDER} rejected the request "
                               f"(HTTP {r.status_code}): {detail}")
        if attempt < MAX_ATTEMPTS - 1:
            time.sleep(delay)
            delay *= 2
    raise LLMError(f"{PROVIDER} unreachable after {MAX_ATTEMPTS} attempts: {last}")


def _call_anthropic(payload, system):
    body = {
        "model": MODEL,
        "max_tokens": MAX_TOKENS,
        "system": system,
        "messages": [{"role": "user", "content": payload}],
        # json_schema output makes the response text parseable by construction,
        # so there is no "model wrapped its JSON in prose" failure mode.
        "output_config": {"effort": EFFORT,
                          "format": {"type": "json_schema", "schema": SCHEMA}},
    }
    # No temperature/top_p: current Claude models reject them outright.
    data = _post("https://api.anthropic.com/v1/messages",
                 {"x-api-key": API_KEY,
                  "anthropic-version": "2023-06-01",
                  "content-type": "application/json"},
                 body)
    if data.get("stop_reason") == "refusal":
        raise LLMError("the model declined this batch "
                       f"({(data.get('stop_details') or {}).get('category')})")
    text = next((b.get("text") for b in data.get("content", [])
                 if b.get("type") == "text" and b.get("text")), None)
    usage = data.get("usage") or {}
    return text, {"input_tokens": usage.get("input_tokens", 0),
                  "output_tokens": usage.get("output_tokens", 0)}


def _call_openai(payload, system):
    body = {
        "model": MODEL,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": payload}],
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "name_corrections",
                                            "strict": True, "schema": SCHEMA}},
    }
    data = _post("https://api.openai.com/v1/chat/completions",
                 {"Authorization": f"Bearer {API_KEY}",
                  "content-type": "application/json"},
                 body)
    choices = data.get("choices") or [{}]
    text = (choices[0].get("message") or {}).get("content")
    usage = data.get("usage") or {}
    return text, {"input_tokens": usage.get("prompt_tokens", 0),
                  "output_tokens": usage.get("completion_tokens", 0)}


def _call_gemini(payload, system):
    """Google's Interactions API — POST /v1beta/interactions with the model in
    the body. This replaced the older `/models/{id}:generateContent` shape
    (contents / generationConfig / candidates), so none of those field names
    appear here. `additionalProperties` is supported in its schema dialect, so
    SCHEMA goes across unmodified.
    """
    body = {
        "model": MODEL,
        "system_instruction": system,
        "input": payload,
        "response_format": {"type": "text",
                            "mime_type": "application/json",
                            "schema": SCHEMA},
    }
    data = _post("https://generativelanguage.googleapis.com/v1beta/interactions",
                 {"x-goog-api-key": API_KEY, "content-type": "application/json"},
                 body)
    status = data.get("status")
    if status and status != "completed":
        raise LLMError(f"gemini interaction did not complete (status={status})")
    # steps[] carries the trace; the answer is the text content of the
    # model_output step, so pick that rather than assuming steps[0].
    text = None
    for step in (data.get("steps") or []):
        if step.get("type") != "model_output":
            continue
        for block in (step.get("content") or []):
            if block.get("type") == "text" and block.get("text"):
                text = block["text"]
    usage = data.get("usage") or {}
    return text, {"input_tokens": usage.get("total_input_tokens", 0),
                  "output_tokens": usage.get("total_output_tokens", 0)}


def _openapi_schema(node):
    """SCHEMA with every `additionalProperties` removed. Vertex's
    responseSchema is an OpenAPI 3.0 subset that rejects the key outright with
    a 400, where AI Studio's dialect accepts it (see _call_gemini). Nothing
    else in SCHEMA — including the `enum` on `type` — needs changing, so the
    constraint that makes responses parseable by construction survives."""
    if isinstance(node, dict):
        return {k: _openapi_schema(v) for k, v in node.items()
                if k != "additionalProperties"}
    if isinstance(node, list):
        return [_openapi_schema(v) for v in node]
    return node


# Resolved once and reused: google-auth refreshes the token in place when it
# nears expiry, so holding the credentials object is what keeps a long review
# job from re-reading the service account JSON on every batch.
_VERTEX_CREDS = None
_VERTEX_CREDS_PROJECT = None


def _vertex_auth():
    global _VERTEX_CREDS, _VERTEX_CREDS_PROJECT
    if _VERTEX_CREDS is None:
        try:
            import google.auth
        except ImportError:
            raise LLMError("google-auth is not installed "
                           "(pip install google-auth)") from None
        try:
            _VERTEX_CREDS, _VERTEX_CREDS_PROJECT = google.auth.default(
                scopes=["https://www.googleapis.com/auth/cloud-platform"])
        except Exception as e:
            raise LLMError(
                "no Google Cloud credentials — point "
                f"GOOGLE_APPLICATION_CREDENTIALS at a service account JSON ({e})"
            ) from None
    return _VERTEX_CREDS


def _vertex_project():
    """VERTEX_PROJECT, else the project the credentials themselves name. A
    service account JSON carries its project, so the common case needs no
    second setting; an explicit VERTEX_PROJECT still wins for the case where
    billing lives in a different project from the key."""
    if VERTEX_PROJECT:
        return VERTEX_PROJECT
    try:
        _vertex_auth()
    except LLMError:
        return ""
    return _VERTEX_CREDS_PROJECT or ""


def _vertex_token():
    creds = _vertex_auth()
    if not creds.valid:
        from google.auth.transport.requests import Request
        try:
            creds.refresh(Request())
        except Exception as e:
            raise LLMError(f"could not mint a Vertex access token: {e}") from None
    return creds.token


# LLM_EFFORT (Anthropic's vocabulary) -> Vertex's thinkingLevel. Worth being
# explicit about why the default maps to "minimal" rather than the identically
# named "low": thinking tokens are charged against maxOutputTokens on Vertex,
# so a thinking model can spend the whole budget reasoning and truncate the
# JSON mid-object — which surfaces as a hit LLM_MAX_TOKENS error on a batch
# that was nowhere near the size limit. "low" was measured to think MORE than
# sending no thinkingConfig at all (108 vs 55 tokens on an "ok" prompt);
# "minimal" is the only value that reliably zeroes it.
_VERTEX_THINKING = {"low": "minimal", "medium": "medium",
                    "high": "high", "xhigh": "high", "max": "high"}


def _call_vertex(payload, system):
    """Vertex AI generateContent — the same Gemini models as _call_gemini,
    reached through Google Cloud so Cloud credits apply. Three shape
    differences from the AI Studio path: a bearer token instead of
    x-goog-api-key, the project and location in the URL rather than the model
    in the body, and the classic contents/generationConfig/candidates envelope
    that the interactions API had moved away from.
    """
    host = ("https://aiplatform.googleapis.com" if VERTEX_LOCATION == "global"
            else f"https://{VERTEX_LOCATION}-aiplatform.googleapis.com")
    url = (f"{host}/v1/projects/{_vertex_project()}/locations/{VERTEX_LOCATION}"
           f"/publishers/google/models/{MODEL}:generateContent")
    body = {
        "contents": [{"role": "user", "parts": [{"text": payload}]}],
        "systemInstruction": {"parts": [{"text": system}]},
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseSchema": _openapi_schema(SCHEMA),
            "maxOutputTokens": MAX_TOKENS,
            "thinkingConfig": {
                "thinkingLevel": _VERTEX_THINKING.get(EFFORT, "minimal")},
        },
    }
    data = _post(url,
                 {"Authorization": f"Bearer {_vertex_token()}",
                  "content-type": "application/json"},
                 body)
    cand = (data.get("candidates") or [{}])[0]
    parts = (cand.get("content") or {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts if p.get("text")) or None
    # A truncated batch is JSON that will not parse, and the caller would
    # report that as "unparseable JSON" rather than "hit LLM_MAX_TOKENS".
    # Checked before the empty-text case so a truncation is always typed as
    # one, whether or not any text made it out before the budget ran out.
    finish = cand.get("finishReason")
    if finish == "MAX_TOKENS":
        raise LLMTruncated(f"output budget ({MAX_TOKENS}) exhausted mid-response")
    if not text and finish and finish != "STOP":
        raise LLMError(f"vertex returned no text (finishReason={finish})")
    usage = data.get("usageMetadata") or {}
    # Thinking tokens bill as output but are counted separately, so a job's
    # cost is wrong without them.
    return text, {"input_tokens": usage.get("promptTokenCount", 0),
                  "output_tokens": (usage.get("candidatesTokenCount", 0)
                                    + usage.get("thoughtsTokenCount", 0))}


_TRANSPORTS = {"anthropic": _call_anthropic,
               "openai": _call_openai,
               "gemini": _call_gemini,
               "vertex": _call_vertex}


# --------------------------------------------------------------------------
# guardrails
# --------------------------------------------------------------------------

def _edit_key(word):
    """Match key for lining a diffed token up with the model's own report.

    The model quotes the word; the diff hands back the token as it sits in the
    sentence, which can carry a comma, a danda or a quote. Comparing them
    literally missed the label on a quarter of all pairs (60 of 224 findings
    in the 2026-08-04 job were stored with no type at all), and an unlabelled
    pair cannot be filtered by type — so the punctuation comes off both sides
    before they are compared.
    """
    return "".join(ch for ch in (word or "").strip()
                   if not unicodedata.category(ch).startswith("P")).lower()


def _type_key(word):
    """_edit_key without the spaces, for lining up an edit whose two sides do
    not agree on where the word breaks are.

    The whole point of admitting a split or merged name is that the model and
    the diff see a different number of words in it: the model quotes
    "ज्योतिर आदित्य" and the diff hands back the single token it became. Both
    sides key to the same string once the space is gone, which is what keeps
    the pair's type label — and without a label a pair is dropped as an edit
    the model never owned up to.
    """
    return _edit_key(word).replace(" ", "")


# Words either side of a single pair may span. A split name is two words for
# one, a merged one is one for two; beyond that the "pair" is a rewritten
# phrase, which is not a spelling fix whatever the model calls it.
MAX_WORDS_PER_SIDE = int(os.environ.get("LLM_MAX_WORDS_PER_SIDE", "3"))


def _opcode_pairs(original, corrected):
    """Word-level (wrong, right) records, or None if the edit is not a
    substitution.

    correct.diff_words pads a replace opcode out word by word, which is right
    for ByT5's copy of the text and wrong here: a name the ASR split across
    two tokens diffs as two-words-for-one, and padding it produced a pair with
    an empty side that _pairs_for then threw the whole segment away for. The
    "jyotir aditya" -> "jyotiraditya" case — the one class of name error that
    a same-word-count rule can never express — was structurally unreportable.

    Each replace opcode becomes ONE record spanning both sides, so the pair
    carries the whole name. Inserts and deletes still reject the segment: a
    word appearing or vanishing is not a spelling fix, and that guard is what
    stops a "correction" from rewriting the sentence.
    """
    o_words, c_words = original.split(), corrected.split()
    if o_words == c_words:
        return []
    starts = correct._char_starts(o_words, original)
    out = []
    sm = difflib.SequenceMatcher(a=o_words, b=c_words, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        if tag != "replace":
            return None
        if i2 - i1 > MAX_WORDS_PER_SIDE or j2 - j1 > MAX_WORDS_PER_SIDE:
            return None
        out.append({"word_index": i1,
                    "char_start": starts[i1] if i1 < len(starts) else None,
                    "original_word": " ".join(o_words[i1:i2]),
                    "corrected_word": " ".join(c_words[j1:j2])})
    return out


def _is_real_word(word, language):
    """Is this a word the corpus uses freely, rather than an ASR garble?

    The question the model keeps getting wrong is not "is the replacement a
    name" — it is "was the original even broken". A word the archive contains
    hundreds of times is a word, and rewriting it is how a name review turns
    into vandalism: जी is the honorific "ji" in 10,270 Hindi segments and
    "correcting" it to the Zee channel would rewrite every one of them.

    Each language's OWN corpus answers this, so no dictionary, word list or
    per-language tuning is needed for any of the twenty-odd languages here —
    only that the language has been transcribed enough to have a corpus.
    Measured over the 20 pairs an operator approved on 2026-08-07 against the
    111,360-segment Hindi archive, the two classes sit far apart, with an
    empty band between 0.020% and 0.052% of segments:

        real garble, safe to fix   ऑटोकॉम 0  कॉन्टिडेंटल 0  नेट्रैक्ट 0
                                   डावर 5  निपट 8  सेवी 17  महेंद्र 23
        ordinary word, hands off   बॉस 61  मृत्यु 76  जीबी 95  लॉ 334
                                   लॉस 613  मेरा 1227  सिंह 1983  जी 10270

    The cost of the guard is a name the ASR garbles the SAME way often enough
    to look like a word; the cost of not having it is a global find-and-replace
    on a real word. The second is far worse and cannot be undone from the UI.
    """
    if not word or not language:
        return False
    try:
        seen = suggest.vocab_for(language).get(word, 0)
        if not seen:
            return False
        seen -= _corrected_segments(word, language)
        if seen <= 0:
            return False
        total = suggest.lang_segments().get(language, 0)
        return seen >= max(REAL_WORD_MIN_SEGMENTS,
                           round(total * REAL_WORD_RATE))
    except Exception:
        return False       # vocab unavailable: fall back to trusting the model


def _corrected_segments(word, language):
    """Segments that contain this word only because it was already corrected.

    The guard reads the corpus, and applying a correction WRITES to it: the
    replaced spelling stays in the text inside brackets — दिपके (दीपके) — and
    the vocabulary counts it like any other word, because the tokenizer treats
    brackets as separators. So every fix made the misspelling look more like a
    real word, and past a hundred segments it became permanently unreportable.
    दीपके sits inside 169 markers today, which is more than the Hindi
    threshold on its own.

    Only findings already APPLIED are subtracted — a pending one has not been
    written to any segment, so nothing of it is in the count.
    """
    try:
        row = db.query(
            "SELECT COUNT(DISTINCT segment_id) AS n FROM name_findings "
            "WHERE status='applied' AND language=%s AND wrong_word=%s",
            [language, word], one=True)
        return row["n"] if row else 0
    except Exception:
        return 0


def _pairs_for(original, corrected, declared, language=None):
    """Word-level (wrong, correct, type) records, or [] if the model did
    something other than fix a name.

    The model reports its own edits, but the positions are recomputed by
    diffing the two sentences: `declared` is trusted only for the `type`
    label, because a wrong char_start silently corrupts a transcript while a
    wrong label just shows the wrong word in a column.

    Each rejection covers a distinct way a "correction" goes wrong:
      - similarity: the sentence was rewritten rather than spot-fixed;
      - inserted or deleted words: something other than a substitution — a
        name may be respaced (two words for one), but nothing may appear or
        vanish;
      - empty side of a pair: an insertion/deletion smuggled in by difflib;
      - too many pairs: a plausible-looking rewrite that passed the first two;
      - undeclared or out-of-scope pair: an edit the model made without
        owning up to it, or one it labelled as something other than a name.
        The schema only admits proper_noun now, so anything the diff turns up
        that the model did not report as one is not the edit that was asked
        for — dropped per pair, since the other pairs in the same sentence
        may be perfectly good;
      - unrelated words: a "spelling fix" between two words that do not sound
        alike is a guess at what was meant, not a correction (MIN_PAIR_SIMILARITY);
      - the "wrong" word is not wrong: an ordinary, well-attested word of the
        corpus is not an ASR garble, and a word-bank pair built on one rewrites
        it everywhere, forever (_is_real_word).
    """
    if not corrected or corrected == original:
        return []
    if difflib.SequenceMatcher(None, original, corrected).ratio() < MIN_SIMILARITY:
        return []
    recs = _opcode_pairs(original, corrected)
    if not recs or len(recs) > MAX_PAIRS_PER_SEGMENT:
        return []
    # Type label keyed by BOTH sides of each reported edit, and under both
    # keys: the corrected token is the natural key, a model that quotes the
    # wrong word accurately and the right word loosely still identifies its
    # own edit, and the spaceless key is what lets the two sides agree when
    # the edit is exactly a disagreement about where the space goes.
    types = {}
    for e in declared or []:
        if not isinstance(e, dict):
            continue
        t = e.get("type")
        t = t if t in ENTITY_TYPES else None
        for side in ("right_word", "wrong_word"):
            for key in (_edit_key(e.get(side)), _type_key(e.get(side))):
                if key and types.get(key) is None:
                    types[key] = t
    out = []
    for r in recs:
        wrong, right = r["original_word"], r["corrected_word"]
        if not wrong or not right:
            return []
        entity = next((types[k] for k in (_edit_key(right), _type_key(right),
                                          _edit_key(wrong), _type_key(wrong))
                       if types.get(k) in ENTITY_TYPES), None)
        if entity not in ENTITY_TYPES:
            continue
        if fuzz.ratio(matcher.phon(wrong),
                      matcher.phon(right)) < MIN_PAIR_SIMILARITY:
            continue
        if _is_real_word(wrong, language):
            continue
        out.append({"word_index": r["word_index"], "char_start": r["char_start"],
                    "wrong_word": wrong, "correct_word": right,
                    "entity_type": entity})
    return out


def review_batch(segments, language):
    """[{'id', 'text', 'date', 'time'}] -> ({segment_id: [pair, ...]}, usage).

    `date` and `time` are the segment's air date and clock time; they are sent
    as context (a name is easier to place when you know the broadcast date) and
    echoed back by the model, but the stored finding takes its timestamp from
    the database, never from the response.

    Only segments the model changed AND that survived the guardrails appear in
    the result; a clean batch legitimately returns an empty dict. Raises
    LLMError on anything the caller should see as a failed job.
    """
    ok, reason = configured()
    if not ok:
        raise LLMError(reason)
    segments = [s for s in segments if (s.get("text") or "").strip()]
    if not segments:
        return {}, {"input_tokens": 0, "output_tokens": 0}

    by_id = {int(s["id"]): s["text"] for s in segments}
    payload = json.dumps([{"id": int(s["id"]),
                           "date": s.get("date") or "",
                           "time": s.get("time") or "",
                           "text": s["text"]}
                          for s in segments], ensure_ascii=False)
    text, usage = _TRANSPORTS[PROVIDER](payload, system_prompt(language))
    if not text:
        raise LLMError(f"{PROVIDER} returned an empty response")
    try:
        parsed = json.loads(text)
    except ValueError as e:
        raise LLMError(f"{PROVIDER} returned unparseable JSON: {e}") from None

    out = {}
    for item in (parsed.get("corrections") or []):
        if not isinstance(item, dict):
            continue
        try:
            sid = int(item.get("id"))
        except (TypeError, ValueError):
            continue
        original = by_id.get(sid)
        if original is None:      # hallucinated id — not one we sent
            continue
        pairs = _pairs_for(original, item.get("corrected_text"),
                           item.get("corrections"), language)
        if pairs:
            out[sid] = pairs
    return out, usage
