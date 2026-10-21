#!/usr/bin/env bash
# Bring up the whole stack with one command instead of starting each service by
# hand. Idempotent: a service that already answers its health check is left
# strictly alone (never restarted), so this is safe to run while transcription
# is in flight.
#
#   ./run_all.sh              start everything that can start
#   ./run_all.sh status       health table, nothing is started
#   ./run_all.sh stop         stop the local services (recorder is remote)
#   ./run_all.sh restart      stop, then start
#   ./run_all.sh logs [svc]   tail the logs (all services, or just one)
#   ./run_all.sh reap         kill worker processes orphaned by an earlier run
#   ./run_all.sh setup        create the missing per-service venvs (slow, one-time)
#
#   ./run_all.sh start translit dashboard    only these
#
# The recorder (port 5005) is a different repo, usually on another box
# (RECORDER_BASE_URL) — it is health-checked and reported, never started here.
set -uo pipefail
cd "$(dirname "$0")"
ROOT="$(pwd)"

# API keys live in .env (gitignored) — this script is tracked, so a key pasted
# here would be committed. set -a exports everything the file defines.
set -a; [ -f .env ] && . ./.env; set +a

# ---------------------------------------------------------------- service table
# Each service: port, health path, log, how long to wait for it to answer, and
# the interpreters to try in order. Model-loading services get long waits
# because a first start downloads the checkpoint.
ORDER=(translit translate english indic dashboard related search)

declare -A PORT HEALTH LOG WAIT DESC
declare -A PY_CANDIDATES SCRIPT REQUIRE_DIR SELF_DETACH SETUP

PORT[translit]=5004
HEALTH[translit]="/health"
LOG[translit]="Logs/translit.log"
WAIT[translit]=180                      # first start downloads the IndicXlit model
DESC[translit]="Transliteration (IndicXlit) — keyword variants, search, roman readings"
SCRIPT[translit]="translit_service/app.py"
SETUP[translit]="translit_service/setup.sh"
# The documented .venv first; the pyenv env is what this box actually has.
PY_CANDIDATES[translit]="translit_service/.venv/bin/python $HOME/.pyenv/versions/translit/bin/python"

PORT[translate]=5008
HEALTH[translate]="/health"
LOG[translate]="Logs/translate.log"
WAIT[translate]=300                     # first start pulls IndicTrans2, ~4.2 GB
DESC[translate]="Translation (IndicTrans2) — meaning-variants for search, off unless TRANSLATE_VARIANTS=1"
SCRIPT[translate]="translate_service/app.py"
SETUP[translate]="translate_service/setup.sh"
# 3.12.3 is the box's env that already has IndicTransToolkit AND transformers
# 4.46 — IndicTrans2's bundled modeling code breaks on 4.5x+, so a newer env
# (search_engine 4.57, intelli_search 5.8) will load the weights and then fail
# at generate().
PY_CANDIDATES[translate]="translate_service/.venv/bin/python $HOME/.pyenv/versions/3.12.3/bin/python"

PORT[english]=5006
HEALTH[english]="/health"
LOG[english]="Logs/english_asr.log"
WAIT[english]=600                       # first start pulls Parakeet, ~2.4 GB
DESC[english]="English ASR (Parakeet) — only used by english channels"
SCRIPT[english]="english_asr_service/app.py"
SETUP[english]="english_asr_service/setup.sh"
PY_CANDIDATES[english]="english_asr_service/.venv/bin/python $HOME/.pyenv/versions/english_transcription/bin/python"

PORT[indic]=5007
HEALTH[indic]="/health"
LOG[indic]="Logs/indic_asr.log"
WAIT[indic]=900                         # first start downloads ~4.9 GB
DESC[indic]="Indic ASR (indic-transcribe-core) — every non-English language"
SCRIPT[indic]="indic_asr_service/app.py"
SETUP[indic]="indic_asr_service/setup.sh"
# Its own venv: the checkpoint's code needs transformers >= 4.54, and the pool
# env is pinned at 4.46 for NeMo 1.23. Same split as english/translate.
PY_CANDIDATES[indic]="indic_asr_service/.venv/bin/python"

PORT[dashboard]=5003
HEALTH[dashboard]="/alerts"
LOG[dashboard]="Logs/dashboard.log"
WAIT[dashboard]=120
DESC[dashboard]="Dashboard + transcription engine + ingest"
SELF_DETACH[dashboard]="./run_dashboard.sh"   # keeps all the tuning knobs in one place

# The dashboard's Search page sends every query here (static/js/search.js) and
# falls back to the dashboard's own search only while this is unreachable. Last
# in the order: it transliterates and translates through :5004/:5008, and a
# stop takes it down first. Health answers only once the engine has loaded its
# sound keys (~10 s).
PORT[search]="${HSEARCH_PORT:-5010}"
HEALTH[search]="/api/health"
LOG[search]="Logs/hsearch.log"
WAIT[search]=120
DESC[search]="Word search (hsearch) — engine behind the dashboard Search page"
SCRIPT[search]="hsearch_app.py"
PY_CANDIDATES[search]="${HSEARCH_PY:-} $HOME/.pyenv/versions/intelli_search/bin/python"

# Related search (2026-10-20): Arctic + EmbeddingGemma vectors of the last 14 days, the meaning layer the Search page
# shows as its Related / More related tabs. Before search, which asks it; search works without it (no Related tabs).
PORT[related]="${RELATED_PORT:-5011}"
HEALTH[related]="/health"
LOG[related]="Logs/related.log"
WAIT[related]=180
DESC[related]="Related search (Arctic + EmbeddingGemma vectors) — the Search page's Related tabs"
SCRIPT[related]="related_service.py"
PY_CANDIDATES[related]="$HOME/.pyenv/versions/intelli_search/bin/python"

# Which card each GPU service runs on, by nvidia-smi index (set in .env). Empty =
# not pinned: CUDA's own choice, the first card — the one-card behaviour. With
# two cards the Indic ASR gets one to itself (it is the bottleneck, and a second
# concurrent decode needs the room) and everything else shares the other.
# CUDA_DEVICE_ORDER=PCI_BUS_ID goes with every pin, so CUDA numbers the cards
# the way nvidia-smi does — its default (fastest first) is not guaranteed to.
declare -A GPU
GPU[translit]="${TRANSLIT_GPU:-}"
GPU[translate]="${TRANSLATE_GPU:-}"
GPU[english]="${ENGLISH_ASR_GPU:-}"
GPU[indic]="${INDIC_ASR_GPU:-}"
GPU[related]="${RELATED_GPU:-}"

RECORDER_BASE_URL="${RECORDER_BASE_URL:-http://192.168.39.7:5005}"

# ------------------------------------------------------------------- primitives
c_ok=$'\033[32m'; c_warn=$'\033[33m'; c_err=$'\033[31m'; c_dim=$'\033[2m'; c_off=$'\033[0m'
[ -t 1 ] || { c_ok=""; c_warn=""; c_err=""; c_dim=""; c_off=""; }

say()  { printf '%s\n' "$*"; }
warn() { printf '%s%s%s\n' "$c_warn" "$*" "$c_off"; }
err()  { printf '%s%s%s\n' "$c_err" "$*" "$c_off" >&2; }

healthy() {   # svc -> 0 if it answers
  local s=$1
  curl -s -m 2 -o /dev/null "http://127.0.0.1:${PORT[$s]}${HEALTH[$s]}"
}

# Resolve the first interpreter that exists. Empty result = not set up yet.
interp() {
  local s=$1 p
  for p in ${PY_CANDIDATES[$s]:-}; do
    [ -x "$p" ] && { printf '%s' "$p"; return 0; }
  done
  return 1
}

# Why a service cannot start, or empty if it can. Reported instead of a
# cryptic crash in the log file.
blocker() {
  local s=$1
  [ -n "${SELF_DETACH[$s]:-}" ] && return 0
  local need="${REQUIRE_DIR[$s]:-}"
  if [ -n "$need" ] && [ ! -d "$need" ]; then
    printf 'missing %s' "$need"; return 0
  fi
  interp "$s" >/dev/null || { printf 'no venv (run: ./run_all.sh setup %s)' "$s"; return 0; }
  return 0
}

# Demand check, separate from blocker(): the service *could* run, but nothing
# needs it right now. Parakeet holds a chunk of the shared 12 GB card, so it is
# only worth loading when an english channel is actually switched on. Naming the
# service on the command line overrides this.
not_needed() {
  local s=$1
  [ "$s" = english ] || return 0
  [ -n "${NAMED[$s]:-}" ] && return 0    # asked for by name -> start it regardless
  local py n
  py="$(command -v python3)"
  [ -x "$py" ] || return 0
  n="$("$py" - <<'EOF' 2>/dev/null
import sqlite3, os
db = os.environ.get("TRANSCRIPTION_DB_PATH", "./transcriptions.db")
try:
    c = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    print(c.execute("select count(*) from channel_config "
                    "where lower(language)='english' and enabled=1").fetchone()[0])
except Exception:
    print("")
EOF
)"
  [ "$n" = "0" ] && printf 'no english channels enabled (start it anyway: ./run_all.sh start english)'
  return 0
}

# PID listening on a port, and its process group — services are started with
# setsid, so the group id is how we take down a pool and its workers together.
pid_on_port() { ss -ltnp "sport = :$1" 2>/dev/null | grep -oP 'pid=\K[0-9]+' | head -1; }

# Multiprocessing workers whose parent dashboard is gone: reparented to init,
# binding no port, so nothing else finds them. Each still holds ~0.9 GB of RAM,
# and since the governor throttles on free RAM (ASR_RAM_FLOOR_MIB), a few stale
# runs' worth quietly shrinks the pool of the next run. A group whose leader pid
# no longer exists is orphaned by definition.
WORKER_PAT='envs/hindi_transcription/bin/python -c from multiprocessing'
orphan_pgids() {
  local live g
  live="$(pid_on_port "${PORT[dashboard]}")"
  ps -eo pid,pgid,args --no-headers 2>/dev/null | grep -F -- "$WORKER_PAT" \
    | awk '{print $2}' | sort -u \
  | while read -r g; do
      [ -n "$g" ] || continue
      [ "$g" = "$live" ] && continue
      kill -0 "$g" 2>/dev/null || printf '%s\n' "$g"
    done
}

reap_orphans() {
  local g n=0
  for g in $(orphan_pgids); do
    kill -TERM -- "-$g" 2>/dev/null || continue
    n=$((n + 1))
  done
  if [ "$n" -gt 0 ]; then
    sleep 2
    for g in $(orphan_pgids); do kill -KILL -- "-$g" 2>/dev/null; done
    printf '  %-10s reaped %s orphaned worker group(s) — RAM released\n' "workers" "$n"
  fi
}

start_one() {
  local s=$1
  if healthy "$s"; then
    printf '  %-10s %salready running%s on :%s\n' "$s" "$c_dim" "$c_off" "${PORT[$s]}"
    return 0
  fi
  local why; why="$(blocker "$s")"
  [ -z "$why" ] && why="$(not_needed "$s")"
  if [ -n "$why" ]; then
    printf '  %-10s %sskipped%s — %s\n' "$s" "$c_warn" "$c_off" "$why"
    return 1
  fi
  mkdir -p Logs
  if [ -n "${SELF_DETACH[$s]:-}" ]; then
    # run_dashboard.sh already detaches and owns the worker/governor env.
    ${SELF_DETACH[$s]} >/dev/null 2>&1
  else
    local py; py="$(interp "$s")"
    local gpu="${GPU[$s]:-}" pin=()
    # A pin to a card that is not there would hide every GPU from the service,
    # and torch then quietly runs it on the CPU — warn and leave it unpinned.
    if [ -n "$gpu" ] && ! nvidia-smi -i "$gpu" --query-gpu=index --format=csv,noheader >/dev/null 2>&1; then
      warn "  $s: GPU $gpu not found by nvidia-smi — starting it unpinned"
      gpu=""
    fi
    [ -n "$gpu" ] && pin=(CUDA_DEVICE_ORDER=PCI_BUS_ID "CUDA_VISIBLE_DEVICES=$gpu")
    env "${pin[@]}" setsid nohup "$py" "${SCRIPT[$s]}" >> "${LOG[$s]}" 2>&1 < /dev/null &
  fi
  printf '  %-10s launching on :%s%s %s(%s)%s\n' "$s" "${PORT[$s]}" \
    "${GPU[$s]:+ GPU ${GPU[$s]}}" "$c_dim" "${LOG[$s]}" "$c_off"
  return 0
}

stop_one() {
  local s=$1 pid pgid
  pid="$(pid_on_port "${PORT[$s]}")"
  if [ -z "$pid" ]; then
    printf '  %-10s %snot running%s\n' "$s" "$c_dim" "$c_off"
    return 0
  fi
  pgid="$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ')"
  # Kill the group: the dashboard's multiprocessing workers are separate
  # processes and would otherwise survive, still holding VRAM.
  if [ -n "$pgid" ]; then kill -TERM -- "-$pgid" 2>/dev/null; else kill -TERM "$pid" 2>/dev/null; fi
  local i
  for i in $(seq 1 20); do
    kill -0 "$pid" 2>/dev/null || break
    sleep 0.5
  done
  if kill -0 "$pid" 2>/dev/null; then
    if [ -n "$pgid" ]; then kill -KILL -- "-$pgid" 2>/dev/null; else kill -KILL "$pid" 2>/dev/null; fi
    printf '  %-10s %sstopped (forced)%s\n' "$s" "$c_warn" "$c_off"
  else
    printf '  %-10s stopped\n' "$s"
  fi
}

# Poll everything that is coming up, printing each one as it answers, so a slow
# model load doesn't look like a hang.
wait_for() {
  local pending=("$@") deadline_s now started
  [ ${#pending[@]} -eq 0 ] && return 0
  started=$SECONDS
  say ""
  say "waiting for health checks (first start loads/downloads models)…"
  while [ ${#pending[@]} -gt 0 ]; do
    local still=() s
    for s in "${pending[@]}"; do
      if healthy "$s"; then
        printf '  %-10s %sup%s on :%s %s(%ss)%s\n' \
          "$s" "$c_ok" "$c_off" "${PORT[$s]}" "$c_dim" "$((SECONDS - started))" "$c_off"
        continue
      fi
      now=$((SECONDS - started)); deadline_s=${WAIT[$s]}
      if [ "$now" -ge "$deadline_s" ]; then
        printf '  %-10s %sno health response after %ss%s — see %s\n' \
          "$s" "$c_err" "$deadline_s" "$c_off" "${LOG[$s]}"
        continue
      fi
      # Died before binding: fail fast rather than sit out the whole timeout.
      if [ -z "$(pid_on_port "${PORT[$s]}")" ] && [ "$now" -gt 20 ] \
         && ! pgrep -f "${SCRIPT[$s]:-__none__}" >/dev/null 2>&1; then
        printf '  %-10s %sexited during startup%s — tail %s\n' \
          "$s" "$c_err" "$c_off" "${LOG[$s]}"
        continue
      fi
      still+=("$s")
    done
    pending=("${still[@]}")
    [ ${#pending[@]} -gt 0 ] && sleep 2
  done
}

status_table() {
  local s state pid
  printf '\n%-10s %-6s %-8s %-9s %s\n' SERVICE PORT STATE PID DESCRIPTION
  printf -- '---------- ------ -------- --------- ------------------------------------------\n'
  for s in "${ORDER[@]}"; do
    pid="$(pid_on_port "${PORT[$s]}")"
    if healthy "$s"; then
      state="${c_ok}up${c_off}     "
    elif [ -n "$pid" ]; then
      state="${c_warn}loading${c_off}"          # bound the port, health not answering yet
    else
      local why; why="$(blocker "$s")"; [ -z "$why" ] && why="$(not_needed "$s")"
      [ -n "$why" ] && state="${c_dim}n/a${c_off}    " || state="${c_err}down${c_off}   "
    fi
    printf '%-10s %-6s %b %-9s %s\n' "$s" "${PORT[$s]}" "$state" "${pid:--}" "${DESC[$s]}"
  done
  if curl -s -m 3 -o /dev/null "$RECORDER_BASE_URL/"; then
    printf '%-10s %-6s %b %-9s %s\n' recorder "${RECORDER_BASE_URL##*:}" "${c_ok}up${c_off}     " remote \
      "Recording source at $RECORDER_BASE_URL (separate repo)"
  else
    printf '%-10s %-6s %b %-9s %s\n' recorder "${RECORDER_BASE_URL##*:}" "${c_err}down${c_off}   " remote \
      "UNREACHABLE at $RECORDER_BASE_URL — ingest has nothing to pull"
  fi
  local s2
  for s2 in "${ORDER[@]}"; do
    local why; why="$(blocker "$s2")"; [ -z "$why" ] && why="$(not_needed "$s2")"
    [ -n "$why" ] && printf '%s  note: %s — %s%s\n' "$c_dim" "$s2" "$why" "$c_off"
  done
  local orph; orph="$(orphan_pgids | wc -l)"
  [ "$orph" -gt 0 ] && warn "  warning: $orph orphaned worker group(s) from earlier runs holding RAM — ./run_all.sh reap"
  if command -v nvidia-smi >/dev/null 2>&1; then
    local idx used total who g
    while IFS=', ' read -r idx used _ total _; do
      who=""
      for g in "${ORDER[@]}"; do [ "${GPU[$g]:-}" = "$idx" ] && who+=" $g"; done
      printf '%s  gpu %s: %s / %s MiB%s%s\n' "$c_dim" "$idx" "$used" "$total" \
        "${who:+  —$who}" "$c_off"
    done < <(nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader 2>/dev/null)
  fi
  say ""
  say "dashboard:  http://127.0.0.1:${PORT[dashboard]}/     queue: http://127.0.0.1:${PORT[dashboard]}/queue     search engine: :${PORT[search]}"
}

do_setup() {
  local targets=("$@") s
  [ ${#targets[@]} -eq 0 ] && targets=(translit english)
  # The per-service setup.sh scripts default to a 3.10.14 interpreter that is
  # not installed here; 3.10.12 is what this box has and satisfies the same pins.
  local base_py="${PY:-$HOME/.pyenv/versions/3.10.12/bin/python}"
  [ -x "$base_py" ] || { err "no base interpreter at $base_py — set PY=/path/to/python3.10"; return 1; }
  for s in "${targets[@]}"; do
    [ -n "${SETUP[$s]:-}" ] || continue
    if interp "$s" >/dev/null; then
      say "  $s: venv already present, skipping"
      continue
    fi
    say ""
    say "=== $s: ${SETUP[$s]} (this downloads several GB) ==="
    PY="$base_py" bash "${SETUP[$s]}" || err "  $s: setup failed"
  done
}

# ----------------------------------------------------------------------- driver
cmd="${1:-start}"; [ $# -gt 0 ] && shift
# Optional service names after the command; default to the full set.
declare -A NAMED           # naming a service means "yes, really start it"
if [ $# -gt 0 ]; then
  targets=()
  for a in "$@"; do
    [ -n "${PORT[$a]:-}" ] || { err "unknown service '$a' (known: ${ORDER[*]})"; exit 2; }
    targets+=("$a"); NAMED[$a]=1
  done
else
  targets=("${ORDER[@]}")
fi

case "$cmd" in
  start)
    say "starting services…"
    launched=()
    for s in "${targets[@]}"; do
      if healthy "$s"; then start_one "$s"; continue; fi
      start_one "$s" && launched+=("$s")
    done
    wait_for "${launched[@]}"
    status_table
    ;;
  stop)
    say "stopping services…"
    # Reverse order: dashboard first so ingest stops asking the others for work.
    for (( i=${#targets[@]}-1 ; i>=0 ; i-- )); do stop_one "${targets[$i]}"; done
    sleep 1
    reap_orphans
    ;;
  reap)
    say "reaping orphaned worker processes…"
    reap_orphans || true
    orph="$(orphan_pgids | wc -l)"
    [ "$orph" -eq 0 ] && say "  none left"
    ;;
  restart)
    "$0" stop "${targets[@]}"
    sleep 2
    "$0" start "${targets[@]}"
    ;;
  status)
    status_table
    ;;
  logs)
    files=()
    for s in "${targets[@]}"; do [ -f "${LOG[$s]}" ] && files+=("${LOG[$s]}"); done
    [ ${#files[@]} -eq 0 ] && { warn "no log files yet"; exit 0; }
    tail -n 40 -f "${files[@]}"
    ;;
  setup)
    do_setup "${targets[@]}"
    ;;
  -h|--help|help)
    # The header comment block is the help text; stop at the first code line.
    awk 'NR>1 { if ($0 !~ /^#/) exit; sub(/^# ?/, ""); print }' "$0"
    ;;
  *)
    err "unknown command '$cmd' — try: start | stop | restart | status | logs | reap | setup"
    exit 2
    ;;
esac
