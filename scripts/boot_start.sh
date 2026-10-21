#!/usr/bin/env bash
# Bring the whole stack up when the machine boots — nobody has to log in and
# run ./run_all.sh in a terminal.
#
#   scripts/boot_start.sh              start everything (what the boot entry runs)
#   scripts/boot_start.sh --install    add the boot entry to this user's crontab
#   scripts/boot_start.sh --uninstall  remove it
#   scripts/boot_start.sh --status     is the boot entry installed? + service table
#
# Why cron @reboot and not a systemd unit: a system unit needs root, and a user
# unit only starts at boot with lingering enabled, which also needs root here.
# The Postgres cluster has been started the same way since 2026-08-11 (its own
# @reboot line, left in place — this script waits for it rather than racing it).
#
# Order is load-bearing, and it is why this does not just call ./run_all.sh:
# that launches English and the dashboard back to back, and the dashboard sizes
# its Hindi worker pool from the VRAM left at startup. English has to already
# hold its ~2.5 GB, or a worker takes it and English OOMs on load (hit
# 2026-08-26). So: helpers first and wait for them to answer, then the dashboard.
#
# Every step is idempotent — run_all.sh never touches a service that already
# answers — so running this by hand on a live box starts nothing and changes
# nothing. Log: Logs/boot.log
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
SELF="$ROOT/scripts/boot_start.sh"
TAG="# Hindi_Audio_Transcriptions: start the whole stack at boot (scripts/boot_start.sh)"
mkdir -p Logs

case "${1:-}" in
  --install)
    current="$(crontab -l 2>/dev/null || true)"
    if grep -qF "$SELF" <<<"$current"; then
      echo "already installed:"; grep -F -B1 "$SELF" <<<"$current"; exit 0
    fi
    # The script keeps its own log, so cron gets nothing to (fail to) mail.
    printf '%s\n%s\n%s\n' "$current" "$TAG" "@reboot $SELF >/dev/null 2>&1" | crontab -
    echo "installed — the stack will start by itself after the next boot:"
    crontab -l | grep -F -B1 "$SELF"
    exit 0
    ;;
  --uninstall)
    crontab -l 2>/dev/null | grep -vF "$SELF" | grep -vxF "$TAG" | crontab -
    echo "removed. crontab now:"; crontab -l
    exit 0
    ;;
  --status)
    if crontab -l 2>/dev/null | grep -qF "$SELF"; then
      echo "boot entry: installed"
    else
      echo "boot entry: NOT installed (scripts/boot_start.sh --install)"
    fi
    exec ./run_all.sh status
    ;;
  "") ;;
  *) echo "usage: $0 [--install|--uninstall|--status]" >&2; exit 2 ;;
esac

# ------------------------------------------------------------------ boot run
# Timestamped, appended to Logs/boot.log, and echoed when run by hand.
exec > >(while IFS= read -r line; do printf '%s  %s\n' "$(date '+%F %T')" "$line"; done \
         | tee -a "$ROOT/Logs/boot.log") 2>&1

# One at a time: a second copy (a manual run during a boot) just leaves.
exec 9>"$ROOT/Logs/.boot_start.lock"
if ! flock -n 9; then
  echo "another boot_start.sh is already running — leaving it to finish"
  exit 0
fi

echo "=== boot_start: bringing the stack up"

# cron's environment is nearly empty. The services' own settings come from .env,
# which run_all.sh and run_dashboard.sh load themselves; what a login shell adds
# on top is pyenv on PATH and a UTF-8 locale (the transcripts are Devanagari).
export HOME="${HOME:-/home/mediaplanet}"
export PYENV_ROOT="$HOME/.pyenv"
export PATH="$PYENV_ROOT/plugins/pyenv-virtualenv/shims:$PYENV_ROOT/shims:$PYENV_ROOT/bin:$HOME/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export LANG="${LANG:-en_US.UTF-8}"

# wait_until <seconds> <what> <command...> — 0 once the command succeeds.
wait_until() {
  local limit=$1 what=$2; shift 2
  local start=$SECONDS
  until "$@" >/dev/null 2>&1; do
    if (( SECONDS - start >= limit )); then
      echo "  $what: not ready after ${limit}s"
      return 1
    fi
    sleep 3
  done
  echo "  $what: ready ($((SECONDS - start))s)"
}

# The recorder is on another box and model loads may check the Hugging Face
# cache online; neither is fatal, so these wait and then carry on regardless.
wait_until 120 "network (default route)" sh -c 'ip route show default | grep -q .'
wait_until 300 "GPU driver" nvidia-smi -L \
  || echo "  carrying on — ASR will fail until the driver answers; see nvidia-smi"

# Postgres: its own @reboot line is usually starting it right now, so give that
# a moment before starting it here (two pg_ctl starts at once is the race the
# old cron.log shows).
PGISREADY=(/usr/lib/postgresql/12/bin/pg_isready -h "$HOME/pg_hindi_test" -p 5433 -q)
if ! wait_until 30 "postgres" "${PGISREADY[@]}"; then
  ./scripts/pg_setup.sh start
  wait_until 120 "postgres" "${PGISREADY[@]}" \
    || echo "  postgres is down — the dashboard will refuse to start (see ~/pg_hindi_test/server.log)"
fi

# Which GPU each service lands on is .env's *_GPU settings, applied by
# run_all.sh (since 2026-10-11: Indic alone on GPU 1, the rest on GPU 0).
echo "--- helpers: translit, translate, english (waiting for each to answer)"
./run_all.sh start translit translate english

# Indic ASR (:5007) transcribes every non-English channel. It was missing here:
# after the reboots of 2026-10-06 (06:56, 12:47) every Hindi and regional slot
# failed with "connection refused" until it was started by hand. Before the
# dashboard, which sends it work, and after English, which must hold its VRAM
# first (see above).
echo "--- indic ASR (:5007)"
./run_all.sh start indic \
  || echo "  indic ASR did not start — every non-English slot will fail (Logs/indic_asr.log)"

echo "--- dashboard + transcription engine"
./run_all.sh start dashboard

# The Search page's engine (hsearch_app.py, :5010). After the helpers, because
# it transliterates and translates through them. If it is down the page falls
# back to the dashboard's own search, so a failure here is not fatal.
# Related search (related_service.py, :5011): the Search page's Related tabs. GPU 0 beside English, after it (English
# must hold its VRAM first). Not fatal: without it the page shows the word tabs only.
echo "--- related search (:5011)"
./run_all.sh start related \
  || echo "  related search did not start — the Search page shows word tabs only (Logs/related.log)"

echo "--- word search (:5010)"
./run_all.sh start search \
  || echo "  word search did not start — the Search page falls back to the previous engine (Logs/hsearch.log)"

echo "=== boot_start: done"
