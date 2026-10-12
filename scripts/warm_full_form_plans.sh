#!/usr/bin/env bash
# Nightly (cron 00:40): the plans of the approved full forms, so an abbreviation
# searched alone finds each full form's plan ready (tools/warm_full_form_plans.py).
cd "$(dirname "$0")/.." || exit 1
set -a; [ -f .env ] && . ./.env; set +a
exec /usr/bin/flock -n Logs/.full_form_plans.lock nice -n 10 \
  "$HOME/.pyenv/versions/intelli_search/bin/python" tools/warm_full_form_plans.py "$@"
