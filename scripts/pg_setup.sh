#!/usr/bin/env bash
# Lifecycle for the PRODUCTION Postgres cluster (since 2026-08-11).
# Nothing here needs sudo.
#
#   ./scripts/pg_setup.sh init     create the cluster (once)
#   ./scripts/pg_setup.sh start    start it            <- needed after a reboot
#   ./scripts/pg_setup.sh stop     stop it
#   ./scripts/pg_setup.sh status   is it up, how big
#   ./scripts/pg_setup.sh psql     open a shell on it
#   ./scripts/pg_setup.sh reset    drop and recreate the DATABASE (keeps cluster)
#   ./scripts/pg_setup.sh destroy  delete the cluster entirely
#
# WHY A SECOND CLUSTER. Ubuntu's packaged postgres already runs a system
# cluster on 5432, but creating a role there needs sudo. This one is initdb'd
# into $HOME, owned by the invoking unix user, and listens on 5433.
#
# IT IS NOT A SYSTEMD SERVICE, because installing a unit needs root. Two things
# start it instead, and both are needed:
#   - run_dashboard.sh, so the app can never come up against a dead database;
#   - an @reboot crontab entry, for a reboot where nobody runs that.
# If you later get root, a real unit is better than both — see the README.
#
# Auth: the unix socket is trusted (this script uses it, so no password lives
# in a shell script), TCP on loopback requires scram-sha-256. The application's
# password is in .env, which is gitignored.
set -euo pipefail

PGBIN=${PGBIN:-/usr/lib/postgresql/12/bin}
PGROOT=${PGROOT:-$HOME/pg_hindi_test}
PGDATA=$PGROOT/data
PGPORT=${PGPORT:-5433}
PGDB=${PGDB:-transcriptions}
PGUSER_=${PGUSER_:-$(id -un)}
LOG=$PGROOT/server.log

[ -x "$PGBIN/pg_ctl" ] || { echo "no postgres binaries at $PGBIN (set PGBIN=)" >&2; exit 1; }

# Admin commands go over the UNIX SOCKET, which pg_hba trusts, so this script
# never needs the password that TCP now requires. That keeps the credential in
# .env only, instead of also living in a shell script or your history.
psql_() { "$PGBIN/psql" -h "$PGROOT" -p "$PGPORT" -U "$PGUSER_" -d "$PGDB" "$@"; }
running() { "$PGBIN/pg_isready" -h "$PGROOT" -p "$PGPORT" -q 2>/dev/null; }

case "${1:-status}" in

init)
  [ -d "$PGDATA" ] && { echo "cluster already exists at $PGDATA"; exit 0; }
  "$PGBIN/initdb" -D "$PGDATA" --encoding=UTF8 --locale=C.UTF-8 \
      --username="$PGUSER_" --auth-local=trust --auth-host=trust
  cat >> "$PGDATA/postgresql.conf" <<EOF

# ---- Hindi_Audio_Transcriptions test cluster ----------------------------
port = $PGPORT
listen_addresses = '127.0.0.1'
unix_socket_directories = '$PGROOT'

# Sized for a test instance sharing the box with the ASR workers: a modest
# slice, not the usual 25% of RAM.
shared_buffers = 4GB
effective_cache_size = 16GB
work_mem = 64MB
maintenance_work_mem = 2GB
max_wal_size = 4GB
checkpoint_completion_target = 0.9
random_page_cost = 1.1
effective_io_concurrency = 200
max_parallel_workers_per_gather = 4

log_min_duration_statement = 500
log_line_prefix = '%m [%p] '
EOF
  "$PGBIN/pg_ctl" -D "$PGDATA" -l "$LOG" start
  sleep 2
  "$PGBIN/createdb" -h "$PGROOT" -p "$PGPORT" -U "$PGUSER_" -E UTF8 "$PGDB"
  psql_ -v ON_ERROR_STOP=1 -f "$(dirname "$0")/../pg_schema.sql" >/dev/null
  echo "initialised. now load data:  python scripts/pg_migrate.py"
  ;;

start)
  running && { echo "already running on $PGPORT"; exit 0; }
  "$PGBIN/pg_ctl" -D "$PGDATA" -l "$LOG" start
  ;;

stop)
  running || { echo "not running"; exit 0; }
  "$PGBIN/pg_ctl" -D "$PGDATA" -m fast stop
  ;;

status)
  if running; then
    echo "UP    127.0.0.1:$PGPORT   data=$PGDATA"
    psql_ -X -A -t -c "select '      database  ' || pg_size_pretty(pg_database_size('$PGDB'))"
    psql_ -X -A -t -c "select '      segments  ' || to_char(count(*), 'FM999,999,999') from segments" 2>/dev/null || true
  else
    echo "DOWN  (start with: $0 start)   data=$PGDATA"
  fi
  ;;

psql)   shift; psql_ "$@" ;;

reset)
  running || { echo "start the cluster first" >&2; exit 1; }
  read -r -p "drop and recreate database '$PGDB'? [y/N] " a
  [ "$a" = y ] || { echo aborted; exit 1; }
  "$PGBIN/dropdb"   -h "$PGROOT" -p "$PGPORT" -U "$PGUSER_" --if-exists "$PGDB"
  "$PGBIN/createdb" -h "$PGROOT" -p "$PGPORT" -U "$PGUSER_" -E UTF8 "$PGDB"
  psql_ -v ON_ERROR_STOP=1 -f "$(dirname "$0")/../pg_schema.sql" >/dev/null
  echo "empty schema recreated. reload with: python scripts/pg_migrate.py"
  ;;

destroy)
  read -r -p "DELETE the whole cluster at $PGROOT? [y/N] " a
  [ "$a" = y ] || { echo aborted; exit 1; }
  running && "$PGBIN/pg_ctl" -D "$PGDATA" -m immediate stop || true
  rm -rf "$PGROOT"
  echo "gone. sqlite (transcriptions.db) is untouched."
  ;;

*) sed -n '2,20p' "$0"; exit 1 ;;
esac
