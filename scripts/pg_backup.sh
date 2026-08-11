#!/usr/bin/env bash
# Nightly dump of the production Postgres database.
#
#   ./scripts/pg_backup.sh            take a backup now
#   ./scripts/pg_backup.sh --list     show what is on disk
#
# WHY THIS EXISTS. Under SQLite a backup was `cp transcriptions.db somewhere`,
# and that habit does not carry over: a Postgres data directory copied while
# the server is running is corrupt, not a backup. pg_dump takes a consistent
# snapshot from INSIDE a transaction, so it is safe with ingest writing.
#
# Custom format (-Fc), not plain SQL: it is compressed, and pg_restore can pull
# a single table out of it without replaying the whole 480k-segment archive.
#
# Runs over the unix socket, which pg_hba trusts, so no password is needed here
# and none is written to crontab.
set -euo pipefail

PGBIN=${PGBIN:-/usr/lib/postgresql/12/bin}
PGROOT=${PGROOT:-$HOME/pg_hindi_test}
PGPORT=${PGPORT:-5433}
PGDB=${PGDB:-transcriptions}
PGUSER_=${PGUSER_:-$(id -un)}
OUTDIR=${PG_BACKUP_DIR:-$HOME/pg_backups}
KEEP=${PG_BACKUP_KEEP:-7}

mkdir -p "$OUTDIR"

if [ "${1:-}" = "--list" ]; then
  echo "backups in $OUTDIR (keeping $KEEP):"
  ls -lh "$OUTDIR"/*.dump 2>/dev/null | awk '{print "  "$9"  "$5"  "$6" "$7" "$8}' \
    || echo "  none yet"
  exit 0
fi

"$PGBIN/pg_isready" -h "$PGROOT" -p "$PGPORT" -q || {
  echo "postgres is down — no backup taken" >&2; exit 1; }

STAMP=$(date +%Y%m%d_%H%M%S)
OUT="$OUTDIR/${PGDB}_${STAMP}.dump"

"$PGBIN/pg_dump" -h "$PGROOT" -p "$PGPORT" -U "$PGUSER_" -d "$PGDB" \
    -Fc --compress=6 -f "$OUT.partial"
# Rename only on success, so a dump killed halfway can never be mistaken for a
# good backup by the retention sweep below.
mv "$OUT.partial" "$OUT"
echo "$(date '+%F %T')  wrote $OUT ($(du -h "$OUT" | cut -f1))"

# Retention. Newest first, delete past $KEEP.
ls -1t "$OUTDIR"/*.dump 2>/dev/null | tail -n +$((KEEP + 1)) | while read -r old; do
  rm -f "$old"
  echo "$(date '+%F %T')  pruned $old"
done

# These live on the SAME disk as the database, which protects against a bad
# migration or a dropped table but NOT against losing the drive. Copy them off
# the box for that.
