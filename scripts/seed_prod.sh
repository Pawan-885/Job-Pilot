#!/usr/bin/env bash
# Copy the locally built job index (rows + embeddings) into a remote Postgres (Neon/Supabase)
# without re-embedding. Usage:
#   PROD_DATABASE_URL='postgresql://USER:PASS@HOST/DB?sslmode=require' scripts/seed_prod.sh
set -euo pipefail
: "${PROD_DATABASE_URL:?set PROD_DATABASE_URL (libpq form, postgresql://...)}"
LOCAL_URL="${LOCAL_DATABASE_URL:-postgresql://jobpilot:jobpilot@localhost:5433/jobpilot}"

echo "1/3 migrating remote schema"
(cd backend && DATABASE_URL="${PROD_DATABASE_URL/postgresql:/postgresql+asyncpg:}" uv run alembic upgrade head)

echo "2/3 dumping local jobs (data only; search_tsv is a generated column and is recomputed)"
DUMP="$(mktemp -t jobs.XXXXXX).sql"
docker exec jobpilot-db pg_dump -U jobpilot -d jobpilot --data-only --table=jobs \
  --column-inserts --rows-per-insert=500 > "$DUMP"
echo "   $(du -h "$DUMP" | cut -f1) dump"

echo "3/3 loading into remote (HNSW index is maintained on insert)"
EXISTING=$(psql "$PROD_DATABASE_URL" -tAc "SELECT count(*) FROM jobs")
if [ "$EXISTING" != "0" ]; then
  # TRUNCATE ... CASCADE would also wipe users' saved jobs / interactions. Refuse by default;
  # for updates to a live index use `make refresh` against the remote DB instead.
  echo "Remote already has $EXISTING jobs. Refusing to overwrite (it would cascade to user data)."
  rm -f "$DUMP"
  exit 1
fi
psql "$PROD_DATABASE_URL" -v ON_ERROR_STOP=1 -q -f "$DUMP"
psql "$PROD_DATABASE_URL" -c "SELECT count(*) AS jobs, pg_size_pretty(pg_database_size(current_database())) AS db_size FROM jobs"
rm -f "$DUMP"
