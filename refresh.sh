#!/usr/bin/env bash
# Daily pipeline refresh script. Runs the full pipeline, then publishes the refreshed
# database to GitHub so the Streamlit Cloud deploy picks it up automatically.
#
# Triggered by a systemd --user timer (gold-forecast-refresh.timer), not plain cron --
# Persistent=true means it catches up on next login/wake if the laptop was asleep or off
# at the scheduled time, instead of silently skipping the day.
#
# Multi-machine safe: this script also runs manually/via its own timer on the office
# laptop. It always pulls the latest data and re-fetches prices (cheap), then checks
# whether the LATEST TRADING DAY now available already has a logged prediction
# (predicted_on in gold.live_predictions tracks MAX(silver.prices.date), not the
# wall-clock date -- they differ whenever today's close isn't in yet, e.g. mornings or
# weekends). If another machine already processed that trading day today, this run
# skips the expensive model-retraining steps and just publishes/no-ops, instead of
# redundantly retraining every model AND racing to git-push a conflicting binary
# database file. Pass --force to bypass the skip and refresh anyway.
#
# If both machines committed a database anyway (e.g. one was offline), the branches have
# diverged and git cannot merge a binary file itself. sync_with_remote() below merges
# them, combining the live prediction history of both copies via pipeline/merge_db.py.
# Anything it can't resolve fails the run and raises a desktop notification.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

DB=gold_forecast.duckdb
LOG_FILE="$SCRIPT_DIR/logs/refresh_$(date +%Y%m%d_%H%M%S).log"
mkdir -p "$SCRIPT_DIR/logs"

exec > >(tee -a "$LOG_FILE") 2>&1

on_exit() {
    local status=$?
    [ "$status" -eq 0 ] && return
    echo "=== Refresh FAILED (exit $status): $(date) ==="
    if command -v notify-send > /dev/null; then
        notify-send -u critical "Gold forecast refresh failed" "See $LOG_FILE" || true
    fi
}
trap on_exit EXIT

# Bring this branch up to date with its upstream, merging if both sides have new commits.
sync_with_remote() {
    if ! git fetch --quiet; then
        echo "[git] fetch failed (offline?) -- continuing with local database state."
        return 0
    fi
    if git merge-base --is-ancestor '@{u}' HEAD; then
        return 0
    fi

    # git is about to replace the database file. Fold any leftover write-ahead log into it
    # first (this fails if another process is writing), then commit anything uncommitted.
    python -c "import duckdb; duckdb.connect('$DB').close()"
    if [ -n "$(git status --porcelain -- "$DB")" ]; then
        git commit --quiet -m "Local data before sync: $(date +%Y-%m-%d)" -- "$DB"
    fi

    if git merge-base --is-ancestor HEAD '@{u}'; then
        git merge --ff-only --quiet '@{u}'
        return
    fi

    echo "[git] local and remote have diverged -- merging."
    if ! git merge --no-ff --no-commit --quiet '@{u}'; then
        if [ "$(git diff --name-only --diff-filter=U)" != "$DB" ]; then
            git merge --abort 2> /dev/null || true
            echo "[git] cannot merge automatically (more than the database conflicts). Resolve by hand."
            return 1
        fi
        local tmp
        tmp=$(mktemp -d)
        git show ":1:$DB" > "$tmp/base.duckdb"
        git show ":2:$DB" > "$tmp/ours.duckdb"
        git show ":3:$DB" > "$tmp/theirs.duckdb"
        if ! python pipeline/merge_db.py "$tmp/ours.duckdb" "$tmp/theirs.duckdb" "$tmp/merged.duckdb" \
                --base "$tmp/base.duckdb"; then
            git merge --abort
            rm -rf "$tmp"
            echo "[git] database merge failed. Resolve by hand."
            return 1
        fi
        cp "$tmp/merged.duckdb" "$DB"
        rm -rf "$tmp"
        git add "$DB"
    fi
    git commit --quiet -m "Merge remote data refresh: $(date +%Y-%m-%d)"
}

echo "=== Gold Forecast Refresh Started: $(date) ==="

source "$SCRIPT_DIR/venv/bin/activate"

echo "[1/10] Pulling latest data (in case another machine already refreshed today)..."
sync_with_remote

echo "[2/10] Collecting raw data..."
python pipeline/collect.py

echo "[3/10] Loading bronze layer..."
python pipeline/bronze.py

echo "[4/10] Building silver layer..."
python pipeline/silver.py

echo "[5/10] Checking whether the latest trading day already has predictions logged..."
ALREADY_DONE=$(python -c "
import duckdb
try:
    con = duckdb.connect('gold_forecast.duckdb', read_only=True)
    latest_trading_day = con.execute('SELECT MAX(date) FROM silver.prices').fetchone()[0]
    n = con.execute('SELECT COUNT(*) FROM gold.live_predictions WHERE predicted_on = ?', [latest_trading_day]).fetchone()[0]
    print(n)
except Exception:
    print(0)
")

if [ "${ALREADY_DONE:-0}" -gt 0 ] && [ "${1:-}" != "--force" ]; then
    echo "[skip] The latest trading day already has predictions logged (most likely from"
    echo "       another machine earlier today) -- skipping model retraining."
    echo "       Run './refresh.sh --force' to refresh again anyway."
else
    echo "[6/10] Building gold layer..."
    python pipeline/gold.py

    echo "[7/10] Generating forecasts..."
    python models/predict.py

    echo "[8/10] Reconciling live predictions + logging tomorrow's..."
    python models/track_predictions.py

    echo "[9/10] Backfilling any missed days (laptop asleep/off)..."
    python models/backfill_live_predictions.py
fi

echo "[10/10] Publishing updated data to GitHub..."
if [ -n "$(git status --porcelain -- "$DB")" ]; then
    git add "$DB"
    git commit -m "Automated daily data refresh: $(date +%Y-%m-%d)"
fi
# Checked separately from the commit above so an earlier failed push gets retried.
if [ "$(git rev-list --count '@{u}..HEAD')" -gt 0 ]; then
    if ! git push; then
        echo "[git] push rejected -- the other machine may have pushed meanwhile. Syncing and retrying once."
        sync_with_remote
        git push
    fi
    echo "[publish] Pushed updated data to GitHub -- Streamlit Cloud will auto-redeploy."
else
    echo "[publish] Nothing new to push."
fi

echo "=== Refresh Complete: $(date) ==="
