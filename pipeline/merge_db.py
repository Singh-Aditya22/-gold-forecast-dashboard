"""
Combine two diverged copies of gold_forecast.duckdb without losing live track record.

The database is one binary file, so git cannot merge it when two machines have each
committed their own copy. Almost everything in it is rebuilt from source on every
refresh; gold.live_predictions is the exception -- it only ever accumulates, and a row
dropped here cannot be recreated.

- The output starts as whichever copy has the newer price data (a tie goes to `theirs`,
  the already-published one).
- gold.live_predictions becomes the union of both, one row per
  (instrument, model_name, predicted_for). If both logged the same key, the row made
  earlier (smaller predicted_on) wins; a tie goes to `theirs`.
- gold.model_scores only changes when evaluate.py is run by hand, so with --base the
  side that actually changed it wins.

Used by refresh.sh. Manual use:
    python pipeline/merge_db.py OURS THEIRS OUT [--base MERGE_BASE_DB]
"""

import argparse
import shutil

import duckdb

KEY = "instrument, model_name, predicted_for"


def _latest_price_date(path: str):
    con = duckdb.connect(path, read_only=True)
    latest = con.execute("SELECT MAX(date) FROM silver.prices").fetchone()[0]
    con.close()
    return latest


def _table_differs(con, table: str, a: str, b: str) -> bool:
    return con.execute(f"""
        SELECT COUNT(*) FROM (
            (SELECT * FROM {a}.{table} EXCEPT ALL SELECT * FROM {b}.{table})
            UNION ALL
            (SELECT * FROM {b}.{table} EXCEPT ALL SELECT * FROM {a}.{table})
        )
    """).fetchone()[0] > 0


def merge(ours: str, theirs: str, out: str, base: str | None = None) -> None:
    newer_is_ours = _latest_price_date(ours) > _latest_price_date(theirs)
    shutil.copyfile(ours if newer_is_ours else theirs, out)

    con = duckdb.connect(out)
    con.execute(f"ATTACH '{ours}' AS ours (READ_ONLY)")
    con.execute(f"ATTACH '{theirs}' AS theirs (READ_ONLY)")

    con.execute(f"""
        CREATE TEMP TABLE merged AS
        WITH both_sides AS (
            SELECT *, 0 AS side FROM theirs.gold.live_predictions
            UNION ALL
            SELECT *, 1 AS side FROM ours.gold.live_predictions
        ),
        ranked AS (
            SELECT *,
                ROW_NUMBER() OVER (PARTITION BY {KEY} ORDER BY predicted_on, side) AS rn,
                MAX(actual_price) OVER (PARTITION BY {KEY}) AS other_actual
            FROM both_sides
        )
        SELECT instrument, model_name, predicted_on, predicted_for, predicted_price,
            COALESCE(actual_price, other_actual) AS actual_price,
            CASE WHEN actual_price IS NULL THEN ABS(other_actual - predicted_price)
                 ELSE abs_error END AS abs_error,
            CASE WHEN actual_price IS NULL THEN ABS(other_actual - predicted_price) / other_actual * 100
                 ELSE pct_error END AS pct_error
        FROM ranked WHERE rn = 1
    """)

    con.execute("BEGIN")
    con.execute("DELETE FROM gold.live_predictions")
    con.execute(f"INSERT INTO gold.live_predictions SELECT * FROM merged ORDER BY predicted_for, instrument, model_name")
    # Rows still open on both sides may have an actual in the newer price data.
    con.execute("""
        UPDATE gold.live_predictions lp
        SET actual_price = sp.close_inr,
            abs_error = ABS(sp.close_inr - lp.predicted_price),
            pct_error = ABS(sp.close_inr - lp.predicted_price) / sp.close_inr * 100
        FROM silver.prices sp
        WHERE lp.actual_price IS NULL
          AND sp.instrument = lp.instrument
          AND sp.date = lp.predicted_for
    """)

    for side in ("ours", "theirs"):
        lost = con.execute(f"""
            SELECT COUNT(*) FROM (SELECT DISTINCT {KEY} FROM {side}.gold.live_predictions) s
            ANTI JOIN gold.live_predictions m USING ({KEY})
        """).fetchone()[0]
        if lost:
            raise RuntimeError(f"merge would drop {lost} prediction(s) from {side}")
    con.execute("COMMIT")

    if base:
        con.execute(f"ATTACH '{base}' AS base (READ_ONLY)")
        winner = "ours" if _table_differs(con, "gold.model_scores", "ours", "base") else "theirs"
        con.execute(f"CREATE OR REPLACE TABLE gold.model_scores AS SELECT * FROM {winner}.gold.model_scores")

    counts = [con.execute(f"SELECT COUNT(*) FROM {t}.live_predictions").fetchone()[0]
              for t in ("ours.gold", "theirs.gold", "gold")]
    con.close()
    print(f"[merge] live_predictions: ours={counts[0]} theirs={counts[1]} -> merged={counts[2]} "
          f"(other tables from {'ours' if newer_is_ours else 'theirs'})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ours")
    parser.add_argument("theirs")
    parser.add_argument("out")
    parser.add_argument("--base")
    args = parser.parse_args()
    merge(args.ours, args.theirs, args.out, args.base)
