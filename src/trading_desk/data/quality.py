"""Missing, duplicated and out-of-session bars, by symbol and year.

It reads only the time of each bar, never prices or volume, so it can cover the locked period.
"""

from datetime import datetime
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow.parquet as pq

from trading_desk.data.bars import Timeframe
from trading_desk.data.market_calendar import finished_sessions

# One row per bar that should exist. Early closes and daylight saving come from the calendar.
_GRID = {
    "1min": """
        SELECT session, 'regular' AS period,
               unnest(generate_series(open, close - INTERVAL 1 MINUTE, INTERVAL 1 MINUTE)) AS slot
        FROM sessions""",
    "5min": """
        SELECT session, 'premarket' AS period,
               unnest(generate_series(premarket_open, open - INTERVAL 5 MINUTE, INTERVAL 5 MINUTE)) AS slot
        FROM sessions
        UNION ALL
        SELECT session, 'regular',
               unnest(generate_series(open, close - INTERVAL 5 MINUTE, INTERVAL 5 MINUTE))
        FROM sessions""",
    "1day": "SELECT session, 'day' AS period, session AS slot FROM sessions",
}


def check_bars(
    root: Path, calendar: pd.DataFrame, symbols: list[str], timeframe: Timeframe, now: datetime
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (totals by symbol, year and period; missing bars by symbol, session and period)."""
    sessions = finished_sessions(calendar, now)  # noqa: F841 (DuckDB reads it by name)
    wanted = pd.DataFrame({"symbol": symbols})  # noqa: F841
    files = str(root / "bars" / timeframe / "*" / "*" / "bars.parquet")
    slot = "session" if timeframe == "1day" else "ts"
    with duckdb.connect() as db:
        db.execute("SET TimeZone = 'America/New_York'")
        db.execute(
            f"""
            CREATE TEMP TABLE stored AS
            SELECT symbol, session, period, {slot} AS slot, count(*) AS copies
            FROM read_parquet(?, hive_partitioning = true, hive_types_autocast = false)
            WHERE symbol IN (SELECT symbol FROM wanted)
            GROUP BY ALL""",
            [files],
        )
        db.execute(
            f"CREATE TEMP TABLE expected AS SELECT symbol, g.* FROM wanted CROSS JOIN ({_GRID[timeframe]}) g"
        )
        totals = db.execute(
            """
            SELECT coalesce(e.symbol, s.symbol) AS symbol,
                   year(coalesce(e.session, s.session))::INT AS year,
                   coalesce(e.period, s.period) AS period,
                   count(e.slot)::INT AS expected,
                   count(*) FILTER (e.slot IS NOT NULL AND s.slot IS NULL)::INT AS missing,
                   coalesce(sum(s.copies - 1), 0)::INT AS duplicated,
                   coalesce(sum(s.copies) FILTER (e.slot IS NULL), 0)::INT AS out_of_session
            FROM expected e FULL JOIN stored s USING (symbol, session, period, slot)
            GROUP BY ALL ORDER BY ALL"""
        ).df()
        gaps = db.execute(
            """
            SELECT e.symbol, e.session, e.period, count(*)::INT AS missing,
                   count(*) = any_value(n.size) AS whole_session
            FROM expected e
            ANTI JOIN stored s USING (symbol, session, period, slot)
            JOIN (SELECT symbol, session, period, count(*) AS size FROM expected GROUP BY ALL) n
              ON (n.symbol, n.session, n.period) = (e.symbol, e.session, e.period)
            GROUP BY ALL ORDER BY e.session, e.symbol, e.period"""
        ).df()
    totals["missing_pct"] = (100 * totals["missing"] / totals["expected"]).round(3)
    return totals, gaps


def off_calendar_bars(root: Path, symbols: list[str], timeframe: Timeframe) -> pd.DataFrame:
    """Bars Alpaca sent for days with no session or before 04:00. They were counted, not stored."""
    rows = []
    for symbol in symbols:
        for path in sorted((root / "bars" / timeframe / f"symbol={symbol}").glob("month=*/bars.parquet")):
            n = int(pq.read_schema(path).metadata[b"off_calendar"])
            if n:
                rows.append((symbol, path.parent.name.removeprefix("month="), n))
    return pd.DataFrame(rows, columns=["symbol", "month", "bars"])
