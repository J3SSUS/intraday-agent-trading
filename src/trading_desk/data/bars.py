"""Raw SIP bars from Alpaca: one Parquet file per timeframe, symbol and month.

Prices are stored as they traded, without adjusting for splits (see DECISIONS.md, E2).
A file records the last session it covers, so a finished month is never requested again.
"""

from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Literal

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from trading_desk.data.http import HttpClient
from trading_desk.data.market_calendar import TZ, finished_sessions
from trading_desk.data.store import write_table

URL = "https://data.alpaca.markets/v2/stocks/{symbol}/bars"
Timeframe = Literal["1min", "5min", "1day"]
API_TIMEFRAME: dict[str, str] = {"1min": "1Min", "5min": "5Min", "1day": "1Day"}
COLUMNS = {
    "t": "ts",
    "o": "open",
    "h": "high",
    "l": "low",
    "c": "close",
    "v": "volume",
    "n": "trade_count",
    "vw": "vwap",
}
SCHEMA = pa.schema(
    [
        ("ts", pa.timestamp("us", tz="UTC")),
        ("session", pa.date32()),
        ("period", pa.string()),  # premarket, regular or day
        *[(c, pa.float64()) for c in ("open", "high", "low", "close")],
        ("volume", pa.int64()),
        ("trade_count", pa.int64()),
        ("vwap", pa.float64()),
    ]
)


def bars_path(root: Path, timeframe: str, symbol: str, month: str) -> Path:
    return root / "bars" / timeframe / f"symbol={symbol}" / f"month={month}" / "bars.parquet"


def fetch_bars(client: HttpClient, symbol: str, timeframe: Timeframe, start: str, end: str) -> list[dict]:
    """Every page of bars between two ISO dates, both included."""
    params = {
        "timeframe": API_TIMEFRAME[timeframe],
        "start": pd.Timestamp(start, tz=TZ).isoformat(),
        "end": (pd.Timestamp(end, tz=TZ) + pd.DateOffset(days=1) - pd.Timedelta(seconds=1)).isoformat(),
        "feed": "sip",
        "adjustment": "raw",
        "limit": 10_000,
    }
    rows: list[dict] = []
    while True:
        page = client.get(URL.format(symbol=symbol), params).json()
        rows += page.get("bars") or []
        if not page.get("next_page_token"):
            return rows
        params = {**params, "page_token": page["next_page_token"]}


def label_bars(
    rows: list[dict], timeframe: Timeframe, sessions: pd.DataFrame
) -> tuple[pd.DataFrame, pd.Series]:
    """Add session and period, and drop the bars that nothing uses: after-hours, and 1-min pre-market.

    Also returns the dates of the bars that fall on a day with no session, or before 04:00. They
    are dropped too, but they are not expected, so the quality report counts them.
    Duplicates are kept for the report to find.
    """
    df = pd.DataFrame(rows, columns=list(COLUMNS)).rename(columns=COLUMNS)
    df["ts"] = pd.to_datetime(df["ts"], utc=True).astype("datetime64[us, UTC]")
    df["session"] = df["ts"].dt.tz_convert(TZ).dt.date
    df = df.merge(
        sessions[["session", "premarket_open", "open", "close"]],
        on="session",
        how="left",
        suffixes=("", "_at"),
    )
    off_calendar = df["close_at"].isna()
    if timeframe == "1day":
        df["period"] = "day"
        keep = ~off_calendar
    else:
        off_calendar |= df["ts"] < df["premarket_open"]
        df["period"] = (df["ts"] < df["open_at"]).map({True: "premarket", False: "regular"})
        keep = ~off_calendar & (df["ts"] < df["close_at"])
        if timeframe == "1min":
            keep &= df["period"] == "regular"
    kept = df.loc[keep, SCHEMA.names].sort_values("ts", kind="stable").reset_index(drop=True)
    return kept, df.loc[off_calendar, "session"]


def covered_through(path: Path) -> str | None:
    if not path.exists():
        return None
    return (pq.read_schema(path).metadata or {}).get(b"through", b"").decode() or None


def _tasks(
    root: Path, symbols: list[str], timeframe: Timeframe, last_by_month: dict[str, str]
) -> Iterator[tuple[str, list[str]]]:
    """Missing months grouped by symbol and year, to use fewer requests."""
    for symbol in symbols:
        by_year: dict[str, list[str]] = {}
        for month, last in last_by_month.items():
            if covered_through(bars_path(root, timeframe, symbol, month)) != last:
                by_year.setdefault(month[:4], []).append(month)
        for months in by_year.values():
            yield symbol, months


def download_bars(
    client: HttpClient,
    root: Path,
    calendar: pd.DataFrame,
    symbols: list[str],
    timeframe: Timeframe,
    since: str,
    until: str,
    now: datetime,
    workers: int = 4,
    log: Callable[[str], None] = print,
) -> int:
    """Download the months (YYYY-MM) that are missing or incomplete. Returns the files written."""
    sessions = finished_sessions(calendar, now)
    month_of = sessions["session"].map(lambda d: f"{d:%Y-%m}")
    sessions = sessions[(month_of >= since) & (month_of <= until)]
    last_by_month = {m: f"{d:%Y-%m-%d}" for m, d in sessions.groupby(month_of)["session"].max().items()}

    def run(task: tuple[str, list[str]]) -> int:
        symbol, months = task
        rows = fetch_bars(client, symbol, timeframe, f"{months[0]}-01", last_by_month[months[-1]])
        df, off_calendar = label_bars(rows, timeframe, sessions)
        got = df["session"].map(lambda d: f"{d:%Y-%m}")
        off_month = off_calendar.map(lambda d: f"{d:%Y-%m}")
        for month in months:
            part = df[got == month]
            if part.empty:
                raise RuntimeError(f"{symbol} {timeframe} {month}: Alpaca returned no bars")
            meta = {"through": last_by_month[month], "off_calendar": str(int((off_month == month).sum()))}
            table = pa.Table.from_pandas(part, schema=SCHEMA, preserve_index=False)
            write_table(table.replace_schema_metadata(meta), bars_path(root, timeframe, symbol, month))
        log(f"{symbol} {timeframe} {months[0]} to {months[-1]}: {len(df):,} bars")
        return len(months)

    with ThreadPoolExecutor(workers) as pool:
        return sum(pool.map(run, list(_tasks(root, symbols, timeframe, last_by_month))))
