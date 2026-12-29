"""The bars that 1B needs: one Parquet file per month, only for the development period.

Prices are stored as they traded, under the symbol each company had when the month's list was made.
A file records what it covers, so a finished month is never requested again.
"""

from collections.abc import Callable, Collection
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from trading_desk.core.config import History
from trading_desk.data.bars import API_TIMEFRAME, COLUMNS, SCHEMA, Timeframe
from trading_desk.data.history import development_dates
from trading_desk.data.http import HttpClient
from trading_desk.data.market_calendar import trading_sessions
from trading_desk.data.store import write_table

URL = "https://data.alpaca.markets/v2/stocks/bars"
OPENING_MINUTES = 15
LOOKBACK_SESSIONS = 14
IN_PLAY_SCHEMA = pa.schema([("symbol", pa.string()), *SCHEMA])


def opening_path(root: Path, month: str) -> Path:
    return root / "in_play" / "opening" / f"{month}.parquet"


def fetch_session(
    client: HttpClient,
    symbols: Collection[str],
    timeframe: Timeframe,
    session: date,
    start: pd.Timestamp,
    end: pd.Timestamp,
    asof: date,
) -> pd.DataFrame:
    """Raw SIP bars of one session, from `start` up to but not including `end`.

    `asof` is the day the symbols belong to. Alpaca ignores a symbol that has no bars.
    """
    params = {
        "symbols": ",".join(sorted(symbols)),
        "timeframe": API_TIMEFRAME[timeframe],
        "start": start.isoformat(),
        "end": (end - pd.Timedelta(seconds=1)).isoformat(),  # Alpaca includes a bar that starts at `end`
        "feed": "sip",
        "adjustment": "raw",
        "limit": 10_000,
        "asof": asof.isoformat(),
    }
    rows: list[dict] = []
    while True:
        page = client.get(URL, params).json()
        for symbol, bars in (page.get("bars") or {}).items():
            rows += [{"symbol": symbol, **bar} for bar in bars]
        if not page.get("next_page_token"):
            break
        params = {**params, "page_token": page["next_page_token"]}
    df = pd.DataFrame(rows, columns=["symbol", *COLUMNS]).rename(columns=COLUMNS)
    df["ts"] = pd.to_datetime(df["ts"], utc=True).astype("datetime64[us, UTC]")
    return df.assign(session=session, period="regular")[IN_PLAY_SCHEMA.names]


def month_sessions(
    calendar: pd.DataFrame, history: History, month: str, skip: Collection[date]
) -> pd.DataFrame:
    """The usable sessions of a month, and the 14 before it. A locked month is an error."""
    period = pd.Period(month)
    days = development_dates(calendar, history, period.start_time.date(), period.end_time.date())
    sessions = trading_sessions(calendar)
    usable = sessions[(sessions["session"] <= days[-1]) & ~sessions["session"].isin(skip)]
    before = usable[usable["session"] < days[0]].tail(LOOKBACK_SESSIONS)
    if len(before) < LOOKBACK_SESSIONS:
        raise ValueError(f"{month}: only {len(before)} usable sessions before it")
    return pd.concat([before, usable[usable["session"] >= days[0]]], ignore_index=True)


def development_months(calendar: pd.DataFrame, history: History) -> list[str]:
    return sorted({f"{day:%Y-%m}" for day in development_dates(calendar, history)})


def download_opening(
    client: HttpClient,
    root: Path,
    calendar: pd.DataFrame,
    history: History,
    lists: pd.DataFrame,
    first_days: list[tuple[str, date]],
    skip: Collection[date],
    months: list[str] | None = None,
    workers: int = 4,
    log: Callable[[str], None] = print,
) -> int:
    """5-min bars from 09:30 to 09:45 of each month's list. Returns the files written.

    `first_days` are the symbols that belonged to another company before that day, as in the daily bars.
    """
    months = development_months(calendar, history) if months is None else months
    # Every month is checked before the first request, so a locked one downloads nothing.
    sessions = {month: month_sessions(calendar, history, month, skip) for month in months}
    all_sessions = trading_sessions(calendar)["session"]
    written = 0
    for month, days in sessions.items():
        symbols = sorted(lists.loc[lists["month"] == month, "symbol"])
        if not symbols:
            raise ValueError(f"there is no list for {month}")
        covers = {
            "first": str(days["session"].iloc[0]),
            "through": str(days["session"].iloc[-1]),
            "symbols": ",".join(symbols),
        }
        path = opening_path(root, month)
        if _covers(path) == covers:
            continue
        chosen_on = all_sessions[all_sessions < pd.Period(month).start_time.date()].iloc[-1]

        def fetch(day, symbols=symbols, chosen_on=chosen_on) -> pd.DataFrame:
            end = day.open + pd.Timedelta(minutes=OPENING_MINUTES)
            bars = fetch_session(client, symbols, "5min", day.session, day.open, end, chosen_on)
            if bars.empty:
                raise RuntimeError(f"{day.session}: Alpaca returned no opening bars")
            return bars

        with ThreadPoolExecutor(workers) as pool:
            df = pd.concat(pool.map(fetch, days.itertuples()), ignore_index=True)
        for symbol, first_day in first_days:
            df = df[(df["symbol"] != symbol) | (df["session"] >= first_day)]
        _write(df, path, covers)
        written += 1
        log(f"{month} opening: {len(df):,} bars of {df['symbol'].nunique()} stocks")
    return written


def _covers(path: Path) -> dict[str, str] | None:
    if not path.exists():
        return None
    return {k.decode(): v.decode() for k, v in (pq.read_schema(path).metadata or {}).items()}


def _write(df: pd.DataFrame, path: Path, covers: dict[str, str]) -> None:
    df = df.sort_values(["symbol", "ts"], kind="stable")
    table = pa.Table.from_pandas(df, schema=IN_PLAY_SCHEMA, preserve_index=False)
    write_table(table.replace_schema_metadata(covers), path)
