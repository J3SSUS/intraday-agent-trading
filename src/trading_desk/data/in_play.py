"""The bars that 1B needs: one Parquet file per month, only for the development period.

It takes two steps. The opening bars of the 500 stocks decide which ones are selected each day, with the
same function as the backtest. Then only the bars of the selected stocks are downloaded.

Prices are stored as they traded, under the symbol each company had when the month's list was made.
A file records what it covers, so a finished month is never requested again.
"""

import hashlib
from collections.abc import Callable, Collection, Mapping
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from trading_desk.core.config import History
from trading_desk.data.bars import API_TIMEFRAME, COLUMNS, SCHEMA, Timeframe
from trading_desk.data.history import development_dates, load_opening
from trading_desk.data.http import HttpClient
from trading_desk.data.market_calendar import trading_sessions
from trading_desk.data.store import write_table
from trading_desk.features.indicators import Opening, openings
from trading_desk.slots.selection.in_play import InPlay, select

URL = "https://data.alpaca.markets/v2/stocks/bars"
OPENING_MINUTES = 15
LOOKBACK_SESSIONS = 14
IN_PLAY_SCHEMA = pa.schema([("symbol", pa.string()), *SCHEMA])


def opening_path(root: Path, month: str) -> Path:
    return root / "in_play" / "opening" / f"{month}.parquet"


def selected_path(root: Path, timeframe: Timeframe, month: str) -> Path:
    return root / "in_play" / timeframe / f"{month}.parquet"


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
        until_0945 = days.assign(close=days["open"] + pd.Timedelta(minutes=OPENING_MINUTES))
        wanted = dict.fromkeys(days["session"], symbols)
        df = _fetch_days(client, until_0945, wanted, "5min", _chosen_on(calendar, month), workers)
        silent = sorted(set(days["session"]) - set(df["session"]))
        if silent:
            raise RuntimeError(f"Alpaca returned no opening bars on {', '.join(map(str, silent))}")
        for symbol, first_day in first_days:
            df = df[(df["symbol"] != symbol) | (df["session"] >= first_day)]
        _write(df, path, covers)
        written += 1
        log(f"{month} opening: {len(df):,} bars of {df['symbol'].nunique()} stocks")
    return written


def selected_by_day(
    opening: pd.DataFrame, sessions: list[date], params: InPlay.Params | None = None
) -> dict[date, tuple[str, ...]]:
    """What 1B selects each day of a month. The first 14 `sessions` only serve as history."""
    found = openings(opening, sessions, OPENING_MINUTES, LOOKBACK_SESSIONS)
    params = params or InPlay.Params()
    chosen = dict.fromkeys(sessions[LOOKBACK_SESSIONS:], ())
    for day, rows in found.groupby("session"):
        stocks = zip(rows["symbol"], rows["rel_volume"], rows["last_price"], strict=True)
        chosen[day] = select([Opening(*stock) for stock in stocks], params)
    return chosen


def with_history(chosen: Mapping[date, Collection[str]], sessions: list[date]) -> dict[date, set[str]]:
    """The stocks whose 5-min bars are needed on each session: selected that day or in the 14 after it."""
    needed: dict[date, set[str]] = {}
    for i, day in enumerate(sessions[LOOKBACK_SESSIONS:]):
        for earlier in sessions[i : i + LOOKBACK_SESSIONS + 1]:
            needed.setdefault(earlier, set()).update(chosen.get(day, ()))
    return needed


def missing_bars(bars: pd.DataFrame, wanted: Mapping[date, Collection[str]]) -> str:
    """The wanted stocks and sessions that have no bar, as text. Empty if there are none."""
    stored = set(zip(bars["symbol"], bars["session"], strict=True))
    missing = sorted({(symbol, day) for day, symbols in wanted.items() for symbol in symbols} - stored)
    return ", ".join(f"{symbol} {day}" for symbol, day in missing)


def download_selected(
    client: HttpClient,
    root: Path,
    calendar: pd.DataFrame,
    history: History,
    skip: Collection[date],
    months: list[str] | None = None,
    workers: int = 4,
    log: Callable[[str], None] = print,
) -> int:
    """Regular-session bars of the selected stocks, from the stored opening bars. Returns the files written.

    5-min bars of each selected day and the 14 usable sessions before it, and 1-min bars of that day.
    """
    months = development_months(calendar, history) if months is None else months
    sessions = {month: month_sessions(calendar, history, month, skip) for month in months}
    written = 0
    for month, days in sessions.items():
        dates = days["session"].tolist()
        chosen = selected_by_day(load_opening(root, history, month), dates)
        if not any(chosen.values()):
            raise RuntimeError(f"{month}: no stock was selected")
        # Only a fingerprint of the selection is kept, to notice that the rule or the bars changed.
        text = ";".join(f"{day}:{','.join(symbols)}" for day, symbols in chosen.items())
        covers = {
            "first": str(dates[0]),
            "through": str(dates[-1]),
            "selection": hashlib.sha256(text.encode()).hexdigest(),
        }
        for timeframe, wanted in (("5min", with_history(chosen, dates)), ("1min", chosen)):
            path = selected_path(root, timeframe, month)
            if _covers(path) == covers:
                continue
            df = _fetch_days(client, days, wanted, timeframe, _chosen_on(calendar, month), workers)
            if missing := missing_bars(df, wanted):
                raise RuntimeError(f"{month}: no {timeframe} bars for {missing}")
            _write(df, path, covers)
            written += 1
            log(f"{month} {timeframe}: {len(df):,} bars of {df['symbol'].nunique()} stocks")
    return written


def _chosen_on(calendar: pd.DataFrame, month: str) -> date:
    """The day the month's list was made: the last session before the month."""
    sessions = trading_sessions(calendar)["session"]
    return sessions[sessions < pd.Period(month).start_time.date()].iloc[-1]


def _fetch_days(
    client: HttpClient,
    days: pd.DataFrame,
    wanted: Mapping[date, Collection[str]],
    timeframe: Timeframe,
    asof: date,
    workers: int,
) -> pd.DataFrame:
    """The bars of the `wanted` symbols of each session, from its open to its close."""

    def fetch(day) -> pd.DataFrame:
        return fetch_session(client, wanted[day.session], timeframe, day.session, day.open, day.close, asof)

    with ThreadPoolExecutor(workers) as pool:
        found = pool.map(fetch, [day for day in days.itertuples() if wanted.get(day.session)])
        return pd.concat(found, ignore_index=True)


def _covers(path: Path) -> dict[str, str] | None:
    if not path.exists():
        return None
    return {k.decode(): v.decode() for k, v in (pq.read_schema(path).metadata or {}).items()}


def _write(df: pd.DataFrame, path: Path, covers: dict[str, str]) -> None:
    df = df.sort_values(["symbol", "ts"], kind="stable")
    table = pa.Table.from_pandas(df, schema=IN_PLAY_SCHEMA, preserve_index=False)
    write_table(table.replace_schema_metadata(covers), path)
