"""The only way to read stored history. It refuses the locked period."""

from datetime import date, timedelta
from pathlib import Path
from typing import Literal

import duckdb
import pandas as pd
import yaml

from trading_desk.core.config import ROOT, History
from trading_desk.data.bars import Timeframe
from trading_desk.data.corporate_actions import add_reviewed_dividends, adjust_for_splits
from trading_desk.data.market_calendar import TZ, load_calendar, trading_sessions

DIVIDENDS_REVIEW = ROOT / "config" / "dividends_review.yaml"


class LockedPeriodError(RuntimeError):
    """Someone asked for dates reserved for the final evaluation."""


def development_dates(
    calendar: pd.DataFrame,
    history: History,
    start: date | None = None,
    end: date | None = None,
    *,
    final_evaluation: bool = False,
) -> list[date]:
    """Trading sessions from `start` to `end`, both included. By default, the whole development period.

    Asking for a date on or after `history.locked_from` is an error, not a shorter list, unless
    `final_evaluation` is set. Only the final evaluation (E12) may set it.
    """
    start = start or history.start
    end = end or history.locked_from - timedelta(days=1)
    if start > end:
        raise ValueError(f"start {start} is after end {end}")
    if start < history.start:
        raise ValueError(f"backtests start on {history.start}: use warmup_sessions to read earlier bars")
    if end >= history.locked_from and not final_evaluation:
        raise LockedPeriodError(
            f"{end} is locked: data from {history.locked_from} on is for the final evaluation"
        )
    sessions = trading_sessions(calendar)["session"]
    return sessions[(sessions >= start) & (sessions <= end)].tolist()


def load_bars(
    root: Path,
    history: History,
    symbols: list[str],
    timeframe: Timeframe,
    start: date | None = None,
    end: date | None = None,
    *,
    warmup_sessions: int = 0,
    final_evaluation: bool = False,
) -> pd.DataFrame:
    """Bars in New York time, in the share units of the last session requested.

    `warmup_sessions` adds earlier sessions, for indicators that need previous days.
    """
    calendar = load_calendar(root)
    dates = development_dates(calendar, history, start, end, final_evaluation=final_evaluation)
    if not dates:
        raise ValueError("no trading sessions in that range")
    earlier = trading_sessions(calendar)["session"]
    earlier = earlier[earlier < dates[0]].tolist()
    if warmup_sessions > len(earlier):
        raise ValueError(f"only {len(earlier)} sessions are stored before {dates[0]}")
    first = earlier[-warmup_sessions] if warmup_sessions else dates[0]
    with duckdb.connect() as db:
        db.execute(f"SET TimeZone = '{TZ}'")
        bars = db.execute(
            """
            SELECT symbol, * EXCLUDE (symbol, month)
            FROM read_parquet(?, hive_partitioning = true, hive_types_autocast = false)
            WHERE symbol IN (SELECT unnest(?)) AND session BETWEEN ? AND ?
              AND month BETWEEN ? AND ?
            ORDER BY symbol, ts
            """,
            [
                str(root / "bars" / timeframe / "*" / "*" / "bars.parquet"),
                symbols,
                first,
                dates[-1],
                f"{first:%Y-%m}",
                f"{dates[-1]:%Y-%m}",
            ],
        ).df()
    bars["session"] = pd.to_datetime(bars["session"]).dt.date
    missing = set(symbols) - set(bars["symbol"])
    if missing:
        raise ValueError(f"no bars stored for {sorted(missing)}")
    return adjust_for_splits(bars, pd.read_parquet(root / "splits.parquet"), as_of=dates[-1])


def load_vix(
    root: Path,
    history: History,
    start: date | None = None,
    end: date | None = None,
    *,
    final_evaluation: bool = False,
) -> pd.DataFrame:
    """Daily VIX. A day's close is only known after that day: a decision must use the previous row."""
    dates = development_dates(load_calendar(root), history, start, end, final_evaluation=final_evaluation)
    vix = pd.read_parquet(root / "vix.parquet")
    return vix[vix["date"].isin(dates)].reset_index(drop=True)


def load_dividends(
    root: Path,
    history: History,
    start: date | None = None,
    end: date | None = None,
    *,
    review: Path = DIVIDENDS_REVIEW,
    final_evaluation: bool = False,
) -> pd.DataFrame:
    """Cash dividends by ex-date, with the reviewed ones that Alpaca misses.

    `amount` is US$ per share as paid that day: it is not adjusted for later splits.
    """
    dates = development_dates(load_calendar(root), history, start, end, final_evaluation=final_evaluation)
    if not dates:
        raise ValueError("no trading sessions in that range")
    reviewed = yaml.safe_load(review.read_text(encoding="utf-8")) or []
    dividends = add_reviewed_dividends(pd.read_parquet(root / "dividends.parquet"), reviewed)
    return dividends[dividends["ex_date"].between(dates[0], dates[-1])].reset_index(drop=True)


def load_universe(
    root: Path, history: History, day: date, *, final_evaluation: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """What 1B knows before the open of `day`: the month's 500 stocks and their earlier daily bars.

    The bars are in the share units of `day`, and stop at the session before it.
    """
    development_dates(load_calendar(root), history, day, day, final_evaluation=final_evaluation)
    folder, month = root / "universe", f"{day:%Y-%m}"
    lists = pd.read_parquet(folder / "lists.parquet", filters=[("month", "==", month)])
    if lists.empty:
        raise ValueError(f"there is no list for {month}")
    bars = pd.read_parquet(folder / "daily" / f"{month}.parquet")
    bars = bars[bars["session"] < day].reset_index(drop=True)
    return lists, adjust_for_splits(bars, pd.read_parquet(folder / "splits.parquet"), as_of=day)


def load_universe_month(
    root: Path, history: History, month: str, *, final_evaluation: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A month's 500 stocks and their daily bars, from three months before to the end of `month`.

    Only for studies after the fact: it includes the month itself, which was not known when the list was
    made. The bars are in the share units of the month's last session.
    """
    first, last = pd.Period(month).start_time.date(), pd.Period(month).end_time.date()
    dates = development_dates(load_calendar(root), history, first, last, final_evaluation=final_evaluation)
    folder = root / "universe"
    lists = pd.read_parquet(folder / "lists.parquet", filters=[("month", "==", month)])
    if lists.empty:
        raise ValueError(f"there is no list for {month}")
    bars = pd.read_parquet(folder / "daily" / f"{month}.parquet")
    bars = bars[bars["session"] <= dates[-1]].reset_index(drop=True)
    splits = pd.read_parquet(folder / "splits.parquet", filters=[("symbol", "in", list(lists["symbol"]))])
    return lists, adjust_for_splits(bars, splits, as_of=dates[-1])


def load_opening(root: Path, history: History, month: str, *, final_evaluation: bool = False) -> pd.DataFrame:
    """Bars from 09:30 to 09:45 of a month's 500 stocks, with the 14 usable sessions before the month."""
    return _load_in_play(root, history, month, "opening", final_evaluation)


def load_selected(
    root: Path,
    history: History,
    month: str,
    timeframe: Literal["5min", "1min"],
    *,
    final_evaluation: bool = False,
) -> pd.DataFrame:
    """Regular-session bars of the stocks that 1B selected in a month.

    The 5-min bars include the 14 usable sessions before each selected day. The 1-min bars are only of
    the days on which the stock was selected.
    """
    return _load_in_play(root, history, month, timeframe, final_evaluation)


def _load_in_play(
    root: Path, history: History, month: str, folder: str, final_evaluation: bool
) -> pd.DataFrame:
    """In New York time and in the share units of the month's last session."""
    first, last = pd.Period(month).start_time.date(), pd.Period(month).end_time.date()
    dates = development_dates(load_calendar(root), history, first, last, final_evaluation=final_evaluation)
    bars = pd.read_parquet(root / "in_play" / folder / f"{month}.parquet")
    if bars["session"].max() > dates[-1]:
        raise ValueError(f"the {folder} bars of {month} go past its last session")
    bars["ts"] = bars["ts"].dt.tz_convert(TZ)
    symbols = bars["symbol"].unique().tolist()
    splits = pd.read_parquet(root / "universe" / "splits.parquet", filters=[("symbol", "in", symbols)])
    return adjust_for_splits(bars, splits, as_of=dates[-1])
