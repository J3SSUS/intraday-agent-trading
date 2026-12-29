"""The only way for slots to read bars, indicators and levels.

Everything is computed once, when the view is built. Each value has the time from which it can be used,
and the view only returns what is usable at the clock's time.
"""

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import date, time
from pathlib import Path
from typing import Self

import numpy as np
import pandas as pd

from trading_desk.core.clock import Clock
from trading_desk.core.config import History
from trading_desk.data.history import development_dates, load_bars
from trading_desk.data.market_calendar import load_calendar
from trading_desk.features import indicators, levels
from trading_desk.features.indicators import Opening

WARMUP_SESSIONS = 100
OPENING_RANGES = (5, 15, 30)
# These continue from the previous day. Any other value belongs to one session.
CONTINUOUS = frozenset({"ema20_15m", "rsi14_5m"})
NAMES = frozenset(
    {
        *(f"or{n}_{side}" for n in OPENING_RANGES for side in ("high", "low")),
        *("vwap", "rel_volume", "rsi14_5m", "ema20_15m"),
        *("atr14", "sma50", "prev_close", "prev_high", "high_5d"),
        *("premarket_high", "premarket_bars"),
    }
)


@dataclass(frozen=True)
class _Series:
    usable_from: np.ndarray  # ns since 1970 in UTC, ascending
    sessions: np.ndarray
    values: np.ndarray


@dataclass(frozen=True)
class _Stock:
    bars: pd.DataFrame
    bar_start: np.ndarray  # same unit as _Series.usable_from
    bar_sessions: np.ndarray
    daily: pd.DataFrame
    daily_sessions: np.ndarray
    values: dict[str, _Series]


class MarketView:
    """What is known about each stock at the clock's time."""

    def __init__(
        self,
        clock: Clock,
        bars: pd.DataFrame,
        daily: pd.DataFrame,
        calendar: pd.DataFrame,
        sessions: Sequence[date],
        bad_sessions: Collection[tuple[str, date]],
        openings: pd.DataFrame | None = None,
    ) -> None:
        """`sessions` are the days that can be traded. Earlier bars are the warm-up.

        `openings` is the table of `indicators.openings`, only for a card that selects with it.
        """
        self._clock = clock
        self._sessions = frozenset(sessions)
        self._bad = frozenset(bad_sessions)
        bars = indicators.without_bad_sessions(bars, self._bad)
        daily = indicators.without_bad_sessions(daily, self._bad)
        self._stocks = {
            symbol: self._prepare(
                stock_bars,
                daily[daily["symbol"] == symbol],
                calendar,
                [day for day in sorted(self._sessions) if (symbol, day) not in self._bad],
            )
            for symbol, stock_bars in bars.groupby("symbol")
        }
        self._openings = None if openings is None else _openings_by_day(openings)

    @classmethod
    def load(
        cls,
        root: Path,
        history: History,
        clock: Clock,
        symbols: list[str],
        bad_sessions: Collection[tuple[str, date]],
        start: date | None = None,
        end: date | None = None,
        *,
        warmup_sessions: int = WARMUP_SESSIONS,
    ) -> Self:
        """Read the stored history from `start` to `end`, by default the whole development period.

        With a shorter warm-up, the indicators that need more history have no value at first.
        """
        calendar = load_calendar(root)
        bars, daily = (
            load_bars(root, history, symbols, timeframe, start, end, warmup_sessions=warmup_sessions)
            for timeframe in ("5min", "1day")
        )
        return cls(
            clock, bars, daily, calendar, development_dates(calendar, history, start, end), bad_sessions
        )

    def is_tradable(self, symbol: str) -> bool:
        """False on a session listed as unusable for this stock."""
        self._stock(symbol)
        return (symbol, self._today()) not in self._bad

    def value(self, symbol: str, name: str) -> float | None:
        """An indicator or level by name, or None if it is not known yet or cannot be computed."""
        if name not in NAMES:
            raise ValueError(f"unknown value {name!r}: choose one of {sorted(NAMES)}")
        series = self._stock(symbol).values[name]
        if not self.is_tradable(symbol):
            return None
        i = int(np.searchsorted(series.usable_from, self._now_ns(), side="right")) - 1
        if i < 0 or (name not in CONTINUOUS and series.sessions[i] != self._today()):
            return None
        found = series.values[i].item()
        return None if pd.isna(found) else found

    def bars(self, symbol: str, sessions: int = 1) -> pd.DataFrame:
        """Finished 5-min bars of today and, with `sessions` above 1, of the stock's previous days.

        Today's pre-market appears at 09:46, when the free plan has served all of it.
        """
        if sessions < 1:
            raise ValueError("sessions must be at least 1")
        stock, today = self._stock(symbol), self._today()
        end = int(np.searchsorted(stock.bar_start, self._now_ns() - indicators.BAR.value, side="right"))
        today_start = int(np.searchsorted(stock.bar_sessions, today))
        # Only for earlier days: sorting every earlier session on each call slowed backtests down.
        first = np.unique(stock.bar_sessions[:today_start])[-(sessions - 1) :][:1] if sessions > 1 else []
        start = int(np.searchsorted(stock.bar_sessions, first[0])) if len(first) else today_start
        found = stock.bars.iloc[start : max(start, end)]
        if self._clock.now().time() < time.fromisoformat(levels.PREMARKET_USABLE_FROM):
            found = found[(found["session"] != today) | (found["period"] != "premarket")]
        return found.reset_index(drop=True)

    def daily_bars(self, symbol: str) -> pd.DataFrame:
        """Daily bars of the stock's earlier days. Today's is never included: it holds the close."""
        stock = self._stock(symbol)
        return stock.daily.iloc[: int(np.searchsorted(stock.daily_sessions, self._today()))]

    def openings(self) -> tuple[Opening, ...]:
        """How unusual the opening volume of each stock is today, from 09:45 on. Before that, nothing.

        It covers the month's whole list, not only the stocks whose bars are loaded.
        """
        if self._openings is None:
            raise ValueError("this view was built without opening volumes")
        usable_from, found = self._openings.get(self._today(), (None, ()))
        return found if found and self._clock.now() >= usable_from else ()

    def _stock(self, symbol: str) -> _Stock:
        if symbol not in self._stocks:
            raise ValueError(f"{symbol} is not loaded")
        return self._stocks[symbol]

    def _today(self) -> date:
        today = self._clock.now().date()
        if today not in self._sessions:
            raise ValueError(f"the clock is at {today}, which is not a loaded session")
        return today

    def _now_ns(self) -> int:
        return pd.Timestamp(self._clock.now()).as_unit("ns").value

    @staticmethod
    def _prepare(
        bars: pd.DataFrame, daily: pd.DataFrame, calendar: pd.DataFrame, sessions: list[date]
    ) -> _Stock:
        bars = bars.sort_values("ts").reset_index(drop=True)
        daily = indicators.daily_bars(daily)
        values = {}
        for table in compute(bars, daily, calendar, sessions):
            for name in table.columns.difference(["session", "usable_from"]):
                values[name] = _Series(
                    _ns(table["usable_from"]), table["session"].to_numpy(), table[name].to_numpy()
                )
        return _Stock(
            bars,
            _ns(bars["ts"]),
            bars["session"].to_numpy(),
            daily,
            daily["session"].to_numpy(),
            values,
        )


def compute(
    bars: pd.DataFrame, daily: pd.DataFrame, calendar: pd.DataFrame, sessions: list[date]
) -> list[pd.DataFrame]:
    """Every indicator and level of one stock, each table with `session` and `usable_from`."""
    return [
        *(indicators.opening_range(bars, minutes) for minutes in OPENING_RANGES),
        indicators.vwap(bars),
        indicators.relative_volume(bars, calendar, sessions),
        indicators.ema_15m(bars),
        indicators.rsi_5m(bars),
        indicators.atr(daily, sessions),
        indicators.sma(daily, sessions),
        levels.previous_close(daily, sessions),
        levels.previous_highs(bars, sessions),
        levels.premarket_high(bars, sessions),
    ]


def _openings_by_day(table: pd.DataFrame) -> dict[date, tuple[pd.Timestamp, tuple[Opening, ...]]]:
    """For each session, when its values can be used and one `Opening` per stock."""
    days = {}
    for day, rows in table.groupby("session"):
        stocks = zip(rows["symbol"], rows["rel_volume"], rows["last_price"], strict=True)
        days[day] = (rows["usable_from"].max(), tuple(Opening(*stock) for stock in stocks))
    return days


def _ns(times: pd.Series) -> np.ndarray:
    return times.dt.tz_convert("UTC").dt.as_unit("ns").astype("int64").to_numpy()
