"""Run a card over stored history: it reads the bars, moves the clock and returns the result in memory.

A card with the fixed list loads its stocks once, for the whole period. A card that selects with `in_play`
watches different stocks every day, so it runs month by month: each month loads only the stocks selected
in it, and starts with the equity that the one before left.
"""

from collections.abc import Collection, Sequence
from datetime import date, datetime
from itertools import groupby
from pathlib import Path

import pandas as pd

from trading_desk.core.clock import NEW_YORK, SimulatedClock
from trading_desk.core.config import Trading, load_in_play_skip
from trading_desk.data import in_play
from trading_desk.data.history import load_opening, load_selected
from trading_desk.data.market_calendar import load_calendar
from trading_desk.engine.backtest import Backtest, BacktestResult
from trading_desk.engine.card import Card
from trading_desk.execution.simulator import BAR, PRICES, MinuteBars
from trading_desk.features.indicators import openings
from trading_desk.features.market_view import WARMUP_SESSIONS, MarketView
from trading_desk.slots import registry
from trading_desk.slots.base import Signal
from trading_desk.slots.selection.in_play import InPlay


def replay(
    card: Card,
    trading: Trading,
    sessions: Sequence[date],
    *,
    root: Path,
    bad_sessions: frozenset[tuple[str, date]],
    warmup_sessions: int = WARMUP_SESSIONS,
    signal: Signal | None = None,
    skip: Collection[date] | None = None,
) -> BacktestResult:
    """`sessions` come from `development_dates`. `signal` replaces the card's, only for a benchmark.

    `skip` are the days on which `in_play` selects nothing, by default those of config/in_play_skip.yaml.
    """
    clock = SimulatedClock(datetime.combine(sessions[0], datetime.min.time(), NEW_YORK))
    selection = registry.validate("selection", card.slots["selection"])
    if isinstance(selection, InPlay.Params):
        skip = load_in_play_skip() if skip is None else skip
        return _month_by_month(card, trading, sessions, root, bad_sessions, signal, skip, selection, clock)
    view = MarketView.load(
        root,
        trading.history,
        clock,
        list(trading.universe.base),
        bad_sessions,
        sessions[0],
        sessions[-1],
        warmup_sessions=warmup_sessions,
    )
    minutes = MinuteBars(root, trading.history)
    backtest = Backtest(card, trading, load_calendar(root), bad_sessions, minutes, signal)
    return backtest.run(clock, view, sessions)


class SelectedMinutes:
    """1-min bars of the stocks selected in one month, in real prices."""

    def __init__(self, bars: pd.DataFrame) -> None:
        real = bars[["symbol", "session", "ts"]].copy()
        for column in PRICES:
            real[column] = bars[column] * bars["split_factor"]
        self._days = dict(tuple(real.groupby(["symbol", "session"])))

    def inside(self, symbol: str, start: datetime) -> pd.DataFrame:
        day = self._days[symbol, start.date()]
        return day[(day["ts"] >= start) & (day["ts"] < start + BAR)].reset_index(drop=True)


def _month_by_month(
    card: Card,
    trading: Trading,
    sessions: Sequence[date],
    root: Path,
    bad_sessions: frozenset[tuple[str, date]],
    signal: Signal | None,
    skip: Collection[date],
    selection: InPlay.Params,
    clock: SimulatedClock,
) -> BacktestResult:
    calendar = load_calendar(root)
    result, equity = BacktestResult(), trading.account.initial_equity
    for month, days in groupby(sessions, key=lambda day: f"{day:%Y-%m}"):
        days = list(days)
        view, minutes = _load_month(
            root, trading, calendar, month, days, bad_sessions, skip, selection, clock
        )
        backtest = Backtest(card, trading, calendar, bad_sessions, minutes, signal)
        found = backtest.run(clock, view, days, equity)
        result.trades += found.trades
        result.decisions += found.decisions
        result.equity |= found.equity
        equity = found.equity[days[-1]]
    return result


def _load_month(
    root: Path,
    trading: Trading,
    calendar: pd.DataFrame,
    month: str,
    days: list[date],
    bad_sessions: frozenset[tuple[str, date]],
    skip: Collection[date],
    selection: InPlay.Params,
    clock: SimulatedClock,
) -> tuple[MarketView, SelectedMinutes]:
    """The view and the 1-min bars of the stocks selected on `days`. A missing bar file or stock stops it.

    There are no daily bars: 1B uses no price from earlier days, so the values that come from them
    (`atr14`, `sma50` and `prev_close`) are never known.
    """
    history = trading.history
    usable = in_play.month_sessions(calendar, history, month, skip)["session"].tolist()
    opening = load_opening(root, history, month)
    chosen = in_play.selected_by_day(opening, usable, selection)
    chosen = {day: symbols for day, symbols in chosen.items() if day in days}
    bars, minutes = (load_selected(root, history, month, timeframe) for timeframe in ("5min", "1min"))
    for name, stored, wanted in (
        ("5min", bars, in_play.with_history(chosen, usable)),
        ("1min", minutes, chosen),
    ):
        if missing := in_play.missing_bars(stored, wanted):
            raise RuntimeError(f"{month}: selected stocks with no {name} bars stored: {missing}")
    symbols = {symbol for selected in chosen.values() for symbol in selected}
    bars = bars[bars["symbol"].isin(symbols) & bars["session"].isin(usable)]
    no_daily = bars.iloc[:0].assign(period="day")
    view = MarketView(clock, bars, no_daily, calendar, days, bad_sessions, openings(opening, usable))
    return view, SelectedMinutes(minutes)
