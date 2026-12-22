"""Run a card over stored history: it reads the bars, moves the clock and returns the result in memory."""

from collections.abc import Sequence
from datetime import date, datetime
from pathlib import Path

from trading_desk.core.clock import NEW_YORK, SimulatedClock
from trading_desk.core.config import Trading
from trading_desk.data.market_calendar import load_calendar
from trading_desk.engine.backtest import Backtest, BacktestResult
from trading_desk.engine.card import Card
from trading_desk.execution.simulator import MinuteBars
from trading_desk.features.market_view import WARMUP_SESSIONS, MarketView
from trading_desk.slots.base import Signal


def replay(
    card: Card,
    trading: Trading,
    sessions: Sequence[date],
    *,
    root: Path,
    bad_sessions: frozenset[tuple[str, date]],
    warmup_sessions: int = WARMUP_SESSIONS,
    signal: Signal | None = None,
) -> BacktestResult:
    """`sessions` come from `development_dates`. `signal` replaces the card's, only for a benchmark."""
    clock = SimulatedClock(datetime.combine(sessions[0], datetime.min.time(), NEW_YORK))
    # V0's selection is the fixed list of base stocks. A dynamic selection (1B) will need its own list here.
    symbols = list(trading.universe.base)
    view = MarketView.load(
        root,
        trading.history,
        clock,
        symbols,
        bad_sessions,
        sessions[0],
        sessions[-1],
        warmup_sessions=warmup_sessions,
    )
    minutes = MinuteBars(root, trading.history)
    backtest = Backtest(card, trading, load_calendar(root), bad_sessions, minutes, signal)
    return backtest.run(clock, view, sessions)
