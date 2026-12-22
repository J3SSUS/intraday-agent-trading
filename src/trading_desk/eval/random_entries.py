"""Random entries: the benchmark that says whether V0's reason to buy is worth anything.

Each stock fires on as many sessions as in V0, drawn at random. The time of the signal and its stop
distance are copied together from a random V0 signal. Everything is drawn before the run starts, so
the signal never looks at whether the price is rising. Exit, sizing, queue, risk engine and simulator
are V0's own.

It is not in the slot registry on purpose: it is a benchmark, and no card may use it.
"""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, time
from pathlib import Path

import numpy as np
import pandas as pd

from trading_desk.core.config import History
from trading_desk.data.history import load_bars
from trading_desk.data.runs import StoredRun
from trading_desk.features.indicators import BAR, opening_range
from trading_desk.features.market_view import MarketView
from trading_desk.slots.base import SignalOut

RANGE_MINUTES = 15  # V0's


@dataclass(frozen=True)
class Mark:
    """What is copied from one V0 signal."""

    time: time  # New York time of the signal
    stop_widths: float  # (reference price - stop) / width of the 15-min range
    short_session: bool


@dataclass(frozen=True)
class RandomPlan:
    """Every entry of one seed, drawn before the run starts."""

    seed: int
    entries: Mapping[tuple[str, date], Mark]


class RandomSignal:
    """The signal of a plan. It reads the last close and today's range, only to place the stop."""

    def __init__(self, plan: RandomPlan) -> None:
        self._entries = plan.entries

    def check(self, view: MarketView, symbol: str) -> SignalOut | None:
        bars = view.bars(symbol)
        if bars.empty:
            return None
        last = bars.iloc[-1]
        mark = self._entries.get((symbol, last["session"]))
        # With no bar at the mark's time, the last bar is an earlier one and nothing fires.
        if mark is None or last["period"] != "regular" or (last["ts"] + BAR).time() != mark.time:
            return None
        high = view.value(symbol, f"or{RANGE_MINUTES}_high")
        low = view.value(symbol, f"or{RANGE_MINUTES}_low")
        if high is None or low is None or not high > low:
            return None
        close = float(last["close"])
        return SignalOut(symbol, close, close - mark.stop_widths * (high - low))


def load_marks(root: Path, history: History, run: StoredRun, short_sessions: Collection[date]) -> list[Mark]:
    """The marks of a stored V0 run. Its bars are read again only to know the width of each range."""
    symbols = sorted(set(run.decisions["symbol"]))
    bars = load_bars(root, history, symbols, "5min", run.start, run.end)
    return marks(run.decisions, range_widths(bars), short_sessions)


def range_widths(bars: pd.DataFrame) -> pd.Series:
    """Width of the 15-min range by (symbol, session), in the same share units as the bars."""
    tables = []
    for symbol, stock in bars.groupby("symbol"):
        found = opening_range(stock, RANGE_MINUTES)
        width = found[f"or{RANGE_MINUTES}_high"] - found[f"or{RANGE_MINUTES}_low"]
        tables.append(pd.DataFrame({"symbol": symbol, "session": found["session"], "width": width}))
    return pd.concat(tables).set_index(["symbol", "session"])["width"]


def marks(decisions: pd.DataFrame, widths: pd.Series, short_sessions: Collection[date]) -> list[Mark]:
    """One mark per V0 signal, whatever became of it."""
    found = []
    for row in decisions.itertuples():
        width = widths.get((row.symbol, row.session), np.nan)
        stop_widths = (row.reference_price - row.reference_stop) / width if width > 0 else np.nan
        if not stop_widths > 0:
            raise ValueError(
                f"{row.symbol} {row.session}: a V0 signal with no range, or a stop above its price"
            )
        found.append(Mark(row.time.time(), float(stop_widths), row.session in short_sessions))
    return found


def draw_plan(
    seed: int,
    decisions: pd.DataFrame,
    marks: Sequence[Mark],
    sessions: Sequence[date],
    short_sessions: Collection[date],
) -> RandomPlan:
    """Draw the sessions of each stock, as many as V0 had signals, and a mark for each one."""
    rng = np.random.default_rng(seed)
    pools = {short: [m for m in marks if m.short_session == short] for short in (False, True)}
    per_stock = decisions.groupby("symbol")["session"].nunique()
    entries = {}
    for symbol in sorted(per_stock.index):
        for i in sorted(rng.choice(len(sessions), size=per_stock[symbol], replace=False)):
            session = sessions[i]
            pool = pools[session in short_sessions]
            if not pool:
                raise ValueError(f"{session}: V0 has no signal on this kind of session to copy")
            entries[symbol, session] = pool[rng.integers(len(pool))]
    return RandomPlan(seed, entries)
