"""The backtest simulator: how approved entries are filled with stored bars.

It works at the close of each 5-min bar and reads bars through the `MarketView`, so it sees a bar only
once the clock has passed its end. An approved entry waits for the first bar that starts at or after
the signal (the close of the signal bar). When that bar has finished, its open is known:

- if the open is below the stop or above the target, the entry is cancelled (`cancelled_gap`): a real
  bracket order would not have entered and exited at once;
- otherwise the entry is filled at the open plus slippage.

An open position is then checked in every bar, starting with the entry bar itself:

- **stop**, when the bar's low touches it: the exit is at the worse of the stop and the bar's open, so a
  gap through the stop exits at the open, less slippage;
- **target**, when the bar's high touches it: the exit is at the target, less slippage, even on a gap
  above it;
- **both in one bar**: the 1-min bars of that bar say which came first (`1min`), and a gap through the
  stop inside them exits at that minute's open. With no 1-min bars, or a single 1-min bar that touches
  both, the stop is assumed (`assumed_stop`).

Closing everything (`close_all`, when the risk engine says so) cancels every pending entry
(`cancelled_close_all`) and closes every position, less slippage:

- **flat_by**: at the close of the bar that has just ended, the 15:50 bar (12:50 on a 13:00 close);
- **daily_loss**: at the open of the next bar, before any stop or target in it. If it is already time to
  be flat, there is no next bar in the session, and it closes at the close like flat_by.

Prices are split-adjusted, like the bars, except when comparing with 1-min bars: those are compared in
real prices (price × `split_factor`), because each month of them is adjusted only to its own end.
The 1-min bars never change a signal or an entry: they only settle these exits.
"""

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Literal, Protocol

import pandas as pd

from trading_desk.core.config import Costs, History
from trading_desk.core.session import SessionTimes
from trading_desk.data.history import load_bars
from trading_desk.features.market_view import MarketView

BAR = timedelta(minutes=5)
PRICES = ["open", "high", "low", "close"]


class MinuteSource(Protocol):
    def inside(self, symbol: str, start: datetime) -> pd.DataFrame:
        """The 1-min bars of the 5-min bar that starts at `start`, in real prices, oldest first."""
        ...


class MinuteBars:
    """1-min bars from the store, read one month at a time through `load_bars` and kept in memory."""

    def __init__(self, root: Path, history: History) -> None:
        self._root, self._history = root, history
        self._months: dict[tuple[str, str], pd.DataFrame] = {}

    def inside(self, symbol: str, start: datetime) -> pd.DataFrame:
        month = self._month(symbol, start.date())
        return month[(month["ts"] >= start) & (month["ts"] < start + BAR)].reset_index(drop=True)

    def _month(self, symbol: str, day: date) -> pd.DataFrame:
        key = (symbol, f"{day:%Y-%m}")
        if key not in self._months:
            self._months[key] = self._read(symbol, day)
        return self._months[key]

    def _read(self, symbol: str, day: date) -> pd.DataFrame:
        first = max(day.replace(day=1), self._history.start)
        following = (day.replace(day=28) + timedelta(days=4)).replace(day=1)
        last = min(following, self._history.locked_from) - timedelta(days=1)
        try:
            bars = load_bars(self._root, self._history, [symbol], "1min", first, last)
        except ValueError as error:
            # A month with no sessions, or no 1-min bars stored for this stock: the stop is assumed.
            if str(error).startswith(("no bars stored", "no trading sessions")):
                return pd.DataFrame(columns=["ts", *PRICES])
            raise
        real = bars[["ts"]].copy()
        for column in PRICES:
            real[column] = bars[column] * bars["split_factor"]
        return real


@dataclass(frozen=True)
class Order:
    """An entry approved by the risk engine, waiting for the next open."""

    symbol: str
    shares: int
    stop: float
    target: float
    signal_time: datetime  # the close of the signal bar, which is the start of the entry bar
    split_factor: float
    planned_risk: float  # US$, from the risk engine


@dataclass(frozen=True)
class Filled:
    order: Order
    time: datetime  # start of the entry bar
    price: float  # its open plus slippage


@dataclass(frozen=True)
class Cancelled:
    order: Order
    time: datetime  # the gap: start of the bar whose open was past a level; close all: the bar close
    open: float | None  # the open that caused a gap; None when everything was closed
    reason: Literal["cancelled_gap", "cancelled_close_all"] = "cancelled_gap"


@dataclass(frozen=True)
class Exited:
    position: Filled
    time: datetime  # start of the bar where it exited
    price: float  # slippage included
    reason: Literal["stop", "target", "flat_by", "daily_loss"]
    resolved_by: Literal["5min", "1min", "assumed_stop"]  # "1min" or "assumed_stop" when it touched both


Event = Filled | Cancelled | Exited


@dataclass
class _Open:
    filled: Filled
    checked_until: datetime | None = field(default=None)  # start of the last bar already checked
    closing_from: datetime | None = None  # after the daily loss limit: exit at the first open from here


class Simulator:
    def __init__(self, costs: Costs, minutes: MinuteSource | None = None) -> None:
        """Without `minutes`, every bar that touches both the stop and the target assumes the stop."""
        self._slippage = costs.slippage_pct_per_side / 100
        self._minutes = minutes
        self._pending: list[Order] = []
        self._open: list[_Open] = []

    @property
    def pending(self) -> tuple[Order, ...]:
        return tuple(self._pending)

    @property
    def positions(self) -> tuple[Filled, ...]:
        return tuple(position.filled for position in self._open)

    def submit(self, order: Order) -> None:
        self._pending.append(order)

    def on_bar_close(self, view: MarketView) -> list[Event]:
        """The entries whose entry bar has finished, then the exits of every open position.

        A new position is checked from its entry bar on, so it can exit in the bar where it entered.
        """
        events: list[Event] = []
        waiting = []
        for order in self._pending:
            event = self._enter(view, order)
            if event is None:
                waiting.append(order)
                continue
            if isinstance(event, Filled):
                self._open.append(_Open(event))
            events.append(event)
        self._pending = waiting
        still_open = []
        for position in self._open:
            exit_ = self._exit(view, position)
            if exit_ is None:
                still_open.append(position)
            else:
                events.append(exit_)
        self._open = still_open
        return _in_time_order(events)

    def _enter(self, view: MarketView, order: Order) -> Filled | Cancelled | None:
        bars = view.bars(order.symbol)
        after = bars[(bars["period"] == "regular") & (bars["ts"] >= order.signal_time)]
        if after.empty:
            return None
        bar = after.iloc[0]
        start, open_ = bar["ts"].to_pydatetime(), float(bar["open"])
        # Written as "not inside" so that a NaN open is not filled.
        if not order.stop <= open_ <= order.target:
            return Cancelled(order, start, open_)
        return Filled(order, start, open_ * (1 + self._slippage))

    def close_all(
        self, view: MarketView, times: SessionTimes, now: datetime, reason: Literal["flat_by", "daily_loss"]
    ) -> list[Event]:
        """Cancel every pending entry, and close every position now or at the next open.

        Called at a bar close after `on_bar_close`, so the positions have been checked up to that bar.
        """
        events: list[Event] = [Cancelled(order, now, None, "cancelled_close_all") for order in self._pending]
        self._pending = []
        if now < times.flat_by:
            for position in self._open:
                position.closing_from = position.closing_from or now
            return events
        for position in self._open:
            bars = _regular(view.bars(position.filled.order.symbol))
            last = bars.iloc[-1]
            price = float(last["close"]) * (1 - self._slippage)
            events.append(Exited(position.filled, last["ts"].to_pydatetime(), price, reason, "5min"))
        self._open = []
        return _in_time_order(events)

    def _exit(self, view: MarketView, position: _Open) -> Exited | None:
        """Check every finished bar not checked yet, from the entry bar on."""
        filled = position.filled
        bars = view.bars(filled.order.symbol)
        if position.closing_from is not None:
            return self._close_at_open(position, bars)
        new = bars[(bars["period"] == "regular") & (bars["ts"] >= filled.time)]
        if position.checked_until is not None:
            new = new[new["ts"] > position.checked_until]
        for bar in new.itertuples():
            position.checked_until = bar.ts.to_pydatetime()
            exit_ = self._touched(filled, bar)
            if exit_ is not None:
                return exit_
        return None

    def _close_at_open(self, position: _Open, bars: pd.DataFrame) -> Exited | None:
        after = _regular(bars)
        after = after[after["ts"] >= position.closing_from]
        if after.empty:
            return None
        bar = after.iloc[0]
        price = float(bar["open"]) * (1 - self._slippage)
        return Exited(position.filled, bar["ts"].to_pydatetime(), price, "daily_loss", "5min")

    def _touched(self, filled: Filled, bar) -> Exited | None:
        order, start = filled.order, bar.ts.to_pydatetime()
        hit_stop, hit_target = bar.low <= order.stop, bar.high >= order.target
        if hit_stop and hit_target:
            return self._settle_with_minutes(filled, start, float(bar.open))
        if hit_stop:
            return self._stop(filled, start, float(bar.open), "5min")
        if hit_target:
            return self._target(filled, start, "5min")
        return None

    def _settle_with_minutes(self, filled: Filled, start: datetime, open_: float) -> Exited:
        """Which came first inside a 5-min bar that touched both, in real prices."""
        order = filled.order
        minutes = pd.DataFrame() if self._minutes is None else self._minutes.inside(order.symbol, start)
        stop, target = order.stop * order.split_factor, order.target * order.split_factor
        for minute in minutes.itertuples():
            hit_stop, hit_target = minute.low <= stop, minute.high >= target
            if hit_stop and hit_target:
                break
            if hit_stop:
                # A gap through the stop inside the bar exits at that minute's open.
                return self._stop(filled, start, minute.open / order.split_factor, "1min")
            if hit_target:
                return self._target(filled, start, "1min")
        return self._stop(filled, start, open_, "assumed_stop")

    def _stop(self, filled: Filled, start: datetime, open_: float, resolved_by) -> Exited:
        # On a gap through the stop, the stop order fills at the market price: the open.
        price = min(filled.order.stop, open_) * (1 - self._slippage)
        return Exited(filled, start, price, "stop", resolved_by)

    def _target(self, filled: Filled, start: datetime, resolved_by) -> Exited:
        return Exited(filled, start, filled.order.target * (1 - self._slippage), "target", resolved_by)


def _regular(bars: pd.DataFrame) -> pd.DataFrame:
    return bars[bars["period"] == "regular"]


def _in_time_order(events: list[Event]) -> list[Event]:
    """Entries before exits of the same bar; otherwise by time. The sort is stable."""
    return sorted(events, key=lambda event: (pd.Timestamp(event.time), isinstance(event, Exited)))
