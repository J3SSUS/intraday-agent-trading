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
- **target**, when the bar's high touches it: the exit is at the target, less slippage;
- **both in one bar**: the stop is assumed (`assumed_stop`). Step 11 asks the 1-min bars first.

Prices are split-adjusted, like the bars.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

import pandas as pd

from trading_desk.core.config import Costs
from trading_desk.features.market_view import MarketView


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
    time: datetime  # start of the bar whose open was past the stop or the target
    open: float
    reason: Literal["cancelled_gap"] = "cancelled_gap"


@dataclass(frozen=True)
class Exited:
    position: Filled
    time: datetime  # start of the bar where the stop or the target was touched
    price: float  # slippage included
    reason: Literal["stop", "target"]
    resolved_by: Literal["5min", "assumed_stop"]  # "assumed_stop" when the bar touched both


Event = Filled | Cancelled | Exited


@dataclass
class _Open:
    filled: Filled
    checked_until: datetime | None = field(default=None)  # start of the last bar already checked


class Simulator:
    def __init__(self, costs: Costs) -> None:
        self._slippage = costs.slippage_pct_per_side / 100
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

    def _exit(self, view: MarketView, position: _Open) -> Exited | None:
        """Check every finished bar not checked yet, from the entry bar on."""
        filled = position.filled
        bars = view.bars(filled.order.symbol)
        new = bars[(bars["period"] == "regular") & (bars["ts"] >= filled.time)]
        if position.checked_until is not None:
            new = new[new["ts"] > position.checked_until]
        for bar in new.itertuples():
            position.checked_until = bar.ts.to_pydatetime()
            exit_ = self._touched(filled, bar)
            if exit_ is not None:
                return exit_
        return None

    def _touched(self, filled: Filled, bar) -> Exited | None:
        order, start = filled.order, bar.ts.to_pydatetime()
        hit_stop, hit_target = bar.low <= order.stop, bar.high >= order.target
        if hit_stop:
            # On a gap through the stop, the stop order fills at the market price: the open.
            price = min(order.stop, float(bar.open)) * (1 - self._slippage)
            return Exited(filled, start, price, "stop", "assumed_stop" if hit_target else "5min")
        if hit_target:
            return Exited(filled, start, order.target * (1 - self._slippage), "target", "5min")
        return None


def _in_time_order(events: list[Event]) -> list[Event]:
    """Entries before exits of the same bar; otherwise by time. The sort is stable."""
    return sorted(events, key=lambda event: (pd.Timestamp(event.time), isinstance(event, Exited)))
