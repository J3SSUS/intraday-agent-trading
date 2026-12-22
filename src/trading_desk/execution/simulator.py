"""The backtest simulator: how approved entries are filled with stored bars.

It works at the close of each 5-min bar and reads bars through the `MarketView`, so it sees a bar only
once the clock has passed its end. An approved entry waits for the first bar that starts at or after
the signal (the close of the signal bar). When that bar has finished, its open is known:

- if the open is below the stop or above the target, the entry is cancelled (`cancelled_gap`): a real
  bracket order would not have entered and exited at once;
- otherwise the entry is filled at the open plus slippage.

Prices are split-adjusted, like the bars.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Literal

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


class Simulator:
    def __init__(self, costs: Costs) -> None:
        self._slippage = costs.slippage_pct_per_side / 100
        self._pending: list[Order] = []
        self.positions: list[Filled] = []

    @property
    def pending(self) -> tuple[Order, ...]:
        return tuple(self._pending)

    def submit(self, order: Order) -> None:
        self._pending.append(order)

    def on_bar_close(self, view: MarketView) -> list[Filled | Cancelled]:
        """Fill or cancel every pending entry whose entry bar has finished, in the order they came."""
        events: list[Filled | Cancelled] = []
        waiting = []
        for order in self._pending:
            event = self._enter(view, order)
            if event is None:
                waiting.append(order)
                continue
            events.append(event)
            if isinstance(event, Filled):
                self.positions.append(event)
        self._pending = waiting
        return events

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
