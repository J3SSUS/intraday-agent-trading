"""2D: key level breakout. A signal on the first 5-min close that crosses the level, from 09:50 on.

The level is the higher of the previous day's high and the pre-market high. A cross is a bar that
closes above it after one that closed at or below it: a stock already above the level at 09:50 has to
come back and cross again. The reference stop is the low of the bar that crosses.

With no pre-market bars the level is the previous day's high, and a thin pre-market is used as it is.
With no previous day's high there is no signal.

Stateless: a later cross qualifies too, and the chain takes only the first signal of each stock.
"""

from datetime import time
from typing import Literal

from trading_desk.core.config import Trading
from trading_desk.features import indicators
from trading_desk.features.market_view import MarketView
from trading_desk.slots.base import SignalOut, SlotParams

# The pre-market is known from 09:46 (delayed SIP), so this is the first bar close that can use it.
# Not a parameter: before it, a missing pre-market cannot be told apart from one not known yet.
FIRST_CLOSE = time(9, 50)


class LevelBreakout:
    class Params(SlotParams):
        max_entries_per_day: Literal[1]  # counted by the chain

    def __init__(self, params: Params, trading: Trading) -> None:
        pass

    def check(self, view: MarketView, symbol: str) -> SignalOut | None:
        level = view.value(symbol, "prev_high")
        if level is None:
            return None
        bars = view.bars(symbol)
        if bars.empty or not bars["close"].iat[-1] > level:  # the level can only be higher than this
            return None
        if (bars["ts"].iat[-1] + indicators.BAR).time() < FIRST_CLOSE:
            return None
        premarket = view.value(symbol, "premarket_high")
        if premarket is not None:
            level = max(level, premarket)
        last = bars[bars["period"] == "regular"].iloc[-2:]
        if len(last) < 2 or not last["close"].iat[0] <= level < last["close"].iat[1]:
            return None
        return SignalOut(
            symbol,
            reference_price=float(last["close"].iat[1]),
            reference_stop=float(last["low"].iat[1]),
        )
