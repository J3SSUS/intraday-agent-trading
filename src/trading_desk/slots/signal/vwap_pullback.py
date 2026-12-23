"""2C: pullback to VWAP in a trend. A signal on a 5-min bar that dips to the VWAP and closes above it.

- Trend: each of the 6 previous bars closed above the VWAP known at its own close.
- Pullback: the bar's low is at or below the VWAP at its close.
- Rebound: the bar closes above that VWAP.

Those 7 bars must be consecutive, so nothing fires before 10:05 or right after a missing bar. The
reference stop is the low of the last 3 bars, this one included.

Stateless, and unlike `orb` it does not check whether an earlier bar of the day already qualified: the
chain takes only the first signal of each stock.
"""

from typing import Literal

import numpy as np

from trading_desk.core.config import Trading
from trading_desk.features import indicators
from trading_desk.features.market_view import MarketView
from trading_desk.slots.base import SignalOut, SlotParams


class VwapPullback:
    class Params(SlotParams):
        # The only values of the variant that was written down. Another one would be another variant.
        trend_bars: Literal[6]
        stop_bars: Literal[3]
        max_entries_per_day: Literal[1]  # counted by the chain

    def __init__(self, params: Params, trading: Trading) -> None:
        self._trend_bars, self._stop_bars = params.trend_bars, params.stop_bars

    def check(self, view: MarketView, symbol: str) -> SignalOut | None:
        now = view.value(symbol, "vwap")
        if now is None:
            return None
        # The bar that just closed goes first: few qualify, and the rest is slower.
        today = view.bars(symbol)
        if today.empty or not today["low"].iat[-1] <= now < today["close"].iat[-1]:
            return None
        bars = indicators.regular_bars(today)
        last = bars.iloc[-(self._trend_bars + 1) :]
        if len(last) <= self._trend_bars:
            return None
        if last["ts"].iat[-1] - last["ts"].iat[0] != self._trend_bars * indicators.BAR:
            return None  # one of them is missing
        vwap = indicators.vwap(bars)["vwap"].to_numpy()[-(self._trend_bars + 1) :]
        if not np.all(last["close"].to_numpy()[:-1] > vwap[:-1]):
            return None
        return SignalOut(
            symbol,
            reference_price=float(last["close"].iat[-1]),
            reference_stop=float(last["low"].iloc[-self._stop_bars :].min()),
        )
