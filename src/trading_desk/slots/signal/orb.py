"""2A: opening range breakout. A signal on the first 5-min close above the range of the day.

Stateless: at each bar close it looks at today's finished bars, and fires only if the bar that just
closed is the first one above the range. A later close above, even after a close back inside the range,
is not a signal. The reference stop is the middle of the range.
"""

from typing import Literal

import pandas as pd

from trading_desk.core.config import Trading
from trading_desk.features.market_view import MarketView
from trading_desk.slots.base import SignalOut, SlotParams


class Orb:
    class Params(SlotParams):
        minutes: Literal[5, 15, 30]
        # Counted by the chain, which keeps the day's entries: the slot keeps no state. Only 1 for now:
        # orb fires only on the first close above the range, so another value would be ignored.
        max_entries_per_day: Literal[1]

    def __init__(self, params: Params, trading: Trading) -> None:
        self._minutes = params.minutes

    def check(self, view: MarketView, symbol: str) -> SignalOut | None:
        high = view.value(symbol, f"or{self._minutes}_high")
        low = view.value(symbol, f"or{self._minutes}_low")
        if high is None or low is None:
            return None
        regular = view.bars(symbol).query("period == 'regular'")
        if regular.empty:
            return None
        range_end = regular["ts"].iloc[0] + pd.Timedelta(minutes=self._minutes)
        closes = regular.loc[regular["ts"] >= range_end, "close"]
        if closes.empty or not closes.iloc[-1] > high or (closes.iloc[:-1] > high).any():
            return None
        return SignalOut(symbol, reference_price=float(closes.iloc[-1]), reference_stop=(high + low) / 2)
