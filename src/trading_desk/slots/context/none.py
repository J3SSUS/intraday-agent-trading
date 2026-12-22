"""3A: no context. Every symbol is allowed."""

from trading_desk.core.config import Trading
from trading_desk.features.market_view import MarketView
from trading_desk.slots.base import ContextOut, SlotParams


class NoContext:
    class Params(SlotParams):
        pass

    def __init__(self, params: Params, trading: Trading) -> None:
        pass

    def check(self, view: MarketView, symbol: str) -> ContextOut:
        return ContextOut(allow=True, reason="none")
