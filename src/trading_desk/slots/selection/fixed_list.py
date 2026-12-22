"""1A: the base stocks of `universe.base` in config/trading.yaml, every day."""

from trading_desk.core.config import Trading
from trading_desk.features.market_view import MarketView
from trading_desk.slots.base import SlotParams


class FixedList:
    class Params(SlotParams):
        pass

    def __init__(self, params: Params, trading: Trading) -> None:
        self._symbols = trading.universe.base

    def symbols(self, view: MarketView) -> tuple[str, ...]:
        return self._symbols
