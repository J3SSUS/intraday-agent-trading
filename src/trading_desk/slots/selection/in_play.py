"""1B: the stocks whose opening volume is the most unusual, chosen once a day, at 09:45."""

from collections.abc import Iterable
from typing import Literal

from pydantic import Field

from trading_desk.core.config import Trading
from trading_desk.features.indicators import Opening
from trading_desk.features.market_view import MarketView
from trading_desk.slots.base import SlotParams


class InPlay:
    class Params(SlotParams):
        """The stored bars cover only 15 opening minutes and 14 earlier sessions."""

        top: int = Field(default=10, ge=1)
        min_price: float = Field(default=50.0, gt=0, allow_inf_nan=False)
        opening_minutes: Literal[15] = 15
        lookback_sessions: Literal[14] = 14

    def __init__(self, params: Params, trading: Trading) -> None:
        self._params = params

    def symbols(self, view: MarketView) -> tuple[str, ...]:
        return select(view.openings(), self._params)


def select(openings: Iterable[Opening], params: InPlay.Params) -> tuple[str, ...]:
    """The highest relative volumes first, and alphabetically on a tie. The download uses it too."""
    enough = [stock for stock in openings if stock.last_price >= params.min_price]
    enough.sort(key=lambda stock: (-stock.rel_volume, stock.symbol))
    return tuple(stock.symbol for stock in enough[: params.top])
