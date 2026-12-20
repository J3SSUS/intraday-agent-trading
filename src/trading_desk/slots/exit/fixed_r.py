"""4A: the stop at the signal's reference stop and the target at a fixed multiple of R above the price.

R is the distance from the reference price down to the reference stop.
"""

from typing import Literal

from pydantic import Field

from trading_desk.core.config import Trading
from trading_desk.features.market_view import MarketView
from trading_desk.slots.base import ExitOut, SignalOut, SlotParams


class FixedR:
    class Params(SlotParams):
        stop: Literal["reference"]
        target_r: float = Field(gt=0, allow_inf_nan=False)

    def __init__(self, params: Params, trading: Trading) -> None:
        self._target_r = params.target_r

    def levels(self, view: MarketView, signal: SignalOut) -> ExitOut:
        r = signal.reference_price - signal.reference_stop
        return ExitOut(stop=signal.reference_stop, target=signal.reference_price + self._target_r * r)
