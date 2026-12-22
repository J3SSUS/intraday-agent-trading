"""6A: the shares that lose `risk_pct` of the equity if the stop is hit.

The loss per share includes slippage when buying and when selling, and is in real US$: prices are
split-adjusted, so they are multiplied by the bar's `split_factor`. The risk engine may still reduce the
shares for its own limits.
"""

import math
from typing import ClassVar, Literal

from pydantic import Field

from trading_desk.core.config import Trading
from trading_desk.features.market_view import MarketView
from trading_desk.slots.base import ExitOut, SignalOut, SlotParams


class FixedRisk:
    kind: ClassVar[Literal["fixed_risk", "prob_scaled"]] = "fixed_risk"

    class Params(SlotParams):
        risk_pct: float = Field(gt=0, allow_inf_nan=False)

    def __init__(self, params: Params, trading: Trading) -> None:
        self._risk_pct = params.risk_pct
        self._slippage = trading.costs.slippage_pct_per_side / 100

    def shares(
        self,
        view: MarketView,
        signal: SignalOut,
        exit: ExitOut,
        equity: float,
        probability: float | None,
    ) -> int:
        bars = view.bars(signal.symbol)
        if bars.empty:
            return 0
        split_factor = float(bars["split_factor"].iloc[-1])
        entry = signal.reference_price * (1 + self._slippage)
        sale = exit.stop * (1 - self._slippage)
        per_share = (entry - sale) * split_factor
        budget = equity * self._risk_pct / 100
        # Written as "not positive" so that a NaN gives no shares.
        if not (per_share > 0 and budget > 0):
            return 0
        shares = math.floor(budget / per_share)
        # Never above the budget, not even by a rounding error.
        return shares - 1 if shares * per_share > budget else shares
