"""What the risk engine receives and returns.

`EntryProposal` uses split-adjusted prices, like the bars. `Position` and `AccountState` are in real
US dollars. Percentages are of `day_start_equity`.
"""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class EntryProposal:
    """A purchase that a strategy wants to make."""

    symbol: str
    shares: int  # requested by the sizing slot
    reference_price: float  # close of the signal bar
    stop: float | None
    target: float | None
    split_factor: float  # price * split_factor is the price that really traded
    sizing: Literal["fixed_risk", "prob_scaled"]
    probability: float | None = None


@dataclass(frozen=True)
class Position:
    """An open position, or an approved entry that is not filled yet."""

    symbol: str
    shares: int
    entry_price: float
    stop: float
    target: float
    last_price: float
    planned_risk: float  # US$, when approved
    actual_risk: float | None  # US$, from the real fill; None until filled


@dataclass(frozen=True)
class AccountState:
    day_start_equity: float
    cash: float
    realized_pnl: float  # today
    positions: tuple[Position, ...]
    pending: tuple[Position, ...]
    halted: bool  # the daily loss limit was reached today


@dataclass(frozen=True)
class RiskDecision:
    outcome: Literal["approved", "reduced", "rejected"]
    shares: int
    planned_risk: float  # US$
    reasons: tuple[str, ...]  # every reason, e.g. "max_position_pct", "after_last_entry"


CloseAllReason = Literal["daily_loss", "flat_by"]
