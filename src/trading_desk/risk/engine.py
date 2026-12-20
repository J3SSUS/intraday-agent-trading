"""The fixed rules that every entry must pass, whatever the variant.

The engine keeps no state: it receives the account and the time, and returns a decision.
"""

import math
from collections.abc import Collection
from datetime import date, datetime

from trading_desk.core.config import Costs, Risk
from trading_desk.core.session import SessionTimes
from trading_desk.risk.models import AccountState, EntryProposal, RiskDecision


class RiskEngine:
    def __init__(self, risk: Risk, costs: Costs, bad_sessions: Collection[tuple[str, date]]) -> None:
        self._risk = risk
        self._slippage = costs.slippage_pct_per_side / 100
        self._bad_sessions = frozenset(bad_sessions)

    def review(
        self, proposal: EntryProposal, account: AccountState, times: SessionTimes, now: datetime
    ) -> RiskDecision:
        """Approve or reject an entry. A rejection lists every rule it breaks, not only the first."""
        if now.date() != times.session:
            raise ValueError(f"{now} is not in the session of {times.session}")
        reasons = [
            *_price_problems(proposal),
            *self._timing_problems(proposal, times, now),
            *self._position_problems(proposal, account),
        ]
        if reasons:
            return RiskDecision("rejected", 0, 0.0, tuple(reasons))
        planned_risk = proposal.shares * self._risk_per_share(proposal)
        return RiskDecision("approved", proposal.shares, planned_risk, ())

    def _timing_problems(self, proposal: EntryProposal, times: SessionTimes, now: datetime) -> list[str]:
        problems = []
        if now > times.last_entry:
            problems.append("after_last_entry")
        if (proposal.symbol, times.session) in self._bad_sessions:
            problems.append("bad_session")
        return problems

    def _position_problems(self, proposal: EntryProposal, account: AccountState) -> list[str]:
        """Entries that are approved but not filled yet count as open positions."""
        taken = (*account.positions, *account.pending)
        problems = []
        if any(position.symbol == proposal.symbol for position in taken):
            problems.append("already_open")
        if len(taken) >= self._risk.max_open_positions:
            problems.append("max_open_positions")
        return problems

    def _risk_per_share(self, proposal: EntryProposal) -> float:
        """Real US$ lost per share if the stop is hit, with slippage when buying and when selling."""
        entry = proposal.reference_price * (1 + self._slippage)
        exit_ = proposal.stop * (1 - self._slippage)
        return (entry - exit_) * proposal.split_factor


def _price_problems(proposal: EntryProposal) -> list[str]:
    """Every entry is a purchase: the stop goes below the price and the target above it."""
    problems = []
    if proposal.stop is None:
        problems.append("no_stop")
    if proposal.target is None:
        problems.append("no_target")
    stop = 0.0 if proposal.stop is None else proposal.stop
    target = math.inf if proposal.target is None else proposal.target
    price = proposal.reference_price
    numbers = [n for n in (price, proposal.stop, proposal.target, proposal.split_factor) if n is not None]
    # Written as "not in order" so that a NaN is also a problem.
    if not all(math.isfinite(n) and n > 0 for n in numbers) or not stop < price < target:
        problems.append("invalid_prices")
    return problems
