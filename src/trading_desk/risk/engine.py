"""The fixed rules that every entry must pass, whatever the variant.

The engine keeps no state: it receives the account and the time, and returns a decision.
"""

import math
from collections.abc import Collection
from datetime import date, datetime

from trading_desk.core.config import Costs, Risk
from trading_desk.core.session import SessionTimes
from trading_desk.risk.models import AccountState, CloseAllReason, EntryProposal, Position, RiskDecision

# Variant 6B (`prob_scaled`) is the only exception to the risk per trade: 1.5 times the configured
# limit, and never above 0.75%. It is fixed here, out of reach of the config and the variants.
# The decision is in DECISIONS.md.
PROB_SCALED_FACTOR = 1.5
PROB_SCALED_MAX_LOSS_PCT = 0.75


class RiskEngine:
    def __init__(self, risk: Risk, costs: Costs, bad_sessions: Collection[tuple[str, date]]) -> None:
        self._risk = risk
        self._slippage = costs.slippage_pct_per_side / 100
        self._bad_sessions = frozenset(bad_sessions)

    def review(
        self, proposal: EntryProposal, account: AccountState, times: SessionTimes, now: datetime
    ) -> RiskDecision:
        """Approve an entry, with fewer shares if it is too large, or reject it.

        The reasons list every rule the request breaks, not only the first.
        """
        _check_session(times, now)
        reasons = [
            *(["halted"] if account.halted else []),
            *([] if proposal.shares >= 1 else ["no_shares"]),
            *_price_problems(proposal),
            *_probability_problems(proposal),
            *self._timing_problems(proposal, times, now),
            *self._position_problems(proposal, account),
        ]
        if reasons:
            return RiskDecision("rejected", 0, 0.0, tuple(reasons))
        limits = self._max_shares(proposal, account)
        shares = min(proposal.shares, *limits.values())
        exceeded = tuple(name for name, limit in limits.items() if proposal.shares > limit)
        if shares == 0:
            return RiskDecision("rejected", 0, 0.0, exceeded)
        planned_risk = shares * self._risk_per_share(proposal)
        # Written as "not within the limit" so that a NaN is rejected.
        if not self._loss_at_every_stop(account) + planned_risk <= self._max_daily_loss(account):
            return RiskDecision("rejected", 0, 0.0, (*exceeded, "max_daily_loss_pct"))
        return RiskDecision("reduced" if exceeded else "approved", shares, planned_risk, exceeded)

    def close_all_reason(
        self, account: AccountState, times: SessionTimes, now: datetime
    ) -> CloseAllReason | None:
        """Why every position must be closed and every pending entry cancelled now, or None.

        After "daily_loss", the caller sets `halted` for the rest of the day.
        """
        _check_session(times, now)
        open_pnl = sum(p.shares * (p.last_price - p.entry_price) for p in account.positions)
        # As above, a NaN closes everything: without a price, the loss is unknown.
        if account.halted or not account.realized_pnl + open_pnl > -self._max_daily_loss(account):
            return "daily_loss"
        return "flat_by" if now >= times.flat_by else None

    def _max_daily_loss(self, account: AccountState) -> float:
        return account.day_start_equity * self._risk.max_daily_loss_pct / 100

    def _loss_at_every_stop(self, account: AccountState) -> float:
        """The day's loss in US$ if every open and pending position ends at its stop."""
        return (
            sum(self._loss_at_stop(position) for position in account.positions)
            + sum(entry.planned_risk for entry in account.pending)
            - account.realized_pnl
        )

    def _loss_at_stop(self, position: Position) -> float:
        # If the price is already below the stop, the sale will be at that price.
        exit_ = min(position.last_price, position.stop) * (1 - self._slippage)
        return position.shares * (position.entry_price - exit_)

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

    def _max_shares(self, proposal: EntryProposal, account: AccountState) -> dict[str, int]:
        """The most whole shares that each limit allows."""
        equity = account.day_start_equity
        cost = proposal.reference_price * (1 + self._slippage) * proposal.split_factor
        # Entries not filled yet will still take their money.
        reserved = sum(entry.shares * entry.entry_price for entry in account.pending)
        return {
            "max_loss_per_trade_pct": _whole_shares(
                equity * self._max_loss_pct(proposal) / 100, self._risk_per_share(proposal)
            ),
            "max_position_pct": _whole_shares(equity * self._risk.max_position_pct / 100, cost),
            "cash": _whole_shares(account.cash - reserved, cost),
        }

    def _max_loss_pct(self, proposal: EntryProposal) -> float:
        limit = self._risk.max_loss_per_trade_pct
        if proposal.sizing == "prob_scaled":
            return min(limit * PROB_SCALED_FACTOR, PROB_SCALED_MAX_LOSS_PCT)
        return limit

    def _risk_per_share(self, proposal: EntryProposal) -> float:
        """Real US$ lost per share if the stop is hit, with slippage when buying and when selling."""
        entry = proposal.reference_price * (1 + self._slippage)
        exit_ = proposal.stop * (1 - self._slippage)
        return (entry - exit_) * proposal.split_factor


def _check_session(times: SessionTimes, now: datetime) -> None:
    if now.date() != times.session:
        raise ValueError(f"{now} is not in the session of {times.session}")


def _whole_shares(budget: float, per_share: float) -> int:
    """How many shares fit in a budget in US$. Never more, not even by a rounding error."""
    if budget <= 0:
        return 0
    shares = math.floor(budget / per_share)
    return shares - 1 if shares * per_share > budget else shares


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


def _probability_problems(proposal: EntryProposal) -> list[str]:
    """`prob_scaled` may risk more only because a filter gives it a probability."""
    if proposal.sizing != "prob_scaled":
        return []
    if proposal.probability is None:
        return ["no_probability"]
    return [] if 0 <= proposal.probability <= 1 else ["invalid_probability"]
