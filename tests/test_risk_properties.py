"""Random accounts, proposals and times never get an approval that breaks a limit.

The limits are worked out again here, from the proposal and the account, without the engine's helpers.
"""

import math
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from hypothesis import given, settings
from hypothesis import strategies as st

from trading_desk.core.clock import NEW_YORK
from trading_desk.core.config import Costs, Risk
from trading_desk.core.session import SessionTimes
from trading_desk.risk.engine import RiskEngine
from trading_desk.risk.models import AccountState, EntryProposal, Position, RiskDecision

DAY = date(2021, 10, 25)
SLIPPAGE = 0.0002
SYMBOLS = ("AAPL", "JPM", "XOM", "WMT", "BA")  # BA is unusable on that day
ENGINE = RiskEngine(
    Risk(max_loss_per_trade_pct=0.5, max_daily_loss_pct=2, max_open_positions=3, max_position_pct=25),
    Costs(slippage_pct_per_side=SLIPPAGE * 100, commission=0),
    {("BA", DAY)},
)
CENT = 0.01  # room for rounding in sums of US dollars


def at(hour, minute):
    return datetime(DAY.year, DAY.month, DAY.day, hour, minute, tzinfo=NEW_YORK)


REGULAR = SessionTimes(DAY, at(9, 30), at(16, 0), at(15, 30), at(15, 55))
EARLY_CLOSE = SessionTimes(DAY, at(9, 30), at(13, 0), at(12, 30), at(12, 55))


@dataclass(frozen=True)
class Case:
    proposal: EntryProposal
    account: AccountState
    times: SessionTimes
    now: datetime

    def review(self) -> RiskDecision:
        return ENGINE.review(self.proposal, self.account, self.times, self.now)


def mostly(usual, unusual):
    """About one case in ten is unusual, so that enough cases reach the limits."""
    return st.integers(0, 9).flatmap(lambda n: unusual if n == 9 else usual)


def numbers(low, high):
    return st.floats(low, high, allow_nan=False)


ANY_PRICE = st.one_of(st.none(), st.floats(), numbers(0.01, 3_000))


@st.composite
def proposals(draw):
    price = draw(numbers(1, 2_000))
    return EntryProposal(
        symbol=draw(st.sampled_from(SYMBOLS)),
        shares=draw(mostly(st.integers(1, 5_000), st.one_of(st.integers(-10, 0), st.integers(1, 10**9)))),
        reference_price=price,
        stop=draw(mostly(numbers(0.0005, 0.2).map(lambda d: price * (1 - d)), ANY_PRICE)),
        target=draw(mostly(numbers(0.0005, 0.5).map(lambda d: price * (1 + d)), ANY_PRICE)),
        split_factor=draw(st.sampled_from([1.0, 1.0, 3.0, 4.0, 20.0, 0.125])),
        sizing=draw(st.sampled_from(["fixed_risk", "prob_scaled"])),
        probability=draw(mostly(numbers(0, 1), st.one_of(st.none(), st.floats()))),
    )


@st.composite
def positions(draw, equity, filled):
    """A position of up to a quarter of the account, with its price anywhere around the stop."""
    entry = draw(numbers(1, 2_000))
    shares = draw(st.integers(1, max(1, int(equity * 0.25 / entry))))
    stop = entry * (1 - draw(numbers(0.0005, 0.05)))
    risk = shares * (entry - stop * (1 - SLIPPAGE))
    return Position(
        symbol=draw(st.sampled_from(SYMBOLS)),
        shares=shares,
        entry_price=entry,
        stop=stop,
        target=entry * 1.1,
        last_price=entry * draw(numbers(0.9, 1.1)) if filled else entry,
        planned_risk=risk,
        actual_risk=risk if filled else None,
    )


@st.composite
def cases(draw):
    equity = draw(numbers(1_000, 1_000_000))
    times = draw(st.sampled_from([REGULAR, EARLY_CLOSE]))
    few = mostly(st.integers(0, 1), st.integers(2, 4))
    return Case(
        proposal=draw(proposals()),
        account=AccountState(
            day_start_equity=equity,
            cash=equity * draw(mostly(numbers(0.1, 1), numbers(-0.5, 2))),
            realized_pnl=equity * draw(mostly(numbers(-0.015, 0.02), numbers(-0.1, 0.1))),
            positions=tuple(draw(positions(equity, filled=True)) for _ in range(draw(few))),
            pending=tuple(draw(positions(equity, filled=False)) for _ in range(draw(few))),
            halted=draw(mostly(st.just(False), st.booleans())),
        ),
        times=times,
        now=times.open
        + timedelta(seconds=draw(st.integers(0, int((times.close - times.open).total_seconds())))),
    )


def check(rule, **options):
    """Run `rule` over 2,000 random cases."""
    return settings(max_examples=2_000, deadline=None, **options)(given(case=cases())(rule))


def entry_cost(proposal):
    return proposal.reference_price * (1 + SLIPPAGE) * proposal.split_factor


def risk_of(proposal, shares):
    exit_ = proposal.stop * (1 - SLIPPAGE) * proposal.split_factor
    return shares * (entry_cost(proposal) - exit_)


@check
def test_the_decision_is_consistent(case):
    decision = case.review()
    assert isinstance(decision.shares, int)
    if decision.outcome == "rejected":
        assert (decision.shares, decision.planned_risk) == (0, 0) and decision.reasons
    elif decision.outcome == "reduced":
        assert 0 < decision.shares < case.proposal.shares and decision.reasons
    else:
        assert decision.shares == case.proposal.shares > 0 and not decision.reasons


@check
def test_every_entry_has_a_stop_below_and_a_target_above(case):
    if case.review().shares:
        assert 0 < case.proposal.stop < case.proposal.reference_price < case.proposal.target < math.inf


@check
def test_no_entry_late_on_an_unusable_session_or_in_a_stock_already_held(case):
    if case.review().shares:
        assert case.now <= case.times.last_entry
        assert case.proposal.symbol != "BA"
        held = {p.symbol for p in (*case.account.positions, *case.account.pending)}
        assert case.proposal.symbol not in held


@check
def test_never_more_than_three_positions(case):
    if case.review().shares:
        assert len(case.account.positions) + len(case.account.pending) + 1 <= 3


@check
def test_the_risk_per_trade_stays_within_its_limit(case):
    decision, proposal = case.review(), case.proposal
    if decision.shares:
        limit = 0.0075 if proposal.sizing == "prob_scaled" else 0.005
        assert risk_of(proposal, decision.shares) <= case.account.day_start_equity * limit + CENT
        assert math.isclose(decision.planned_risk, risk_of(proposal, decision.shares), rel_tol=1e-6)
        if proposal.sizing == "prob_scaled":
            assert proposal.probability is not None and 0 <= proposal.probability <= 1


@check
def test_the_position_fits_in_a_quarter_of_the_account_and_in_the_cash(case):
    decision, account = case.review(), case.account
    if decision.shares:
        cost = decision.shares * entry_cost(case.proposal)
        assert cost <= account.day_start_equity * 0.25 + CENT
        assert cost + sum(p.shares * p.entry_price for p in account.pending) <= account.cash + CENT


@check
def test_hitting_every_stop_stays_within_the_daily_loss(case):
    decision, account = case.review(), case.account
    if decision.shares:
        day = account.realized_pnl - risk_of(case.proposal, decision.shares)
        for p in account.positions:
            day += p.shares * (min(p.stop, p.last_price) * (1 - SLIPPAGE) - p.entry_price)
        for p in account.pending:
            day += p.shares * (p.stop * (1 - SLIPPAGE) - p.entry_price)
        assert day >= -account.day_start_equity * 0.02 - CENT


@check
def test_everything_closes_at_the_daily_loss_and_nothing_is_approved_after_it(case):
    account = case.account
    day = account.realized_pnl + sum(p.shares * (p.last_price - p.entry_price) for p in account.positions)
    limit = -account.day_start_equity * 0.02
    reason = ENGINE.close_all_reason(account, case.times, case.now)
    if account.halted or day <= limit - CENT:
        assert reason == "daily_loss"
        assert case.review().outcome == "rejected"
    elif day >= limit + CENT:
        assert reason != "daily_loss"


@check
def test_everything_closes_from_flat_by_on(case):
    reason = ENGINE.close_all_reason(case.account, case.times, case.now)
    assert (reason is not None) if case.now >= case.times.flat_by else (reason != "flat_by")


def test_the_random_cases_reach_every_outcome():
    """Otherwise the tests above could pass because every case is rejected."""
    seen = Counter()

    def count(case):
        decision = case.review()
        seen[decision.outcome] += 1
        seen[case.proposal.sizing] += decision.shares > 0
        seen.update(decision.reasons)

    check(count, derandomize=True)()  # always the same cases, so that this count never varies
    assert min(seen[name] for name in ("approved", "reduced", "fixed_risk", "prob_scaled")) >= 20, seen
    expected = {
        *("halted", "no_shares", "no_stop", "no_target", "invalid_prices", "no_probability"),
        *("invalid_probability", "after_last_entry", "bad_session", "already_open", "max_open_positions"),
        *("max_loss_per_trade_pct", "max_position_pct", "cash", "max_daily_loss_pct"),
    }
    assert expected <= set(seen), expected - set(seen)
