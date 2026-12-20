"""The fixed risk rules."""

from dataclasses import replace
from datetime import date, datetime, timedelta

import pytest

from trading_desk.core.clock import NEW_YORK
from trading_desk.core.config import Costs, Risk
from trading_desk.core.session import SessionTimes
from trading_desk.risk.engine import RiskEngine
from trading_desk.risk.models import AccountState, EntryProposal, Position

DAY = date(2021, 10, 25)


def at(text):
    return datetime.fromisoformat(f"{DAY} {text}").replace(tzinfo=NEW_YORK)


TIMES = SessionTimes(DAY, at("09:30"), at("16:00"), at("15:30"), at("15:55"))
EARLY_CLOSE = SessionTimes(DAY, at("09:30"), at("13:00"), at("12:30"), at("12:55"))
LIMITS = Risk(max_loss_per_trade_pct=0.5, max_daily_loss_pct=2, max_open_positions=3, max_position_pct=25)
ENTRY = EntryProposal(
    symbol="AAPL",
    shares=100,
    reference_price=100.0,
    stop=98.0,
    target=104.0,
    split_factor=1.0,
    sizing="fixed_risk",
)
ACCOUNT = AccountState(
    day_start_equity=100_000.0, cash=100_000.0, realized_pnl=0.0, positions=(), pending=(), halted=False
)


def position(symbol):
    return Position(symbol, 10, 50.0, 49.0, 52.0, 50.0, planned_risk=10.0, actual_risk=10.0)


def engine(limits=LIMITS, slippage=0.02):
    costs = Costs(slippage_pct_per_side=slippage, commission=0)
    return RiskEngine(limits, costs, {("BA", DAY)})


def review(account=ACCOUNT, times=TIMES, now="10:00", **changes):
    return engine().review(replace(ENTRY, **changes), account, times, at(now))


def test_a_valid_entry_is_approved_with_its_risk():
    decision = review()
    assert (decision.outcome, decision.shares, decision.reasons) == ("approved", 100, ())
    # Buys at 100.02 and sells at 98 - 0.0196
    assert decision.planned_risk == pytest.approx(100 * (100.02 - 97.9804))


def test_the_risk_is_in_real_dollars():
    # Adjusted for a later 4-for-1 split: the stock really traded at 400.
    adjusted, unadjusted = review(shares=50, split_factor=4.0), review(shares=50)
    assert adjusted.outcome == "approved"
    assert adjusted.planned_risk == pytest.approx(4 * unadjusted.planned_risk)


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"stop": None}, "no_stop"),
        ({"target": None}, "no_target"),
        ({"stop": 100.0}, "invalid_prices"),
        ({"stop": 101.0}, "invalid_prices"),
        ({"target": 100.0}, "invalid_prices"),
        ({"target": 99.0}, "invalid_prices"),
        ({"stop": 0.0}, "invalid_prices"),
        ({"stop": -1.0}, "invalid_prices"),
        ({"stop": float("nan")}, "invalid_prices"),
        ({"target": float("nan")}, "invalid_prices"),
        ({"target": float("inf")}, "invalid_prices"),
        ({"reference_price": float("nan")}, "invalid_prices"),
        ({"split_factor": 0.0}, "invalid_prices"),
        ({"split_factor": float("nan")}, "invalid_prices"),
        ({"symbol": "BA"}, "bad_session"),
        ({"shares": 0}, "no_shares"),
        ({"shares": -5}, "no_shares"),
    ],
)
def test_an_invalid_entry_is_rejected(changes, reason):
    decision = review(**changes)
    assert (decision.outcome, decision.shares, decision.planned_risk) == ("rejected", 0, 0)
    assert decision.reasons == (reason,)


def test_last_entry_is_included():
    assert review(now="15:30").outcome == "approved"
    assert review(now="15:30:01").reasons == ("after_last_entry",)
    assert review(times=EARLY_CLOSE, now="12:30").outcome == "approved"
    assert review(times=EARLY_CLOSE, now="12:35").reasons == ("after_last_entry",)


def test_one_position_per_stock():
    for account in (
        replace(ACCOUNT, positions=(position("AAPL"),)),
        replace(ACCOUNT, pending=(position("AAPL"),)),
    ):
        assert review(account).reasons == ("already_open",)


def test_three_positions_at_most_counting_the_pending_ones():
    two = replace(ACCOUNT, positions=(position("JPM"),), pending=(position("XOM"),))
    assert review(two).outcome == "approved"
    three = replace(two, pending=(position("XOM"), position("WMT")))
    assert review(three).reasons == ("max_open_positions",)


def test_the_config_can_allow_fewer_positions():
    one = replace(ACCOUNT, positions=(position("JPM"),))
    tighter = engine(LIMITS.model_copy(update={"max_open_positions": 1}))
    assert tighter.review(ENTRY, one, TIMES, at("10:00")).reasons == ("max_open_positions",)


def test_every_broken_rule_is_listed():
    full = replace(ACCOUNT, positions=tuple(position(s) for s in ("BA", "JPM", "XOM")))
    decision = review(full, now="15:45", symbol="BA", stop=None, target=90.0)
    assert decision.reasons == (
        "no_stop",
        "invalid_prices",
        "after_last_entry",
        "bad_session",
        "already_open",
        "max_open_positions",
    )


def test_the_time_must_belong_to_the_session():
    with pytest.raises(ValueError, match="not in the session"):
        engine().review(ENTRY, ACCOUNT, TIMES, at("10:00") + timedelta(days=1))


def test_the_risk_per_trade_is_limited():
    # US$500 at 5.0390 per share (100.02 - 94.981): 99 shares
    decision = review(shares=1000, stop=95.0, target=110.0)
    assert (decision.outcome, decision.shares) == ("reduced", 99)
    assert "max_loss_per_trade_pct" in decision.reasons
    assert decision.planned_risk == pytest.approx(99 * 5.039)
    assert review(shares=99, stop=95.0, target=110.0).outcome == "approved"
    assert review(shares=100, stop=95.0, target=110.0).reasons == ("max_loss_per_trade_pct",)


def test_a_close_stop_reaches_the_position_limit_first():
    # A 1% stop distance, slippage included: 100.02 - 99.0198 = 1.0002
    stop = 99.0198 / 0.9998
    shares = int(500 / 1.0002)
    decision = review(shares=shares, stop=stop)
    assert (decision.outcome, decision.reasons) == ("reduced", ("max_position_pct",))
    assert decision.shares == 249  # 249 * 100.02 = 24,904.98, and one more would pass 25,000
    assert decision.planned_risk == pytest.approx(250, abs=1)


def test_the_size_uses_the_price_that_really_traded():
    # Shown as 100 after a later 4-for-1 split, but it traded at 400: 25,000 / 400.08
    decision = review(shares=1000, stop=99.0, split_factor=4.0)
    assert decision.shares == 62
    assert decision.shares * 400.08 <= 25_000 < (decision.shares + 1) * 400.08


def test_an_entry_cannot_cost_more_than_the_cash():
    decision = review(replace(ACCOUNT, cash=5_000.0))
    assert (decision.outcome, decision.shares, decision.reasons) == ("reduced", 49, ("cash",))


def test_pending_entries_reserve_their_cash():
    waiting = replace(position("JPM"), shares=100, entry_price=50.0, actual_risk=None)
    decision = review(replace(ACCOUNT, cash=10_000.0, pending=(waiting,)))
    assert (decision.shares, decision.reasons) == (49, ("cash",))
    # An open position was already paid for.
    assert review(replace(ACCOUNT, cash=10_100.0, positions=(waiting,))).outcome == "approved"


@pytest.mark.parametrize("cash", [100.0, 0.0, -500.0])
def test_no_room_for_one_share_is_a_rejection(cash):
    decision = review(replace(ACCOUNT, cash=cash))
    assert (decision.outcome, decision.shares, decision.planned_risk) == ("rejected", 0, 0)
    assert decision.reasons == ("cash",)


def test_limits_follow_the_equity_at_the_start_of_the_day():
    small = replace(ACCOUNT, day_start_equity=10_000.0)
    assert review(small).shares == 24  # both limits bind, and 2,500 / 100.02 is the lower
    assert review(small).reasons == ("max_loss_per_trade_pct", "max_position_pct")


def test_every_limit_the_request_exceeds_is_listed():
    decision = review(replace(ACCOUNT, cash=1_000.0), shares=10_000)
    assert decision.reasons == ("max_loss_per_trade_pct", "max_position_pct", "cash")
    assert decision.shares == 9


def test_the_config_can_tighten_the_size():
    tighter = engine(LIMITS.model_copy(update={"max_position_pct": 5.0}))
    decision = tighter.review(ENTRY, ACCOUNT, TIMES, at("10:00"))
    assert (decision.shares, decision.reasons) == (49, ("max_position_pct",))
