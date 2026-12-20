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
    assert review(split_factor=4.0).planned_risk == pytest.approx(4 * review().planned_risk)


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
