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


def holding(symbol, loss_at_stop=500.0, last_price=100.0):
    """100 shares bought at 100 that lose `loss_at_stop` at the stop, slippage included."""
    stop = (100 - loss_at_stop / 100) / 0.9998
    return Position(symbol, 100, 100.0, stop, 120.0, last_price, loss_at_stop, loss_at_stop)


# ENTRY risks 203.96 and the day's limit is 2,000.
@pytest.mark.parametrize(
    ("changes", "outcome"),
    [
        ({"realized_pnl": -1_796.0}, "approved"),
        ({"realized_pnl": -1_797.0}, "rejected"),
        ({"realized_pnl": -800.0, "positions": (holding("JPM"), holding("XOM", 490))}, "approved"),
        ({"realized_pnl": -800.0, "positions": (holding("JPM"), holding("XOM", 500))}, "rejected"),
        ({"realized_pnl": -800.0, "positions": (holding("JPM"),), "pending": (holding("XOM"),)}, "rejected"),
        ({"realized_pnl": 300.0, "positions": (holding("JPM", 1_000), holding("XOM", 1_000))}, "approved"),
    ],
)
def test_an_entry_cannot_put_the_day_past_its_limit(changes, outcome):
    decision = review(replace(ACCOUNT, **changes))
    assert decision.outcome == outcome
    if outcome == "rejected":
        assert (decision.shares, decision.reasons) == (0, ("max_daily_loss_pct",))


def test_a_price_below_the_stop_counts_at_that_price():
    # The stop would lose 500, but the price has fallen to 82: 1,800 and its slippage.
    fallen = replace(ACCOUNT, positions=(holding("JPM", last_price=82.0),))
    assert review(fallen).reasons == ("max_daily_loss_pct",)


def test_the_daily_limit_is_checked_with_the_reduced_size():
    account = replace(ACCOUNT, realized_pnl=-1_400.0)
    decision = review(account, shares=10_000)  # would lose 20,396 at its stop, but is cut to 245 shares
    assert (decision.outcome, decision.shares) == ("reduced", 245)


def test_nothing_is_approved_while_halted():
    assert review(replace(ACCOUNT, halted=True)).reasons == ("halted",)


def close_all(now="10:00", times=TIMES, **changes):
    return engine().close_all_reason(replace(ACCOUNT, **changes), times, at(now))


def test_close_all_at_the_daily_loss_limit():
    assert close_all() is None
    assert close_all(realized_pnl=-1_999.99) is None
    assert close_all(realized_pnl=-2_000.0) == "daily_loss"
    # Open losses count, and so do open gains.
    losing, winning = holding("JPM", last_price=90.0), holding("XOM", last_price=101.0)
    assert close_all(realized_pnl=-1_000.0, positions=(losing,)) == "daily_loss"
    assert close_all(realized_pnl=-999.0, positions=(losing,)) is None
    assert close_all(realized_pnl=-1_000.0, positions=(losing, winning)) is None
    # A pending entry has not lost anything yet.
    assert close_all(realized_pnl=-1_000.0, pending=(losing,)) is None


def test_close_all_while_halted_even_if_the_price_recovers():
    assert close_all(halted=True, positions=(holding("JPM", last_price=110.0),)) == "daily_loss"


def test_close_all_from_flat_by_on():
    assert close_all("15:54:59") is None
    assert close_all("15:55") == close_all("15:59") == "flat_by"
    assert close_all("12:54:59", EARLY_CLOSE) is None
    assert close_all("12:55", EARLY_CLOSE) == "flat_by"
    assert close_all("15:55", realized_pnl=-2_000.0) == "daily_loss"  # the one that also halts the day


def test_an_unknown_price_is_treated_as_the_worst_case():
    unknown = replace(ACCOUNT, positions=(holding("JPM", last_price=float("nan")),))
    assert review(unknown).reasons == ("max_daily_loss_pct",)
    assert engine().close_all_reason(unknown, TIMES, at("10:00")) == "daily_loss"


def test_close_all_checks_the_session():
    with pytest.raises(ValueError, match="not in the session"):
        engine().close_all_reason(ACCOUNT, TIMES, at("10:00") + timedelta(days=1))


def test_the_config_can_tighten_the_daily_loss():
    tighter = engine(LIMITS.model_copy(update={"max_daily_loss_pct": 0.2}))
    assert tighter.review(ENTRY, ACCOUNT, TIMES, at("10:00")).reasons == ("max_daily_loss_pct",)
    lost = replace(ACCOUNT, realized_pnl=-200.0)
    assert tighter.close_all_reason(lost, TIMES, at("10:00")) == "daily_loss"


# With this stop, each share risks 5.039.
WIDE = {"shares": 1000, "stop": 95.0, "target": 110.0}


def test_prob_scaled_may_risk_up_to_075_pct():
    decision = review(**WIDE, sizing="prob_scaled", probability=0.6)
    assert (decision.outcome, decision.shares) == ("reduced", 148)
    assert decision.planned_risk <= 750 < decision.planned_risk + 5.039
    assert "max_loss_per_trade_pct" in decision.reasons


@pytest.mark.parametrize("probability", [None, 0.6, 1.0])
def test_fixed_risk_never_gets_the_exception(probability):
    assert review(**WIDE, sizing="fixed_risk", probability=probability).shares == 99


@pytest.mark.parametrize(
    ("probability", "reason"),
    [
        (None, "no_probability"),
        (float("nan"), "invalid_probability"),
        (-0.1, "invalid_probability"),
        (60.0, "invalid_probability"),
    ],
)
def test_prob_scaled_needs_a_probability(probability, reason):
    decision = review(sizing="prob_scaled", probability=probability)
    assert (decision.outcome, decision.shares, decision.reasons) == ("rejected", 0, (reason,))


def test_tightening_the_config_also_tightens_prob_scaled():
    tighter = engine(LIMITS.model_copy(update={"max_loss_per_trade_pct": 0.2}))
    entry = replace(ENTRY, **WIDE, sizing="prob_scaled", probability=0.6)
    assert tighter.review(entry, ACCOUNT, TIMES, at("10:00")).shares == 59  # US$300, 0.3%


def test_prob_scaled_stays_below_its_maximum_whatever_the_config_says():
    # The config refuses more than 0.5% on load. This skips that check on purpose.
    looser = engine(LIMITS.model_copy(update={"max_loss_per_trade_pct": 5.0}))
    entry = replace(ENTRY, **WIDE, sizing="prob_scaled", probability=0.6)
    assert looser.review(entry, ACCOUNT, TIMES, at("10:00")).shares == 148


def test_prob_scaled_has_the_other_limits():
    close_stop = {"shares": 1000, "stop": 99.5, "sizing": "prob_scaled", "probability": 0.9}
    assert review(**close_stop).shares == 249  # 25% of the account
    three = tuple(position(s) for s in ("JPM", "XOM", "WMT"))
    assert review(replace(ACCOUNT, positions=three), **close_stop).reasons == ("max_open_positions",)
    almost = replace(ACCOUNT, realized_pnl=-1_400.0)
    entry = {**WIDE, "shares": 200, "sizing": "prob_scaled", "probability": 0.9}
    assert review(almost, **entry).reasons == ("max_loss_per_trade_pct", "max_daily_loss_pct")
