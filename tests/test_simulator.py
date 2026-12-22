"""The simulator's entries with handmade bars: the next open plus slippage, or a cancellation on a gap."""

import math

import pandas as pd
import pytest
from handmade import TRADED, at, make_view

from trading_desk.core.config import load_settings
from trading_desk.execution.simulator import Cancelled, Exited, Filled, Order, Simulator

COSTS = load_settings().trading.costs
DAY = TRADED[0]
SLIPPAGE = COSTS.slippage_pct_per_side / 100


def order(symbol="AAPL", signal="09:55", stop=99.0, target=103.0):
    """An entry approved after the close of the 09:50 bar: it enters at the open of the 09:55 bar.

    The flat bars (low 99.5, high 100.5) touch neither level.
    """
    return Order(symbol, 50, stop, target, at(DAY, signal), split_factor=1.0, planned_risk=52.0)


def run(changes, orders, times, symbols=("AAPL",)):
    """The events of each bar close in `times`, after submitting `orders` at the first one."""
    clock, view = make_view({"AAPL": {DAY: changes}}, symbols=symbols)
    simulator = Simulator(COSTS)
    for o in orders:
        simulator.submit(o)
    found = {}
    for text in times:
        clock.advance_to(at(DAY, text))
        found[text] = simulator.on_bar_close(view)
    return simulator, found


def test_the_entry_is_at_the_next_open_plus_slippage():
    simulator, found = run({"09:55": {"open": 101.2}}, [order()], ["09:55", "10:00"])
    assert found["09:55"] == []  # the 09:55 bar has not finished yet
    (filled,) = found["10:00"]
    assert isinstance(filled, Filled)
    assert filled.time == at(DAY, "09:55")
    assert filled.price == pytest.approx(101.2 * (1 + SLIPPAGE))
    assert simulator.pending == ()
    assert simulator.positions == (filled,)


def test_the_entry_bar_is_not_read_before_it_ends():
    simulator, found = run({"09:55": {"open": 101.2}}, [order()], ["09:59", "09:59:59"])
    assert found == {"09:59": [], "09:59:59": []}
    assert simulator.pending == (order(),)


@pytest.mark.parametrize(("open_", "why"), [(98.9, "below the stop"), (103.1, "above the target")])
def test_an_open_past_the_stop_or_the_target_cancels_the_entry(open_, why):
    bar = {"open": open_, "high": max(open_, 100.5), "low": min(open_, 99.5)}
    simulator, found = run({"09:55": bar}, [order()], ["10:00"])
    (cancelled,) = found["10:00"]
    assert isinstance(cancelled, Cancelled), why
    assert (cancelled.reason, cancelled.open, cancelled.time) == ("cancelled_gap", open_, at(DAY, "09:55"))
    assert simulator.positions == ()
    assert simulator.pending == ()


def test_an_open_at_the_stop_or_the_target_is_filled():
    """Only an open beyond them cancels, as the spec says."""
    for open_ in (99.0, 103.0):
        bar = {"open": open_, "high": max(open_, 100.5), "low": min(open_, 99.5)}
        _, found = run({"09:55": bar}, [order()], ["10:00"])
        assert isinstance(found["10:00"][0], Filled)


def test_a_nan_open_is_not_filled():
    _, found = run({"09:55": {"open": math.nan}}, [order()], ["10:00"])
    assert isinstance(found["10:00"][0], Cancelled)


def test_a_missing_entry_bar_enters_at_the_open_of_the_next_one():
    simulator, found = run({"09:55": None, "10:00": {"open": 101.4}}, [order()], ["10:00", "10:05"])
    assert found["10:00"] == []
    (filled,) = found["10:05"]
    assert (filled.time, filled.price) == (at(DAY, "10:00"), pytest.approx(101.4 * (1 + SLIPPAGE)))


def test_each_order_uses_its_own_stock_and_time():
    orders = [order("AAPL"), order("MSFT", signal="10:00")]
    simulator, found = run({"09:55": {"open": 101.2}}, orders, ["10:00", "10:05"], symbols=("AAPL", "MSFT"))
    assert [(e.order.symbol, e.time) for e in found["10:00"]] == [("AAPL", at(DAY, "09:55"))]
    # MSFT's flat bars open at 100, inside its stop and target.
    assert [(e.order.symbol, e.time, e.price) for e in found["10:05"]] == [
        ("MSFT", at(DAY, "10:00"), pytest.approx(100.0 * (1 + SLIPPAGE)))
    ]
    assert [p.order.symbol for p in simulator.positions] == ["AAPL", "MSFT"]


# Stop and target inside 5-min bars

ENTRY = 100.0 * (1 + SLIPPAGE)  # the flat 09:55 bar opens at 100


def exits(changes, until="16:00", stop=99.0, target=101.5):
    """Every event from the close of the 09:55 bar to `until`, for an entry at the 09:55 open."""
    times = [t.strftime("%H:%M") for t in pd.date_range(f"{DAY} 10:00", f"{DAY} {until}", freq="5min")]
    simulator, found = run(changes, [order(stop=stop, target=target)], times)
    return simulator, [event for events in found.values() for event in events]


def test_a_stop_touched_inside_a_bar_exits_at_the_stop_less_slippage():
    simulator, events = exits({"10:30": {"low": 98.9}})
    filled, exited = events
    assert isinstance(exited, Exited) and exited.position == filled
    assert (exited.reason, exited.resolved_by, exited.time) == ("stop", "5min", at(DAY, "10:30"))
    assert exited.price == pytest.approx(99.0 * (1 - SLIPPAGE))
    assert simulator.positions == ()


def test_a_target_touched_inside_a_bar_exits_at_the_target_less_slippage():
    _, events = exits({"11:00": {"high": 101.6}})
    exited = events[-1]
    assert (exited.reason, exited.resolved_by, exited.time) == ("target", "5min", at(DAY, "11:00"))
    assert exited.price == pytest.approx(101.5 * (1 - SLIPPAGE))


def test_a_touch_exactly_at_the_level_counts():
    _, events = exits({"10:10": {"low": 99.0}})
    assert events[-1].reason == "stop"
    _, events = exits({"10:10": {"high": 101.5}})
    assert events[-1].reason == "target"


def test_a_gap_below_the_stop_exits_at_the_open_less_slippage():
    _, events = exits({"10:30": {"open": 97.0, "high": 97.5, "low": 96.5, "close": 97.2}})
    exited = events[-1]
    assert (exited.reason, exited.time) == ("stop", at(DAY, "10:30"))
    assert exited.price == pytest.approx(97.0 * (1 - SLIPPAGE))


def test_the_entry_bar_is_checked_too():
    """The 09:55 bar opens at 100, inside the levels, and then falls through the stop."""
    _, events = exits({"09:55": {"low": 98.5}}, until="10:00")
    filled, exited = events
    assert filled.time == exited.time == at(DAY, "09:55")
    assert (exited.reason, exited.price) == ("stop", pytest.approx(99.0 * (1 - SLIPPAGE)))


def test_a_bar_that_touches_both_assumes_the_stop_for_now():
    """Without 1-min bars, the spec assumes the stop. Step 11 asks the 1-min bars first."""
    _, events = exits({"10:30": {"low": 98.9, "high": 101.6}})
    exited = events[-1]
    assert (exited.reason, exited.resolved_by) == ("stop", "assumed_stop")
    assert exited.price == pytest.approx(99.0 * (1 - SLIPPAGE))


def test_a_position_exits_only_once_and_bars_after_the_exit_are_ignored():
    _, events = exits({"10:30": {"high": 101.6}, "11:00": {"low": 98.0}})
    assert [type(e).__name__ for e in events] == ["Filled", "Exited"]
    assert events[-1].reason == "target"


def test_a_quiet_position_stays_open_and_each_bar_is_checked_once():
    clock, view = make_view({"AAPL": {DAY: {"10:05": {"low": 98.9}}}})
    simulator = Simulator(COSTS)
    simulator.submit(order(stop=99.0, target=101.5))
    clock.advance_to(at(DAY, "10:05"))
    assert [type(e).__name__ for e in simulator.on_bar_close(view)] == ["Filled"]
    assert simulator.on_bar_close(view) == []  # the same bar close again reads nothing new
    assert len(simulator.positions) == 1
    clock.advance_to(at(DAY, "10:10"))
    (exited,) = simulator.on_bar_close(view)
    assert exited.time == at(DAY, "10:05")


def test_the_entry_and_the_target_never_trade_at_a_better_price_than_the_bar():
    """The gap entry is at the open, and an open above the target never improves the exit."""
    _, events = exits({"10:30": {"open": 102.0, "high": 102.5, "low": 101.8}})
    filled, exited = events
    assert filled.price == pytest.approx(ENTRY)
    assert exited.price == pytest.approx(101.5 * (1 - SLIPPAGE))
