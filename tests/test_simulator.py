"""The simulator's entries with handmade bars: the next open plus slippage, or a cancellation on a gap."""

import math

import pytest
from handmade import TRADED, at, make_view

from trading_desk.core.config import load_settings
from trading_desk.execution.simulator import Cancelled, Filled, Order, Simulator

COSTS = load_settings().trading.costs
DAY = TRADED[0]
SLIPPAGE = COSTS.slippage_pct_per_side / 100


def order(symbol="AAPL", signal="09:55", stop=100.0, target=103.0):
    """An entry approved after the close of the 09:50 bar: it enters at the open of the 09:55 bar."""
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
    assert simulator.positions == [filled]


def test_the_entry_bar_is_not_read_before_it_ends():
    simulator, found = run({"09:55": {"open": 101.2}}, [order()], ["09:59", "09:59:59"])
    assert found == {"09:59": [], "09:59:59": []}
    assert simulator.pending == (order(),)


@pytest.mark.parametrize(("open_", "why"), [(99.9, "below the stop"), (103.1, "above the target")])
def test_an_open_past_the_stop_or_the_target_cancels_the_entry(open_, why):
    bar = {"open": open_, "high": max(open_, 100.5), "low": min(open_, 99.5)}
    simulator, found = run({"09:55": bar}, [order()], ["10:00"])
    (cancelled,) = found["10:00"]
    assert isinstance(cancelled, Cancelled), why
    assert (cancelled.reason, cancelled.open, cancelled.time) == ("cancelled_gap", open_, at(DAY, "09:55"))
    assert simulator.positions == []
    assert simulator.pending == ()


def test_an_open_at_the_stop_or_the_target_is_filled():
    """Only an open beyond them cancels, as the spec says."""
    for open_ in (100.0, 103.0):
        _, found = run({"09:55": {"open": open_, "high": 103.0}}, [order()], ["10:00"])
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
