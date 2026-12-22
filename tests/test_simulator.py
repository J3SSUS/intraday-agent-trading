"""The simulator's entries with handmade bars: the next open plus slippage, or a cancellation on a gap."""

import math
from datetime import date
from types import SimpleNamespace

import pandas as pd
import pytest
from handmade import TRADED, at, make_view

from trading_desk.core.clock import NEW_YORK
from trading_desk.core.config import load_settings
from trading_desk.data.bars import bars_path
from trading_desk.data.market_calendar import build_calendar
from trading_desk.data.store import write_if_changed
from trading_desk.execution.simulator import Cancelled, Exited, Filled, MinuteBars, Order, Simulator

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


# A 5-min bar that touched both: the 1-min bars decide

BOTH = {"10:30": {"low": 98.9, "high": 101.6}}  # stop 99 and target 101.5 in one bar


class FakeMinutes:
    """1-min bars for the 10:30 bar of AAPL, in real prices, given as (open, high, low) per minute."""

    def __init__(self, bars, factor=1.0):
        start = pd.Timestamp(at(DAY, "10:30"))
        self.frame = pd.DataFrame(
            [
                {
                    "ts": start + pd.Timedelta(minutes=i),
                    "open": o * factor,
                    "high": h * factor,
                    "low": lo * factor,
                }
                for i, (o, h, lo) in enumerate(bars)
            ]
        )
        self.asked = []

    def inside(self, symbol, start):
        self.asked.append((symbol, start))
        is_ours = symbol == "AAPL" and start == at(DAY, "10:30")
        return self.frame if is_ours else self.frame.iloc[0:0]


def settle(minutes, split_factor=1.0, changes=BOTH):
    """The exit of an entry at the 09:55 open, with the given 1-min source."""
    clock, view = make_view({"AAPL": {DAY: changes}})
    simulator = Simulator(COSTS, minutes)
    simulator.submit(Order("AAPL", 50, 99.0, 101.5, at(DAY, "09:55"), split_factor, 52.0))
    events = []
    for ts in pd.date_range(f"{DAY} 10:00", f"{DAY} 11:00", freq="5min", tz=NEW_YORK):
        clock.advance_to(ts.to_pydatetime())
        events += simulator.on_bar_close(view)
    return events


QUIET = (100.0, 100.4, 99.6)


def test_the_1min_bars_put_the_target_first():
    exited = settle(FakeMinutes([QUIET, (100.5, 101.6, 100.4), (101.0, 101.0, 98.9)]))[-1]
    assert (exited.reason, exited.resolved_by, exited.time) == ("target", "1min", at(DAY, "10:30"))
    assert exited.price == pytest.approx(101.5 * (1 - SLIPPAGE))


def test_the_1min_bars_put_the_stop_first():
    exited = settle(FakeMinutes([QUIET, (99.5, 99.6, 98.9), (100.0, 101.6, 99.9)]))[-1]
    assert (exited.reason, exited.resolved_by) == ("stop", "1min")
    assert exited.price == pytest.approx(99.0 * (1 - SLIPPAGE))


def test_a_gap_through_the_stop_inside_the_bar_exits_at_that_minutes_open():
    exited = settle(FakeMinutes([QUIET, (98.5, 98.7, 98.4), (99.0, 101.6, 98.9)]))[-1]
    assert (exited.reason, exited.resolved_by) == ("stop", "1min")
    assert exited.price == pytest.approx(98.5 * (1 - SLIPPAGE))


def test_a_single_1min_bar_that_touches_both_assumes_the_stop():
    exited = settle(FakeMinutes([QUIET, (100.0, 101.6, 98.9), (100.0, 101.6, 99.9)]))[-1]
    assert (exited.reason, exited.resolved_by) == ("stop", "assumed_stop")
    assert exited.price == pytest.approx(99.0 * (1 - SLIPPAGE))


@pytest.mark.parametrize("minutes", [None, FakeMinutes([])])
def test_missing_1min_bars_assume_the_stop(minutes):
    exited = settle(minutes)[-1]
    assert (exited.reason, exited.resolved_by) == ("stop", "assumed_stop")


def test_the_1min_bars_are_compared_in_real_prices():
    """After a later split, the 5-min prices are halved while the 1-min bars are in real prices."""
    minutes = FakeMinutes([QUIET, (100.5, 101.6, 100.4), (101.0, 101.0, 98.9)], factor=2.0)
    exited = settle(minutes, split_factor=2.0)[-1]
    assert (exited.reason, exited.resolved_by) == ("target", "1min")
    assert exited.price == pytest.approx(101.5 * (1 - SLIPPAGE))  # in the 5-min bars' units


def test_the_1min_bars_are_asked_only_when_a_bar_touched_both():
    minutes = FakeMinutes([QUIET, (100.5, 101.6, 100.4)])
    settle(minutes, changes={"10:30": {"low": 98.9}})
    assert minutes.asked == []
    settle(minutes)
    assert minutes.asked == [("AAPL", at(DAY, "10:30"))]


def test_removing_the_1min_bars_changes_no_entry_only_the_exit():
    target_first = FakeMinutes([QUIET, (100.5, 101.6, 100.4), (101.0, 101.0, 98.9)])
    with_minutes, without = settle(target_first), settle(None)
    assert with_minutes[0] == without[0]  # the same Filled
    assert (with_minutes[-1].reason, without[-1].reason) == ("target", "stop")


# MinuteBars: the 1-min bars from the store


MONTH = [d.date() for d in pd.bdate_range("2024-03-01", "2024-04-30")]
SPLIT = MONTH[10]  # a 2-for-1 split in the middle of March


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    folder = tmp_path_factory.mktemp("data")
    calendar = [{"date": f"{d}", "open": "09:30", "close": "16:00"} for d in MONTH]
    write_if_changed(build_calendar(calendar, MONTH[0], MONTH[-1]), folder / "calendar.parquet")
    splits = pd.DataFrame({"symbol": ["AAPL"], "ex_date": [SPLIT], "ratio": [2.0]})
    write_if_changed(splits, folder / "splits.parquet")
    rows = []
    for i, day in enumerate(MONTH):
        real = (200.0 if day < SPLIT else 100.0) + i  # the price that really traded
        for j, ts in enumerate(pd.date_range(f"{day} 10:28", f"{day} 10:36", freq="1min", tz=NEW_YORK)):
            price = real + j / 100
            rows.append(
                {
                    "ts": ts.tz_convert("UTC"),
                    "session": day,
                    "period": "regular",
                    "open": price,
                    "high": price + 0.5,
                    "low": price - 0.5,
                    "close": price,
                    "volume": 100,
                    "trade_count": 1,
                    "vwap": price,
                }
            )
    bars = pd.DataFrame(rows)
    for month, part in bars.groupby(bars["session"].map(lambda d: f"{d:%Y-%m}")):
        write_if_changed(part, bars_path(folder, "1min", "AAPL", month))
    return folder


HISTORY = SimpleNamespace(start=MONTH[0], locked_from=date(2024, 4, 20))


def test_minute_bars_gives_the_five_bars_of_a_5min_bar_in_real_prices(store):
    day = MONTH[2]  # before the split: load_bars halves its prices, and split_factor 2 restores them
    found = MinuteBars(store, HISTORY).inside("AAPL", at(day, "10:30"))
    assert list(found["ts"]) == [pd.Timestamp(at(day, f"10:3{m}")) for m in range(5)]
    assert list(found["open"]) == pytest.approx([202.02 + m / 100 for m in range(5)])
    assert list(found["low"]) == pytest.approx([201.52 + m / 100 for m in range(5)])


def test_minute_bars_is_empty_for_a_stock_or_a_time_without_1min_bars(store):
    minutes = MinuteBars(store, HISTORY)
    assert minutes.inside("MSFT", at(MONTH[2], "10:30")).empty
    assert minutes.inside("AAPL", at(MONTH[2], "14:00")).empty


def test_minute_bars_never_reads_the_locked_period(store):
    """April is cut at the day before locked_from, so the month loads without touching locked dates."""
    day = date(2024, 4, 16)
    assert len(MinuteBars(store, HISTORY).inside("AAPL", at(day, "10:30"))) == 5
