"""The orb signal (2A) with handmade bars."""

import pytest
from handmade import TRADED, at, make_view

from trading_desk.core.config import load_settings
from trading_desk.slots import registry

DAY = TRADED[0]
ORB = registry.build(
    "signal", {"impl": "orb", "minutes": 15, "max_entries_per_day": 1}, load_settings().trading
)


def signals(changes, times, orb=ORB):
    """The signal at each bar close in `times`, or None."""
    clock, view = make_view({"AAPL": {DAY: changes}})
    out = {}
    for text in times:
        clock.advance_to(at(DAY, text))
        out[text] = orb.check(view, "AAPL")
    return out


def test_nothing_before_0945_even_on_a_close_above_the_highs_so_far():
    found = signals({"09:35": {"high": 103.0, "close": 102.0}}, ["09:30", "09:35", "09:40", "09:44", "09:45"])
    assert set(found.values()) == {None}


def test_nothing_when_the_range_is_missing():
    """A day whose 09:35 bar is missing has no or15_high."""
    clock, view = make_view({"AAPL": {DAY: {"09:35": None, "09:45": {"high": 102.0, "close": 101.0}}}})
    clock.advance_to(at(DAY, "09:50"))
    assert view.value("AAPL", "or15_high") is None
    assert ORB.check(view, "AAPL") is None


def test_it_fires_on_the_first_close_above_the_range():
    found = signals({"09:50": {"high": 101.5, "close": 101.0}}, ["09:50", "09:55"])
    assert found["09:50"] is None  # the 09:50 bar closes at 09:55
    signal = found["09:55"]
    assert signal is not None
    assert (signal.symbol, signal.reference_price) == ("AAPL", 101.0)


def test_a_touch_above_the_range_is_not_a_close_above():
    found = signals({"09:45": {"high": 102.0, "close": 100.4}}, ["09:50"])
    assert found["09:50"] is None


def test_the_reference_stop_is_the_middle_of_the_range():
    changes = {"09:30": {"high": 102.0}, "09:40": {"low": 98.0}, "09:45": {"high": 103, "close": 102.5}}
    signal = signals(changes, ["09:50"])["09:50"]
    assert signal.reference_stop == pytest.approx(100.0)
    assert signal.reference_price == 102.5


def test_it_never_fires_again_that_day():
    changes = {
        "09:45": {"high": 101.5, "close": 101.0},  # first close above: the signal
        "09:50": {"high": 101.5, "close": 101.2},  # still above
        "10:00": {"close": 100.0},  # back inside the range
        "10:30": {"high": 102.0, "close": 101.8},  # above again
    }
    found = signals(changes, ["09:50", "09:55", "10:05", "10:35", "15:55"])
    assert found["09:50"] is not None
    assert [found[t] for t in ("09:55", "10:05", "10:35", "15:55")] == [None] * 4


def test_the_next_day_is_a_new_chance():
    clock, view = make_view(
        {"AAPL": {TRADED[0]: {"09:45": {"close": 101.0}}, TRADED[1]: {"10:00": {"close": 101.0}}}}
    )
    clock.advance_to(at(TRADED[1], "09:50"))
    assert ORB.check(view, "AAPL") is None
    clock.advance_to(at(TRADED[1], "10:05"))
    assert ORB.check(view, "AAPL").reference_price == 101.0


@pytest.mark.parametrize(
    ("minutes", "fires_at", "price", "stop"),
    [
        (5, "09:40", 102.5, 100.5),  # range 99 to 102, from the first bar
        (15, "09:55", 103.5, 100.0),  # 97 to 103, from the first three
        (30, "10:05", 105.0, 99.5),  # 95 to 104, from the first six
    ],
)
def test_each_length_uses_its_own_range(minutes, fires_at, price, stop):
    """The same bars for the three (2A and 2B). Closes inside a range that is not over do not count."""
    changes = {
        "09:30": {"high": 102.0, "low": 99.0},
        "09:35": {"high": 102.8, "close": 102.5},  # the first close above the 5-min range
        "09:40": {"high": 103.0, "low": 97.0},
        "09:50": {"high": 103.8, "close": 103.5},  # above the 15-min range
        "09:55": {"high": 104.0, "low": 95.0},
        "10:00": {"high": 105.5, "close": 105.0},  # above the 30-min range
    }
    params = {"impl": "orb", "minutes": minutes, "max_entries_per_day": 1}
    orb = registry.build("signal", params, load_settings().trading)
    times = ["09:35", "09:40", "09:45", "09:50", "09:55", "10:00", "10:05", "10:10", "15:55"]
    found = {time: signal for time, signal in signals(changes, times, orb).items() if signal}
    assert list(found) == [fires_at]
    assert found[fires_at].reference_price == price
    assert found[fires_at].reference_stop == pytest.approx(stop)


@pytest.mark.parametrize(
    "params",
    [
        {"minutes": 20, "max_entries_per_day": 1},
        {"minutes": 15, "max_entries_per_day": 0},
        {"minutes": 15, "max_entries_per_day": 2},
        {"minutes": 15},
    ],
)
def test_wrong_orb_parameters_are_rejected(params):
    with pytest.raises(registry.SlotError):
        registry.validate("signal", {"impl": "orb", **params})
