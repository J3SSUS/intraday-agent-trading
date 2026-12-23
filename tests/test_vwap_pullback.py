"""The pullback to VWAP (2C) with handmade bars. Every bar trades at 100 on average, so VWAP is 100."""

import pytest
from handmade import TRADED, at, make_view

from trading_desk.core.config import ROOT, load_settings
from trading_desk.engine.card import load_card
from trading_desk.engine.chain import Chain
from trading_desk.slots import registry

DAY = TRADED[0]
TRADING = load_settings().trading
PARAMS = {"impl": "vwap_pullback", "trend_bars": 6, "stop_bars": 3, "max_entries_per_day": 1}
PULLBACK = registry.build("signal", PARAMS, TRADING)
TREND = ["09:30", "09:35", "09:40", "09:45", "09:50", "09:55"]
ABOVE = {"high": 101.5, "low": 100.2, "close": 101.0, "vwap": 100.0}
DIP = {"high": 101.2, "low": 99.8, "close": 100.9, "vwap": 100.0}  # touches VWAP and closes above it


def day(**changes):
    """Six bars above VWAP and a dip at 10:00, with single bars changed: t0955={...}, or None to remove."""
    bars = {time: dict(ABOVE) for time in TREND} | {"10:00": dict(DIP)}
    for name, change in changes.items():
        time = f"{name[1:3]}:{name[3:]}"
        bars[time] = None if change is None else bars.get(time, {"vwap": 100.0}) | change
    return bars


def signals(bars, times=("10:05",)):
    clock, view = make_view({"AAPL": {DAY: bars}})
    found = {}
    for time in times:
        clock.advance_to(at(DAY, time))
        found[time] = PULLBACK.check(view, "AAPL")
    return found


def test_it_fires_when_the_dip_closes_and_not_before():
    times = ["09:30", *TREND[1:], "10:00", "10:04", "10:05"]
    found = signals(day(), times)
    assert [time for time in times if found[time]] == ["10:05"]
    assert (found["10:05"].symbol, found["10:05"].reference_price) == ("AAPL", 100.9)


def test_a_dip_before_1005_is_too_early():
    """The bar of 09:55 qualifies by itself, but only 5 bars came before it."""
    assert signals(day(t0955=DIP), ["10:00"])["10:00"] is None


@pytest.mark.parametrize("time", TREND)
@pytest.mark.parametrize("close", [99.9, 100.0])
def test_no_trend_if_one_of_the_six_did_not_close_above(time, close):
    assert signals(day(**{f"t{time.replace(':', '')}": {"low": 99.5, "close": close}}))["10:05"] is None


def test_each_bar_is_compared_with_the_vwap_of_its_own_time():
    """VWAP climbs to 101 with the last bars: the first ones closed below that, but above their own."""
    late = {"high": 104.0, "low": 102.0, "close": 103.0, "vwap": 102.0}
    dip = {"high": 103.0, "low": 100.5, "close": 102.0, "vwap": 101.0}
    bars = day(t0930={"close": 100.5}, t0945=late, t0950=late, t0955=late, t1000=dip)
    assert signals(bars)["10:05"].reference_price == 102.0


def test_no_pullback_if_the_low_stays_above_vwap():
    assert signals(day(t1000={"low": 100.1}))["10:05"] is None
    assert signals(day(t1000={"low": 100.0}))["10:05"] is not None  # a touch is enough


@pytest.mark.parametrize("close", [99.9, 100.0])
def test_no_rebound_if_it_does_not_close_above_vwap(close):
    assert signals(day(t1000={"close": close}))["10:05"] is None


@pytest.mark.parametrize("time", TREND)
def test_nothing_if_one_of_the_six_is_missing(time):
    assert signals(day(**{f"t{time.replace(':', '')}": None}))["10:05"] is None


def test_after_a_missing_bar_it_needs_six_new_ones():
    """09:45 is missing. The six bars from 09:50 to 10:15 are complete, so 10:20 is the first chance."""
    bars = day(t0945=None, t1005=ABOVE, t1010=DIP, t1015=ABOVE, t1020=DIP)
    found = signals(bars, ["10:05", "10:15", "10:25"])
    assert [found["10:05"], found["10:15"]] == [None, None]
    assert found["10:25"] is not None


def test_the_reference_stop_is_the_low_of_the_last_three_bars():
    lows = {"t0945": {"low": 98.0}, "t0950": {"low": 99.6}}
    assert signals(day(**lows))["10:05"].reference_stop == 99.6  # 09:45 is the fourth
    assert signals(day())["10:05"].reference_stop == 99.8  # its own low


def test_the_chain_takes_only_the_first_of_the_day():
    later = {f"t{m // 60:02}{m % 60:02}": ABOVE for m in range(605, 635, 5)}  # 10:05 to 10:30
    bars = day(**later, t1035=DIP)
    assert signals(bars, ["10:40"])["10:40"] is not None  # the second dip qualifies by itself
    card = load_card(ROOT / "variants" / "v-2c-vwap-pullback.yaml", TRADING)
    trading = TRADING.model_copy(update={"universe": TRADING.universe.model_copy(update={"base": ("AAPL",)})})
    chain, (clock, view) = Chain(card, trading), make_view({"AAPL": {DAY: bars}})
    fired = []
    for minute in range(575, 660, 5):
        now = at(DAY, f"{minute // 60:02}:{minute % 60:02}")
        clock.advance_to(now)
        fired += [candidate.time for candidate in chain.run(view, now, 100_000)]
    assert fired == [at(DAY, "10:05")]


@pytest.mark.parametrize(
    "change", [{"trend_bars": 5}, {"stop_bars": 4}, {"max_entries_per_day": 2}, {"minutes": 15}]
)
def test_other_parameters_are_rejected(change):
    with pytest.raises(registry.SlotError):
        registry.validate("signal", PARAMS | change)
