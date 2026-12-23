"""The key level breakout (2D) with handmade bars. Yesterday's high is 100.5 unless a test changes it."""

import pytest
from handmade import TRADED, WARMUP, at, make_view

from trading_desk.core.config import ROOT, load_settings
from trading_desk.engine.card import load_card
from trading_desk.engine.chain import Chain
from trading_desk.features.market_view import NAMES
from trading_desk.slots import registry

DAY = TRADED[0]
TRADING = load_settings().trading
PARAMS = {"impl": "level_breakout", "max_entries_per_day": 1}
BREAKOUT = registry.build("signal", PARAMS, TRADING)
UP = {"high": 101.5, "low": 99.7, "close": 101.0}  # closes above yesterday's high
CLOSES = [f"{m // 60:02}:{m % 60:02}" for m in range(575, 955, 5)]  # 09:35 to 15:50


def signals(bars, yesterday=None):
    """The signals of the day by bar close, whatever the chain would do with them."""
    clock, view = make_view({"AAPL": {WARMUP[0]: yesterday or {}, DAY: bars}})
    found = {}
    for text in CLOSES:
        clock.advance_to(at(DAY, text))
        signal = BREAKOUT.check(view, "AAPL")
        if signal is not None:
            found[text] = signal
    return found


def test_a_cross_at_0950():
    found = signals({"09:45": UP})
    assert list(found) == ["09:50"]
    assert (found["09:50"].symbol, found["09:50"].reference_price) == ("AAPL", 101.0)


def test_already_above_at_0950_is_not_a_cross():
    assert signals({"09:40": UP, "09:45": UP, "09:50": UP}) == {}


def test_an_early_cross_does_not_use_up_the_day():
    """Above at 09:45, back below at 09:55, and a new cross at 10:35."""
    assert list(signals({"09:40": UP, "09:45": UP, "10:30": UP})) == ["10:35"]


def test_a_close_at_the_level_is_not_above_it():
    assert signals({"09:45": {"close": 100.5}}) == {}
    # And it is still "at or below" for the next bar.
    assert list(signals({"09:45": {"close": 100.5}, "09:50": UP})) == ["09:55"]


def test_a_touch_is_not_a_close_above():
    assert signals({"09:45": {"high": 103.0}}) == {}


def test_the_level_is_the_higher_of_the_two():
    crosses = {"10:00": UP, "11:00": {"high": 103.0, "close": 102.5}}
    # The pre-market high is above yesterday's: only the second bar crosses it.
    assert list(signals({"08:00": {"high": 102.0}, **crosses})) == ["11:05"]
    # It is below yesterday's: it does not matter.
    assert list(signals({"08:00": {"high": 100.1}, **crosses})) == ["10:05", "11:05"]
    # Yesterday's is the higher one.
    assert list(signals({"08:00": {"high": 101.2}, **crosses}, {"12:00": {"high": 102.0}})) == ["11:05"]


def test_with_no_premarket_the_level_is_yesterdays_high():
    assert list(signals({"10:00": UP})) == ["10:05"]
    assert signals({"10:00": UP}, {"12:00": {"high": 101.0}}) == {}


def test_with_no_previous_high_there_is_no_signal():
    """Even if there is a pre-market high to cross. The same bars fire when yesterday's high is known."""
    clock, view = make_view({"AAPL": {DAY: {"08:00": {"high": 100.1}, "10:00": UP}}})
    clock.advance_to(at(DAY, "10:05"))
    assert BREAKOUT.check(view, "AAPL") is not None

    class NoPreviousHigh:
        bars = staticmethod(view.bars)

        def value(self, symbol, name):
            return None if name == "prev_high" else view.value(symbol, name)

    assert BREAKOUT.check(NoPreviousHigh(), "AAPL") is None


def test_the_reference_stop_is_the_low_of_the_bar_that_crosses():
    bars = {"10:20": {"low": 95.0}, "10:25": {"low": 96.0}, "10:30": UP | {"low": 98.3}}
    assert signals(bars)["10:35"].reference_stop == 98.3


def test_after_a_missing_bar_the_previous_one_is_the_last_that_traded():
    assert list(signals({"10:00": None, "10:05": UP})) == ["10:10"]
    assert signals({"09:40": UP, "09:45": None, "09:50": UP, "09:55": UP}) == {}


def test_changing_the_premarket_changes_no_decision_before_0946():
    """And from 09:50 it does, so the test would notice. All the signals of the project are checked."""
    params = {
        "orb": {"minutes": 5, "max_entries_per_day": 1},
        "vwap_pullback": {"trend_bars": 6, "stop_bars": 3, "max_entries_per_day": 1},
        "level_breakout": {"max_entries_per_day": 1},
    }
    assert set(params) == set(registry.IMPLEMENTATIONS["signal"])
    slots = {name: registry.build("signal", {"impl": name, **p}, TRADING) for name, p in params.items()}
    bars = {"09:35": UP, "09:40": {}, "09:45": UP}

    def seen(premarket):
        clock, view = make_view({"AAPL": {DAY: premarket | bars}})
        out = {}
        for text in ("09:35", "09:40", "09:45", "09:50"):
            clock.advance_to(at(DAY, text))
            out |= {(text, name): slot.check(view, "AAPL") for name, slot in slots.items()}
            out |= {(text, name): view.value("AAPL", name) for name in NAMES}
        return out

    without, high = seen({}), seen({"08:00": {"high": 110.0, "volume": 9e6}, "09:25": {"high": 120.0}})
    changed = {key for key in without if without[key] != high[key]}
    assert {time for time, _ in changed} == {"09:50"}
    assert {("09:50", "level_breakout"), ("09:50", "premarket_high")} <= changed
    assert without["09:40", "orb"] is not None  # something was decided before 09:46


def test_the_chain_takes_only_the_first_of_the_day():
    bars = {"10:00": UP, "11:00": UP}
    assert list(signals(bars)) == ["10:05", "11:05"]
    card = load_card(ROOT / "variants" / "v-2d-level-breakout.yaml", TRADING)
    universe = TRADING.universe.model_copy(update={"base": ("AAPL",)})
    chain = Chain(card, TRADING.model_copy(update={"universe": universe}))
    clock, view = make_view({"AAPL": {DAY: bars}})
    fired = []
    for text in CLOSES:
        clock.advance_to(at(DAY, text))
        fired += [candidate.time for candidate in chain.run(view, at(DAY, text), 100_000)]
    assert fired == [at(DAY, "10:05")]


@pytest.mark.parametrize("params", [{}, {"max_entries_per_day": 2}, {"max_entries_per_day": 1, "start": 1}])
def test_other_parameters_are_rejected(params):
    with pytest.raises(registry.SlotError):
        registry.validate("signal", {"impl": "level_breakout", **params})
