"""Truncation test: delete the future, compute everything again, and nothing already visible may change.

A value that does change was using data from after its time. Deliberately cheating indicators check
that the test would notice.
"""

from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from trading_desk.core.clock import NEW_YORK, SimulatedClock
from trading_desk.data.market_calendar import build_calendar
from trading_desk.features import market_view
from trading_desk.features.indicators import openings
from trading_desk.features.market_view import NAMES, MarketView
from trading_desk.slots.selection.in_play import InPlay

DAYS = [d.date() for d in pd.bdate_range("2024-09-02", periods=66)]
EARLY_CLOSE, BAD, HALTED, LAST = DAYS[-5], DAYS[-4], DAYS[-3], DAYS[-1]
TRADED = DAYS[-6:]
SYMBOLS = ("AAPL", "BA")
# Just before and just after each value appears: a value announced too early shows up in between.
TIMES = (
    *("04:00", "09:34", "09:35", "09:40", "09:44", "09:45", "09:46", "09:55", "10:00"),
    *("10:20", "12:07", "12:55", "15:30", "15:55"),
)


def at(day, text):
    return datetime.fromisoformat(f"{day} {text}").replace(tzinfo=NEW_YORK)


MOMENTS = [at(day, text) for day in TRADED for text in TIMES]
# Every kind of day, at times when something has just appeared or is about to.
CUTS = [
    *(at(EARLY_CLOSE, t) for t in ("09:45", "12:55")),
    at(BAD, "12:07"),
    *(at(HALTED, t) for t in ("09:35", "10:00", "10:20")),
    *(at(LAST, t) for t in TIMES),
]


@pytest.fixture(scope="module")
def history():
    """Random prices and volumes, with an early close, a halt and bars missing at random."""
    random = np.random.default_rng(7)
    five_min, daily = [], []
    for symbol in SYMBOLS:
        price = 100.0
        for day in DAYS:
            end = "12:55" if day == EARLY_CLOSE else "15:55"
            times = pd.date_range(f"{day} 08:00", f"{day} {end}", freq="5min", tz=NEW_YORK)
            price *= 1 + random.normal(0, 0.01)
            path = price * np.exp(np.cumsum(random.normal(0, 0.001, len(times))))
            spread = path * random.uniform(0, 0.002, len(times))
            bars = pd.DataFrame(
                {
                    "symbol": symbol,
                    "ts": times,
                    "session": day,
                    "period": np.where(times < at(day, "09:30"), "premarket", "regular"),
                    "open": path,
                    "high": path + spread,
                    "low": path - spread,
                    "close": path + spread * random.uniform(-1, 1, len(times)),
                    "volume": random.integers(100, 10_000, len(times)).astype(float),
                    "vwap": path,
                }
            )
            price = bars["close"].iloc[-1]
            regular = bars[bars["period"] == "regular"]
            daily.append(
                {
                    "symbol": symbol,
                    "session": day,
                    "period": "day",
                    "high": regular["high"].max(),
                    "low": regular["low"].min(),
                    "close": price,
                }
            )
            keep = random.random(len(times)) > 0.03
            if day == HALTED:
                keep &= (times < at(day, "09:40")) | (times >= at(day, "10:15"))
            five_min.append(bars[keep])
    rows = [
        {"date": f"{d}", "open": "09:30", "close": "13:00" if d == EARLY_CLOSE else "16:00"} for d in DAYS
    ]
    return pd.concat(five_min), pd.DataFrame(daily), build_calendar(rows, DAYS[0], DAYS[-1])


def known_at(five_min, daily, cut):
    """What had really arrived by `cut`: finished bars, today's pre-market from 09:46, and no daily bar."""
    arrived = five_min["ts"] + pd.Timedelta(minutes=5) <= cut
    if cut < at(cut.date(), "09:46"):
        arrived &= (five_min["session"] != cut.date()) | (five_min["period"] != "premarket")
    return five_min[arrived], daily[daily["session"] < cut.date()]


def build(history, cut=None):
    five_min, daily, calendar = history
    if cut is not None:
        five_min, daily = known_at(five_min, daily, cut)
    clock = SimulatedClock(MOMENTS[0])
    return clock, MarketView(clock, five_min, daily, calendar, TRADED, {("BA", BAD)})


def snapshots(clock, view, until):
    """Every value and bar the view shows at each moment up to `until`."""
    out = {}
    for moment in (m for m in MOMENTS if m <= until):
        clock.advance_to(moment)
        for symbol in SYMBOLS:
            for name in NAMES:
                out[moment, symbol, name] = view.value(symbol, name)
            out[moment, symbol, "bars"] = tuple(view.bars(symbol, sessions=2)["close"])
            out[moment, symbol, "daily_bars"] = tuple(view.daily_bars(symbol)["close"])
    return out


def changed_names(history):
    """Names whose visible values change when the future is deleted."""
    full = snapshots(*build(history), until=MOMENTS[-1])
    changed = set()
    for cut in CUTS:
        for key, value in snapshots(*build(history, cut), until=cut).items():
            if value != full[key]:
                changed.add(key[2])
    return changed


def test_deleting_the_future_changes_nothing_already_visible(history):
    assert changed_names(history) == set()


def test_every_value_is_compared_at_least_once(history):
    """Otherwise the test above could pass by comparing None with None."""
    seen = snapshots(*build(history), until=MOMENTS[-1])
    assert {name for (_, _, name), value in seen.items() if value is not None} >= NAMES


def test_changing_the_premarket_changes_nothing_before_0946(history):
    """The delayed pre-market of a day arrives at 09:46. What is known earlier cannot depend on it."""
    five_min, daily, calendar = history
    changed = five_min.copy()
    early = (changed["session"] == LAST) & (changed["period"] == "premarket")
    assert early.any()
    changed.loc[early, ["open", "high", "low", "close", "vwap"]] *= 1.1
    changed.loc[early, "volume"] *= 5
    honest, other = (
        snapshots(*build((bars, daily, calendar)), until=MOMENTS[-1]) for bars in (five_min, changed)
    )
    different = {(key[0], key[2]) for key in honest if honest[key] != other[key]}
    assert different and min(moment for moment, _ in different) == at(LAST, "09:46")
    assert (at(LAST, "09:46"), "premarket_high") in different


def next_bar(tables, bars, daily):
    """VWAP of the bar that has not happened yet."""
    table = tables["vwap"]
    table["vwap"] = table["vwap"].shift(-1)


def whole_period_average(tables, bars, daily):
    """Relative volume scaled with the average of all the history, future included."""
    tables["rel_volume"]["rel_volume"] /= tables["rel_volume"]["rel_volume"].mean()


def todays_daily_bar(tables, bars, daily):
    """The close of the day itself, presented as yesterday's."""
    closes = daily.set_index("session")["close"]
    tables["prev_close"]["prev_close"] = tables["prev_close"]["session"].map(closes)


def too_early(tables, bars, daily):
    """A correct opening range, announced 5 minutes before it is complete."""
    tables["or15_high"]["usable_from"] -= pd.Timedelta(minutes=5)


def early_premarket(tables, bars, daily):
    """The pre-market high at 09:45, before the delayed data arrives."""
    tables["premarket_high"]["usable_from"] -= pd.Timedelta(minutes=1)


@pytest.mark.parametrize(
    ("cheat", "caught"),
    [
        (next_bar, {"vwap"}),
        (whole_period_average, {"rel_volume"}),
        (todays_daily_bar, {"prev_close"}),
        (too_early, {"or15_high", "or15_low"}),
        (early_premarket, {"premarket_high", "premarket_bars"}),
    ],
)
def test_a_cheating_indicator_is_caught(history, monkeypatch, cheat, caught):
    honest = market_view.compute

    def cheating(bars, daily, calendar, sessions):
        tables = honest(bars, daily, calendar, sessions)
        cheat({name: table for table in tables for name in table.columns}, bars, daily)
        return tables

    monkeypatch.setattr(market_view, "compute", cheating)
    assert changed_names(history) == caught


def test_the_sample_has_every_kind_of_day(history):
    five_min, _, calendar = history
    assert calendar.set_index("session")["kind"][EARLY_CLOSE] == "early_close"
    halted = five_min[(five_min["session"] == HALTED) & (five_min["period"] == "regular")]
    assert not halted["ts"].between(at(HALTED, "09:40"), at(HALTED, "10:10")).any()
    assert isinstance(BAD, date)


# --- The opening volumes and the selection of 1B ---


def opening_view(history, bars=None, table=openings):
    """`BAD` plays the part of a day that 1B skips."""
    five_min, daily, calendar = history
    bars = five_min if bars is None else bars
    clock = SimulatedClock(MOMENTS[0])
    found = table(bars.assign(split_factor=1.0), [day for day in DAYS if day != BAD])
    return clock, MarketView(clock, five_min, daily, calendar, TRADED, set(), found)


def seen_openings(clock, view, until=MOMENTS[-1]):
    out = {}
    for moment in (m for m in MOMENTS if m <= until):
        clock.advance_to(moment)
        out[moment] = view.openings()
    return out


def test_there_are_no_openings_before_0945_or_on_a_skipped_day(history):
    for moment, found in seen_openings(*opening_view(history)).items():
        known = moment >= at(moment.date(), "09:45") and moment.date() != BAD
        assert {stock.symbol for stock in found} == (set(SYMBOLS) if known else set())


def test_nothing_is_selected_before_0945_and_the_list_does_not_change_during_the_day(history):
    clock, view = opening_view(history)
    slot = InPlay(InPlay.Params(), trading=None)
    lists = {}
    for moment in MOMENTS:
        clock.advance_to(moment)
        lists.setdefault((moment.date(), moment >= at(moment.date(), "09:45")), set()).add(slot.symbols(view))
    assert all(len(found) == 1 for found in lists.values())
    assert all(lists[day, False] == {()} for day in TRADED)
    assert all(set(*lists[day, True]) == (set() if day == BAD else set(SYMBOLS)) for day in TRADED)


@pytest.mark.parametrize("day", [day for day in TRADED if day != BAD])
def test_changing_any_later_bar_does_not_change_the_openings(history, day):
    changed = history[0].copy()
    later = changed["ts"] >= at(day, "09:45")
    changed.loc[later, "volume"] *= 50
    changed.loc[later, ["open", "high", "low", "close", "vwap"]] /= 10
    until = at(day, "15:55")
    before = seen_openings(*opening_view(history), until)
    assert len(before[until]) == len(SYMBOLS)
    assert seen_openings(*opening_view(history, changed), until) == before


def test_deleting_the_future_does_not_change_the_openings(history):
    full = seen_openings(*opening_view(history))
    for cut in CUTS:
        bars, _ = known_at(history[0], history[1], cut)
        for moment, found in seen_openings(*opening_view(history, bars), cut).items():
            assert found == full[moment]


def test_openings_that_use_a_later_bar_are_caught(history):
    def cheating(bars, sessions):
        found = openings(bars, sessions, minutes=20)
        return found.assign(usable_from=found["usable_from"] - pd.Timedelta(minutes=5))

    full = seen_openings(*opening_view(history, table=cheating))
    cut = at(LAST, "09:45")
    bars, _ = known_at(history[0], history[1], cut)
    assert seen_openings(*opening_view(history, bars, cheating), cut)[cut] != full[cut]


def test_a_view_without_openings_says_so(history):
    _, view = build(history)
    with pytest.raises(ValueError, match="without opening volumes"):
        view.openings()
