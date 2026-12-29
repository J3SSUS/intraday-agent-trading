"""The selection of 1B on hand-made opening bars."""

from datetime import date
from types import SimpleNamespace

import pandas as pd
import pytest
from pydantic import ValidationError

from trading_desk.data.corporate_actions import adjust_for_splits
from trading_desk.features.indicators import Opening, openings
from trading_desk.slots.selection.in_play import InPlay, select

TZ = "America/New_York"
DAYS = [d.date() for d in pd.bdate_range("2024-11-01", "2024-11-22")]  # 14 earlier sessions, and two more
TODAY, TOMORROW = DAYS[14], DAYS[15]
DEFAULT = InPlay.Params()


def bar(symbol, day, time="09:30", volume=100, price=80.0):
    return {
        "symbol": symbol,
        "ts": pd.Timestamp(f"{day} {time}", tz=TZ),
        "session": day,
        "period": "regular",
        **dict.fromkeys(("open", "high", "low", "close", "vwap"), price),
        "volume": volume,
        "split_factor": 1.0,
    }


def usual(symbol, days=DAYS[:14], **values):
    return [bar(symbol, day, **values) for day in days]


def today(rows, sessions=DAYS):
    found = openings(pd.DataFrame(rows), sessions)
    return found[found["session"] == TODAY].set_index("symbol")


def picked(*stocks, **params):
    return select([Opening(*stock) for stock in stocks], InPlay.Params(**params))


# --- Relative volume ---


def test_the_volume_of_the_15_minutes_against_its_average():
    past = [bar("AAPL", day, volume=100 + 10 * i) for i, day in enumerate(DAYS[:14])]  # 165 on average
    rows = [
        *past,
        bar("AAPL", TODAY, "09:30", 300, 80.0),
        bar("AAPL", TODAY, "09:35", 200, 81.0),
        bar("AAPL", TODAY, "09:40", 160, 82.0),
        bar("AAPL", TODAY, "09:45", 9_000, 99.0),  # it starts at 09:45: not known yet
    ]
    found = today(rows)
    assert found.loc["AAPL", "rel_volume"] == 4.0
    assert found.loc["AAPL", "last_price"] == 82.0
    assert found.loc["AAPL", "usable_from"] == pd.Timestamp(f"{TODAY} 09:45", tz=TZ)


def test_the_first_14_sessions_have_no_value():
    found = openings(pd.DataFrame(usual("AAPL", DAYS)), DAYS)
    assert found["session"].tolist() == DAYS[14:]


def test_a_later_day_changes_nothing():
    rows = [*usual("AAPL"), bar("AAPL", TODAY, volume=500)]
    later = [*rows, bar("AAPL", TOMORROW, volume=90_000, price=5.0)]
    pd.testing.assert_frame_equal(today(rows), today(later))


@pytest.mark.parametrize("ex_day", [DAYS[7], TODAY, TOMORROW])
def test_a_split_does_not_change_the_relative_volume_or_the_real_price(ex_day):
    """4 for 1: from that day on, four times the shares at a quarter of the price."""
    rows = [
        bar("NVDA", day, volume=400 if day >= ex_day else 100, price=60.0 if day >= ex_day else 240.0)
        for day in DAYS
    ]
    splits = pd.DataFrame({"symbol": ["NVDA"], "ex_date": [ex_day], "ratio": [4.0]})
    bars = adjust_for_splits(pd.DataFrame(rows).drop(columns="split_factor"), splits, as_of=DAYS[-1])
    found = today(bars)
    assert found.loc["NVDA", "rel_volume"] == 1.0
    assert found.loc["NVDA", "last_price"] == (60.0 if TODAY >= ex_day else 240.0)


@pytest.mark.parametrize("missing", [DAYS[0], DAYS[13], TODAY])
def test_a_stock_with_a_missing_session_is_left_out(missing):
    rows = [*usual("AAPL", DAYS[:15]), *usual("MSFT", [d for d in DAYS[:15] if d != missing])]
    assert today(rows).index.tolist() == ["AAPL"]


def test_a_skipped_day_does_not_count_and_an_earlier_one_takes_its_place():
    skipped = DAYS[7]
    earlier = date(2024, 10, 31)
    rows = [
        *usual("AAPL", [earlier, *DAYS[:14]]),
        bar("AAPL", skipped, "09:35", volume=50_000),
        bar("AAPL", TODAY, volume=300),
    ]
    sessions = [day for day in [earlier, *DAYS] if day != skipped]
    assert today(rows, sessions).loc["AAPL", "rel_volume"] == 3.0
    # Nothing is selected on the skipped day itself.
    assert skipped not in set(openings(pd.DataFrame(rows), sessions)["session"])


def test_sessions_out_of_order_are_an_error():
    with pytest.raises(ValueError, match="in order"):
        openings(pd.DataFrame(usual("AAPL")), DAYS[::-1])


# --- Selection ---


def test_the_highest_relative_volumes_come_first():
    assert picked(("A", 2.0, 80.0), ("B", 5.0, 80.0), ("C", 3.0, 80.0), top=2) == ("B", "C")


def test_the_minimum_price_is_included_and_uses_the_real_price():
    assert picked(("A", 9.0, 49.99), ("B", 1.0, 50.0)) == ("B",)


def test_a_tie_goes_in_alphabetical_order():
    assert picked(("C", 2.0, 80.0), ("A", 2.0, 80.0), ("B", 2.0, 80.0), top=2) == ("A", "B")


def test_with_fewer_than_10_only_those_are_watched():
    assert picked(("A", 2.0, 80.0), ("B", 3.0, 80.0)) == ("B", "A")
    assert picked() == ()


def test_the_slot_and_the_shared_function_select_the_same():
    found = [Opening(f"S{i:02}", float(i % 7), 40.0 + i) for i in range(30)]
    slot = InPlay(DEFAULT, trading=None)
    chosen = slot.symbols(SimpleNamespace(openings=lambda: found))
    assert chosen == select(found, DEFAULT)
    assert len(chosen) == 10


@pytest.mark.parametrize(
    "wrong", [{"opening_minutes": 30}, {"lookback_sessions": 20}, {"top": 0}, {"min_price": 0.0}]
)
def test_values_that_the_stored_bars_do_not_cover_are_rejected(wrong):
    with pytest.raises(ValidationError):
        InPlay.Params(**wrong)
