"""Session times from a small calendar: regular days, early closes and daylight saving."""

from datetime import UTC, date, datetime, time

import pytest
from pydantic import ValidationError

from trading_desk.core.clock import NEW_YORK
from trading_desk.core.config import Market, load_settings
from trading_desk.core.session import session_times
from trading_desk.data.market_calendar import build_calendar

CLOSES = {
    "2024-11-01": "16:00",  # the last session before daylight saving ends
    "2024-11-04": "16:00",
    "2024-11-27": "16:00",
    "2024-11-29": "13:00",
}


@pytest.fixture
def calendar():
    rows = [{"date": d, "open": "09:30", "close": c} for d, c in CLOSES.items()]
    return build_calendar(rows, date(2024, 11, 1), date(2024, 11, 29))


@pytest.fixture
def market():
    return load_settings().trading.market


def changed(market, **values):
    return Market.model_validate(market.model_dump() | values)


def wall_clock(times):
    return [t.strftime("%H:%M") for t in (times.open, times.close, times.last_entry, times.flat_by)]


def test_regular_day(calendar, market):
    times = session_times(calendar, market, date(2024, 11, 27))
    assert times.session == date(2024, 11, 27)
    assert wall_clock(times) == ["09:30", "16:00", "15:30", "15:55"]
    for t in (times.open, times.close, times.last_entry, times.flat_by):
        assert t.tzinfo is NEW_YORK
        assert t.date() == times.session


def test_early_close(calendar, market):
    times = session_times(calendar, market, date(2024, 11, 29))
    assert wall_clock(times) == ["09:30", "13:00", "12:30", "12:55"]


def test_daylight_saving_change(calendar, market):
    before = session_times(calendar, market, date(2024, 11, 1))
    after = session_times(calendar, market, date(2024, 11, 4))
    assert wall_clock(before) == wall_clock(after) == ["09:30", "16:00", "15:30", "15:55"]
    assert before.last_entry.astimezone(UTC) == datetime(2024, 11, 1, 19, 30, tzinfo=UTC)
    assert after.last_entry.astimezone(UTC) == datetime(2024, 11, 4, 20, 30, tzinfo=UTC)


def test_an_earlier_last_entry_also_moves_the_early_close(calendar, market):
    tighter = changed(market, last_entry=time(15, 0))
    assert session_times(calendar, tighter, date(2024, 11, 27)).last_entry.time() == time(15, 0)
    assert session_times(calendar, tighter, date(2024, 11, 29)).last_entry.time() == time(12, 0)


@pytest.mark.parametrize("day", [date(2024, 11, 28), date(2024, 11, 30), date(2030, 1, 2)])
def test_days_without_a_session_are_an_error(calendar, market, day):
    with pytest.raises(ValueError, match="not a trading session"):
        session_times(calendar, market, day)


def test_early_close_must_leave_flat_by_after_the_last_entry(market):
    assert changed(market, short_session_flat_minutes_before_close=29)
    with pytest.raises(ValidationError, match="short_session_flat_minutes_before_close"):
        changed(market, short_session_flat_minutes_before_close=30)
