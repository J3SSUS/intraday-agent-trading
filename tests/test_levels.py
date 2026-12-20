"""Levels against values worked out by hand."""

from datetime import date

import pandas as pd
import pytest

from trading_desk.features.indicators import without_bad_sessions
from trading_desk.features.levels import premarket_high, previous_close, previous_highs

TZ = "America/New_York"


def bars(highs, symbol="AAPL"):
    """5-min bars from {"2021-10-22 09:30": high}."""
    rows = []
    for text, high in highs.items():
        ts = pd.Timestamp(text, tz=TZ)
        period = "premarket" if f"{ts:%H:%M}" < "09:30" else "regular"
        rows.append({"symbol": symbol, "ts": ts, "session": ts.date(), "period": period, "high": float(high)})
    return pd.DataFrame(rows)


WEEK = {
    "2021-10-18 10:00": 120,
    "2021-10-19 10:00": 105,
    "2021-10-20 10:00": 110,
    "2021-10-21 10:00": 104,
    "2021-10-22 08:00": 300,  # the pre-market does not count for the previous days' highs
    "2021-10-22 09:30": 101,
    "2021-10-22 12:00": 103,
    "2021-10-22 15:55": 102,
    "2021-10-25 09:30": 500,
    "2021-10-26 09:30": 106,
}


def test_previous_highs():
    out = previous_highs(bars(WEEK), [date(2021, 10, 22), date(2021, 10, 25), date(2021, 10, 26)])
    assert out["prev_high"].tolist() == [104, 103, 500]
    assert pd.isna(out["high_5d"].iloc[0])  # only four earlier days
    assert out["high_5d"].iloc[1:].tolist() == [120, 500]
    assert out["usable_from"].iloc[0] == pd.Timestamp("2021-10-22 04:00", tz=TZ)


def test_the_day_after_a_bad_session():
    clean = without_bad_sessions(bars(WEEK), {("AAPL", date(2021, 10, 25))})
    out = previous_highs(clean, [date(2021, 10, 26), date(2021, 10, 27)])
    assert out["prev_high"].tolist() == [103, 106]  # October 22, not the 25th
    assert out["high_5d"].tolist() == [120, 110]  # still five valid days


def test_previous_highs_never_use_the_day_itself():
    today = date(2021, 10, 26)
    full, before = bars(WEEK), bars({k: v for k, v in WEEK.items() if k < "2021-10-26"})
    pd.testing.assert_frame_equal(previous_highs(full, [today]), previous_highs(before, [today]))


def test_premarket_high():
    day = {"2021-10-22 04:00": 10, "2021-10-22 08:00": 12, "2021-10-22 09:25": 11, "2021-10-22 09:30": 99}
    row = premarket_high(bars(day), [date(2021, 10, 22)]).iloc[0]
    assert (row["premarket_high"], row["premarket_bars"]) == (12, 3)
    assert row["usable_from"] == pd.Timestamp("2021-10-22 09:46", tz=TZ)


def test_an_empty_and_a_thin_premarket():
    day = {"2021-10-21 09:20": 12, "2021-10-21 09:30": 99, "2021-10-22 09:30": 99}
    out = premarket_high(bars(day), [date(2021, 10, 21), date(2021, 10, 22)])
    assert out["premarket_high"].iloc[0] == 12
    assert pd.isna(out["premarket_high"].iloc[1])  # never the high of an earlier day
    assert out["premarket_bars"].tolist() == [1, 0]


@pytest.mark.parametrize("level", [previous_highs, premarket_high])
def test_bars_of_two_stocks_are_rejected(level):
    mixed = pd.concat([bars(WEEK), bars(WEEK, symbol="BA")])
    with pytest.raises(ValueError, match="one stock"):
        level(mixed, [date(2021, 10, 26)])


def daily(closes, symbol="AAPL"):
    days = [date.fromisoformat(d) for d in closes]
    return pd.DataFrame(
        {"symbol": symbol, "session": days, "period": "day", "close": [float(c) for c in closes.values()]}
    )


def test_previous_close():
    closes = daily({"2021-10-21": 100, "2021-10-22": 101, "2021-10-25": 7, "2021-10-26": 103})
    days = [date(2021, 10, 21), date(2021, 10, 22), date(2021, 10, 26), date(2021, 10, 27)]
    out = previous_close(closes, days)
    assert pd.isna(out["prev_close"].iloc[0])
    assert out["prev_close"].iloc[1:].tolist() == [100, 7, 103]
    assert out["usable_from"].iloc[2] == pd.Timestamp("2021-10-26 04:00", tz=TZ)
    clean = without_bad_sessions(closes, {("AAPL", date(2021, 10, 25))})
    assert previous_close(clean, days)["prev_close"].iloc[1:].tolist() == [100, 101, 103]


def test_previous_close_takes_daily_bars():
    with pytest.raises(ValueError, match="daily bars"):
        previous_close(bars(WEEK), [date(2021, 10, 26)])
