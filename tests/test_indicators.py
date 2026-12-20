"""Indicators against values worked out by hand."""

from datetime import date, time

import pandas as pd
import pytest

from trading_desk.data.market_calendar import build_calendar
from trading_desk.features.indicators import (
    atr,
    ema_15m,
    opening_range,
    relative_volume,
    rsi_5m,
    sma,
    vwap,
    without_bad_sessions,
)

TZ = "America/New_York"
DAY = "2024-12-02"


def bar(ts, high=101.0, low=99.0, price=100.0, volume=10.0, symbol="AAPL"):
    ts = pd.Timestamp(ts, tz=TZ)
    minute = ts.hour * 60 + ts.minute
    return {
        "symbol": symbol,
        "ts": ts,
        "session": ts.date(),
        "period": "premarket" if minute < 9 * 60 + 30 else "regular",
        "open": price,
        "high": high,
        "low": low,
        "close": price,
        "volume": volume,
        "vwap": price,
    }


def frame(*rows):
    return pd.DataFrame(rows)


def at(text, day=DAY):
    return pd.Timestamp(f"{day} {text}", tz=TZ)


@pytest.fixture
def morning():
    """A wild pre-market bar, then 09:30 to 09:55. The extremes move with each range."""
    return frame(
        bar(f"{DAY} 09:25", high=500, low=1),
        bar(f"{DAY} 09:30", high=102, low=99),
        bar(f"{DAY} 09:35", high=103, low=100),
        bar(f"{DAY} 09:40", high=101, low=98),
        bar(f"{DAY} 09:45", high=104, low=101),
        bar(f"{DAY} 09:50", high=103, low=97),
        bar(f"{DAY} 09:55", high=102, low=100),
        bar(f"{DAY} 10:00", high=200, low=50),
    )


@pytest.mark.parametrize(
    ("minutes", "high", "low", "usable_from"),
    [(5, 102, 99, "09:35"), (15, 103, 98, "09:45"), (30, 104, 97, "10:00")],
)
def test_opening_range(morning, minutes, high, low, usable_from):
    out = opening_range(morning, minutes)
    assert len(out) == 1
    row = out.iloc[0]
    assert (row[f"or{minutes}_high"], row[f"or{minutes}_low"]) == (high, low)
    assert row["usable_from"] == at(usable_from)
    assert row["session"] == at("09:30").date()


@pytest.mark.parametrize("missing", ["09:30", "09:35", "09:40"])
def test_no_opening_range_when_one_of_its_bars_is_missing(morning, missing):
    bars = morning[morning["ts"] != at(missing)]
    row = opening_range(bars, 15).iloc[0]
    assert pd.isna(row["or15_high"]) and pd.isna(row["or15_low"])


def test_a_gap_after_the_opening_range_does_not_matter(morning):
    bars = morning[morning["ts"] != at("09:45")]
    assert opening_range(bars, 15).iloc[0]["or15_high"] == 103
    assert pd.isna(opening_range(bars, 30).iloc[0]["or30_high"])


def test_each_session_has_its_own_opening_range(morning):
    other = frame(bar("2024-12-03 09:30", high=12, low=11))
    out = opening_range(pd.concat([morning, other]), 5)
    assert out["or5_high"].tolist() == [102, 12]
    assert out["usable_from"].tolist() == [at("09:35"), at("09:35", "2024-12-03")]


@pytest.mark.parametrize("minutes", [0, -5, 7])
def test_opening_range_must_fit_whole_bars(morning, minutes):
    with pytest.raises(ValueError, match="multiple of 5"):
        opening_range(morning, minutes)


def test_vwap():
    out = vwap(
        frame(
            bar(f"{DAY} 09:25", price=500, volume=1000),  # the pre-market does not count
            bar(f"{DAY} 09:30", price=100, volume=10),
            bar(f"{DAY} 09:35", price=103, volume=20),
            bar(f"{DAY} 09:40", price=98, volume=30),
            bar("2024-12-03 09:30", price=50, volume=5),  # and each day starts again
        )
    )
    # 1000 / 10, then (1000 + 2060) / 30, then (1000 + 2060 + 2940) / 60
    assert out["vwap"].tolist() == [100, 102, 100, 50]
    assert out["usable_from"].tolist() == [at("09:35"), at("09:40"), at("09:45"), at("09:35", "2024-12-03")]


def test_vwap_uses_the_average_price_of_each_bar_not_its_close():
    row = bar(f"{DAY} 09:30", price=100) | {"vwap": 100.4}
    assert vwap(frame(row))["vwap"].tolist() == [100.4]


def test_vwap_without_volume_has_no_value():
    out = vwap(frame(bar(f"{DAY} 09:30", volume=0), bar(f"{DAY} 09:35", price=102, volume=5)))
    assert pd.isna(out["vwap"].iloc[0])
    assert out["vwap"].iloc[1] == 102


@pytest.mark.parametrize("indicator", [vwap, lambda bars: opening_range(bars, 15)])
def test_bars_of_two_stocks_are_rejected(indicator):
    with pytest.raises(ValueError, match="one stock"):
        indicator(frame(bar(f"{DAY} 09:30"), bar(f"{DAY} 09:30", symbol="MSFT")))


def daily(*rows, symbol="AAPL", start="2021-10-01"):
    """One (high, low, close) per weekday."""
    days = pd.bdate_range(start, periods=len(rows))
    return pd.DataFrame(
        [
            {"symbol": symbol, "session": d.date(), "period": "day", "high": h, "low": lo, "close": c}
            for d, (h, lo, c) in zip(days, rows, strict=True)
        ]
    )


def following(bars):
    """The weekday after the last bar."""
    return (pd.Timestamp(bars["session"].iloc[-1]) + pd.offsets.BDay()).date()


def test_atr_with_every_kind_of_true_range():
    bars = daily(
        (50, 10, 100),  # only its close counts
        (103, 101, 102),  # gap up: 103 - 100 = 3
        (104, 99, 100),  # widest inside the day: 104 - 99 = 5
        (97, 96, 96),  # gap down: 100 - 96 = 4
        (106, 96, 100),  # 10
    )
    out = atr(bars, [*bars["session"], following(bars)], n=3)
    assert out["atr3"].iloc[:4].isna().all()
    # (3 + 5 + 4) / 3, then (4 * 2 + 10) / 3
    assert out["atr3"].iloc[4:].tolist() == pytest.approx([4, 6])


def test_atr14_needs_15_days():
    steady = [(101, 99, 100)] * 15
    bars = daily(*steady, (116, 100, 100))
    out = atr(bars, [*bars["session"], following(bars)])
    assert out["atr14"].iloc[:15].isna().all()
    assert out["atr14"].iloc[15:].tolist() == pytest.approx([2, 3])  # then (2 * 13 + 16) / 14


def test_sma50_needs_50_days():
    bars = daily(*[(c, c, c) for c in range(1, 52)])
    out = sma(bars, [*bars["session"], following(bars)])
    assert out["sma50"].iloc[:50].isna().all()
    assert out["sma50"].iloc[50:].tolist() == pytest.approx([25.5, 26.5])


def test_daily_indicators_use_only_earlier_days():
    bars = daily(*[(101, 99, 100)] * 20)
    today = bars["session"].iloc[-1]
    changed = bars.copy()
    changed.loc[changed["session"] == today, ["high", "low", "close"]] = [900, 1, 500]
    for indicator in (atr, lambda b, s: sma(b, s, n=5)):
        with_today = indicator(bars, [today])
        pd.testing.assert_frame_equal(with_today, indicator(changed, [today]))
        pd.testing.assert_frame_equal(with_today, indicator(bars.iloc[:-1], [today]))
        assert with_today["usable_from"].iloc[0] == pd.Timestamp.combine(today, time(4)).tz_localize(TZ)


def test_a_bad_session_is_skipped():
    # 2021-10-25 is the 17th weekday of the month. Its range and close would move both indicators.
    good, bad = [(101, 99, 100)] * 16, (900, 1, 500)
    bars = daily(*good, bad, (103, 99, 101))
    days = [date(2021, 10, 26), date(2021, 10, 27)]
    clean = without_bad_sessions(bars, {("AAPL", date(2021, 10, 25)), ("AAPL", date(2021, 10, 1))})
    assert len(clean) == len(bars) - 2
    assert atr(clean, days)["atr14"].tolist() == pytest.approx([2, (2 * 13 + 4) / 14])
    assert sma(clean, days, n=2)["sma2"].tolist() == pytest.approx([100, 100.5])


def test_bad_sessions_belong_to_one_stock():
    bars = pd.concat([daily((2, 1, 1)), daily((2, 1, 1), symbol="BA")])
    clean = without_bad_sessions(bars, {("BA", date(2021, 10, 1))})
    assert clean["symbol"].tolist() == ["AAPL"]
    assert without_bad_sessions(bars.iloc[:0], set()).empty


def test_no_earlier_days_means_no_value():
    bars = daily((2, 1, 1))
    assert atr(bars, [date(2021, 10, 1)])["atr14"].isna().all()
    assert sma(bars, [date(2021, 10, 1)], n=1)["sma1"].isna().all()


def test_daily_indicators_reject_5_min_bars():
    with pytest.raises(ValueError, match="daily bars"):
        atr(frame(bar(f"{DAY} 09:30")), [date(2024, 12, 2)])


def closes(*prices, start=f"{DAY} 09:30", minutes=5):
    times = pd.date_range(start, periods=len(prices), freq=f"{minutes}min")
    return frame(*[bar(t.strftime("%Y-%m-%d %H:%M"), price=p) for t, p in zip(times, prices, strict=True)])


def test_ema_uses_the_close_of_each_15_min_bar():
    bars = closes(1, 1, 10, 1, 1, 20, 1, 1, 40)
    out = ema_15m(bars, n=2)
    assert pd.isna(out["ema2_15m"].iloc[0])
    # (10 + 20) / 2, then 15 + 2/3 * (40 - 15)
    assert out["ema2_15m"].iloc[1:].tolist() == pytest.approx([15, 15 + 50 / 3])
    assert out["usable_from"].tolist() == [at("09:45"), at("10:00"), at("10:15")]


def test_ema20_needs_20_bars_and_continues_the_next_day():
    first_day = closes(*[100] * 19, minutes=15)
    next_day = closes(121, 142, start="2024-12-03 09:30", minutes=15)
    out = ema_15m(pd.concat([first_day, next_day]))
    assert out["ema20_15m"].iloc[:19].isna().all()
    # (19 * 100 + 121) / 20 = 101.05, then 2/21 of the way to 142
    assert out["ema20_15m"].iloc[19:].tolist() == pytest.approx([101.05, 101.05 + 40.95 * 2 / 21])
    assert out["usable_from"].iloc[19] == at("09:45", "2024-12-03")


def test_ema_with_missing_bars():
    bars = closes(1, 1, 10, 1, 1, 20, 1, 1, 40)
    without_last = ema_15m(bars.drop(index=5), n=1)
    assert without_last["ema1_15m"].tolist() == [10, 1, 40]
    assert without_last["usable_from"].tolist() == [at("09:45"), at("10:00"), at("10:15")]
    without_any = ema_15m(bars.drop(index=[3, 4, 5]), n=1)
    assert without_any["ema1_15m"].tolist() == [10, 40]
    assert without_any["usable_from"].tolist() == [at("09:45"), at("10:15")]


def test_rsi():
    out = rsi_5m(closes(100, 103, 102, 102, 106), n=2)
    assert out["rsi2_5m"].iloc[:2].isna().all()
    # Gains 3 0 0 4 and losses 0 1 0 0: averages 1.5/0.5, 0.75/0.25 and 2.375/0.125
    assert out["rsi2_5m"].iloc[2:].tolist() == pytest.approx([75, 75, 95])
    assert out["usable_from"].iloc[2] == at("09:45")


def test_rsi14_needs_15_bars_and_continues_the_next_day():
    first_day = closes(*[100 + i % 2 for i in range(14)])  # 7 rises and 6 falls of 1
    next_day = closes(100, 114, start="2024-12-03 09:30")  # the gap down is the 7th fall
    out = rsi_5m(pd.concat([first_day, next_day]))
    assert out["rsi14_5m"].iloc[:14].isna().all()
    # Averages 0.5 and 0.5, then (0.5 * 13 + 14) / 14 and 0.5 * 13 / 14
    assert out["rsi14_5m"].iloc[14:].tolist() == pytest.approx([50, 100 * 20.5 / 27])
    assert out["usable_from"].iloc[14] == at("09:35", "2024-12-03")


def test_rsi_limits():
    assert rsi_5m(closes(1, 2, 3), n=2)["rsi2_5m"].iloc[-1] == 100
    assert rsi_5m(closes(3, 2, 1), n=2)["rsi2_5m"].iloc[-1] == 0
    assert pd.isna(rsi_5m(closes(1, 1, 1), n=2)["rsi2_5m"].iloc[-1])  # no moves to compare


@pytest.mark.parametrize("indicator", [ema_15m, rsi_5m])
def test_continuous_indicators_ignore_the_premarket_and_bad_sessions(indicator):
    days = ["2024-12-02", "2024-12-03", "2024-12-04"]
    parts = [closes(*[100 + i % 3 for i in range(78)], start=f"{d} 09:30") for d in days]
    expected = indicator(pd.concat([parts[0], parts[2]]))
    noise = closes(500, 1, start="2024-12-04 09:20")
    bars = without_bad_sessions(pd.concat([*parts, noise]), {("AAPL", date(2024, 12, 3))})
    pd.testing.assert_frame_equal(indicator(bars), expected)


def market_days(count, early=(), start="2024-12-02"):
    """A calendar of weekdays. `early` are the positions of the days that close at 13:00."""
    days = [d.date() for d in pd.bdate_range(start, periods=count)]
    rows = [
        {"date": f"{d}", "open": "09:30", "close": "13:00" if i in early else "16:00"}
        for i, d in enumerate(days)
    ]
    return days, build_calendar(rows, days[0], days[-1])


def volumes(day, **by_time):
    """Bars of one day: volumes(day, t0930=10, t1300=5)."""
    return frame(*[bar(f"{day} {t[1:3]}:{t[3:]}", volume=v) for t, v in by_time.items()])


def value_at(out, day, text):
    return out.set_index("usable_from")["rel_volume"][at(text, day)]


def test_relative_volume_compares_the_same_time_of_day():
    days, calendar = market_days(4)
    bars = pd.concat(
        [
            volumes(days[0], t0925=999, t0930=900, t0935=900),  # older than the last two sessions
            volumes(days[1], t0930=10, t0935=30, t1555=1000),
            volumes(days[2], t0930=30, t0935=10, t1555=1000),
            volumes(days[3], t0925=999, t0930=40, t0935=80),
        ]
    )
    out = relative_volume(bars, calendar, [days[3]], n=2)
    assert value_at(out, days[3], "09:35") == 2  # 40 / 20
    assert value_at(out, days[3], "09:40") == 3  # 120 / 40
    assert value_at(out, days[3], "16:00") == pytest.approx(120 / 1040)
    assert len(out) == 78


def test_relative_volume_needs_14_earlier_sessions():
    days, calendar = market_days(16)
    bars = pd.concat([volumes(d, t0930=10 if i < 14 else 30) for i, d in enumerate(days)])
    out = relative_volume(bars, calendar, days)
    assert out[out["session"] < days[14]]["rel_volume"].isna().all()
    assert value_at(out, days[14], "09:35") == 3
    assert value_at(out, days[15], "09:35") == pytest.approx(30 / (160 / 14))


def test_early_closes_do_not_count_in_the_afternoon():
    days, calendar = market_days(4, early=[2])
    bars = pd.concat(
        [
            volumes(days[0], t0930=10, t1300=10),
            volumes(days[1], t0930=20, t1300=20),
            volumes(days[2], t0930=60),
            volumes(days[3], t0930=80, t1300=40),
        ]
    )
    out = relative_volume(bars, calendar, days[2:], n=2)
    assert value_at(out, days[3], "13:00") == 2  # 80 / mean(20, 60)
    assert value_at(out, days[3], "13:05") == 4  # 120 / mean(20, 40): the early close is left out
    early = out[out["session"] == days[2]]
    assert len(early) == 42
    assert early["usable_from"].max() == at("13:00", days[2])


def test_a_missing_bar_counts_as_zero_volume():
    days, calendar = market_days(3)
    bars = pd.concat(
        [
            volumes(days[0], t0930=10, t0935=10),
            volumes(days[1], t0930=10),  # nothing at 09:35
            volumes(days[2], t0935=30),  # nothing at 09:30
        ]
    )
    out = relative_volume(bars, calendar, [days[2]], n=2)
    assert value_at(out, days[2], "09:35") == 0
    assert value_at(out, days[2], "09:40") == 2  # 30 / mean(20, 10)
    # The same before the first bar of the day arrives.
    before = relative_volume(bars[bars["session"] != days[2]], calendar, [days[2]], n=2)
    assert value_at(before, days[2], "09:35") == 0


def test_relative_volume_skips_bad_sessions():
    days, calendar = market_days(4)
    bars = pd.concat([volumes(d, t0930=v) for d, v in zip(days, (10, 10, 1000, 20), strict=True)])
    clean = without_bad_sessions(bars, {("AAPL", days[2])})
    assert value_at(relative_volume(clean, calendar, [days[3]], n=2), days[3], "09:35") == 2


def test_relative_volume_without_usual_volume_has_no_value():
    days, calendar = market_days(2)
    bars = pd.concat([volumes(days[0], t0935=10), volumes(days[1], t0930=5)])
    out = relative_volume(bars, calendar, [days[1]], n=1)
    assert pd.isna(value_at(out, days[1], "09:35"))
    assert value_at(out, days[1], "09:40") == 0.5


def test_relative_volume_rejects_days_outside_the_calendar():
    days, calendar = market_days(2)
    with pytest.raises(ValueError, match="calendar"):
        relative_volume(volumes(days[0], t0930=1), calendar, [date(2030, 1, 2)])
