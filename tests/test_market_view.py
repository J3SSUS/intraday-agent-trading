"""The market view over a small stored history: 70 sessions of two stocks, without network."""

from datetime import date, datetime, timedelta
from types import SimpleNamespace

import pandas as pd
import pytest

from trading_desk.core.clock import NEW_YORK, SimulatedClock
from trading_desk.data.bars import bars_path
from trading_desk.data.history import LockedPeriodError
from trading_desk.data.market_calendar import build_calendar
from trading_desk.data.store import write_if_changed
from trading_desk.features.market_view import NAMES, MarketView

DAYS = [d.date() for d in pd.bdate_range("2024-01-01", periods=70)]
START, BAD, TODAY, LOCKED = DAYS[60], DAYS[64], DAYS[65], DAYS[68]
HISTORY = SimpleNamespace(start=START, locked_from=LOCKED)
BAD_SESSIONS = frozenset({("BA", BAD)})


def stored_bars(symbol):
    """Prices that rise by 1 a day and by 0.01 every 5 minutes, from 08:00 to 16:00."""
    rows, daily = [], []
    for i, day in enumerate(DAYS):
        for j, ts in enumerate(
            pd.date_range(f"{day} 08:00", f"{day} 15:55", freq="5min", tz="America/New_York")
        ):
            price = 100 + i + j / 100
            rows.append(
                {
                    "ts": ts.tz_convert("UTC"),
                    "session": day,
                    "period": "premarket" if j < 18 else "regular",
                    "open": price,
                    "high": price + 0.5,
                    "low": price - 0.5,
                    "close": price - (0.02 if j % 2 == 0 else 0),  # some falls, for the RSI
                    "volume": 100,
                    "trade_count": 1,
                    "vwap": price,
                }
            )
        midnight = pd.Timestamp(day, tz="America/New_York").tz_convert("UTC")
        daily.append(rows[-1] | {"ts": midnight, "period": "day", "high": 102.0 + i, "low": 100.0 + i})
    return pd.DataFrame(rows), pd.DataFrame(daily)


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    folder = tmp_path_factory.mktemp("data")
    calendar = [{"date": f"{d}", "open": "09:30", "close": "16:00"} for d in DAYS]
    write_if_changed(build_calendar(calendar, DAYS[0], DAYS[-1]), folder / "calendar.parquet")
    splits = pd.DataFrame({"symbol": ["NONE"], "ex_date": [DAYS[0]], "ratio": [2.0]})
    write_if_changed(splits, folder / "splits.parquet")
    for symbol in ("AAPL", "BA"):
        for timeframe, bars in zip(("5min", "1day"), stored_bars(symbol), strict=True):
            for month, part in bars.groupby(bars["session"].map(lambda d: f"{d:%Y-%m}")):
                write_if_changed(part, bars_path(folder, timeframe, symbol, month))
    return folder


def at(text, day=TODAY):
    return datetime.fromisoformat(f"{day} {text}").replace(tzinfo=NEW_YORK)


@pytest.fixture(scope="module")
def loaded(root):
    """Built once, because it is never changed. Each test gets its own clock through `view`."""
    return MarketView.load(root, HISTORY, None, ["AAPL", "BA"], BAD_SESSIONS, warmup_sessions=60)


@pytest.fixture
def view(loaded):
    def set_time(text, day=TODAY):
        loaded._clock = SimulatedClock(at(text, day))
        return loaded

    return set_time


def test_a_bar_appears_when_it_ends(view):
    assert view("09:34:59").bars("AAPL").empty
    bars = view("09:35").bars("AAPL")
    assert bars["ts"].tolist() == [at("09:30")]
    assert view("09:44:59").bars("AAPL")["ts"].max() == at("09:35")


def test_premarket_appears_at_0946(view):
    before = view("09:45:59")
    assert before.value("AAPL", "premarket_high") is None
    assert before.value("AAPL", "premarket_bars") is None
    assert set(before.bars("AAPL")["period"]) == {"regular"}
    after = view("09:46")
    assert after.value("AAPL", "premarket_high") == pytest.approx(165 + 0.17 + 0.5)
    assert after.value("AAPL", "premarket_bars") == 18
    assert (after.bars("AAPL")["period"] == "premarket").sum() == 18


@pytest.mark.parametrize(
    ("name", "last_without", "first_with"),
    [
        ("or5_high", "09:34:59", "09:35"),
        ("or15_high", "09:40", "09:45"),
        ("or15_low", "09:44:59", "09:45"),
        ("or30_low", "09:59:59", "10:00"),
        ("vwap", "09:34:59", "09:35"),
        ("rel_volume", "09:34:59", "09:35"),
        ("atr14", "03:59:59", "04:00"),
        ("sma50", "03:59:59", "04:00"),
        ("prev_close", "03:59:59", "04:00"),
        ("prev_high", "03:59:59", "04:00"),
        ("high_5d", "03:59:59", "04:00"),
    ],
)
def test_each_value_has_its_time(view, name, last_without, first_with):
    assert view(last_without).value("AAPL", name) is None
    assert view(first_with).value("AAPL", name) is not None


def test_values(view):
    now = view("09:45")
    assert now.value("AAPL", "or15_high") == pytest.approx(165 + 0.20 + 0.5)
    assert now.value("AAPL", "vwap") == pytest.approx(165.19)
    assert now.value("AAPL", "rel_volume") == 1
    assert now.value("AAPL", "prev_high") == pytest.approx(164 + 0.95 + 0.5)
    assert now.value("AAPL", "prev_close") == pytest.approx(164.95)
    assert now.value("AAPL", "high_5d") == now.value("AAPL", "prev_high")


def test_ema_and_rsi_continue_from_the_previous_day(view):
    early = {name: view("09:34").value("AAPL", name) for name in ("ema20_15m", "rsi14_5m")}
    assert None not in early.values()
    assert early == {name: view("04:00").value("AAPL", name) for name in early}
    assert view("09:35").value("AAPL", "rsi14_5m") != early["rsi14_5m"]
    assert view("09:44").value("AAPL", "ema20_15m") == early["ema20_15m"]
    assert view("09:45").value("AAPL", "ema20_15m") != early["ema20_15m"]


def test_every_value_has_a_name_and_a_value_by_mid_morning(view, loaded):
    assert set(loaded._stocks["AAPL"].values) == NAMES
    assert [name for name in NAMES if view("10:00").value("AAPL", name) is None] == []


def test_bars_of_previous_days(view):
    bars = view("09:40").bars("AAPL", sessions=3)
    assert bars["session"].unique().tolist() == DAYS[63:66]
    assert bars.groupby("session").size().tolist() == [96, 96, 2]
    assert view("09:40").bars("BA", sessions=2)["session"].unique().tolist() == [DAYS[63], TODAY]
    assert view("08:00").bars("AAPL", sessions=2)["session"].unique().tolist() == [DAYS[64]]
    assert len(view("16:00").bars("AAPL", sessions=1000)) == 66 * 96
    with pytest.raises(ValueError, match="at least 1"):
        view("09:40").bars("AAPL", sessions=0)


def test_daily_bars_stop_the_day_before(view):
    assert view("15:55").daily_bars("AAPL")["session"].iloc[-1] == DAYS[64]
    assert view("15:55").daily_bars("BA")["session"].iloc[-1] == DAYS[63]


def test_an_unusable_session(view):
    during = view("10:00", BAD)
    assert not during.is_tradable("BA") and during.is_tradable("AAPL")
    assert {during.value("BA", name) for name in NAMES} == {None}
    assert during.bars("BA").empty
    after = view("10:00")
    assert after.is_tradable("BA")
    assert after.value("BA", "prev_close") == pytest.approx(163.95)  # two days before
    assert after.value("AAPL", "prev_close") == pytest.approx(164.95)


def test_bars_returned_cannot_change_the_view(view):
    bars = view("10:00").bars("AAPL")
    bars["close"] = 0.0
    daily = view("10:00").daily_bars("AAPL")
    daily["close"] = 0.0
    assert (view("10:00").bars("AAPL")["close"] > 0).all()
    assert (view("10:00").daily_bars("AAPL")["close"] > 0).all()


def test_the_view_follows_the_clock(root):
    clock = SimulatedClock(at("09:40"))
    view = MarketView.load(root, HISTORY, clock, ["AAPL"], BAD_SESSIONS, warmup_sessions=60)
    assert view.value("AAPL", "or15_high") is None
    clock.advance_to(at("09:40") + timedelta(minutes=5))
    assert view.value("AAPL", "or15_high") is not None


def test_a_short_warmup_leaves_values_empty(root):
    clock = SimulatedClock(at("10:00", START))
    view = MarketView.load(root, HISTORY, clock, ["AAPL"], BAD_SESSIONS, warmup_sessions=20)
    assert view.value("AAPL", "sma50") is None
    assert view.value("AAPL", "atr14") is not None


def test_errors(view, root):
    with pytest.raises(ValueError, match="unknown value"):
        view("10:00").value("AAPL", "or10_high")
    with pytest.raises(ValueError, match="not loaded"):
        view("10:00").value("MSFT", "vwap")
    for day in (DAYS[59], date(2024, 4, 6)):  # a warm-up session and a Saturday
        with pytest.raises(ValueError, match="not a loaded session"):
            view("10:00", day).value("AAPL", "vwap")
    with pytest.raises(LockedPeriodError):
        MarketView.load(root, HISTORY, None, ["AAPL"], BAD_SESSIONS, START, LOCKED, warmup_sessions=60)
