"""1B month by month, over two made-up months of 12 stocks: no network and no downloaded data."""

from datetime import date, datetime
from types import SimpleNamespace

import pandas as pd
import pytest

from trading_desk.core.clock import NEW_YORK
from trading_desk.core.config import ROOT, History, load_settings
from trading_desk.data import in_play
from trading_desk.data.history import load_opening
from trading_desk.data.market_calendar import TZ, build_calendar
from trading_desk.data.store import write_if_changed
from trading_desk.engine.card import load_card
from trading_desk.engine.replay import SelectedMinutes, replay
from trading_desk.engine.run_folder import decisions_table, trades_table

HISTORY = History(start=date(2016, 7, 1), locked_from=date(2016, 9, 1))
TRADING = load_settings().trading.model_copy(update={"history": HISTORY})
V0 = load_card(ROOT / "variants" / "v0-base.yaml", TRADING)
CARD = V0.model_copy(update={"id": "in-play", "slots": V0.slots | {"selection": {"impl": "in_play"}}})
STOCKS = [f"S{i:02}" for i in range(12)]
SKIPPED = date(2016, 7, 20)
DAYS = [d.date() for d in pd.bdate_range("2016-07-01", "2016-08-31")]
JULY = [day for day in DAYS if day.month == 7]


def price(day, minute):
    """A breakout at 09:50 every day. It reaches the target on even days, and the stop on odd ones."""
    if minute < 20:
        return 100.0, 100.5, 99.5, 100.0
    if minute < 90:
        return 101.0, 101.4, 100.6, 101.0
    if day.day % 2 == 0:
        return 101.0, 104.0, 100.9, 103.0
    return 101.0, 101.1, 98.0, 99.0


class FakeAlpaca:
    """Each day, two stocks trade more than usual, so the selection changes."""

    def get(self, _, params):
        start, end = pd.Timestamp(params["start"]), pd.Timestamp(params["end"])
        times = pd.date_range(start, end, freq=params["timeframe"].lower())
        day = start.tz_convert(TZ).date()
        bars = {}
        for symbol in params["symbols"].split(","):
            volume = 5000 if int(symbol[1:]) % 6 == day.day % 6 else 1000
            bars[symbol] = [
                dict(zip("tohlc", (t.isoformat(), *price(day, i)), strict=True))
                | {"v": volume, "n": 1, "vw": 100.0}
                for t, i in zip(times, ((times - start).total_seconds() // 60).astype(int), strict=True)
            ]
        return SimpleNamespace(json=lambda: {"bars": bars, "next_page_token": None})


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    folder = tmp_path_factory.mktemp("data")
    days = pd.bdate_range("2016-06-01", "2016-09-30")
    rows = [{"date": f"{d:%Y-%m-%d}", "open": "09:30", "close": "16:00"} for d in days]
    calendar = build_calendar(rows, days[0].date(), days[-1].date())
    write_if_changed(calendar, folder / "calendar.parquet")
    splits = pd.DataFrame({"symbol": ["NONE"], "ex_date": [DAYS[0]], "ratio": [2.0]})
    write_if_changed(splits, folder / "universe" / "splits.parquet")
    lists = pd.DataFrame(
        [(m, s) for m in ("2016-07", "2016-08") for s in STOCKS], columns=["month", "symbol"]
    )
    args = (FakeAlpaca(), folder, calendar, HISTORY)
    in_play.download_opening(*args, lists, [], {SKIPPED}, log=lambda _: None)
    in_play.download_selected(*args, {SKIPPED}, log=lambda _: None)
    return folder


def run(root, sessions=DAYS, trading=TRADING):
    return replay(CARD, trading, sessions, root=root, bad_sessions=frozenset(), skip={SKIPPED})


@pytest.fixture(scope="module")
def both(root):
    return run(root)


def test_every_session_has_its_equity_and_it_follows_the_trades(both):
    assert list(both.equity) == DAYS
    pnl = pd.Series([t.pnl for t in both.trades]).groupby([t.session for t in both.trades]).sum()
    equity = TRADING.account.initial_equity
    for day in DAYS:
        equity += pnl.get(day, 0.0)
        assert both.equity[day] == pytest.approx(equity)


def test_the_second_month_starts_with_the_equity_of_the_first(root, both):
    left = both.equity[JULY[-1]]
    assert left != TRADING.account.initial_equity
    account = TRADING.account.model_copy(update={"initial_equity": left})
    august = run(root, DAYS[len(JULY) :], TRADING.model_copy(update={"account": account}))
    july = run(root, JULY)
    assert july.trades and august.trades
    expected = pd.concat([trades_table(july.trades), trades_table(august.trades)], ignore_index=True)
    pd.testing.assert_frame_equal(trades_table(both.trades), expected)
    assert both.equity == july.equity | august.equity


def test_only_the_stocks_selected_that_day_have_signals(root, both):
    signals = {}
    for decision in both.decisions:
        signals.setdefault(decision.candidate.session, set()).add(decision.candidate.signal.symbol)
    for month in ("2016-07", "2016-08"):
        calendar = pd.read_parquet(root / "calendar.parquet")
        usable = in_play.month_sessions(calendar, HISTORY, month, {SKIPPED})["session"].tolist()
        for day, chosen in in_play.selected_by_day(load_opening(root, HISTORY, month), usable).items():
            assert signals.pop(day) == set(chosen)  # every stock breaks out every day
    assert signals == {}


def test_nothing_happens_on_a_skipped_day(both):
    assert SKIPPED not in {d.candidate.session for d in both.decisions}
    assert SKIPPED not in {t.session for t in both.trades}
    assert both.equity[SKIPPED] == both.equity[date(2016, 7, 19)]
    # On any other day the same prices give ten signals.
    assert len(both.decisions) == 10 * (len(DAYS) - 1)


def test_the_queue_uses_the_relative_volume_of_the_14_sessions(both):
    first = [d.candidate for d in both.decisions if d.candidate.session == DAYS[0]]
    assert all(candidate.rel_volume is not None for candidate in first)
    volumes = [candidate.rel_volume for candidate in first]
    assert volumes == sorted(volumes, reverse=True)
    assert decisions_table(both.decisions).num_rows == len(both.decisions)


@pytest.mark.parametrize("timeframe", ["5min", "1min"])
def test_a_selected_stock_without_bars_stops_the_run(root, timeframe):
    path = in_play.selected_path(root, timeframe, "2016-08")
    original = path.read_bytes()
    bars = pd.read_parquet(path)
    symbol = bars.loc[bars["session"] == date(2016, 8, 10), "symbol"].iloc[0]
    try:
        gone = (bars["symbol"] == symbol) & (bars["session"] == date(2016, 8, 10))
        bars[~gone].to_parquet(path)
        with pytest.raises(RuntimeError, match=f"no {timeframe} bars stored: {symbol} 2016-08-10"):
            run(root)
    finally:
        path.write_bytes(original)


def test_minutes_are_in_real_prices():
    ts = pd.date_range("2016-07-05 09:50", periods=10, freq="1min", tz=NEW_YORK)
    bars = pd.DataFrame({"symbol": "A", "session": date(2016, 7, 5), "ts": ts, "split_factor": 4.0})
    bars[["open", "high", "low", "close"]] = 25.0
    found = SelectedMinutes(bars).inside("A", datetime(2016, 7, 5, 9, 55, tzinfo=NEW_YORK))
    assert found["ts"].tolist() == ts[5:].tolist()
    assert set(found["close"]) == {100.0}
