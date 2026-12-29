"""The bars of 1B, with a fake Alpaca: no network and no keys."""

from datetime import date
from types import SimpleNamespace

import pandas as pd
import pytest

from trading_desk.data import in_play
from trading_desk.data.history import LockedPeriodError, load_opening
from trading_desk.data.market_calendar import TZ, build_calendar
from trading_desk.data.store import write_if_changed

HISTORY = SimpleNamespace(start=date(2016, 7, 1), locked_from=date(2016, 9, 1))
LISTS = pd.DataFrame(
    [("2016-07", "AAPL"), ("2016-07", "SIVB"), ("2016-08", "AAPL"), ("2016-08", "FB")],
    columns=["month", "symbol"],
)


class FakeAlpaca:
    """5-min bars all day, in pages. It fails on the sessions in `down`."""

    def __init__(self, missing=(), down=(), page_size=4):
        self.missing, self.down, self.page_size = missing, down, page_size
        self.requests = []

    def get(self, _, params):
        self.requests.append(params)
        start, end = pd.Timestamp(params["start"]), pd.Timestamp(params["end"])
        day = start.tz_convert(TZ).date()
        if day in self.down:
            raise RuntimeError("HTTP 500")
        rows = [
            (
                symbol,
                {"t": f"{t:%Y-%m-%dT%H:%M:%SZ}", **dict.fromkeys("ohlc", 80.0), "v": 10, "n": 1, "vw": 80.0},
            )
            for symbol in params["symbols"].split(",")
            if symbol not in self.missing
            for t in pd.date_range(f"{day} 09:30", f"{day} 15:55", freq="5min", tz=TZ).tz_convert("UTC")
            if start <= t <= end
        ]
        i = int(params.get("page_token", 0))
        bars = {}
        for symbol, bar in rows[i : i + self.page_size]:
            bars.setdefault(symbol, []).append(bar)
        token = str(i + self.page_size) if i + self.page_size < len(rows) else None
        return SimpleNamespace(json=lambda: {"bars": bars, "next_page_token": token})

    @property
    def days(self):
        return {pd.Timestamp(p["start"]).tz_convert(TZ).date() for p in self.requests}


@pytest.fixture
def calendar():
    days = pd.bdate_range("2016-05-02", "2016-10-31")
    rows = [{"date": f"{d:%Y-%m-%d}", "open": "09:30", "close": "16:00"} for d in days]
    return build_calendar(rows, date(2016, 5, 2), date(2016, 10, 31))


def download(client, root, calendar, skip=(), months=None, lists=LISTS, first_days=()):
    return in_play.download_opening(
        client, root, calendar, HISTORY, lists, first_days, skip, months, log=lambda _: None
    )


def stored(root, month):
    return pd.read_parquet(in_play.opening_path(root, month))


def test_only_the_first_15_minutes_are_stored(tmp_path, calendar):
    assert download(FakeAlpaca(), tmp_path, calendar) == 2
    july = stored(tmp_path, "2016-07")
    assert july.columns.tolist() == in_play.IN_PLAY_SCHEMA.names
    assert set(july["ts"].dt.tz_convert(TZ).dt.strftime("%H:%M")) == {"09:30", "09:35", "09:40"}
    assert set(july["period"]) == {"regular"}
    assert (july.groupby(["symbol", "session"]).size() == 3).all()  # also across pages


def test_each_month_has_the_14_sessions_before_it(tmp_path, calendar):
    download(FakeAlpaca(), tmp_path, calendar)
    days = sorted(set(stored(tmp_path, "2016-08")["session"]))
    assert len([d for d in days if d < date(2016, 8, 1)]) == 14
    assert (days[0], days[-1]) == (date(2016, 7, 12), date(2016, 8, 31))


def test_a_skipped_day_is_replaced_by_an_earlier_session(tmp_path, calendar):
    skip = {date(2016, 7, 25), date(2016, 8, 10)}
    client = FakeAlpaca()
    download(client, tmp_path, calendar, skip)
    days = sorted(set(stored(tmp_path, "2016-08")["session"]))
    assert len([d for d in days if d < date(2016, 8, 1)]) == 14
    assert days[0] == date(2016, 7, 11)
    assert not skip & client.days


def test_requests_use_the_symbols_of_the_day_the_list_was_made(tmp_path, calendar):
    client = FakeAlpaca()
    download(client, tmp_path, calendar, months=["2016-08"])
    assert {p["symbols"] for p in client.requests} == {"AAPL,FB"}
    assert {p["asof"] for p in client.requests} == {"2016-07-29"}
    assert {(p["feed"], p["adjustment"], p["timeframe"]) for p in client.requests} == {("sip", "raw", "5Min")}


def test_a_finished_month_is_not_requested_again(tmp_path, calendar):
    download(FakeAlpaca(), tmp_path, calendar)
    files = sorted(tmp_path.rglob("*.parquet"))
    before = [(f.read_bytes(), f.stat().st_mtime_ns) for f in files]
    again = FakeAlpaca()
    assert download(again, tmp_path, calendar) == 0
    assert again.requests == []
    assert [(f.read_bytes(), f.stat().st_mtime_ns) for f in files] == before


def test_an_interrupted_download_continues_with_the_missing_month(tmp_path, calendar):
    with pytest.raises(RuntimeError, match="HTTP 500"):
        download(FakeAlpaca(down={date(2016, 8, 15)}), tmp_path, calendar)
    assert [p.name for p in tmp_path.rglob("*.parquet")] == ["2016-07.parquet"]
    client = FakeAlpaca()
    assert download(client, tmp_path, calendar) == 1
    assert {p["asof"] for p in client.requests} == {"2016-07-29"}  # only August


def test_a_month_is_requested_again_if_its_list_or_its_sessions_change(tmp_path, calendar):
    download(FakeAlpaca(), tmp_path, calendar)
    changed = LISTS.replace("FB", "META")
    assert download(FakeAlpaca(), tmp_path, calendar, lists=changed) == 1
    assert download(FakeAlpaca(), tmp_path, calendar, {date(2016, 7, 25)}, lists=changed) == 1


def test_nothing_is_requested_from_the_locked_period(tmp_path, calendar):
    client = FakeAlpaca()
    download(client, tmp_path, calendar)
    assert max(client.days) == date(2016, 8, 31)
    locked = FakeAlpaca()
    with pytest.raises(LockedPeriodError):
        download(locked, tmp_path / "other", calendar, months=["2016-08", "2016-09"])
    assert locked.requests == []


def test_a_stock_without_bars_is_left_out_but_an_empty_session_is_an_error(tmp_path, calendar):
    download(FakeAlpaca(missing={"SIVB"}), tmp_path, calendar, months=["2016-07"])
    assert set(stored(tmp_path, "2016-07")["symbol"]) == {"AAPL"}
    with pytest.raises(RuntimeError, match="no opening bars"):
        download(FakeAlpaca(missing={"AAPL", "FB"}), tmp_path, calendar, months=["2016-08"])


def test_bars_of_an_older_company_are_dropped(tmp_path, calendar):
    download(FakeAlpaca(), tmp_path, calendar, first_days=[("SIVB", date(2016, 7, 11))])
    first = stored(tmp_path, "2016-07").groupby("symbol")["session"].min()
    assert first["SIVB"] == date(2016, 7, 11)
    assert first["AAPL"] == date(2016, 6, 13)


def test_a_month_without_a_list_is_an_error(tmp_path, calendar):
    with pytest.raises(ValueError, match="no list for 2016-08"):
        download(FakeAlpaca(), tmp_path, calendar, lists=LISTS[LISTS["month"] == "2016-07"])


def test_the_reader_applies_splits_and_respects_the_lock(tmp_path, calendar):
    download(FakeAlpaca(), tmp_path, calendar)
    write_if_changed(calendar, tmp_path / "calendar.parquet")
    splits = pd.DataFrame({"symbol": ["AAPL"], "ex_date": [date(2016, 7, 20)], "ratio": [4.0]})
    write_if_changed(splits, tmp_path / "universe" / "splits.parquet")

    bars = load_opening(tmp_path, HISTORY, "2016-07")
    assert str(bars["ts"].dt.tz) == TZ
    aapl = bars[bars["symbol"] == "AAPL"].set_index("session")
    before, after = aapl.loc[date(2016, 7, 19)], aapl.loc[date(2016, 7, 20)]
    assert set(before["close"]) == {20.0} and set(before["volume"]) == {40}
    assert set(before["close"] * before["split_factor"]) == {80.0}
    assert set(after["close"]) == {80.0} and set(after["volume"]) == {10}
    with pytest.raises(LockedPeriodError):
        load_opening(tmp_path, HISTORY, "2016-09")
