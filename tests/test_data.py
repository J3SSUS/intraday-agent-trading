"""Historical data, with a fake Alpaca: no network and no keys."""

from datetime import UTC, date, datetime
from types import SimpleNamespace

import pandas as pd
import pyarrow.parquet as pq
import pytest
import requests

from trading_desk.core.config import ROOT
from trading_desk.data import macro
from trading_desk.data.bars import bars_path, download_bars
from trading_desk.data.corporate_actions import adjust_for_splits, download_corporate_actions
from trading_desk.data.history import LockedPeriodError, development_dates, load_bars, load_vix
from trading_desk.data.http import HttpClient, RateLimiter
from trading_desk.data.market_calendar import TZ, build_calendar, finished_sessions, trading_sessions
from trading_desk.data.quality import check_bars, off_calendar_bars
from trading_desk.data.store import write_if_changed

# Thanksgiving week of 2024 and the first days of December: a holiday and a 13:00 close.
DAYS = {
    "2024-11-26": "16:00",
    "2024-11-27": "16:00",
    "2024-11-29": "13:00",
    "2024-12-02": "16:00",
    "2024-12-03": "16:00",
}
NOW = datetime(2024, 12, 4, 15, tzinfo=UTC)
HISTORY = SimpleNamespace(start=date(2024, 11, 27), locked_from=date(2024, 12, 3))


def bar(ts, price=100.0):
    t = pd.Timestamp(ts, tz=TZ).tz_convert("UTC").isoformat().replace("+00:00", "Z")
    return {"t": t, "o": price, "h": price, "l": price, "c": price, "v": 10, "n": 1, "vw": price}


def full_day(day, minutes=5):
    """Every bar from 04:00 to 20:00, after-hours included, as Alpaca sends them."""
    return [bar(t) for t in pd.date_range(f"{day} 04:00", f"{day} 19:55", freq=f"{minutes}min")]


class FakeAlpaca:
    """Serves bars in pages and records each request."""

    def __init__(self, bars, page_size=150):
        self.bars, self.page_size, self.requests = bars, page_size, []

    def get(self, url, params):
        self.requests.append((url, params))
        start, end = pd.Timestamp(params["start"]), pd.Timestamp(params["end"])
        rows = [b for b in self.bars[params["timeframe"]] if start <= pd.Timestamp(b["t"]) <= end]
        i = int(params.get("page_token", 0))
        more = i + self.page_size < len(rows)
        page = {
            "bars": rows[i : i + self.page_size],
            "next_page_token": str(i + self.page_size) if more else None,
        }
        return SimpleNamespace(json=lambda: page)


@pytest.fixture
def calendar():
    rows = [{"date": d, "open": "09:30", "close": c} for d, c in DAYS.items()]
    return build_calendar(rows, date(2024, 11, 26), date(2024, 12, 3))


def all_bars():
    return {"5Min": [b for d in DAYS for b in full_day(d)], "1Day": [bar(d) for d in DAYS]}


def download(client, root, calendar, timeframe="5min", now=NOW):
    return download_bars(
        client, root, calendar, ["AAPL"], timeframe, "2024-11", "2024-12", now, log=lambda _: None
    )


@pytest.fixture
def stored(tmp_path, calendar):
    write_if_changed(calendar, tmp_path / "calendar.parquet")
    client = FakeAlpaca(all_bars())
    for timeframe in ("5min", "1day"):
        download(client, tmp_path, calendar, timeframe)
    splits = pd.DataFrame({"symbol": ["AAPL"], "ex_date": [date(2024, 12, 2)], "ratio": [4.0]})
    write_if_changed(splits, tmp_path / "splits.parquet")
    return tmp_path


# --- Calendar ---


def test_calendar_has_holidays_and_early_closes(calendar):
    kinds = {str(r.session): r.kind for r in calendar.itertuples()}
    assert kinds["2024-11-28"] == "holiday"
    assert kinds["2024-11-29"] == "early_close"
    assert kinds["2024-12-02"] == "regular"
    assert "2024-11-30" not in kinds
    assert len(trading_sessions(calendar)) == 5


def test_calendar_follows_daylight_saving():
    rows = [{"date": d, "open": "09:30", "close": "16:00"} for d in ("2024-03-08", "2024-03-11")]
    cal = build_calendar(rows, date(2024, 3, 8), date(2024, 3, 11))
    assert cal["open"].dt.strftime("%H:%M").tolist() == ["14:30", "13:30"]


def test_todays_session_is_not_finished(calendar):
    late_evening = datetime(2024, 12, 4, 4, 30, tzinfo=UTC)  # still December 3 in New York
    assert finished_sessions(calendar, late_evening)["session"].max() == date(2024, 12, 2)


# --- Download ---


def test_bars_are_split_by_month_and_limited_to_the_session(stored):
    november = pd.read_parquet(bars_path(stored, "5min", "AAPL", "2024-11"))
    counts = november.groupby(["session", "period"]).size()
    assert counts[date(2024, 11, 26)].to_dict() == {"premarket": 66, "regular": 78}
    assert counts[date(2024, 11, 29)].to_dict() == {"premarket": 66, "regular": 42}
    december = pd.read_parquet(bars_path(stored, "5min", "AAPL", "2024-12"))
    assert set(december["session"]) == {date(2024, 12, 2), date(2024, 12, 3)}


def test_requests_ask_for_raw_sip_bars(tmp_path, calendar):
    client = FakeAlpaca(all_bars())
    download(client, tmp_path, calendar)
    assert len(client.requests) > 1  # several pages
    assert all(p["feed"] == "sip" and p["adjustment"] == "raw" for _, p in client.requests)


def test_a_second_download_changes_nothing(stored, calendar):
    files = sorted(stored.rglob("*.parquet"))
    before = [(f.read_bytes(), f.stat().st_mtime_ns) for f in files]
    client = FakeAlpaca(all_bars())
    assert download(client, stored, calendar) == 0
    assert client.requests == []
    assert [(f.read_bytes(), f.stat().st_mtime_ns) for f in files] == before


def test_an_interrupted_download_resumes_with_the_missing_month(stored, calendar):
    november, december = (bars_path(stored, "5min", "AAPL", m) for m in ("2024-11", "2024-12"))
    kept, content = november.stat().st_mtime_ns, pq.read_table(december)
    december.unlink()
    client = FakeAlpaca(all_bars())
    assert download(client, stored, calendar) == 1
    assert all(p["start"].startswith("2024-12-01") for _, p in client.requests)
    assert november.stat().st_mtime_ns == kept
    assert pq.read_table(december).equals(content)


def test_an_unfinished_month_is_completed_later(tmp_path, calendar):
    client = FakeAlpaca(all_bars())
    assert download(client, tmp_path, calendar, now=datetime(2024, 12, 3, 15, tzinfo=UTC)) == 2
    assert download(client, tmp_path, calendar) == 1  # only December
    december = pd.read_parquet(bars_path(tmp_path, "5min", "AAPL", "2024-12"))
    assert december["session"].nunique() == 2


def test_a_month_without_bars_is_an_error(tmp_path, calendar):
    with pytest.raises(RuntimeError, match="AAPL 5min 2024-11"):
        download(FakeAlpaca({"5Min": [], "1Day": []}), tmp_path, calendar)
    assert not list(tmp_path.rglob("*.parquet"))


# --- HTTP client ---


def test_rate_limit_spaces_the_calls():
    now, waits = [0.0], []

    def sleep(seconds):
        waits.append(seconds)
        now[0] += seconds

    limiter = RateLimiter(120, clock=lambda: now[0], sleep=sleep)
    for _ in range(4):
        limiter.wait()
    assert waits == pytest.approx([0.5, 0.5, 0.5])


class FakeSession:
    def __init__(self, *answers):
        self.answers, self.calls = list(answers), 0

    def get(self, *_, **__):
        self.calls += 1
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return SimpleNamespace(status_code=answer, text="bad key SECRET")


def http(session):
    return HttpClient(secrets=("SECRET",), session=session, sleep=lambda _: None, attempts=3)


def test_temporary_errors_are_retried():
    session = FakeSession(429, requests.ConnectionError("reset"), 200)
    assert http(session).get("https://x").status_code == 200


def test_errors_never_show_keys():
    session = FakeSession(403)
    with pytest.raises(RuntimeError, match="HTTP 403") as e:
        http(session).get("https://x", {"api_key": "SECRET"})
    assert session.calls == 1  # not worth retrying
    assert "SECRET" not in str(e.value)

    broken = FakeSession(*[requests.ConnectionError("https://x?api_key=SECRET")] * 3)
    with pytest.raises(RuntimeError, match="ConnectionError") as e:
        http(broken).get("https://x")
    assert "SECRET" not in str(e.value)


# --- Splits ---


def test_corporate_actions_join_every_page(tmp_path):
    split = {"symbol": "AAPL", "ex_date": "2020-08-31", "new_rate": 4, "old_rate": 1}
    reverse = {"symbol": "GE", "ex_date": "2021-08-02", "new_rate": 1, "old_rate": 8}
    dividend = {"symbol": "JPM", "ex_date": "2024-01-04", "rate": 1.05}
    pages = [
        {"corporate_actions": {"forward_splits": [split]}, "next_page_token": "p2"},
        {"corporate_actions": {"reverse_splits": [reverse], "cash_dividends": [dividend]}},
    ]
    client = SimpleNamespace(get=lambda _, p: SimpleNamespace(json=lambda: pages["page_token" in p]))
    args = (client, tmp_path, ["AAPL", "GE", "JPM"], date(2016, 1, 1), date(2024, 12, 31))
    assert download_corporate_actions(*args) == {"splits": True, "dividends": True}
    assert pd.read_parquet(tmp_path / "splits.parquet")["ratio"].tolist() == [4.0, 0.125]
    assert pd.read_parquet(tmp_path / "dividends.parquet")["amount"].tolist() == [1.05]
    assert download_corporate_actions(*args) == {"splits": False, "dividends": False}


def test_split_adjustment_ignores_splits_after_the_as_of_date():
    days = [date(2020, 8, 28), date(2020, 8, 31), date(2022, 8, 25)]
    bars = pd.DataFrame({"symbol": "TSLA", "session": days, "volume": 10})
    bars = bars.assign(open=1500.0, high=1500.0, low=1500.0, close=1500.0, vwap=1500.0)
    splits = pd.DataFrame({"symbol": "TSLA", "ex_date": days[1:], "ratio": [5.0, 3.0]})
    assert adjust_for_splits(bars, splits, days[0])["close"].tolist() == [1500, 1500, 1500]
    assert adjust_for_splits(bars, splits, days[1])["close"].tolist() == [300, 1500, 1500]
    both = adjust_for_splits(bars, splits, days[2])
    assert both["close"].tolist() == [100, 500, 1500]
    assert both["volume"].tolist() == [150, 30, 10]
    assert (both["close"] * both["split_factor"]).tolist() == [1500, 1500, 1500]


# --- Quality ---


def test_complete_data_has_no_problems(stored, calendar):
    for timeframe in ("5min", "1day"):
        totals, gaps = check_bars(stored, calendar, ["AAPL"], timeframe, NOW)
        assert totals[["missing", "duplicated", "out_of_session"]].to_numpy().sum() == 0
        assert gaps.empty
    totals, _ = check_bars(stored, calendar, ["AAPL"], "5min", NOW)
    assert totals.set_index("period")["expected"].to_dict() == {"premarket": 5 * 66, "regular": 4 * 78 + 42}


def test_quality_finds_missing_duplicated_and_out_of_session_bars(tmp_path, calendar):
    bars = [b for d in DAYS if d != "2024-12-02" for b in full_day(d)]
    gone = {bar(t)["t"] for t in ("2024-11-26 10:00", "2024-11-26 10:05", "2024-11-27 08:00")}
    bars = [b for b in bars if b["t"] not in gone] + [bar("2024-11-27 12:00")]
    bars += [bar("2024-11-28 11:00"), bar("2024-11-26 03:55")]  # a holiday, and before 04:00
    download(FakeAlpaca({"5Min": bars}), tmp_path, calendar)

    # A bar the download would have dropped, written by hand.
    path = bars_path(tmp_path, "5min", "AAPL", "2024-11")
    table = pq.read_table(path)
    odd = table.to_pandas().tail(1).assign(ts=pd.Timestamp("2024-11-29 14:00", tz=TZ).tz_convert("UTC"))
    with_odd = pd.concat([table.to_pandas(), odd])
    pq.write_table(table.from_pandas(with_odd, schema=table.schema, preserve_index=False), path)

    totals, gaps = check_bars(tmp_path, calendar, ["AAPL"], "5min", NOW)
    regular = totals.set_index("period").loc["regular"]
    assert regular[["missing", "duplicated", "out_of_session"]].tolist() == [2 + 78, 1, 1]
    premarket = totals.set_index("period").loc["premarket"]
    assert premarket[["missing", "duplicated", "out_of_session"]].tolist() == [1 + 66, 0, 0]
    assert set(gaps.loc[gaps["whole_session"], "session"].astype(str)) == {"2024-12-02"}
    assert off_calendar_bars(tmp_path, ["AAPL"], "5min")["bars"].tolist() == [2]


# --- Locked period ---


def test_development_dates_stop_before_the_locked_period(calendar):
    dates = development_dates(calendar, HISTORY)
    assert dates == [date(2024, 11, 27), date(2024, 11, 29), date(2024, 12, 2)]


def test_locked_dates_need_the_final_evaluation_flag(calendar):
    with pytest.raises(LockedPeriodError, match="2024-12-03"):
        development_dates(calendar, HISTORY, end=HISTORY.locked_from)
    with pytest.raises(LockedPeriodError):
        development_dates(calendar, HISTORY, HISTORY.locked_from, date(2024, 12, 31))
    locked = development_dates(
        calendar, HISTORY, HISTORY.locked_from, HISTORY.locked_from, final_evaluation=True
    )
    assert locked == [date(2024, 12, 3)]


def test_development_does_not_start_before_the_backtest_period(calendar):
    with pytest.raises(ValueError, match="warmup_sessions"):
        development_dates(calendar, HISTORY, start=date(2024, 11, 26))


def test_readers_refuse_the_locked_period(stored):
    for timeframe in ("5min", "1day"):
        assert load_bars(stored, HISTORY, ["AAPL"], timeframe)["session"].max() == date(2024, 12, 2)
        with pytest.raises(LockedPeriodError):
            load_bars(stored, HISTORY, ["AAPL"], timeframe, end=date(2024, 12, 3))
    vix = pd.DataFrame({"date": [date(2024, 12, 2), date(2024, 12, 3)], "close": [13.0, 14.0]})
    write_if_changed(vix, stored / "vix.parquet")
    assert load_vix(stored, HISTORY)["date"].tolist() == [date(2024, 12, 2)]
    with pytest.raises(LockedPeriodError):
        load_vix(stored, HISTORY, end=date(2024, 12, 3))


def test_load_bars_adds_warmup_and_adjusts_for_splits(stored):
    bars = load_bars(
        stored, HISTORY, ["AAPL"], "5min", date(2024, 12, 2), date(2024, 12, 2), warmup_sessions=2
    )
    by_day = bars.groupby("session")["close"].first()
    assert by_day.to_dict() == {date(2024, 11, 27): 25, date(2024, 11, 29): 25, date(2024, 12, 2): 100}
    assert str(bars["ts"].dt.tz) == TZ
    with pytest.raises(ValueError, match="only 3 sessions"):
        load_bars(stored, HISTORY, ["AAPL"], "5min", date(2024, 12, 2), warmup_sessions=4)
    with pytest.raises(ValueError, match="MSFT"):
        load_bars(stored, HISTORY, ["AAPL", "MSFT"], "5min")


# It writes a run's results and never reads them: checked below.
RUN_FOLDER = ROOT / "src" / "trading_desk" / "engine" / "run_folder.py"
READING_CALLS = ("read_parquet", "read_table", "parquetfile", "parquetdataset", "duckdb", "load_bars")


def test_only_the_data_package_reads_parquet():
    """Any other module would be able to skip the lock."""
    src = ROOT / "src" / "trading_desk"
    others = [f for f in src.rglob("*.py") if f.parent != src / "data" and f != RUN_FOLDER]
    assert others
    assert [f.name for f in others if "parquet" in f.read_text(encoding="utf-8").lower()] == []


def test_the_run_folder_only_writes_parquet():
    text = RUN_FOLDER.read_text(encoding="utf-8").lower()
    assert [call for call in READING_CALLS if call in text] == []


# --- VIX and macro dates ---


def test_vix_file_is_parsed():
    text = "DATE,OPEN,HIGH,LOW,CLOSE\n01/03/2024,14,15,13,14.04\n01/02/2024,13,14,13,13.2\n"
    vix = macro.parse_vix(text)
    assert vix["date"].tolist() == [date(2024, 1, 2), date(2024, 1, 3)]
    assert vix["close"].tolist() == [13.2, 14.04]
    with pytest.raises(ValueError, match="empty"):
        macro.parse_vix(text.replace("14.04", ""))


def test_fomc_list_is_complete():
    fomc = macro.load_fomc(ROOT / "config" / "fomc.yaml")
    assert not fomc["date"].duplicated().any()
    scheduled = fomc.loc[fomc["scheduled"], "date"]
    per_year = scheduled.map(lambda d: d.year).value_counts().to_dict()
    assert per_year.pop(2020) == 7  # the March meeting was cancelled
    assert set(range(2016, 2027)) - {2020} <= set(per_year)
    assert set(per_year.values()) == {8}
    assert all(d.weekday() < 5 for d in scheduled)


def test_macro_dates_are_stored_and_missing_upcoming_dates_reported(tmp_path):
    def get(_, params):
        days = (
            ["2024-01-11", "2024-12-11"] if params["release_id"] == macro.RELEASES["cpi"] else ["2024-01-05"]
        )
        return SimpleNamespace(json=lambda: {"release_dates": [{"date": d} for d in days]})

    fomc = pd.DataFrame(
        [(date(2015, 12, 16), "fomc", True), (date(2024, 12, 18), "fomc", True)],
        columns=["date", "event", "scheduled"],
    )
    args = (SimpleNamespace(get=get), tmp_path, "key", date(2016, 1, 1), fomc)
    assert macro.download_macro_dates(*args) is True
    assert macro.download_macro_dates(*args) is False
    dates = pd.read_parquet(tmp_path / "macro_dates.parquet")
    assert dates["date"].min() == date(2024, 1, 5)
    missing = macro.events_without_upcoming_date(dates, date(2024, 12, 1))
    assert missing == ["employment", "gdp", "pce", "ppi", "retail_sales"]


def test_one_minute_bars_keep_only_the_regular_session(tmp_path, calendar):
    write_if_changed(calendar, tmp_path / "calendar.parquet")
    bars = {"1Min": [b for d in DAYS for b in full_day(d, minutes=1)]}
    bars["1Min"] = [b for b in bars["1Min"] if b["t"] != bar("2024-11-27 10:07")["t"]]
    assert download(FakeAlpaca(bars), tmp_path, calendar, "1min") == 2
    stored = pd.concat(pd.read_parquet(p) for p in sorted((tmp_path / "bars" / "1min").rglob("*.parquet")))
    assert set(stored["period"]) == {"regular"}
    per_day = stored.groupby("session").size()
    assert per_day[date(2024, 11, 26)] == 390
    assert per_day[date(2024, 11, 29)] == 210  # closes at 13:00
    totals, gaps = check_bars(tmp_path, calendar, ["AAPL"], "1min", NOW)
    assert totals[["missing", "duplicated", "out_of_session"]].sum().tolist() == [1, 0, 0]
    assert gaps["session"].tolist() == [pd.Timestamp("2024-11-27")]
    assert download(FakeAlpaca(bars), tmp_path, calendar, "1min") == 0  # nothing left to request
