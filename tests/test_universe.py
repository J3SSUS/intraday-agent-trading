"""The 1B universe, with a fake Alpaca: no network and no keys."""

from datetime import UTC, date, datetime
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

from trading_desk.core.config import ROOT
from trading_desk.data import universe
from trading_desk.data.corporate_actions import correct_splits
from trading_desk.data.history import LockedPeriodError, load_universe, load_universe_month
from trading_desk.data.market_calendar import build_calendar
from trading_desk.data.store import write_if_changed

REVIEW = {"stocks": ["CBOE"], "not_stocks": ["TVIX"], "first_days": [["SIVB", date(2016, 7, 11)]]}


class FakeBars:
    """Monthly bars dated the 1st, as Alpaca does. Symbols depend on `asof`."""

    def __init__(self, rows):
        self.rows, self.requests = rows, []

    def get(self, _, params):
        self.requests.append(params)
        asked = params["symbols"].split(",")
        bars = {
            s: [{"t": f"{day}T05:00:00Z", "o": 1, "h": 1, "l": 1, "c": 1, "v": 10, "vw": 2}]
            for s, day in self.rows
            if s in asked and params["start"] <= day <= params["end"]
        }
        return SimpleNamespace(json=lambda: {"bars": bars, "next_page_token": None})


def test_a_monthly_bar_is_found_when_the_month_starts_on_a_weekend():
    client = FakeBars([("TWX", "2016-10-01")])  # a Saturday: the first session was October 3
    df = universe.fetch_many(
        client, {"TWX"}, "1Month", date(2016, 10, 3), date(2016, 10, 31), date(2016, 10, 3)
    )
    assert df["symbol"].tolist() == ["TWX"]
    assert client.requests[0]["asof"] == "2016-10-03"


def test_daily_bars_keep_the_requested_start():
    client = FakeBars([])
    universe.fetch_many(client, {"TWX"}, "1Day", date(2016, 10, 3), date(2016, 10, 31), None)
    assert client.requests[0]["start"] == "2016-10-03"
    assert "asof" not in client.requests[0]


def test_finra_symbols_leave_out_preferred_shares_and_warrants():
    text = "Date|Symbol|Short|Exempt|Total|Market\n" + "".join(
        f"20230301|{s}|1|0|2|Q\n" for s in ("SIVB", "BRK/B", "BACpL", "ABCw", "GOOGL")
    )
    assert universe.parse_finra(text + "5\n") == {"SIVB", "BRK.B", "GOOGL"}


def test_every_short_symbol_is_tried():
    symbols = universe.every_short_symbol()
    assert len(symbols) == 26 + 26**2 + 26**3 + 26**4
    assert {"F", "GE", "TWX", "YHOO"} <= set(symbols)


def test_an_empty_symbol_list_is_an_error_and_is_not_saved(tmp_path):
    with pytest.raises(RuntimeError, match="probe-2016-01"):
        universe._symbols_file(tmp_path, "probe-2016-01", set)
    assert not list(tmp_path.rglob("*.parquet"))


# --- Lists ---


@pytest.mark.parametrize(
    ("name", "exchange", "fund"),
    [
        ("Invesco QQQ Trust, Series 1", "NASDAQ", True),
        ("Sprott Physical Gold Trust", "ARCA", True),
        ("Alphabet Inc. Depositary Shares representing a 1/20th Interest", "NASDAQ", True),
        ("Digital Realty Trust, Inc.", "NYSE", False),
        ("Alibaba Group Holding Limited American Depositary Shares, each representing eight", "NYSE", False),
        ("Energy Transfer LP Common Units", "NYSE", False),
    ],
)
def test_funds_are_told_apart_by_name_and_exchange(name, exchange, fund):
    assert universe.looks_like_fund(name, exchange) is fund


def test_the_last_run_starts_after_a_gap():
    assert universe.last_run_start(["2016-01", "2016-02", "2016-04", "2016-05"]) == "2016-04"
    assert universe.last_run_start(["2016-11", "2016-12", "2017-01"]) == "2016-11"


@pytest.fixture
def root(tmp_path):
    """ULTI is a company until August and an ETF from October: September has no trading."""
    volume = {
        "2016-06": {"SPY": 900, "TVIX": 800, "AAPL": 500, "ULTI": 400, "CBOE": 300, "SIVB": 200},
        "2016-07": {"SPY": 900, "AAPL": 100, "ULTI": 400, "CBOE": 300, "SIVB": 200},
        "2016-08": {"SPY": 900, "AAPL": 500, "ULTI": 400, "CBOE": 300},
        "2016-09": {"SPY": 900, "AAPL": 500, "CBOE": 300},
        "2016-10": {"SPY": 900, "AAPL": 500, "ULTI": 400, "CBOE": 300},
    }
    for month, v in volume.items():
        df = pd.DataFrame({"symbol": list(v), "dollar_volume": [float(x) for x in v.values()]})
        write_if_changed(df, universe.monthly_path(tmp_path, month))
        write_if_changed(df[["symbol"]], universe.active_path(tmp_path, month))
    names = [
        ("AAPL", "Apple Inc. Common Stock", "NASDAQ"),
        ("CBOE", "Cboe Global Markets, Inc.", "BATS"),
        ("SPY", "SPDR S&P 500 ETF Trust", "ARCA"),
        ("ULTI", "REX IncomeMax Option Strategy ETF", "NASDAQ"),
    ]
    df = pd.DataFrame(names, columns=["symbol", "name", "exchange"])
    write_if_changed(df, tmp_path / "universe" / "names.parquet")
    return tmp_path


def members(lists, month):
    return lists.loc[lists["month"] == month, "symbol"].tolist()


def test_each_list_uses_only_the_previous_month(root):
    lists = universe.build_lists(root, REVIEW, size=3)
    assert lists["month"].unique().tolist() == ["2016-07", "2016-08", "2016-09", "2016-10", "2016-11"]
    assert members(lists, "2016-07") == ["AAPL", "ULTI", "CBOE"]  # ranked with June
    assert members(lists, "2016-08") == ["ULTI", "CBOE", "SIVB"]  # ranked with July


def test_companies_that_disappeared_are_included(root):
    assert "SIVB" in members(universe.build_lists(root, REVIEW), "2016-08")


def test_a_reused_symbol_is_a_fund_only_in_its_last_run(root):
    lists = universe.build_lists(root, REVIEW)
    assert "ULTI" in members(lists, "2016-09")
    assert "ULTI" not in members(lists, "2016-11")


def test_the_review_file_has_no_repeated_or_contradictory_symbols():
    review = yaml.safe_load((ROOT / "config" / "universe_review.yaml").read_text())
    everything = review["stocks"] + review["not_stocks"]
    assert len(everything) == len(set(everything))
    assert all(universe.is_plain(s) for s in everything)


# --- Daily bars ---


class FakeDaily:
    """Daily bars on every weekday, except for the symbols in `missing`."""

    def __init__(self, missing=(), volume=lambda symbol: int.from_bytes(symbol.encode())):
        self.missing, self.volume, self.requests = missing, volume, []

    def get(self, _, params):
        self.requests.append(params)
        days = pd.bdate_range(params["start"], params["end"]).strftime("%Y-%m-%d")
        bars = {
            s: [
                {"t": f"{d}T04:00:00Z", "o": 8, "h": 8, "l": 8, "c": 8, "v": self.volume(s), "vw": 8}
                for d in days
            ]
            for s in params["symbols"].split(",")
            if s not in self.missing
        }
        return SimpleNamespace(json=lambda: {"bars": bars, "next_page_token": None})


@pytest.fixture
def calendar():
    days = pd.bdate_range("2016-04-01", "2016-08-31")
    rows = [{"date": f"{d:%Y-%m-%d}", "open": "09:30", "close": "16:00"} for d in days]
    return build_calendar(rows, date(2016, 4, 1), date(2016, 8, 31))


def download(client, root, calendar, now=datetime(2016, 9, 1, 15, tzinfo=UTC)):
    lists = universe.build_lists(root, REVIEW)
    write_if_changed(lists, root / "universe" / "lists.parquet")
    return universe.download_daily(client, root, calendar, lists, REVIEW, now, log=lambda _: None)


def test_daily_bars_cover_the_lookback_under_the_symbol_of_the_choice(root, calendar):
    client = FakeDaily()
    assert download(client, root, calendar) == 2
    july = min(client.requests, key=lambda p: p["end"])
    assert (july["start"], july["end"], july["asof"]) == ("2016-04-01", "2016-07-29", "2016-06-30")


def test_a_second_daily_download_asks_for_nothing(root, calendar):
    download(FakeDaily(), root, calendar)
    again = FakeDaily()
    assert download(again, root, calendar) == 0
    assert again.requests == []


def test_an_unfinished_month_is_completed(root, calendar):
    assert download(FakeDaily(), root, calendar, datetime(2016, 8, 10, 15, tzinfo=UTC)) == 2
    assert download(FakeDaily(), root, calendar) == 1  # only August


def test_a_member_without_daily_bars_is_an_error(root, calendar):
    with pytest.raises(RuntimeError, match="SIVB"):
        download(FakeDaily(missing={"SIVB"}), root, calendar)


def test_the_reader_stops_before_the_day_and_respects_the_lock(root, calendar):
    download(FakeDaily(), root, calendar)
    write_if_changed(calendar, root / "calendar.parquet")
    days = [date(2016, 7, 5), date(2016, 7, 20)]
    splits = pd.DataFrame({"symbol": ["AAPL", "AAPL"], "ex_date": days, "ratio": [2.0, 4.0]})
    write_if_changed(splits, root / "universe" / "splits.parquet")
    history = SimpleNamespace(start=date(2016, 7, 1), locked_from=date(2016, 8, 1))

    lists, bars = load_universe(root, history, date(2016, 7, 5))
    assert lists["symbol"].iloc[0] == "AAPL"
    assert bars["session"].max() == date(2016, 7, 4)
    assert set(bars.loc[bars["symbol"] == "AAPL", "close"]) == {4.0}  # only the split known that day
    with pytest.raises(LockedPeriodError):
        load_universe(root, history, date(2016, 8, 1))


def test_the_month_reader_includes_the_month_and_respects_the_lock(root, calendar):
    download(FakeDaily(), root, calendar)
    write_if_changed(calendar, root / "calendar.parquet")
    splits = pd.DataFrame({"symbol": ["AAPL"], "ex_date": [date(2016, 7, 20)], "ratio": [4.0]})
    write_if_changed(splits, root / "universe" / "splits.parquet")
    history = SimpleNamespace(start=date(2016, 7, 1), locked_from=date(2016, 8, 1))

    lists, bars = load_universe_month(root, history, "2016-07")
    assert set(bars["symbol"]) == set(lists["symbol"])
    assert bars["session"].max() == date(2016, 7, 29)
    assert bars.loc[bars["symbol"] == "AAPL", "split_factor"].iloc[0] == 4.0
    with pytest.raises(LockedPeriodError):
        load_universe_month(root, history, "2016-08")


def test_monthly_volume_uses_the_symbols_of_the_last_day(tmp_path, calendar, monkeypatch):
    monkeypatch.setattr(universe, "FINRA_START", "2016-04")
    monkeypatch.setattr(universe, "MIN_SYMBOLS", 1)
    finra = "Date|Symbol|Short|Exempt|Total|Market\n20160401|AAPL|1|0|2|Q\n20160401|MRKT|1|0|2|Q\n"
    public = SimpleNamespace(get=lambda _: SimpleNamespace(text=finra))
    alpaca = FakeBars([("AAPL", "2016-07-01"), ("AAPL", "2016-06-01")])
    now = datetime(2016, 7, 5, 15, tzinfo=UTC)
    alpaca.rows += [("AAPL", "2016-04-01"), ("AAPL", "2016-05-01")]
    args = (alpaca, public, tmp_path, calendar, now)
    assert universe.download_monthly(*args, log=lambda _: None) == 3  # July is not finished
    assert {p["asof"] for p in alpaca.requests} == {"2016-04-29", "2016-05-31", "2016-06-30"}
    assert universe.download_monthly(*args, log=lambda _: None) == 0


def test_a_symbol_that_stopped_trading_during_the_month_is_left_out(root, calendar):
    """FB became META in June 2022: the July list must not have FB."""
    universe.active_path(root, "2016-07").unlink()
    now = datetime(2016, 8, 1, 15, tzinfo=UTC)
    for later in ("2016-08", "2016-09", "2016-10"):
        universe.monthly_path(root, later).unlink()
    client = FakeDaily(missing={"ULTI"})
    assert universe.download_active(client, root, calendar, now) == 1
    (request,) = client.requests
    assert request["end"] == request["asof"] == "2016-07-29"
    assert request["start"] < "2016-07-01"  # so that a change of name falls inside the dates
    assert members(universe.build_lists(root, REVIEW), "2016-08") == ["CBOE", "SIVB", "AAPL"]
    assert universe.download_active(client, root, calendar, now) == 0


def test_the_same_company_under_two_symbols_is_an_error(root, calendar):
    universe.active_path(root, "2016-07").unlink()
    for later in ("2016-08", "2016-09", "2016-10"):
        universe.monthly_path(root, later).unlink()
    client = FakeDaily(volume=lambda s: 5 if s in ("ULTI", "CBOE") else len(s) * 100 + ord(s[0]))
    with pytest.raises(RuntimeError, match=r"twice: \['CBOE', 'ULTI'\]"):
        universe.download_active(client, root, calendar, datetime(2016, 8, 1, 15, tzinfo=UTC))


def test_bars_cut_by_a_new_record_are_completed(root, calendar):
    """AAPL gets a new record on July 18. ULTI stops on July 14 and its symbol returns on the 25th."""

    class Cut(FakeDaily):
        def get(self, url, params):
            page = super().get(url, params).json()
            old = params["asof"] < "2016-07-18"
            for symbol, stop, back in (
                ("AAPL", "2016-07-18", "2016-07-18"),
                ("ULTI", "2016-07-15", "2016-07-25"),
            ):
                if symbol in page["bars"]:
                    page["bars"][symbol] = [
                        b
                        for b in page["bars"][symbol]
                        if b["t"][:10] < stop or (not old and b["t"][:10] >= back)
                    ]
            return SimpleNamespace(json=lambda: page)

    assert download(Cut(), root, calendar, datetime(2016, 8, 1, 15, tzinfo=UTC)) == 1
    bars = pd.read_parquet(universe.daily_path(root, "2016-07"))
    last = bars.groupby("symbol")["session"].max()
    assert last["AAPL"] == date(2016, 7, 29)
    assert last["ULTI"] == date(2016, 7, 14)  # another company may have the symbol now
    assert not bars.duplicated(["symbol", "session"]).any()


def test_reviewed_corrections_are_applied_to_the_splits():
    splits = pd.DataFrame(
        {"symbol": ["NVS", "AAPL"], "ex_date": [date(2019, 4, 9), date(2020, 8, 31)], "ratio": [0.2, 4.0]}
    )
    review = {"not_splits": [["NVS", date(2019, 4, 9)]], "missing_splits": [["BTI", date(2017, 2, 14), 2.0]]}
    fixed = correct_splits(splits, review)
    assert list(fixed.itertuples(index=False, name=None)) == [
        ("AAPL", date(2020, 8, 31), 4.0),
        ("BTI", date(2017, 2, 14), 2.0),
    ]


def test_a_symbol_taken_by_another_company_overnight_is_not_joined(root, calendar):
    class Taken(FakeDaily):
        def get(self, url, params):
            page = super().get(url, params).json()
            new = [{**b, "o": 80} for b in page["bars"].get("AAPL", []) if b["t"][:10] >= "2016-07-18"]
            old = [b for b in page["bars"].get("AAPL", []) if b["t"][:10] < "2016-07-18"]
            page["bars"]["AAPL"] = old if params["asof"] < "2016-07-18" else new
            return SimpleNamespace(json=lambda: page)

    download(Taken(), root, calendar, datetime(2016, 8, 1, 15, tzinfo=UTC))
    bars = pd.read_parquet(universe.daily_path(root, "2016-07"))
    assert bars.loc[bars["symbol"] == "AAPL", "session"].max() == date(2016, 7, 15)


def test_bars_of_an_older_company_are_dropped(root, calendar):
    download(FakeDaily(), root, calendar)
    first = pd.read_parquet(universe.daily_path(root, "2016-07")).groupby("symbol")["session"].min()
    assert first["SIVB"] == date(2016, 7, 11)
    assert first["AAPL"] == date(2016, 4, 1)
