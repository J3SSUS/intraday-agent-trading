"""Dividends as they are read: Alpaca's table plus the reviewed ones, inside the development period."""

from datetime import date

import pandas as pd
import pytest
import yaml

from trading_desk.core.config import History
from trading_desk.data.history import DIVIDENDS_REVIEW, LockedPeriodError, load_dividends
from trading_desk.data.market_calendar import build_calendar
from trading_desk.data.store import write_if_changed

HISTORY = History(start=date(2018, 3, 1), locked_from=date(2018, 9, 3))
JUNE = date(2018, 6, 15)


def write_dividends(root, rows):
    df = pd.DataFrame(rows, columns=["symbol", "ex_date", "amount"])
    write_if_changed(df, root / "dividends.parquet")


@pytest.fixture
def root(tmp_path):
    days = pd.bdate_range("2018-02-01", "2018-09-28")
    rows = [{"date": f"{d:%Y-%m-%d}", "open": "09:30", "close": "16:00"} for d in days]
    calendar = build_calendar(rows, days[0].date(), days[-1].date())
    write_if_changed(calendar, tmp_path / "calendar.parquet")
    write_dividends(
        tmp_path,
        [
            ("AAPL", date(2018, 5, 11), 0.73),
            ("AAPL", JUNE, 0.5),
            ("SPY", date(2018, 2, 16), 1.0),
            ("SPY", date(2018, 3, 16), 1.096775),
            ("SPY", date(2018, 9, 21), 1.322611),
        ],
    )
    return tmp_path


def test_june_2018_is_added_once_from_the_reviewed_file(root):
    spy = load_dividends(root, HISTORY).query("symbol == 'SPY'")
    assert spy["ex_date"].tolist() == [date(2018, 3, 16), JUNE]
    assert spy["amount"].tolist() == [1.096775, 1.2456]


def test_a_dividend_that_alpaca_already_has_is_an_error(root):
    write_dividends(root, [("SPY", JUNE, 1.245568)])
    with pytest.raises(ValueError, match="already in the table: SPY 2018-06-15"):
        load_dividends(root, HISTORY)


def test_a_dividend_reviewed_twice_is_an_error(root, tmp_path):
    twice = tmp_path / "twice.yaml"
    twice.write_text(yaml.safe_dump(yaml.safe_load(DIVIDENDS_REVIEW.read_text()) * 2))
    with pytest.raises(ValueError, match="SPY 2018-06-15"):
        load_dividends(root, HISTORY, review=twice)


@pytest.mark.parametrize("change", [{"sources": []}, {"amount": 0}])
def test_a_reviewed_dividend_needs_an_amount_and_sources(root, tmp_path, change):
    review = tmp_path / "review.yaml"
    review.write_text(yaml.safe_dump([yaml.safe_load(DIVIDENDS_REVIEW.read_text())[0] | change]))
    with pytest.raises(ValueError, match="needs a positive amount and its sources"):
        load_dividends(root, HISTORY, review=review)


def test_locked_dates_are_refused(root):
    with pytest.raises(LockedPeriodError):
        load_dividends(root, HISTORY, end=date(2018, 9, 28))


def test_only_the_dates_requested_are_returned(root):
    found = load_dividends(root, HISTORY, date(2018, 5, 1), date(2018, 5, 31))
    assert found["ex_date"].tolist() == [date(2018, 5, 11)]
