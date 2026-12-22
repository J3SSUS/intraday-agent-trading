"""Buy-and-hold SPY, against a case worked out by hand."""

from datetime import date

import pandas as pd
import pytest

from trading_desk.data.corporate_actions import adjust_for_splits
from trading_desk.eval.benchmark import buy_and_hold
from trading_desk.eval.metrics import net_return

DAYS = [date(2024, 3, d) for d in (4, 5, 6)]


def make_bars():
    """What really traded: 100 to 110, then 100, then 55 after a 2-for-1 split."""
    raw = pd.DataFrame(
        {
            "symbol": "SPY",
            "session": DAYS,
            "open": [100.0, 110.0, 50.0],
            "close": [110.0, 100.0, 55.0],
            "volume": 1.0,
        }
    )
    raw = raw.assign(high=raw["close"], low=raw["close"], vwap=raw["close"])
    splits = pd.DataFrame({"symbol": ["SPY"], "ex_date": [DAYS[2]], "ratio": [2.0]})
    return adjust_for_splits(raw, splits, as_of=DAYS[-1])


def dividends(*rows):
    return pd.DataFrame(rows, columns=["ex_date", "amount"])


def test_a_split_is_not_a_loss():
    returns = buy_and_hold(make_bars(), dividends(), 0.0)
    assert returns.index.tolist() == DAYS
    # One share bought at 100 becomes two shares worth 55.
    assert returns.tolist() == pytest.approx([0.10, 100 / 110 - 1, 0.10])
    assert net_return(returns) == pytest.approx(0.10)


def test_a_dividend_is_reinvested_at_the_close_of_its_ex_date():
    # US$2 on a close of 100 before the split: 1.02 shares, then 2.04 worth 55 each.
    returns = buy_and_hold(make_bars(), dividends((DAYS[1], 2.0)), 0.0)
    assert returns.tolist() == pytest.approx([0.10, 102 / 110 - 1, 0.10])
    assert net_return(returns) == pytest.approx(2.04 * 55 / 100 - 1)


def test_a_dividend_after_the_split_is_in_the_new_shares():
    returns = buy_and_hold(make_bars(), dividends((DAYS[2], 0.55)), 0.0)
    assert net_return(returns) == pytest.approx(2 * 55.55 / 100 - 1)


def test_slippage_is_paid_once_per_side():
    returns = buy_and_hold(make_bars(), dividends((DAYS[1], 2.0)), 0.02)
    assert net_return(returns) == pytest.approx(2.04 * 55 * 0.9998 / (100 * 1.0002) - 1)
    assert returns.iloc[1] == pytest.approx(102 / 110 - 1)  # nothing is traded in between


def test_a_dividend_on_the_day_of_the_purchase_is_not_received():
    without = buy_and_hold(make_bars(), dividends(), 0.02)
    assert buy_and_hold(make_bars(), dividends((DAYS[0], 2.0)), 0.02).equals(without)


def test_a_dividend_on_a_day_with_no_bar_is_an_error():
    with pytest.raises(ValueError, match="2024-03-09"):
        buy_and_hold(make_bars(), dividends((date(2024, 3, 9), 2.0)), 0.02)
