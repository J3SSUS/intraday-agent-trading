"""Buy-and-hold SPY: bought at the first open, sold at the last close, with its dividends reinvested."""

from datetime import date
from pathlib import Path

import pandas as pd

from trading_desk.core.config import Costs, History
from trading_desk.data.history import load_bars, load_dividends

SYMBOL = "SPY"


def spy_returns(root: Path, history: History, costs: Costs, start: date, end: date) -> pd.Series:
    """Daily returns of buy-and-hold SPY over the sessions from `start` to `end`."""
    bars = load_bars(root, history, [SYMBOL], "1day", start, end)
    dividends = load_dividends(root, history, start, end)
    return buy_and_hold(bars, dividends[dividends["symbol"] == SYMBOL], costs.slippage_pct_per_side)


def buy_and_hold(bars: pd.DataFrame, dividends: pd.DataFrame, slippage_pct: float) -> pd.Series:
    """Daily returns of one symbol's daily bars, fully invested from the first open to the last close.

    Slippage is paid on the purchase and on the sale. A dividend buys more shares at the close of its
    ex-date, with no slippage, and only if the shares were already held the day before. Fractions of a
    share are allowed.
    """
    bars = bars.set_index("session").sort_index()
    slippage = slippage_pct / 100
    # Bars are in the share units of the last session, and dividends in those of their own day.
    paid = dividends[dividends["ex_date"] > bars.index[0]].groupby("ex_date")["amount"].sum()
    unknown = set(paid.index) - set(bars.index)
    if unknown:
        raise ValueError(f"dividends on days with no bar: {sorted(map(str, unknown))}")
    paid = paid.reindex(bars.index, fill_value=0.0).astype("float64") / bars["split_factor"]
    shares = (1 + paid / bars["close"]).cumprod()

    value = shares * bars["close"]
    value.iloc[-1] *= 1 - slippage
    cost = bars["open"].iloc[0] * (1 + slippage)
    return (value / value.shift(1, fill_value=cost) - 1).rename("return")
