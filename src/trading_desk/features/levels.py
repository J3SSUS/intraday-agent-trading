"""Price levels that many traders watch, from the bars of one stock.

Same rules as the indicators: one row per session, with `usable_from`, and NaN when there is no value.
Bars of unusable sessions are removed first, with `without_bad_sessions`.
"""

from collections.abc import Sequence
from datetime import date

import pandas as pd

from trading_desk.data.market_calendar import TZ
from trading_desk.features.indicators import before_open, check_one_stock, daily_bars, regular_bars

# The last pre-market bar ends at 09:30, and the free plan serves SIP bars 16 minutes later.
PREMARKET_USABLE_FROM = "09:46"


def previous_close(daily: pd.DataFrame, sessions: Sequence[date]) -> pd.DataFrame:
    """prev_close: the last daily close before each session, the same closes that the SMA averages."""
    daily = daily_bars(daily)
    return before_open(daily, daily["close"].rename("prev_close"), sessions)


def previous_highs(bars: pd.DataFrame, sessions: Sequence[date]) -> pd.DataFrame:
    """prev_high and high_5d: the regular session's high of the last day, and of the last 5 days."""
    highs = regular_bars(bars).groupby("session", as_index=False)["high"].max()
    out = before_open(highs, highs["high"].rename("prev_high"), sessions)
    last_5 = before_open(highs, highs["high"].rolling(5).max().rename("high_5d"), sessions)
    return out.assign(high_5d=last_5["high_5d"])


def premarket_high(bars: pd.DataFrame, sessions: Sequence[date]) -> pd.DataFrame:
    """premarket_high, from 04:00 to 09:30, and premarket_bars: how many 5-min bars it comes from.

    A thin pre-market still gives its high. Each variant decides whether to trust it.
    """
    check_one_stock(bars)
    premarket = bars[bars["period"] == "premarket"].groupby("session")["high"].agg(["max", "count"])
    days = sorted(sessions)
    found = premarket.reindex(days)
    return pd.DataFrame(
        {
            "session": days,
            "usable_from": pd.to_datetime([f"{d} {PREMARKET_USABLE_FROM}" for d in days]).tz_localize(TZ),
            "premarket_high": found["max"].to_numpy(),
            "premarket_bars": found["count"].fillna(0).astype(int).to_numpy(),
        }
    )
