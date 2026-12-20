"""Indicators as plain functions over the bars of one stock.

Each function returns one row per value, with `session` and `usable_from`: the time from which a
decision may use it. A value that cannot be computed is NaN, never a partial result.
"""

import pandas as pd

from trading_desk.core.session import REGULAR_OPEN

BAR = pd.Timedelta(minutes=5)


def opening_range(bars: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """High and low of the first `minutes` of each session: or15_high and or15_low for 15.

    If any of those 5-min bars is missing, the session has no range.
    """
    if minutes <= 0 or pd.Timedelta(minutes=minutes) % BAR:
        raise ValueError(f"{minutes} is not a positive multiple of 5 minutes")
    regular = _regular(bars)
    end = _open_of(regular) + pd.Timedelta(minutes=minutes)
    inside = regular["ts"] < end
    by_session = regular.assign(
        usable_from=end, high=regular["high"].where(inside), low=regular["low"].where(inside), inside=inside
    ).groupby("session", as_index=False)
    out = by_session.agg(
        usable_from=("usable_from", "first"),
        high=("high", "max"),
        low=("low", "min"),
        found=("inside", "sum"),
    )
    complete = out.pop("found") == minutes * 60 / BAR.total_seconds()
    out[["high", "low"]] = out[["high", "low"]].where(complete)
    return out.rename(columns={"high": f"or{minutes}_high", "low": f"or{minutes}_low"})


def vwap(bars: pd.DataFrame) -> pd.DataFrame:
    """Average price paid since 09:30, weighted by volume, at the end of each 5-min bar.

    It uses the average price that Alpaca gives for each bar, which comes from its trades.
    """
    regular = _regular(bars)
    traded = (regular["vwap"] * regular["volume"]).groupby(regular["session"]).cumsum()
    volume = regular["volume"].groupby(regular["session"]).cumsum()
    return pd.DataFrame(
        {
            "session": regular["session"],
            "usable_from": regular["ts"] + BAR,
            "vwap": traded / volume.where(volume > 0),
        }
    )


def _regular(bars: pd.DataFrame) -> pd.DataFrame:
    """The regular session's bars, in order."""
    if bars["symbol"].nunique() > 1:
        raise ValueError("indicators take the bars of one stock at a time")
    return bars[bars["period"] == "regular"].sort_values("ts").reset_index(drop=True)


def _open_of(bars: pd.DataFrame) -> pd.Series:
    """09:30 of each bar's day. Bars are in New York time, and the clocks never change on a session."""
    return bars["ts"].dt.normalize() + pd.Timedelta(hours=REGULAR_OPEN.hour, minutes=REGULAR_OPEN.minute)
