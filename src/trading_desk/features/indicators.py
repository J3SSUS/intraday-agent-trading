"""Indicators as plain functions over the bars of one stock.

Each function returns one row per value, with `session` and `usable_from`: the time from which a
decision may use it. A value that cannot be computed is NaN, never a partial result.

Bars of unusable sessions are removed first, with `without_bad_sessions`.
"""

from bisect import bisect_left
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import date

import pandas as pd

from trading_desk.core.session import REGULAR_OPEN
from trading_desk.data.market_calendar import PREMARKET_OPEN, TZ, trading_sessions

BAR = pd.Timedelta(minutes=5)


def without_bad_sessions(bars: pd.DataFrame, bad_sessions: Collection[tuple[str, date]]) -> pd.DataFrame:
    """Bars without the (symbol, session) pairs of config/bad_sessions.yaml."""
    bad = [pair in bad_sessions for pair in zip(bars["symbol"], bars["session"], strict=True)]
    return bars[~pd.Series(bad, index=bars.index, dtype=bool)].reset_index(drop=True)


def opening_range(bars: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """High and low of the first `minutes` of each session: or15_high and or15_low for 15.

    If any of those 5-min bars is missing, the session has no range.
    """
    if minutes <= 0 or pd.Timedelta(minutes=minutes) % BAR:
        raise ValueError(f"{minutes} is not a positive multiple of 5 minutes")
    regular = regular_bars(bars)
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
    regular = regular_bars(bars)
    traded = (regular["vwap"] * regular["volume"]).groupby(regular["session"]).cumsum()
    volume = regular["volume"].groupby(regular["session"]).cumsum()
    return pd.DataFrame(
        {
            "session": regular["session"],
            "usable_from": regular["ts"] + BAR,
            "vwap": traded / volume.where(volume > 0),
        }
    )


def atr(daily: pd.DataFrame, sessions: Sequence[date], n: int = 14) -> pd.DataFrame:
    """Wilder's average true range of the earlier days: how much the stock usually moves in a day.

    The first day only gives its close, so it needs n + 1 daily bars.
    """
    daily = daily_bars(daily)
    previous_close = daily["close"].shift()
    true_range = daily["high"].combine(previous_close, max) - daily["low"].combine(previous_close, min)
    value = _smoothed(true_range.where(previous_close.notna()), n, alpha=1 / n)
    return before_open(daily, value.rename(f"atr{n}"), sessions)


def sma(daily: pd.DataFrame, sessions: Sequence[date], n: int = 50) -> pd.DataFrame:
    """Simple average of the last n daily closes before each session."""
    daily = daily_bars(daily)
    return before_open(daily, daily["close"].rolling(n).mean().rename(f"sma{n}"), sessions)


def ema_15m(bars: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    """Exponential average of the last 15-min closes, at the end of each 15-min bar.

    It continues from the previous day. A 5-min bar with no trades is left out: the 15-min bar closes
    at its last known price, and is skipped if it has none.
    """
    regular = regular_bars(bars)
    start = regular["ts"].dt.floor("15min").rename("start")
    closes = regular.groupby(start, as_index=False).agg(session=("session", "last"), close=("close", "last"))
    return pd.DataFrame(
        {
            "session": closes["session"],
            "usable_from": closes["start"] + pd.Timedelta(minutes=15),
            f"ema{n}_15m": _smoothed(closes["close"], n, alpha=2 / (n + 1)),
        }
    )


def rsi_5m(bars: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    """Wilder's RSI at the end of each 5-min bar: 100 if the price only went up, 0 if it only fell.

    It continues from the previous day, so the overnight gap counts as one more change.
    """
    regular = regular_bars(bars)
    change = regular["close"].diff()
    gain = _smoothed(change.clip(lower=0), n, alpha=1 / n)
    loss = _smoothed(-change.clip(upper=0), n, alpha=1 / n)
    moved = gain + loss
    return pd.DataFrame(
        {
            "session": regular["session"],
            "usable_from": regular["ts"] + BAR,
            f"rsi{n}_5m": 100 * gain / moved.where(moved > 0),
        }
    )


def relative_volume(
    bars: pd.DataFrame, calendar: pd.DataFrame, sessions: Sequence[date], n: int = 14
) -> pd.DataFrame:
    """Volume since 09:30 divided by its average at the same time of day: 2 means twice the usual.

    The average uses the last n earlier sessions that have bars and were open at that time, so an
    early close does not count in the afternoon. A missing 5-min bar counts as zero volume, and
    every 5 minutes of the session get a value: whether a bar came later must not change a past one.
    """
    regular = regular_bars(bars)
    hours = trading_sessions(calendar).set_index("session")[["open", "close"]]
    unknown = (set(sessions) | set(regular["session"])) - set(hours.index)
    if unknown:
        raise ValueError(f"not in the stored calendar: {sorted(unknown)}")
    length = (hours["close"] - hours["open"]) // BAR
    slot = (regular["ts"] - _open_of(regular)) // BAR
    traded = set(regular["session"])
    table = (
        regular.groupby(["session", slot.rename("slot")])["volume"]
        .sum()
        .unstack("slot")
        .reindex(index=sorted(traded | set(sessions)), columns=range(length.max()))
        .fillna(0.0)
        .cumsum(axis=1)
    )
    targets = sorted(sessions)
    parts = []
    for i in table.columns:
        was_open = table.index[length[table.index] > i]
        past = table.loc[[day for day in was_open if day in traded], i]
        today = table.loc[[day for day in targets if length[day] > i], i]
        usual = _last_before(past.rolling(n).mean(), past.index, today.index)
        parts.append(
            pd.DataFrame(
                {
                    "session": today.index,
                    "usable_from": hours["open"][today.index].dt.tz_convert(TZ).to_numpy() + (i + 1) * BAR,
                    "rel_volume": [
                        v / u if u > 0 else float("nan") for v, u in zip(today, usual, strict=True)
                    ],
                }
            )
        )
    return pd.concat(parts).sort_values("usable_from").reset_index(drop=True)


@dataclass(frozen=True)
class Opening:
    """One stock at 09:45."""

    symbol: str
    rel_volume: float  # volume from 09:30 to 09:45 / its average over the 14 earlier sessions
    last_price: float  # real US$, not split-adjusted


def openings(bars: pd.DataFrame, sessions: Sequence[date], minutes: int = 15, n: int = 14) -> pd.DataFrame:
    """How unusual the opening volume of each stock is. Unlike the others, it takes many stocks at once.

    `sessions` are the usable ones, in order: the first n only serve as history. A stock has a row on a
    session only if it traded in those minutes that day and in each of the n sessions before it.
    """
    if list(sessions) != sorted(set(sessions)):
        raise ValueError("sessions must be in order and not repeated")
    usable_from = _open_of(bars) + pd.Timedelta(minutes=minutes)
    inside = (bars["period"] == "regular") & (bars["ts"] < usable_from) & bars["session"].isin(sessions)
    today = (
        bars.assign(usable_from=usable_from, last_price=bars["close"] * bars["split_factor"])[inside]
        .sort_values("ts")
        .groupby(["session", "symbol"], as_index=False)
        .agg(
            usable_from=("usable_from", "first"), volume=("volume", "sum"), last_price=("last_price", "last")
        )
    )
    table = today.pivot(index="session", columns="symbol", values="volume").reindex(list(sessions))
    # Added one by one, so a day's average depends on nothing but its own n sessions.
    usual = sum(table.shift(i) for i in range(1, n + 1)) / n
    ratio = (table / usual.where(usual > 0)).rename_axis(index="session", columns="symbol")
    found = today.merge(ratio.stack().rename("rel_volume").reset_index(), on=["session", "symbol"])
    found = found.dropna(subset="rel_volume").sort_values(["session", "symbol"], ignore_index=True)
    return found[["session", "usable_from", "symbol", "rel_volume", "last_price"]]


def _smoothed(values: pd.Series, n: int, alpha: float) -> pd.Series:
    """The plain mean of the first n values, and then `alpha` of weight for each new one."""
    known = values.dropna()
    seeded = known.where(known.reset_index(drop=True).index.to_numpy() >= n)
    if len(known) >= n:
        seeded.iloc[n - 1] = known.iloc[:n].mean()
    return seeded.ewm(alpha=alpha, adjust=False).mean().reindex(values.index)


def before_open(daily: pd.DataFrame, value: pd.Series, sessions: Sequence[date]) -> pd.DataFrame:
    """For each session, the value at the last daily bar before it. The day's own bar is never used."""
    out = pd.DataFrame({"session": sorted(sessions)})
    out["usable_from"] = pd.to_datetime([f"{day} {PREMARKET_OPEN}" for day in out["session"]]).tz_localize(TZ)
    out[value.name] = _last_before(value, daily["session"], out["session"])
    return out


def _last_before(values: pd.Series, days: Sequence[date], sessions: Sequence[date]) -> list[float]:
    """For each session, the value of the last day before it. `days` are the sorted days of `values`."""
    days = list(days)
    positions = [bisect_left(days, session) - 1 for session in sessions]
    return [values.iloc[i] if i >= 0 else float("nan") for i in positions]


def daily_bars(bars: pd.DataFrame) -> pd.DataFrame:
    check_one_stock(bars)
    if (bars["period"] != "day").any():
        raise ValueError("this indicator takes daily bars")
    return bars.sort_values("session").reset_index(drop=True)


def check_one_stock(bars: pd.DataFrame) -> None:
    if bars["symbol"].nunique() > 1:
        raise ValueError("indicators take the bars of one stock at a time")


def regular_bars(bars: pd.DataFrame) -> pd.DataFrame:
    """The regular session's bars, in order."""
    check_one_stock(bars)
    return bars[bars["period"] == "regular"].sort_values("ts").reset_index(drop=True)


def _open_of(bars: pd.DataFrame) -> pd.Series:
    """09:30 of each bar's day. Bars are in New York time, and the clocks never change on a session."""
    return bars["ts"].dt.normalize() + pd.Timedelta(hours=REGULAR_OPEN.hour, minutes=REGULAR_OPEN.minute)
