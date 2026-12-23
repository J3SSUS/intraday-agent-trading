"""Handmade bars for slot, chain and simulator tests: flat days that each test bends where it needs.

Every regular 5-min bar is open 100, high 100.5, low 99.5, close 100, so the 15-min range is 99.5 to
100.5 and its middle is 100. A bar's `vwap` is its close. A test changes single bars by their start
time in New York, or removes one with None. There is no pre-market unless a change adds a bar before
09:30.
"""

from collections.abc import Mapping
from datetime import date, datetime

import pandas as pd

from trading_desk.core.clock import NEW_YORK, SimulatedClock
from trading_desk.data.market_calendar import build_calendar
from trading_desk.features.market_view import MarketView

DAYS = [d.date() for d in pd.bdate_range("2024-03-04", periods=6)]
WARMUP, TRADED = DAYS[:1], DAYS[1:]
FLAT = {"open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0, "volume": 1000.0}

# symbol -> session -> "HH:MM" -> fields of that bar to change, or None to remove the bar
Changes = Mapping[str, Mapping[date, Mapping[str, Mapping[str, float] | None]]]


def at(day: date, text: str) -> datetime:
    return datetime.fromisoformat(f"{day} {text}").replace(tzinfo=NEW_YORK)


def day_bars(symbol: str, day: date, changes: Mapping[str, Mapping[str, float] | None], close: str = "16:00"):
    last = (pd.Timestamp(f"{day} {close}") - pd.Timedelta(minutes=5)).strftime("%H:%M")
    early = [pd.Timestamp(f"{day} {text}", tz=NEW_YORK) for text in sorted(changes) if text < "09:30"]
    rows = []
    for ts in [*early, *pd.date_range(f"{day} 09:30", f"{day} {last}", freq="5min", tz=NEW_YORK)]:
        change = changes.get(ts.strftime("%H:%M"), {})
        if change is None:
            continue
        bar = FLAT | dict(change)
        bar.setdefault("vwap", bar["close"])
        rows.append(
            {
                "symbol": symbol,
                "ts": ts,
                "session": day,
                "period": "premarket" if ts in early else "regular",
                **bar,
            }
        )
    out = pd.DataFrame(rows)
    out["split_factor"] = 1.0
    return out


def make_view(
    changes: Changes, symbols=("AAPL",), early_closes=frozenset(), start: datetime | None = None
) -> tuple[SimulatedClock, MarketView]:
    """A clock at 09:30 of the first traded day (or `start`) and a view over the handmade days."""
    bars, daily = [], []
    for symbol in symbols:
        for day in DAYS:
            close = "13:00" if day in early_closes else "16:00"
            today = day_bars(symbol, day, changes.get(symbol, {}).get(day, {}), close)
            bars.append(today)
            today = today[today["period"] == "regular"]
            daily.append(
                {
                    "symbol": symbol,
                    "session": day,
                    "period": "day",
                    "high": today["high"].max(),
                    "low": today["low"].min(),
                    "close": today["close"].iloc[-1],
                }
            )
    clock = SimulatedClock(start or at(TRADED[0], "09:30"))
    view = MarketView(
        clock, pd.concat(bars), pd.DataFrame(daily), make_calendar(early_closes), TRADED, frozenset()
    )
    return clock, view


def make_calendar(early_closes=frozenset()) -> pd.DataFrame:
    rows = [
        {"date": f"{d}", "open": "09:30", "close": "13:00" if d in early_closes else "16:00"} for d in DAYS
    ]
    return build_calendar(rows, DAYS[0], DAYS[-1])
