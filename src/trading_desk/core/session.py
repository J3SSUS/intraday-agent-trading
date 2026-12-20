"""The key times of one trading session, in New York."""

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta

import pandas as pd

from trading_desk.core.clock import NEW_YORK
from trading_desk.core.config import Market

REGULAR_OPEN = time(9, 30)
REGULAR_CLOSE = time(16)


@dataclass(frozen=True)
class SessionTimes:
    session: date
    open: datetime
    close: datetime
    last_entry: datetime  # 15:30, or 12:30 on a 13:00 close
    flat_by: datetime  # 15:55, or 12:55 on a 13:00 close


def session_times(calendar: pd.DataFrame, market: Market, session: date) -> SessionTimes:
    """Times of `session`, from the stored calendar and config/trading.yaml.

    On an early close, the last entry is as far from the close as on a regular day. If the config
    moves it so early that it falls before the open, that session has no entries.
    """
    row = calendar[(calendar["session"] == session) & (calendar["kind"] != "holiday")]
    if row.empty:
        raise ValueError(f"{session} is not a trading session in the stored calendar")
    opens, close = (row.iloc[0][c].to_pydatetime().astimezone(NEW_YORK) for c in ("open", "close"))
    if row.iloc[0]["kind"] == "early_close":
        last_entry = close - _before_regular_close(market.last_entry)
        flat_by = close - timedelta(minutes=market.short_session_flat_minutes_before_close)
    else:
        last_entry = datetime.combine(session, market.last_entry, NEW_YORK)
        flat_by = datetime.combine(session, market.flat_by, NEW_YORK)
    return SessionTimes(session, opens, close, last_entry, flat_by)


def _before_regular_close(moment: time) -> timedelta:
    day = date.min
    return datetime.combine(day, REGULAR_CLOSE) - datetime.combine(day, moment)
