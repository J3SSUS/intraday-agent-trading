"""Alpaca's market calendar: one row per weekday, with holidays and early closes."""

from datetime import date, datetime
from pathlib import Path

import pandas as pd

from trading_desk.data.http import HttpClient
from trading_desk.data.store import write_if_changed

URL = "https://paper-api.alpaca.markets/v2/calendar"
TZ = "America/New_York"
PREMARKET_OPEN = "04:00"


def build_calendar(rows: list[dict], start: date, end: date) -> pd.DataFrame:
    """Columns: session, kind (regular, early_close or holiday), premarket_open, open, close (UTC)."""
    sessions = {r["date"]: r for r in rows}
    weekdays = {d.date().isoformat() for d in pd.bdate_range(start, end)}
    out = []
    for day in sorted(weekdays | set(sessions)):
        r = sessions.get(day)
        if r is None:
            kind = "holiday"
        else:
            kind = "regular" if r["close"] == "16:00" else "early_close"
        out.append(
            {
                "session": date.fromisoformat(day),
                "kind": kind,
                "premarket_open": f"{day} {PREMARKET_OPEN}" if r else None,
                "open": f"{day} {r['open']}" if r else None,
                "close": f"{day} {r['close']}" if r else None,
            }
        )
    df = pd.DataFrame(out)
    for c in ("premarket_open", "open", "close"):
        df[c] = pd.to_datetime(df[c]).dt.tz_localize(TZ).dt.tz_convert("UTC").astype("datetime64[us, UTC]")
    return df


def download_calendar(client: HttpClient, root: Path, start: date, end: date) -> bool:
    rows = client.get(URL, {"start": start.isoformat(), "end": end.isoformat()}).json()
    return write_if_changed(build_calendar(rows, start, end), root / "calendar.parquet")


def load_calendar(root: Path) -> pd.DataFrame:
    return pd.read_parquet(root / "calendar.parquet")


def trading_sessions(calendar: pd.DataFrame) -> pd.DataFrame:
    return calendar[calendar["kind"] != "holiday"].reset_index(drop=True)


def finished_sessions(calendar: pd.DataFrame, now: datetime) -> pd.DataFrame:
    """Sessions before today in New York. Today's are left out: their bars can still change."""
    today = pd.Timestamp(now).tz_convert(TZ).date()
    sessions = trading_sessions(calendar)
    return sessions[sessions["session"] < today].reset_index(drop=True)
