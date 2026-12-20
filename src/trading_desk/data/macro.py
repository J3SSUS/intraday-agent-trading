"""Daily VIX from Cboe, macro release dates from FRED and FOMC decisions from config/fomc.yaml."""

import io
from datetime import date
from pathlib import Path

import pandas as pd
import yaml

from trading_desk.data.http import HttpClient
from trading_desk.data.store import write_if_changed

VIX_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"
FRED_URL = "https://api.stlouisfed.org/fred/release/dates"
RELEASES = {
    "cpi": 10,
    "employment": 50,
    "ppi": 46,
    "gdp": 53,
    "pce": 54,
    "retail_sales": 9,
}


def parse_vix(text: str) -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(text)).rename(columns=str.lower)[["date", "open", "high", "low", "close"]]
    df["date"] = pd.to_datetime(df["date"], format="%m/%d/%Y").dt.date
    if df.isna().any().any() or df["date"].duplicated().any():
        raise ValueError("the VIX file has empty values or repeated dates")
    return df.sort_values("date").reset_index(drop=True)


def download_vix(client: HttpClient, root: Path) -> bool:
    return write_if_changed(parse_vix(client.get(VIX_URL).text), root / "vix.parquet")


def load_fomc(path: Path) -> pd.DataFrame:
    """FOMC decision dates. `scheduled` is False for emergency moves, which nobody knew in advance."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    rows = [(d, "fomc", True) for d in raw["scheduled"]] + [(d, "fomc", False) for d in raw["unscheduled"]]
    return pd.DataFrame(rows, columns=["date", "event", "scheduled"])


def download_macro_dates(client: HttpClient, root: Path, key: str, start: date, fomc: pd.DataFrame) -> bool:
    """One row per event and day, including the upcoming dates already published."""
    rows = []
    for event, release_id in RELEASES.items():
        params = {
            "release_id": release_id,
            "realtime_start": start.isoformat(),
            "realtime_end": "9999-12-31",
            "include_release_dates_with_no_data": "true",
            "limit": 10_000,
            "api_key": key,
            "file_type": "json",
        }
        found = client.get(FRED_URL, params).json()["release_dates"]
        rows += [(date.fromisoformat(x["date"]), event, True) for x in found]
    df = pd.concat([pd.DataFrame(rows, columns=fomc.columns), fomc[fomc["date"] >= start]])
    df = df.drop_duplicates().sort_values(["date", "event"]).reset_index(drop=True)
    return write_if_changed(df, root / "macro_dates.parquet")


def events_without_upcoming_date(dates: pd.DataFrame, today: date) -> list[str]:
    """No upcoming date means it is not published yet, not that there is no release."""
    upcoming = set(dates.loc[dates["date"] >= today, "event"])
    return sorted((set(RELEASES) | {"fomc"}) - upcoming)
