"""Download and check the historical data. Running it again only requests what is missing.

uv run python -m trading_desk.data download
uv run python -m trading_desk.data quality
"""

import argparse
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd

from trading_desk.core.config import ROOT, load_settings
from trading_desk.data import macro
from trading_desk.data.bars import download_bars
from trading_desk.data.corporate_actions import download_corporate_actions
from trading_desk.data.http import HttpClient
from trading_desk.data.market_calendar import download_calendar, load_calendar
from trading_desk.data.quality import check_bars, off_calendar_bars
from trading_desk.data.store import DATA_DIR

FIRST_DAY = date(2016, 1, 1)  # SIP history starts here
BENCHMARK = "SPY"


def download(args: argparse.Namespace, now: datetime) -> None:
    keys = load_settings().keys
    alpaca_keys = (keys.require("alpaca_api_key"), keys.require("alpaca_secret_key"))
    alpaca = HttpClient(
        {"APCA-API-KEY-ID": alpaca_keys[0], "APCA-API-SECRET-KEY": alpaca_keys[1]}, secrets=alpaca_keys
    )
    changed = {"calendar": download_calendar(alpaca, args.root, FIRST_DAY, date(now.year + 1, 12, 31))}
    changed |= download_corporate_actions(alpaca, args.root, args.symbols, FIRST_DAY, now.date())
    calendar = load_calendar(args.root)
    for timeframe in ("1day", "5min"):
        changed[f"bars {timeframe} (files)"] = download_bars(
            alpaca, args.root, calendar, args.symbols, timeframe, args.since, args.until, now
        )
    fred_key = keys.require("fred_api_key")
    public = HttpClient(secrets=(fred_key,), per_minute=60)
    changed["vix"] = macro.download_vix(public, args.root)
    fomc = macro.load_fomc(ROOT / "config" / "fomc.yaml")
    changed["macro dates"] = macro.download_macro_dates(public, args.root, fred_key, FIRST_DAY, fomc)
    for event in macro.events_without_upcoming_date(
        pd.read_parquet(args.root / "macro_dates.parquet"), now.date()
    ):
        print(f"WARNING: {event} has no upcoming date yet")
    print("Changed:", {name: value for name, value in changed.items() if value} or "nothing")


def quality(args: argparse.Namespace, now: datetime) -> None:
    calendar = load_calendar(args.root)
    out = args.root / "quality"
    out.mkdir(exist_ok=True)
    for timeframe in ("1day", "5min"):
        totals, gaps = check_bars(args.root, calendar, args.symbols, timeframe, now)
        totals.to_csv(out / f"{timeframe}_by_year.csv", index=False)
        gaps.to_csv(out / f"{timeframe}_gaps.csv", index=False)
        print(f"\n{timeframe}: missing bars, % of expected")
        for period, part in totals.groupby("period"):
            print(f"\n{period}")
            print(part.pivot(index="symbol", columns="year", values="missing_pct").to_string())
        print("\nTotals:", totals[["expected", "missing", "duplicated", "out_of_session"]].sum().to_dict())
        print("Whole sessions missing:", int(gaps["whole_session"].sum()))
        off = off_calendar_bars(args.root, args.symbols, timeframe)
        print("Sent by Alpaca outside any session, not stored:", int(off["bars"].sum()))
    print(f"\nDetails in {out}")


def main() -> None:
    base = list(load_settings().trading.universe.base)
    parser = argparse.ArgumentParser(prog="trading_desk.data", description=__doc__)
    parser.add_argument("command", choices=["download", "quality"])
    parser.add_argument("--symbols", nargs="+", default=[*base, BENCHMARK])
    parser.add_argument("--since", default="2016-01", help="first month, YYYY-MM")
    parser.add_argument("--until", default="9999-12", help="last month, YYYY-MM")
    parser.add_argument("--root", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    {"download": download, "quality": quality}[args.command](args, datetime.now(UTC))


if __name__ == "__main__":
    main()
