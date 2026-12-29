"""Download and check the historical data. Running it again only requests what is missing.

uv run python -m trading_desk.data download
uv run python -m trading_desk.data minutes     # 1-min bars of the base stocks, for the simulator
uv run python -m trading_desk.data quality
uv run python -m trading_desk.data universe    # the 500 stocks of each month, for variant 1B
uv run python -m trading_desk.data in-play     # the bars of the stocks that 1B selects, after universe
"""

import argparse
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import yaml

from trading_desk.core.config import ROOT, load_in_play_skip, load_settings
from trading_desk.data import in_play, macro, universe
from trading_desk.data.bars import download_bars
from trading_desk.data.corporate_actions import download_corporate_actions, download_market_splits
from trading_desk.data.http import HttpClient
from trading_desk.data.market_calendar import download_calendar, load_calendar
from trading_desk.data.quality import check_bars, off_calendar_bars
from trading_desk.data.store import DATA_DIR, write_if_changed

FIRST_DAY = date(2016, 1, 1)  # SIP history starts here
BENCHMARK = "SPY"


def alpaca_client() -> HttpClient:
    keys = load_settings().keys
    pair = (keys.require("alpaca_api_key"), keys.require("alpaca_secret_key"))
    return HttpClient({"APCA-API-KEY-ID": pair[0], "APCA-API-SECRET-KEY": pair[1]}, secrets=pair)


def download(args: argparse.Namespace, now: datetime) -> None:
    alpaca = alpaca_client()
    changed = {"calendar": download_calendar(alpaca, args.root, FIRST_DAY, date(now.year + 1, 12, 31))}
    changed |= download_corporate_actions(alpaca, args.root, args.symbols, FIRST_DAY, now.date())
    calendar = load_calendar(args.root)
    for timeframe in ("1day", "5min"):
        changed[f"bars {timeframe} (files)"] = download_bars(
            alpaca, args.root, calendar, args.symbols, timeframe, args.since, args.until, now
        )
    fred_key = load_settings().keys.require("fred_api_key")
    public = HttpClient(secrets=(fred_key,), per_minute=60)
    changed["vix"] = macro.download_vix(public, args.root)
    fomc = macro.load_fomc(ROOT / "config" / "fomc.yaml")
    changed["macro dates"] = macro.download_macro_dates(public, args.root, fred_key, FIRST_DAY, fomc)
    for event in macro.events_without_upcoming_date(
        pd.read_parquet(args.root / "macro_dates.parquet"), now.date()
    ):
        print(f"WARNING: {event} has no upcoming date yet")
    print("Changed:", {name: value for name, value in changed.items() if value} or "nothing")


def download_minutes(args: argparse.Namespace, now: datetime) -> None:
    files = download_bars(
        alpaca_client(),
        args.root,
        load_calendar(args.root),
        without_benchmark(args.symbols),
        "1min",
        args.since,
        args.until,
        now,
    )
    print("Files written:", files)


def without_benchmark(symbols: list[str]) -> list[str]:
    """SPY is never traded, so the simulator does not need its 1-min bars."""
    return [symbol for symbol in symbols if symbol != BENCHMARK]


def quality(args: argparse.Namespace, now: datetime) -> None:
    calendar = load_calendar(args.root)
    out = args.root / "quality"
    out.mkdir(exist_ok=True)
    for timeframe in ("1day", "5min", "1min"):
        if not (args.root / "bars" / timeframe).exists():
            print(f"\n{timeframe}: not downloaded")
            continue
        symbols = without_benchmark(args.symbols) if timeframe == "1min" else args.symbols
        totals, gaps = check_bars(args.root, calendar, symbols, timeframe, now)
        totals.to_csv(out / f"{timeframe}_by_year.csv", index=False)
        gaps.to_csv(out / f"{timeframe}_gaps.csv", index=False)
        print(f"\n{timeframe}: missing bars, % of expected")
        for period, part in totals.groupby("period"):
            print(f"\n{period}")
            print(part.pivot(index="symbol", columns="year", values="missing_pct").to_string())
        print("\nTotals:", totals[["expected", "missing", "duplicated", "out_of_session"]].sum().to_dict())
        print("Whole sessions missing:", int(gaps["whole_session"].sum()))
        off = off_calendar_bars(args.root, symbols, timeframe)
        print("Sent by Alpaca outside any session, not stored:", int(off["bars"].sum()))
    print(f"\nDetails in {out}")


def build_universe(args: argparse.Namespace, now: datetime) -> None:
    alpaca, public = alpaca_client(), HttpClient(per_minute=60)
    calendar = load_calendar(args.root)
    review = yaml.safe_load((ROOT / "config" / "universe_review.yaml").read_text(encoding="utf-8"))
    changed = {
        "months": universe.download_monthly(alpaca, public, args.root, calendar, now),
        "active": universe.download_active(alpaca, args.root, calendar, now),
        "names": universe.download_names(alpaca, args.root),
        "splits": download_market_splits(alpaca, args.root, FIRST_DAY, now.date(), review),
    }
    lists = universe.build_lists(args.root, review)
    changed["lists"] = write_if_changed(lists, args.root / "universe" / "lists.parquet")
    changed["daily bars (files)"] = universe.download_daily(alpaca, args.root, calendar, lists, review, now)
    print("Changed:", {name: value for name, value in changed.items() if value} or "nothing")


def download_in_play(args: argparse.Namespace, now: datetime) -> None:
    """Only the development period: `--since` and `--until` can shorten it, never extend it."""
    history = load_settings().trading.history
    calendar = load_calendar(args.root)
    months = [m for m in in_play.development_months(calendar, history) if args.since <= m <= args.until]
    if not months:
        raise SystemExit("no month of the development period in that range")
    lists = pd.read_parquet(args.root / "universe" / "lists.parquet")
    review = yaml.safe_load((ROOT / "config" / "universe_review.yaml").read_text(encoding="utf-8"))
    skip, alpaca = load_in_play_skip(), alpaca_client()
    files = in_play.download_opening(
        alpaca, args.root, calendar, history, lists, review["first_days"], skip, months
    )
    files += in_play.download_selected(alpaca, args.root, calendar, history, skip, months)
    print("Files written:", files)


def main() -> None:
    base = list(load_settings().trading.universe.base)
    parser = argparse.ArgumentParser(prog="trading_desk.data", description=__doc__)
    parser.add_argument("command", choices=["download", "minutes", "quality", "universe", "in-play"])
    parser.add_argument("--symbols", nargs="+", default=[*base, BENCHMARK])
    parser.add_argument("--since", default="2016-01", help="first month, YYYY-MM")
    parser.add_argument("--until", default="9999-12", help="last month, YYYY-MM")
    parser.add_argument("--root", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    commands = {
        "download": download,
        "minutes": download_minutes,
        "quality": quality,
        "universe": build_universe,
        "in-play": download_in_play,
    }
    commands[args.command](args, datetime.now(UTC))


if __name__ == "__main__":
    main()
