"""Run a variant card over stored history, with no network access.

uv run python -m trading_desk.engine backtest variants/v0-base.yaml
uv run python -m trading_desk.engine backtest variants/v0-base.yaml --start 2020-01-02 --end 2020-03-31

By default it runs the whole development period. A date in the locked period is an error.
"""

import argparse
import time
from datetime import date, datetime
from pathlib import Path

from trading_desk.core.clock import NEW_YORK, SimulatedClock
from trading_desk.core.config import Trading, load_bad_sessions, load_settings
from trading_desk.data.history import LockedPeriodError, development_dates
from trading_desk.data.market_calendar import load_calendar
from trading_desk.data.store import DATA_DIR
from trading_desk.engine.backtest import Backtest
from trading_desk.engine.card import load_card
from trading_desk.engine.run_folder import RUNS, write_run
from trading_desk.execution.simulator import MinuteBars
from trading_desk.features.market_view import WARMUP_SESSIONS, MarketView


def run(
    card_path: Path,
    trading: Trading,
    start: date | None = None,
    end: date | None = None,
    *,
    root: Path = DATA_DIR,
    runs: Path = RUNS,
    bad_sessions: frozenset[tuple[str, date]] | None = None,
    warmup_sessions: int = WARMUP_SESSIONS,
    started: datetime | None = None,
) -> tuple[Path, int, float]:
    """Run the card and write its folder. Returns the folder, the number of trades and the seconds taken."""
    history = trading.history
    for name, day in (("start", start), ("end", end)):
        if day is not None and day >= history.locked_from:
            raise LockedPeriodError(
                f"{name} {day} is locked: data from {history.locked_from} on is for the final evaluation"
            )
    began = time.perf_counter()
    started = started or datetime.now(NEW_YORK)
    card = load_card(card_path, trading)
    bad_sessions = load_bad_sessions() if bad_sessions is None else bad_sessions
    calendar = load_calendar(root)
    sessions = development_dates(calendar, history, start, end)
    clock = SimulatedClock(datetime.combine(sessions[0], datetime.min.time(), NEW_YORK))
    # V0's selection is the fixed list of base stocks. A dynamic selection (1B) will need its own list here.
    symbols = list(trading.universe.base)
    view = MarketView.load(
        root,
        history,
        clock,
        symbols,
        bad_sessions,
        sessions[0],
        sessions[-1],
        warmup_sessions=warmup_sessions,
    )
    backtest = Backtest(card, trading, calendar, bad_sessions, MinuteBars(root, history))
    result = backtest.run(clock, view, sessions)
    seconds = time.perf_counter() - began
    folder = write_run(
        result, card, sessions[0], sessions[-1], trading.account.initial_equity, seconds,
        started=started, runs=runs,
    )  # fmt: skip
    return folder, len(result.trades), seconds


def main() -> None:
    parser = argparse.ArgumentParser(prog="trading_desk.engine", description=__doc__)
    parser.add_argument("command", choices=["backtest"])
    parser.add_argument("card", type=Path, help="a card in variants/")
    parser.add_argument("--start", type=date.fromisoformat, help="first session, YYYY-MM-DD")
    parser.add_argument("--end", type=date.fromisoformat, help="last session, YYYY-MM-DD")
    args = parser.parse_args()
    folder, trades, seconds = run(args.card, load_settings().trading, args.start, args.end)
    print(f"Run folder: {folder}")
    print(f"Trades: {trades}")
    print(f"Time taken: {seconds:.1f} s")


if __name__ == "__main__":
    main()
