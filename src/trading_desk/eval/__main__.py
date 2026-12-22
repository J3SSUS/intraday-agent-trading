"""Judge base V0 against random entries and SPY, with no network access.

uv run python -m trading_desk.eval stage0 runs/v0-base/20261221-212729

It runs the 20 seeds of random entries, writes docs/reports/stage-0.md and logs everything in MLflow.
If it is interrupted, the same command continues with the missing seeds.
"""

import argparse
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path

from trading_desk.core.config import Trading, load_settings
from trading_desk.data.history import development_dates
from trading_desk.data.market_calendar import load_calendar
from trading_desk.data.runs import load_run
from trading_desk.data.store import DATA_DIR
from trading_desk.engine.run_folder import git_commit
from trading_desk.eval.benchmark import spy_returns
from trading_desk.eval.metrics import daily_equity, daily_returns, daily_sharpe
from trading_desk.eval.report import CHART, REPORTS, Stage0, analyse, write_report
from trading_desk.eval.seeds import SEEDS, WORKERS, run_seeds
from trading_desk.eval.tracking import MLRUNS, log_report
from trading_desk.eval.trials import TRIALS, Trial, record_trial, with_trial
from trading_desk.features.market_view import WARMUP_SESSIONS


def stage0(
    folder: Path,
    trading: Trading,
    *,
    seeds: Sequence[int] = SEEDS,
    workers: int = WORKERS,
    root: Path = DATA_DIR,
    reports: Path = REPORTS,
    mlruns: Path = MLRUNS,
    trials: Path = TRIALS,
    bad_sessions: frozenset[tuple[str, date]] | None = None,
    warmup_sessions: int = WARMUP_SESSIONS,
    log: Callable[[str], None] = print,
) -> tuple[Path, Stage0]:
    """Everything the command does. Returns the path of the report and what it says."""
    history = trading.history
    commit = git_commit()  # before the trial and the report change the working tree
    base = load_run(folder, history)
    sessions = development_dates(load_calendar(root), history, base.start, base.end)
    # What can fail quickly goes before the seeds, which take a long time.
    initial = base.info["initial_equity"]
    returns = daily_returns(daily_equity(base.trades, sessions, initial), initial)
    trial = Trial(
        card=base.card["id"],
        run=base.folder.name,
        sessions=len(sessions),
        daily_sharpe=float(daily_sharpe(returns)),
    )
    with_trial(trial, trials)
    spy = spy_returns(root, history, trading.costs, base.start, base.end)

    runs = run_seeds(
        base, trading, seeds=seeds, workers=workers, root=root, bad_sessions=bad_sessions,
        warmup_sessions=warmup_sessions, log=log,
    )  # fmt: skip
    found = analyse(base, runs, spy, sessions, trading, record_trial(trial, trials))
    report = write_report(found, reports)
    log_report(found, report, report.with_name(CHART), mlruns, commit=commit)
    return report, found


def main() -> None:
    parser = argparse.ArgumentParser(prog="trading_desk.eval", description=__doc__)
    parser.add_argument("command", choices=["stage0"])
    parser.add_argument("run", type=Path, help="the folder of a V0 run, in runs/v0-base/")
    parser.add_argument("--workers", type=int, default=WORKERS, help="seeds at a time (default: %(default)s)")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    report, found = stage0(args.run.resolve(), load_settings().trading, workers=args.workers)
    print(f"Report: {report}")
    print(f"V0 has an edge: {'yes' if found.verdict.has_edge else 'no'}")


if __name__ == "__main__":
    main()
