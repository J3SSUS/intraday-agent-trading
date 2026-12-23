"""Judge base V0, and compare each variant with it, with no network access.

uv run python -m trading_desk.eval stage0 runs/v0-base/20261221-212729
uv run python -m trading_desk.eval compare variants/v-2b-orb5.yaml

`stage0` runs the 20 seeds of random entries, writes docs/reports/stage-0.md and logs everything in
MLflow. If it is interrupted, the same command continues with the missing seeds.

`compare` runs a committed card over the whole development period, applies the rule, records the trial
whatever the result, updates docs/reports/stage-1.md and logs the run in MLflow. If the card already has
a trial, there is no new backtest: the report is rebuilt from the recorded run.
"""

import argparse
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path

from trading_desk.core.config import Trading, load_bad_sessions, load_settings
from trading_desk.data.history import development_dates
from trading_desk.data.market_calendar import load_calendar
from trading_desk.data.runs import load_run
from trading_desk.data.store import DATA_DIR
from trading_desk.engine.__main__ import run as backtest
from trading_desk.engine.card import CardError
from trading_desk.engine.run_folder import RUNS, git_commit
from trading_desk.eval import stage1
from trading_desk.eval.benchmark import spy_returns
from trading_desk.eval.bootstrap import Bootstrap
from trading_desk.eval.compare import CompareError, check
from trading_desk.eval.report import CHART, REPORTS, Stage0, analyse, write_report
from trading_desk.eval.seeds import SEEDS, WORKERS, run_seeds
from trading_desk.eval.tracking import MLRUNS, log_comparison, log_report
from trading_desk.eval.trials import TRIALS, load_trials, record_trial, trial_of, with_trial
from trading_desk.eval.verdict import RULE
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
    trial = trial_of(base, sessions)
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


def compare(
    card_path: Path,
    trading: Trading,
    *,
    root: Path = DATA_DIR,
    runs: Path = RUNS,
    reports: Path = REPORTS,
    mlruns: Path = MLRUNS,
    trials: Path = TRIALS,
    bad_sessions: frozenset[tuple[str, date]] | None = None,
    warmup_sessions: int = WARMUP_SESSIONS,
    bootstrap: Bootstrap = RULE,
    log: Callable[[str], None] = print,
) -> tuple[Path, stage1.Row]:
    """Everything the command does. Returns the path of the report and the card's row in it."""
    commit = git_commit()  # before the trial and the report change the working tree
    checked = check(card_path, trading, root=root, runs=runs, trials=trials)
    card, known = checked.card, load_trials(trials)
    bad_sessions = load_bad_sessions() if bad_sessions is None else bad_sessions
    # Also before the backtest: without these runs, the report could not be made after it.
    recorded = {run.card["id"]: run for run in stage1.load_runs(known, trading, checked.sessions, runs)}

    if card.id in recorded:
        folder = recorded[card.id].folder
        if recorded[card.id].card != card.model_dump(mode="json"):
            raise CompareError(f"{card.id} changed after its trial: it is not the card run in {folder}")
        log(f"{card.id} already has a trial, no new backtest: {folder}")
    else:
        minutes = checked.base.info["seconds"] / 60
        log(f"Running {card.id} over {len(checked.sessions):,} sessions. V0 took {minutes:.0f} minutes.")
        folder, trades, seconds = backtest(
            card_path, trading, root=root, runs=runs, bad_sessions=bad_sessions,
            warmup_sessions=warmup_sessions,
        )  # fmt: skip
        log(f"Run folder: {folder} ({trades:,} trades, {seconds:.0f} s)")
        known = record_trial(trial_of(load_run(folder, trading.history), checked.sessions), trials)

    found = stage1.build(known, trading, bad_sessions, root=root, runs=runs, bootstrap=bootstrap)
    row = next(row for row in found.rows if row.card == card.id)
    report = stage1.write_report(found, reports)
    log_comparison(found, row, report, mlruns, commit=commit)
    return report, row


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="trading_desk.eval", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    first = commands.add_parser("stage0", help="base V0 against random entries and SPY")
    first.add_argument("run", type=Path, help="the folder of a V0 run, in runs/v0-base/")
    first.add_argument("--workers", type=int, default=WORKERS, help="seeds at a time (default: %(default)s)")
    second = commands.add_parser("compare", help="a variant against V0")
    second.add_argument("card", type=Path, help="a committed card in variants/")
    args = parser.parse_args()
    trading = load_settings().trading

    if args.command == "compare":
        try:
            report, row = compare(args.card.resolve(), trading)
        except (CompareError, CardError) as error:
            raise SystemExit(f"Not run: {error}") from None
        verdict = row.comparison
        print(f"Report: {report}")
        print(f"1. Improves on V0: {'yes' if verdict.improves else 'no'}")
        print(f"2. Mean R above zero: {'yes' if verdict.positive else 'no'}")
        print(f"{row.card} passes the rule: {'yes' if verdict.passes else 'no'}")
        return
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    report, found = stage0(args.run.resolve(), trading, workers=args.workers)
    print(f"Report: {report}")
    print(f"V0 has an edge: {'yes' if found.verdict.has_edge else 'no'}")


if __name__ == "__main__":
    main()
