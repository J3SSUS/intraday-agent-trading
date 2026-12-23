"""What must be true before a variant is run against V0. Each failure stops the command.

The card has to be in git first: that is the evidence that its hypothesis came before its result.
"""

import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from trading_desk.core.config import Trading
from trading_desk.data.history import development_dates
from trading_desk.data.market_calendar import load_calendar
from trading_desk.data.runs import StoredRun, load_run
from trading_desk.data.store import DATA_DIR
from trading_desk.engine.card import Card, load_card
from trading_desk.engine.run_folder import RUNS
from trading_desk.eval.trials import TRIALS, load_trials

BASE = "v0-base"
METRIC = "expectancy_r"  # the only one the rule in `verdict.compare` measures


class CompareError(ValueError):
    """A comparison that cannot start."""


@dataclass(frozen=True)
class Checked:
    card: Card
    base: StoredRun  # V0's run, the one in the trials
    sessions: Sequence[date]  # the whole development period, the same for both


def check(
    card_path: Path,
    trading: Trading,
    *,
    root: Path = DATA_DIR,
    runs: Path = RUNS,
    trials: Path = TRIALS,
) -> Checked:
    """Everything that can stop the command before its backtest."""
    card = load_card(card_path, trading)
    if card.id == BASE:
        raise CompareError(f"{BASE} is the base: there is nothing to compare it with")
    if card.accept_if.metric != METRIC:
        raise CompareError(
            f"{card.id}: accept_if uses {card.accept_if.metric}, and only {METRIC} is supported for now"
        )
    _check_committed(card_path)
    sessions = development_dates(load_calendar(root), trading.history)
    return Checked(card, _base_run(trading, sessions, runs, trials), sessions)


def _check_committed(path: Path) -> None:
    """The file must be in the last commit, and be the same now, staged changes included."""

    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(["git", *args], cwd=path.parent, capture_output=True, text=True)

    if git("cat-file", "-e", f"HEAD:./{path.name}").returncode != 0:
        raise CompareError(f"{path.name} is not committed: commit the card before running it")
    changes = git("diff", "--quiet", "HEAD", "--", path.name)
    if changes.returncode == 1:
        raise CompareError(f"{path.name} has uncommitted changes: commit them before running the card")
    if changes.returncode != 0:
        raise CompareError(f"git cannot compare {path.name} with its commit: {changes.stderr.strip()}")


def _base_run(trading: Trading, sessions: Sequence[date], runs: Path, trials: Path) -> StoredRun:
    trial = next((t for t in load_trials(trials) if t.card == BASE), None)
    if trial is None:
        raise CompareError(f"{trials.name} has no run of {BASE}: run stage0 first")
    folder = runs / BASE / trial.run
    if not folder.is_dir():
        raise CompareError(f"the run of {BASE} in {trials.name} is missing: {folder}")
    base = load_run(folder, trading.history)
    start, end, count = sessions[0], sessions[-1], len(sessions)
    if (base.start, base.end, trial.sessions) != (start, end, count):
        raise CompareError(
            f"{BASE}'s run {trial.run} covers other sessions: {base.start} to {base.end} "
            f"({trial.sessions}), and the development period is {start} to {end} ({count})"
        )
    return base
