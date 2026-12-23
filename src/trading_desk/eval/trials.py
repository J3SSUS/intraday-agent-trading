"""The list of cards tried, `variants/trials.yaml`: what the deflated Sharpe discounts.

It lives in git, one entry per card. Random entries and SPY are benchmarks, not trials.
"""

from collections.abc import Sequence
from datetime import date
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from trading_desk.core.config import ROOT
from trading_desk.data.runs import StoredRun
from trading_desk.eval.metrics import daily_equity, daily_returns, daily_sharpe

TRIALS = ROOT / "variants" / "trials.yaml"
HEADER = """\
# Every card tried, counted by the deflated Sharpe. Written by `python -m trading_desk.eval`.
# Never remove an entry: a card that failed was still a trial. Random entries and SPY are not trials.
"""


class Trial(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    card: str = Field(min_length=1)
    run: str = Field(min_length=1)
    sessions: int = Field(gt=1)
    daily_sharpe: float = Field(allow_inf_nan=False)  # not annualized


def trial_of(run: StoredRun, sessions: Sequence[date]) -> Trial:
    """What the list keeps of a run."""
    initial = run.info["initial_equity"]
    returns = daily_returns(daily_equity(run.trades, sessions, initial), initial)
    return Trial(
        card=run.card["id"],
        run=run.folder.name,
        sessions=len(sessions),
        daily_sharpe=float(daily_sharpe(returns)),
    )


def load_trials(path: Path = TRIALS) -> list[Trial]:
    """The trials in the order they were added. No file means none yet."""
    if not path.exists():
        return []
    trials = [Trial(**entry) for entry in yaml.safe_load(path.read_text(encoding="utf-8")) or []]
    cards = [trial.card for trial in trials]
    repeated = sorted({card for card in cards if cards.count(card) > 1})
    if repeated:
        raise ValueError(f"{path}: cards listed more than once: {', '.join(repeated)}")
    return trials


def with_trial(trial: Trial, path: Path = TRIALS) -> list[Trial]:
    """The trials with this one included, without writing. Another result for its card is an error."""
    trials = load_trials(path)
    known = next((t for t in trials if t.card == trial.card), None)
    if known is not None and known != trial:
        raise ValueError(f"{path} already has another result for {trial.card}: {known}, not {trial}")
    return trials if known else [*trials, trial]


def record_trial(trial: Trial, path: Path = TRIALS) -> list[Trial]:
    """Add the trial if its card has none, and return them all. A different result is never overwritten."""
    trials = with_trial(trial, path)
    if trials != load_trials(path):
        entries = yaml.safe_dump([t.model_dump() for t in trials], sort_keys=False)
        path.write_text(HEADER + entries, encoding="utf-8")
    return trials
