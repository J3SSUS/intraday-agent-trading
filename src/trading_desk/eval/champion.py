"""The champion, `variants/champion.yaml`: the card that the next stage builds on.

It is written by hand after a verdict. Provisional means that it is only a base to measure against, and
has not shown an edge.
"""

from datetime import date
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from trading_desk.core.config import ROOT
from trading_desk.eval.trials import TRIALS, load_trials

CHAMPION = ROOT / "variants" / "champion.yaml"


class Champion(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    card: str = Field(min_length=1)
    provisional: bool
    since: date  # when the verdict was given
    reason: str = Field(min_length=1)


def load_champion(path: Path = CHAMPION, trials: Path = TRIALS) -> Champion:
    """The champion. A card that was never tried cannot be one."""
    champion = Champion(**yaml.safe_load(path.read_text(encoding="utf-8")))
    if champion.card not in {trial.card for trial in load_trials(trials)}:
        raise ValueError(f"{path.name}: {champion.card} has no entry in {trials.name}")
    return champion
