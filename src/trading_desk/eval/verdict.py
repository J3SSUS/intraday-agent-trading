"""The rule for "the base has an edge", written in DECISIONS.md before any random run.

Both conditions are needed: beating random entries while losing money is not an edge.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd

from trading_desk.eval.bootstrap import Bootstrap, Interval

RULE = Bootstrap()  # blocks of 10 sessions, 10,000 resamples and 90%: fixed by the rule


@dataclass(frozen=True)
class Verdict:
    expectancy: Interval  # V0's mean R
    versus_random: Interval  # V0's mean R minus the random one

    @property
    def positive(self) -> bool:
        return self.expectancy.low > 0

    @property
    def beats_random(self) -> bool:
        return self.versus_random.low > 0

    @property
    def has_edge(self) -> bool:
        return self.positive and self.beats_random


def judge(base: pd.DataFrame, random: Sequence[pd.DataFrame], bootstrap: Bootstrap = RULE) -> Verdict:
    """Apply the rule to the session totals (`bootstrap.session_totals`) of V0 and of each random seed."""
    return Verdict(bootstrap.of_mean(base, "r"), bootstrap.of_difference(base, random, "r"))
