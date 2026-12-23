"""The rules that decide, written in DECISIONS.md before the runs they judge.

`judge` answers "does the base have an edge?" (stage 0), and `compare` answers "does this variant improve
on V0?" (E4). Each rule has two conditions, reported separately, and needs both: beating random entries
or V0 while losing money is not enough.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace

import pandas as pd

from trading_desk.engine.card import AcceptIf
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


@dataclass(frozen=True)
class Comparison:
    improvement: Interval  # the variant's mean R minus V0's, on the same resampled sessions
    expectancy: Interval  # the variant's mean R
    min_improvement: float  # from the card's accept_if

    @property
    def improves(self) -> bool:
        return self.improvement.value >= self.min_improvement and self.improvement.low > 0

    @property
    def positive(self) -> bool:
        return self.expectancy.low > 0

    @property
    def passes(self) -> bool:
        return self.improves and self.positive


def compare(
    base: pd.DataFrame, variant: pd.DataFrame, accept_if: AcceptIf, bootstrap: Bootstrap = RULE
) -> Comparison:
    """Apply the rule to the session totals of V0 and of a variant. The card gives the interval level."""
    bootstrap = replace(bootstrap, level=accept_if.ci)
    return Comparison(
        improvement=bootstrap.of_difference(variant, [base], "r"),
        expectancy=bootstrap.of_mean(variant, "r"),
        min_improvement=accept_if.min_improvement,
    )
