"""The edge rule: two conditions, reported separately, and both needed."""

from math import nan

import numpy as np
import pandas as pd
import pytest

from trading_desk.eval.bootstrap import Bootstrap, Interval
from trading_desk.eval.verdict import RULE, Verdict, judge

ABOVE, ACROSS = Interval(0.05, 0.01, 0.09), Interval(0.05, -0.01, 0.11)


@pytest.mark.parametrize(
    ("expectancy", "versus_random", "expected"),
    [
        (ABOVE, ABOVE, (True, True, True)),
        (ABOVE, ACROSS, (True, False, False)),
        (ACROSS, ABOVE, (False, True, False)),
        (ACROSS, ACROSS, (False, False, False)),
    ],
)
def test_the_four_combinations(expectancy, versus_random, expected):
    found = Verdict(expectancy, versus_random)
    assert (found.positive, found.beats_random, found.has_edge) == expected


@pytest.mark.parametrize("low", [0.0, nan])
def test_a_low_end_of_zero_or_unknown_is_not_above_zero(low):
    found = Verdict(Interval(0.05, low, 0.1), Interval(0.05, low, 0.1))
    assert not found.positive and not found.beats_random


def test_the_rule_is_the_one_in_decisions():
    assert (RULE.block, RULE.resamples, RULE.level) == (10, 10_000, 0.90)


@pytest.mark.parametrize(
    ("base_r", "random_r", "expected"),
    [(0.3, 0.0, (True, True)), (0.3, 0.3, (True, False)), (-0.3, -0.6, (False, True))],
)
def test_it_is_applied_to_the_session_totals(base_r, random_r, expected):
    def run(seed, mean):
        r = np.random.default_rng(seed).normal(2 * mean, 0.5, 300)
        return pd.DataFrame({"r": r, "wins": 1.0, "trades": 2.0})

    found = judge(run(0, base_r), [run(s, random_r) for s in (1, 2, 3)], Bootstrap(resamples=500))
    assert found.expectancy.value == pytest.approx(base_r, abs=0.05)
    assert found.versus_random.value == pytest.approx(base_r - random_r, abs=0.05)
    assert (found.positive, found.beats_random) == expected
