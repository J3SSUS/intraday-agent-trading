"""The edge rule and the rule for variants: two conditions each, reported separately, both needed."""

from math import nan

import numpy as np
import pandas as pd
import pytest

from trading_desk.engine.card import AcceptIf
from trading_desk.eval.bootstrap import Bootstrap, Interval
from trading_desk.eval.verdict import RULE, Comparison, Verdict, compare, judge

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


# --- A variant against V0 ---

ACCEPT_IF = AcceptIf(metric="expectancy_r", min_improvement=0.05, ci=0.90)
FAST = Bootstrap(resamples=500)


def totals(mean, seed=0):
    r = np.random.default_rng(seed).normal(2 * mean, 0.5, 300)
    return pd.DataFrame({"r": r, "wins": 1.0, "trades": 2.0})


@pytest.mark.parametrize(
    ("improvement", "expectancy", "expected"),
    [
        (Interval(0.06, 0.01, 0.11), ABOVE, (True, True, True)),
        (Interval(0.05, 0.01, 0.09), ABOVE, (True, True, True)),  # exactly the minimum is enough
        (Interval(0.04, 0.01, 0.07), ABOVE, (False, True, False)),  # real, but too small
        (Interval(0.06, 0.0, 0.12), ABOVE, (False, True, False)),  # large, but maybe luck
        (Interval(0.06, 0.01, 0.11), ACROSS, (True, False, False)),
        (Interval(0.06, 0.01, 0.11), Interval(0.05, 0.0, 0.1), (True, False, False)),
        (Interval(nan, nan, nan), Interval(nan, nan, nan), (False, False, False)),
    ],
)
def test_a_variant_needs_both_conditions(improvement, expectancy, expected):
    found = Comparison(improvement, expectancy, min_improvement=0.05)
    assert (found.improves, found.positive, found.passes) == expected


def test_v0_against_itself_improves_by_exactly_zero():
    v0 = totals(0.3)
    found = compare(v0, v0.copy(), ACCEPT_IF, FAST)
    assert found.improvement == Interval(0.0, 0.0, 0.0)
    assert found.positive and not found.improves and not found.passes


@pytest.mark.parametrize(
    ("v0_r", "variant_r", "expected"),
    [
        (-0.04, 0.3, (True, True, True)),
        (0.3, 0.3, (False, True, False)),
        (-0.6, -0.3, (True, False, False)),
    ],
)
def test_the_rule_for_variants_is_applied_to_the_session_totals(v0_r, variant_r, expected):
    found = compare(totals(v0_r, seed=1), totals(variant_r, seed=2), ACCEPT_IF, FAST)
    assert found.improvement.value == pytest.approx(variant_r - v0_r, abs=0.05)
    assert found.expectancy.value == pytest.approx(variant_r, abs=0.05)
    assert (found.improves, found.positive, found.passes) == expected


def test_the_threshold_and_the_level_come_from_the_card():
    v0, variant = totals(0.0, seed=1), totals(0.3, seed=2)
    usual = compare(v0, variant, ACCEPT_IF, FAST)
    strict = compare(v0, variant, AcceptIf(metric="expectancy_r", min_improvement=0.9, ci=0.99), FAST)
    assert usual.improves and not strict.improves
    assert strict.min_improvement == 0.9
    for wide, narrow in ((strict.improvement, usual.improvement), (strict.expectancy, usual.expectancy)):
        assert wide.low < narrow.low < narrow.high < wide.high


def test_a_variant_with_other_sessions_is_not_compared():
    with pytest.raises(ValueError, match="same sessions"):
        compare(totals(0.0), totals(0.0).iloc[1:], ACCEPT_IF, FAST)
