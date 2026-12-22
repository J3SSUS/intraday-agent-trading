"""Deflated Sharpe ratio: the probability that the true Sharpe is above what luck alone would give.

Trying many strategies and keeping the best one inflates its Sharpe. The benchmark is the highest
Sharpe expected among that many trials with no skill at all. Every Sharpe here is daily, not
annualized. Source: D. H. Bailey and M. López de Prado, "The Deflated Sharpe Ratio", Journal of
Portfolio Management 40(5), 2014.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from math import e, sqrt
from statistics import NormalDist, variance

import numpy as np

from trading_desk.eval.metrics import daily_sharpe

NORMAL = NormalDist()


@dataclass(frozen=True)
class DeflatedSharpe:
    probability: float  # that the true Sharpe is above the benchmark
    benchmark: float  # daily; zero with one trial
    trials: int


def deflated_sharpe(returns: Sequence[float], trial_sharpes: Sequence[float]) -> DeflatedSharpe:
    """`trial_sharpes` has the daily Sharpe of every card tried, including this one."""
    values = np.asarray(returns, dtype="float64")
    centered = values - values.mean()
    deviation = centered.std()
    benchmark = 0.0
    if not trial_sharpes:
        raise ValueError("there is at least one trial: the strategy itself")
    if len(trial_sharpes) > 1:
        benchmark = expected_maximum(variance(trial_sharpes), len(trial_sharpes))
    probability = probabilistic_sharpe(
        float(daily_sharpe(values)),
        benchmark,
        len(values),
        skewness=float(np.mean(centered**3) / deviation**3),
        kurtosis=float(np.mean(centered**4) / deviation**4),
    )
    return DeflatedSharpe(probability, benchmark, len(trial_sharpes))


def expected_maximum(sharpe_variance: float, trials: int) -> float:
    """The highest Sharpe expected among `trials` independent strategies whose true Sharpe is zero."""
    if trials < 2:
        return 0.0
    weight = float(np.euler_gamma)
    first, second = NORMAL.inv_cdf(1 - 1 / trials), NORMAL.inv_cdf(1 - 1 / (trials * e))
    return sqrt(sharpe_variance) * ((1 - weight) * first + weight * second)


def probabilistic_sharpe(
    sharpe: float, benchmark: float, observations: int, *, skewness: float, kurtosis: float
) -> float:
    """Probability that the true Sharpe is above `benchmark`. Kurtosis is plain: 3 for a normal."""
    error = sqrt((1 - skewness * sharpe + (kurtosis - 1) / 4 * sharpe**2) / (observations - 1))
    return NORMAL.cdf((sharpe - benchmark) / error)
