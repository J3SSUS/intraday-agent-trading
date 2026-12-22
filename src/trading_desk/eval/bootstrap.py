"""90% intervals by resampling blocks of consecutive sessions.

Trades of the same day resemble each other, so whole sessions are resampled, never single trades. The
blocks are circular: one that starts near the end continues at the beginning, so every session is
equally likely. The same `Bootstrap` always draws the same sessions, whatever is measured, and that is
what pairs V0 with the random entries.
"""

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

CHUNK = 1_000  # resamples held in memory at once


@dataclass(frozen=True)
class Interval:
    value: float  # measured on the real sessions
    low: float  # 5th percentile of the resamples, at the 90% level
    high: float  # 95th percentile


@dataclass(frozen=True)
class Bootstrap:
    block: int = 10  # sessions
    resamples: int = 10_000
    seed: int = 20261221
    level: float = 0.90

    def sessions(self, n: int) -> Iterator[np.ndarray]:
        """Positions of the resampled sessions, one resample of length `n` per row, in chunks."""
        rng = np.random.default_rng(self.seed)
        starts = rng.integers(0, n, size=(self.resamples, -(-n // self.block)))
        for i in range(0, self.resamples, CHUNK):
            chunk = starts[i : i + CHUNK, :, None] + np.arange(self.block)
            yield chunk.reshape(len(chunk), -1)[:, :n] % n

    def of_returns(self, returns: np.ndarray, metric: Callable[[np.ndarray], np.ndarray]) -> Interval:
        """Interval of a metric of daily returns, such as `metrics.sharpe`."""
        returns = np.asarray(returns)
        samples = np.concatenate([metric(returns[rows]) for rows in self.sessions(len(returns))])
        return self._interval(float(metric(returns)), samples)

    def of_mean(self, totals: pd.DataFrame, column: str) -> Interval:
        """Interval of a mean per trade: `r` for the mean R, `wins` for the win rate."""
        value, samples = self._means([totals], column)
        return self._interval(value[0], samples[0])

    def of_difference(self, base: pd.DataFrame, others: Sequence[pd.DataFrame], column: str) -> Interval:
        """Interval of the base's mean per trade minus the average of the others' (one per seed).

        Base and others share the resampled sessions. Each resample also draws the seeds again, because
        other seeds would have given another average.
        """
        if any(not other.index.equals(base.index) for other in others):
            raise ValueError("the runs compared do not have the same sessions")
        value, samples = self._means([base, *others], column)
        rng = np.random.default_rng([self.seed, 1])
        seeds = rng.integers(0, len(others), size=(len(others), self.resamples))
        drawn = np.take_along_axis(samples[1:], seeds, axis=0)
        return self._interval(value[0] - value[1:].mean(), (samples[0] - drawn).mean(axis=0))

    def _means(self, runs: Sequence[pd.DataFrame], column: str) -> tuple[np.ndarray, np.ndarray]:
        """Mean per trade of each run: on the real sessions, and with one column per resample."""
        sums = np.column_stack([run[column] for run in runs]).astype("float64")
        trades = np.column_stack([run["trades"] for run in runs]).astype("float64")
        n, samples = len(sums), []
        with np.errstate(invalid="ignore"):  # NaN if a resample has no trades
            for rows in self.sessions(n):
                shifted = rows + n * np.arange(len(rows))[:, None]
                times = np.bincount(shifted.ravel(), minlength=n * len(rows)).reshape(len(rows), n)
                times = times.astype("float64")
                samples.append((times @ sums) / (times @ trades))
            return sums.sum(axis=0) / trades.sum(axis=0), np.concatenate(samples).T

    def _interval(self, value: float, samples: np.ndarray) -> Interval:
        tail = 100 * (1 - self.level) / 2
        low, high = np.percentile(samples, [tail, 100 - tail])
        return Interval(float(value), float(low), float(high))


def session_totals(trades: pd.DataFrame, sessions: Sequence[date]) -> pd.DataFrame:
    """Per session: the sum of R (`r`), the number of winning trades (`wins`) and of `trades`."""
    rows = pd.DataFrame({"r": trades["r_multiple"], "wins": trades["pnl"] > 0, "trades": 1})
    totals = rows.astype("float64").groupby(trades["session"]).sum()
    outside = set(totals.index) - set(sessions)
    if outside:
        raise ValueError(
            f"{len(outside)} days with trades are not in the sessions given: first {min(outside)}"
        )
    return totals.reindex(list(sessions), fill_value=0.0)
