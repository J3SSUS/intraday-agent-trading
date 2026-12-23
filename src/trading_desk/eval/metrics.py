"""Daily equity rebuilt from a run's trades, and the six metrics of the report.

The functions on daily returns work along the last axis, so the bootstrap can pass one resample per row.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

SESSIONS_PER_YEAR = 252


@dataclass(frozen=True)
class Metrics:
    net_return: float  # 0.10 is +10%, over the whole period
    max_drawdown: float  # positive: 0.35 is a 35% fall from the peak
    sharpe: float  # annualized
    expectancy_r: float | None  # None for SPY
    win_rate: float | None
    trades: int | None


def daily_equity(trades: pd.DataFrame, sessions: Sequence[date], initial_equity: float) -> pd.Series:
    """Equity at the end of every session, including those with no trades.

    Every position is closed the same day, so a day's P&L is the sum of its trades.
    """
    outside = set(trades["session"]) - set(sessions)
    if outside:
        raise ValueError(
            f"{len(outside)} days with trades are not in the sessions given: first {min(outside)}"
        )
    pnl = trades.groupby("session")["pnl"].sum().reindex(list(sessions), fill_value=0.0)
    return (initial_equity + pnl.astype("float64").cumsum()).rename("equity")


def daily_returns(equity: pd.Series, initial_equity: float) -> pd.Series:
    """Each day's P&L divided by the equity at the start of that day."""
    start = equity.shift(1, fill_value=initial_equity)
    return (equity / start - 1).rename("return")


def gross_pnl(trades: pd.DataFrame, slippage: float) -> pd.Series:
    """P&L of the same trades, with the same shares, if every fill had been at the price before slippage."""
    entry, exit_ = trades["entry_price"] / (1 + slippage), trades["exit_price"] / (1 - slippage)
    return trades["shares"] * trades["split_factor"] * (exit_ - entry)


def net_return(returns: np.ndarray) -> np.ndarray:
    return np.prod(1 + np.asarray(returns), axis=-1) - 1


def max_drawdown(returns: np.ndarray) -> np.ndarray:
    """The largest fall from a previous peak, at the end of each session. The first peak is the start."""
    equity = np.cumprod(1 + np.asarray(returns), axis=-1)
    peak = np.maximum(np.maximum.accumulate(equity, axis=-1), 1.0)
    return np.max(1 - equity / peak, axis=-1)


def daily_sharpe(returns: np.ndarray) -> np.ndarray:
    """Mean over sample standard deviation, not annualized. NaN if the returns never change."""
    returns = np.asarray(returns)
    deviation = np.std(returns, axis=-1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(deviation > 0, np.mean(returns, axis=-1) / deviation, np.nan)


def sharpe(returns: np.ndarray) -> np.ndarray:
    """Annualized, with no risk-free rate."""
    return daily_sharpe(returns) * np.sqrt(SESSIONS_PER_YEAR)


def measure(returns: pd.Series, trades: pd.DataFrame | None = None) -> Metrics:
    """The six metrics. Without trades (SPY), only the first three. With zero trades, R and wins are NaN."""
    values = returns.to_numpy()
    return Metrics(
        net_return=float(net_return(values)),
        max_drawdown=float(max_drawdown(values)),
        sharpe=float(sharpe(values)),
        expectancy_r=None if trades is None else float(trades["r_multiple"].mean()),
        win_rate=None if trades is None else float((trades["pnl"] > 0).mean()),
        trades=None if trades is None else len(trades),
    )
