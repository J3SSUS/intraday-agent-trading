"""Block bootstrap: reproducible, paired, and with intervals that cover what they say."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from trading_desk.eval.bootstrap import Bootstrap, session_totals
from trading_desk.eval.metrics import max_drawdown, net_return, sharpe

FAST = Bootstrap(resamples=2_000)


def totals(r, trades):
    return pd.DataFrame({"r": r, "wins": 0.0, "trades": trades}, dtype="float64")


def simulated(rng, sessions=400, mean=0.0):
    """Trades of a day share that day's luck, as real ones do."""
    trades = rng.integers(0, 8, size=sessions)
    day = rng.normal(0, 0.5, size=sessions)
    noise = rng.normal(0, 1, size=sessions) * np.sqrt(trades)
    return totals(trades * (mean + day) + noise, trades)


def test_the_resamples_are_blocks_of_consecutive_sessions():
    rows = np.concatenate(list(Bootstrap(block=10, resamples=1_500).sessions(95)))
    assert rows.shape == (1_500, 95)
    steps = np.diff(rows, axis=1) % 95
    inside = np.arange(1, 95) % 10 != 0
    assert (steps[:, inside] == 1).all()
    # Circular blocks: no session is favored, not even the first or the last.
    share = np.bincount(rows.ravel(), minlength=95) / rows.size * 95
    assert share.min() > 0.85 and share.max() < 1.15


def test_the_same_seed_gives_the_same_interval():
    returns = np.random.default_rng(1).normal(0, 0.01, 300)
    found = FAST.of_returns(returns, sharpe)
    assert found == FAST.of_returns(returns, sharpe)
    assert found != Bootstrap(resamples=2_000, seed=2).of_returns(returns, sharpe)
    assert found.low < found.value < found.high


def test_a_block_as_long_as_the_history_changes_no_total():
    returns = np.random.default_rng(1).normal(0, 0.01, 50)
    found = Bootstrap(block=50, resamples=100).of_returns(returns, net_return)
    assert [found.low, found.high] == pytest.approx([found.value, found.value])


def test_drawdown_has_an_interval_too():
    returns = np.random.default_rng(1).normal(0, 0.01, 300)
    found = FAST.of_returns(returns, max_drawdown)
    assert 0 < found.low < found.high < 1


def test_a_run_compared_with_itself_differs_by_zero():
    run = simulated(np.random.default_rng(3))
    found = FAST.of_difference(run, [run] * 20, "r")
    assert [found.value, found.low, found.high] == pytest.approx([0, 0, 0], abs=1e-12)


def test_pairing_removes_what_both_runs_share():
    """Half an R better every day: the difference is known exactly, although each mean is not."""
    run = simulated(np.random.default_rng(3))
    better = run.assign(r=run["r"] + 0.5 * run["trades"])
    found = FAST.of_difference(better, [run] * 5, "r")
    assert [found.value, found.low, found.high] == pytest.approx([0.5] * 3)
    alone = FAST.of_mean(better, "r")
    assert alone.high - alone.low > 0.05


def test_the_choice_of_seeds_adds_uncertainty():
    run = simulated(np.random.default_rng(3))
    others = [run.assign(r=run["r"] + shift * run["trades"]) for shift in (-0.2, 0.0, 0.2)]
    found = FAST.of_difference(run, others, "r")
    assert found.value == pytest.approx(0)
    assert found.low < -0.05 and found.high > 0.05


def test_runs_with_other_sessions_are_not_compared():
    run = simulated(np.random.default_rng(3))
    with pytest.raises(ValueError, match="same sessions"):
        FAST.of_difference(run, [run.iloc[1:]], "r")


def test_coverage_is_close_to_90_percent():
    """300 histories with a known mean: about 90% of the intervals must contain it."""
    rng, small = np.random.default_rng(7), Bootstrap(resamples=400)
    found = [small.of_mean(simulated(rng, mean=0.1), "r") for _ in range(300)]
    assert 0.85 <= np.mean([i.low <= 0.1 <= i.high for i in found]) <= 0.95


def test_session_totals():
    days = [date(2024, 3, d) for d in (4, 5, 6)]
    trades = pd.DataFrame(
        {"session": [days[0], days[0], days[2]], "r_multiple": [2.0, -1.0, 0.5], "pnl": [20.0, -9.0, 0.0]}
    )
    found = session_totals(trades, days)
    assert found.index.tolist() == days
    assert found["r"].tolist() == [1.0, 0.0, 0.5]
    assert found["wins"].tolist() == [1.0, 0.0, 0.0]
    assert found["trades"].tolist() == [2.0, 0.0, 1.0]
    with pytest.raises(ValueError, match="not in the sessions"):
        session_totals(trades, days[:2])
