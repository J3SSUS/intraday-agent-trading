"""Daily equity and the six metrics, against values worked out by hand."""

from datetime import date
from math import isnan, sqrt

import numpy as np
import pandas as pd
import pytest
from handmade import TRADED
from test_backtest import DAY1, above, run

from trading_desk.engine.run_folder import trades_table
from trading_desk.eval.metrics import (
    daily_equity,
    daily_returns,
    max_drawdown,
    measure,
    net_return,
    sharpe,
)

SESSIONS = [date(2024, 3, d) for d in (4, 5, 6, 7)]


def trades(*rows):
    return pd.DataFrame(rows, columns=["session", "pnl", "r_multiple"])


# Day 1: +10 of 100. Day 2: none. Day 3: -33 + 0 of 110, a fall of 30%. Day 4: +7.7 of 77.
BY_HAND = trades(
    (SESSIONS[0], 10.0, 2.0),
    (SESSIONS[2], -33.0, -1.0),
    (SESSIONS[2], 0.0, 0.0),
    (SESSIONS[3], 7.7, 1.0),
)


def test_equity_has_one_value_per_session():
    equity = daily_equity(BY_HAND, SESSIONS, 100.0)
    assert equity.index.tolist() == SESSIONS
    assert equity.tolist() == pytest.approx([110.0, 110.0, 77.0, 84.7])
    assert daily_returns(equity, 100.0).tolist() == pytest.approx([0.1, 0.0, -0.3, 0.1])


def test_the_six_metrics_by_hand():
    found = measure(daily_returns(daily_equity(BY_HAND, SESSIONS, 100.0), 100.0), BY_HAND)
    assert found.net_return == pytest.approx(-0.153)
    assert found.max_drawdown == pytest.approx(0.3)  # from 110 to 77
    # Mean -0.025; squared deviations 0.015625 + 0.000625 + 0.075625 + 0.015625 = 0.1075, over 3.
    assert found.sharpe == pytest.approx(-0.025 / sqrt(0.1075 / 3) * sqrt(252))
    assert found.expectancy_r == pytest.approx(0.5)
    assert found.win_rate == 0.5  # a trade with a P&L of zero is not a win
    assert found.trades == 4


def test_drawdown_starts_from_the_initial_equity():
    assert max_drawdown(np.array([-0.2, 0.1])) == pytest.approx(0.2)
    assert max_drawdown(np.array([0.1, 0.1])) == 0


def test_metrics_work_on_one_resample_per_row():
    rows = np.array([[0.1, 0.0, -0.3, 0.1], [0.01, 0.02, 0.03, 0.04]])
    for metric in (net_return, max_drawdown, sharpe):
        assert metric(rows).tolist() == [pytest.approx(float(metric(row))) for row in rows]


def test_a_run_with_no_trades_is_flat():
    equity = daily_equity(trades(), SESSIONS, 100.0)
    assert equity.tolist() == [100.0] * 4
    found = measure(daily_returns(equity, 100.0), trades())
    assert (found.net_return, found.max_drawdown, found.trades) == (0, 0, 0)
    assert isnan(found.sharpe) and isnan(found.expectancy_r) and isnan(found.win_rate)


def test_without_trades_there_is_no_r_no_win_rate_and_no_count():
    found = measure(pd.Series([0.1, -0.1]))
    assert (found.expectancy_r, found.win_rate, found.trades) == (None, None, None)


def test_a_trade_outside_the_sessions_is_an_error():
    with pytest.raises(ValueError, match="2024-03-07"):
        daily_equity(BY_HAND, SESSIONS[:3], 100.0)


def test_equity_matches_the_engine_every_day():
    changes = {"AAPL": {DAY1: above(**{"11h00": {"high": 103.1}})}, "AMZN": {TRADED[2]: above()}}
    result = run(changes, TRADED)
    sessions = list(result.equity)
    equity = daily_equity(trades_table(result.trades), sessions, 100_000.0)
    assert len(result.trades) == 2 and len(sessions) == 5
    assert equity.tolist() == pytest.approx(list(result.equity.values()))
