"""The stage 0 report: what it must say, and that the same inputs give an identical file."""

from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from trading_desk.core.config import ROOT, load_settings
from trading_desk.data.runs import StoredRun
from trading_desk.engine.card import load_card
from trading_desk.eval.bootstrap import Bootstrap, Interval
from trading_desk.eval.report import CHART, REPORT, analyse, render, write_report
from trading_desk.eval.trials import Trial
from trading_desk.eval.verdict import Verdict

TRADING = load_settings().trading
CARD = load_card(ROOT / "variants" / "v0-base.yaml", TRADING).model_dump(mode="json")
SESSIONS = [d.date() for d in pd.bdate_range("2023-12-01", periods=60)]  # two calendar years
SLIPPAGE = TRADING.costs.slippage_pct_per_side / 100
TRIAL = Trial(card="v0-base", run="20261221-212729", sessions=60, daily_sharpe=-0.01)
FAST = Bootstrap(resamples=300)


def make_run(number, move=0.0, seed=None, commit="abc"):
    """One trade per session: 100 shares bought at 50, with a stop one dollar below."""
    rng = np.random.default_rng(number)
    entry = 50 * (1 + SLIPPAGE)
    exit_ = (50 + move + rng.normal(0, 0.5, len(SESSIONS))) * (1 - SLIPPAGE)
    pnl = 100 * (exit_ - entry)
    trades = pd.DataFrame(
        {
            "session": SESSIONS, "symbol": "AAPL", "entry_price": entry, "exit_price": exit_, "stop": 49.0,
            "split_factor": 1.0, "shares": 100, "exit_reason": ["stop", "target", "flat_by"] * 20,
            "actual_risk": 100.0, "pnl": pnl, "r_multiple": pnl / 100,
        }
    )  # fmt: skip
    # Three out of four filled trades were cut by the position limit. Rejected ones do not count.
    reasons = [["max_position_pct", "cash"], ["max_position_pct"], [], ["max_position_pct"]] * 15
    filled = pd.DataFrame({"session": SESSIONS, "status": "filled", "risk_reasons": reasons})
    rejected = filled.head(5).assign(status="rejected")
    info = {"initial_equity": 100_000.0, "git_commit": commit} | ({} if seed is None else {"seed": seed})
    folder = Path("/somewhere/runs/v0-base/20261221-212729")
    return StoredRun(folder, CARD, info, SESSIONS[0], SESSIONS[-1], trades, pd.concat([filled, rejected]))


def stage0(seeds=None, trials=(TRIAL,)):
    seeds = seeds or [make_run(n, seed=n) for n in (1, 2, 3)]
    spy = pd.Series(np.random.default_rng(9).normal(0.001, 0.01, len(SESSIONS)), index=SESSIONS)
    return analyse(make_run(0, move=-0.05), seeds, spy, SESSIONS, TRADING, trials, FAST)


@pytest.fixture(scope="module")
def found():
    return stage0()


def test_the_same_inputs_give_an_identical_file(found, tmp_path):
    first = write_report(found, tmp_path / "a").read_text()
    assert write_report(stage0(), tmp_path / "b").read_text() == first
    assert sorted(p.name for p in (tmp_path / "a").iterdir()) == [REPORT, CHART]
    assert (tmp_path / "a" / CHART).stat().st_size > 10_000
    assert "/somewhere" not in first  # no path of this computer


def test_it_shows_the_three_side_by_side(found):
    text = render(found)
    assert "| V0 (90% interval) | Random entries (range of 3 seeds) | SPY (90% interval) |" in text
    for label in ("Net return", "Mean R per trade", "Maximum drawdown", "Sharpe, annualized", "Win rate"):
        [row] = [line for line in text.splitlines() if line.startswith(f"| {label} |") and " to " in line]
        assert row.count(" to ") == (2 if label in ("Mean R per trade", "Win rate") else 3)
    assert "| Trades | 60 | 60 (60 to 60) |  |" in text


def test_it_says_what_the_spec_asks(found):
    text = " ".join(render(found).split())
    assert "V0's own result was already known when the rule was written" in text
    assert "after 1 trial. With only one trial there is nothing to discount" in text
    assert "with blocks of 5 and" in text and "with blocks of 20" in text
    assert "copy their times and stop distances from V0's signals over the whole period" in text
    assert "interval of the maximum drawdown is unreliable" in text
    assert "Drawdowns use the equity at the end of each day" in text
    assert "3 seeds, commit `abc`" in text and "Warning" not in text


def test_results_before_slippage(found):
    trades = found.base.trades
    # Bought at 50, and sold at the exit price before its slippage. The risk is US$100 per trade.
    gross = 100 * (trades["exit_price"] / (1 - SLIPPAGE) - 50)
    assert found.gross_r == pytest.approx((gross / 100).mean())
    assert found.gross_return == pytest.approx(gross.sum() / 100_000)
    assert found.slippage == pytest.approx((gross - trades["pnl"]).sum())
    assert found.gross_r > found.v0.expectancy_r


def test_the_position_limit_and_the_risk_taken(found):
    assert found.capped == 45
    assert "position limit reduced 45 of 60 trades (75.0%)" in render(found)
    assert found.risk_taken.iloc[0] == pytest.approx(0.1)  # US$100 of US$100,000
    assert "asks to risk 0.5% of the account per trade" in render(found)


def test_years_and_exits_add_up(found):
    assert found.by_year.index.tolist() == [2023, 2024]
    assert found.by_year["trades"].sum() == found.by_exit["trades"].sum() == 60
    assert np.prod(1 + found.by_year["return"]) - 1 == pytest.approx(found.v0.net_return)
    assert found.by_exit["pnl"].sum() == pytest.approx(found.base.trades["pnl"].sum())


@pytest.mark.parametrize(
    ("versus", "phrase"),
    [
        (Interval(0.05, 0.01, 0.09), "V0 does better than random entries"),
        (Interval(0.0, -0.04, 0.04), "not distinguishable from random entries with this history"),
        (Interval(-0.05, -0.09, -0.01), "V0 does worse than random entries"),
    ],
)
def test_each_condition_is_given_separately(found, versus, phrase):
    text = render(replace(found, verdict=Verdict(Interval(0.05, 0.01, 0.09), versus)))
    assert "| 1. Mean R above zero | 0.050 (0.010 to 0.090) | Met |" in text
    second = "Met" if versus.low > 0 else "Not met"
    assert f"to {versus.high:.3f}) | {second} |" in text
    assert ("**Yes: V0 meets both" if versus.low > 0 else "**No: V0 does not meet") in text
    assert phrase in text


def test_it_warns_about_the_commits_of_the_seeds():
    mixed = render(stage0([make_run(1, seed=1), make_run(2, seed=2, commit="def-dirty")]))
    assert "not all made with the same commit" in mixed
    assert "code that was not committed" in mixed


def test_more_trials_are_discounted():
    other = TRIAL.model_copy(update={"card": "2b", "daily_sharpe": 0.05})
    text = render(stage0(trials=(TRIAL, other)))
    assert "after 2 trials. The benchmark is a daily Sharpe of 0." in text


def test_spy_must_cover_the_same_sessions():
    spy = pd.Series(0.0, index=[date(2024, 1, 2)])
    with pytest.raises(ValueError, match="same sessions"):
        analyse(make_run(0), [make_run(1, seed=1)], spy, SESSIONS, TRADING, (TRIAL,), FAST)
