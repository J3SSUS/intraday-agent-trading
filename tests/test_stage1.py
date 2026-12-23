"""The stage 1 report: every trial in one place, rebuilt from the run folders."""

from dataclasses import replace
from datetime import datetime

import pytest
from test_engine_command import TRADING as SHORT
from test_engine_command import backtest, root  # noqa: F401 (root is a fixture)
from test_report import CARD, FAST, SESSIONS, TRADING, make_run

from trading_desk.core.clock import NEW_YORK
from trading_desk.core.config import ROOT
from trading_desk.data.history import development_dates, load_bars
from trading_desk.data.market_calendar import load_calendar
from trading_desk.data.runs import load_run
from trading_desk.engine.__main__ import run as run_card
from trading_desk.eval.metrics import daily_equity, daily_returns, daily_sharpe
from trading_desk.eval.stage1 import (
    REPORT,
    PremarketGaps,
    analyse,
    build,
    premarket_gaps,
    render,
    write_report,
)
from trading_desk.eval.trials import Trial


def trial_of(run, sessions):
    returns = daily_returns(daily_equity(run.trades, sessions, 100_000.0), 100_000.0)
    return Trial(
        card=run.card["id"], run=run.folder.name, sessions=len(sessions),
        daily_sharpe=float(daily_sharpe(returns)),
    )  # fmt: skip


def variant(card, number, move, commit="abc"):
    found = make_run(number, move=move, commit=commit)
    return replace(found, card=CARD | {"id": card, "hypothesis": f"Why {card} may work."})


def stage1(*variants, premarket=None):
    runs = [make_run(0, move=-0.05), *variants]
    return analyse(runs, [trial_of(r, SESSIONS) for r in runs], SESSIONS, TRADING, premarket, FAST)


GOOD, BAD = variant("v-good", 1, 0.8), variant("v-bad", 2, -0.5)


@pytest.fixture(scope="module")
def found():
    return stage1(GOOD, BAD)


def line(text, start, section):
    """The one table row that starts with `start` in a section."""
    [row] = [
        x for x in text.split(f"## {section}\n")[1].split("\n## ")[0].splitlines() if x.startswith(start)
    ]
    return [cell.strip() for cell in row.strip("|").split("|")]


def test_one_row_per_trial_and_each_condition_apart(found):
    text = render(found)
    assert [row.card for row in found.rows] == ["v0-base", "v-good", "v-bad"]
    assert line(text, "| `v0-base`", "Rule")[2:] == ["", "", "", "Base"]
    assert line(text, "| `v-good`", "Rule")[3:] == ["Met", "Met", "**Passes**"]
    assert line(text, "| `v-bad`", "Rule")[3:] == ["Not met", "Not met", "Does not pass"]
    assert "Passed the rule: `v-good`** (1 of 2 variants)" in text
    assert "Trials so far, V0 included: 3." in text
    better = found.rows[1]
    assert better.comparison.improvement.value == pytest.approx(
        better.metrics.expectancy_r - found.rows[0].metrics.expectancy_r
    )


def test_it_has_every_column_and_hypothesis(found):
    text = render(found)
    for column in (
        "Mean R", "Improvement on V0", "1. Improves", "2. Above zero", "Verdict", "Mean R before slippage",
        "Median stop distance", "Trades", "Net return", "Maximum drawdown", "Sharpe, annualized", "Win rate",
        "Deflated Sharpe", "Commit",
    ):  # fmt: skip
        assert f"| {column} |" in text
    for card in ("v-good", "v-bad"):
        assert f"- **`{card}`:** Why {card} may work." in text
        assert line(text, f"| `{card}`", "Runs")[1:] == [f"`runs/{card}/20261221-212729`", "`abc`"]
    assert "/somewhere" not in text and "Warning" not in text and "Pre-market" not in text


def test_costs(found):
    base = found.rows[0]
    slippage = TRADING.costs.slippage_pct_per_side / 100
    # Bought at 50 with the stop at 49, and US$100 at risk.
    assert base.stop_distance == pytest.approx(1 - 49 / (50 * (1 + slippage)))
    gross = base.run.trades["exit_price"] / (1 - slippage) - 50
    assert base.gross_r == pytest.approx(gross.mean())
    assert line(render(found), "| `v0-base`", "Costs")[3] == "2.02%"


def test_the_deflated_sharpe_counts_every_trial(found):
    assert {row.deflated.trials for row in found.rows} == {3}
    assert found.rows[0].deflated.benchmark > 0
    assert "after 3 trials" in render(found)
    alone = stage1()
    assert alone.rows[0].deflated.benchmark == 0
    assert "**No variant has been run yet.**" in render(alone)


def test_the_interval_level_comes_from_the_card(found):
    strict = replace(GOOD, card=GOOD.card | {"accept_if": GOOD.card["accept_if"] | {"ci": 0.99}})
    row = stage1(strict).rows[1]
    assert row.expectancy.low < found.rows[1].expectancy.low


def test_the_premarket_is_only_mentioned_with_2d():
    text = render(stage1(premarket=PremarketGaps(187, 24_900)))
    assert "187 of 24,900 stock-days have no pre-market bar" in text
    assert "A thin pre-market is used as it is" in text


def test_it_warns_about_uncommitted_code():
    assert "Warning: some runs" in render(stage1(variant("v-x", 1, 0.0, commit="def-dirty")))


def test_a_run_that_is_not_the_one_in_the_trials_is_refused():
    runs = [make_run(0), GOOD]
    trials = [trial_of(run, SESSIONS) for run in runs]
    for wrong in ({"daily_sharpe": 0.5}, {"sessions": 59}, {"card": "v-other"}):
        with pytest.raises(ValueError, match="does not agree with its trial"):
            analyse(runs, [trials[0], trials[1].model_copy(update=wrong)], SESSIONS, TRADING, None, FAST)
    with pytest.raises(ValueError, match="no v0-base"):
        analyse(runs[1:], trials[1:], SESSIONS, TRADING, None, FAST)


# --- From the run folders ---


@pytest.fixture
def stored(root, tmp_path):  # noqa: F811
    """V0 and a 30-min variant, run over the short stored history."""
    runs = tmp_path / "runs"
    base, _, _ = backtest(root, runs, 0)
    card = tmp_path / "variants" / "v-test.yaml"
    card.parent.mkdir()
    text = (ROOT / "variants" / "v0-base.yaml").read_text()
    card.write_text(text.replace("id: v0-base", "id: v-test").replace("minutes: 15", "minutes: 30"))
    started = datetime(2026, 12, 21, 19, tzinfo=NEW_YORK)
    other, _, _ = run_card(
        card, SHORT, root=root, runs=runs, bad_sessions=frozenset(), warmup_sessions=60, started=started
    )
    sessions = development_dates(load_calendar(root), SHORT.history)
    trials = [trial_of(load_run(folder, SHORT.history), sessions) for folder in (base, other)]
    return runs, trials


def test_the_same_runs_give_an_identical_file(root, stored, tmp_path):  # noqa: F811
    runs, trials = stored
    texts = [
        write_report(
            build(trials, SHORT, frozenset(), root=root, runs=runs, bootstrap=FAST), tmp_path / name
        ).read_text()
        for name in "ab"
    ]
    assert texts[0] == texts[1]
    assert "| `v-test` |" in texts[0] and str(tmp_path) not in texts[0]


def test_a_missing_run_leaves_the_current_report_untouched(root, stored, tmp_path):  # noqa: F811
    runs, trials = stored
    path = tmp_path / REPORT
    path.write_text("the current report")
    (runs / "v-test").rename(tmp_path / "moved")
    with pytest.raises(FileNotFoundError, match=f"v-test/{trials[1].run}"):
        write_report(build(trials, SHORT, frozenset(), root=root, runs=runs, bootstrap=FAST), tmp_path)
    assert path.read_text() == "the current report"


def test_stock_days_without_premarket(root):  # noqa: F811
    bars = load_bars(root, SHORT.history, ["AAPL", "BA"], "5min")
    regular, early = (
        set(zip(part["symbol"], part["session"], strict=True))
        for part in (bars[bars["period"] == "regular"], bars[bars["period"] == "premarket"])
    )
    gaps = premarket_gaps(root, SHORT, frozenset())
    assert (gaps.without, gaps.total) == (len(regular - early), 16)
    bad = min(regular)
    assert premarket_gaps(root, SHORT, frozenset({bad})).total == 15
