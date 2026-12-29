"""The stage 1 report: every trial in one place, rebuilt from the run folders."""

from dataclasses import replace
from datetime import datetime

import pytest
from test_engine_command import TRADING as SHORT
from test_engine_command import backtest, root  # noqa: F401 (root is a fixture)
from test_report import CARD, FAST, SESSIONS, TRADING, make_run

from trading_desk.core.clock import NEW_YORK
from trading_desk.core.config import ROOT, load_settings
from trading_desk.data.history import development_dates, load_bars
from trading_desk.data.market_calendar import load_calendar
from trading_desk.data.runs import load_run
from trading_desk.data.store import DATA_DIR
from trading_desk.engine.__main__ import run as run_card
from trading_desk.engine.run_folder import RUNS
from trading_desk.eval.report import REPORTS
from trading_desk.eval.stage1 import (
    REPORT,
    PremarketGaps,
    analyse,
    build,
    load_runs,
    premarket_gaps,
    render,
    write_report,
)
from trading_desk.eval.trials import load_trials, trial_of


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


def test_the_stocks_are_only_mentioned_with_1b(found):
    assert found.in_play is None and "Stocks of 1B" not in render(found)
    slots = GOOD.card["slots"] | {"selection": {"impl": "in_play"}}
    trades = GOOD.trades.assign(symbol=[f"S{i % 7}" for i in range(len(GOOD.trades))])
    trades.loc[trades.index[:3], "symbol"] = TRADING.universe.base[0]
    with_1b = stage1(BAD, replace(GOOD, card=GOOD.card | {"slots": slots}, trades=trades))
    assert (with_1b.in_play.different, with_1b.in_play.in_base) == (8, 3)
    text = render(with_1b)
    assert "1B traded 8 different stocks" in text
    assert f"3 of its {len(trades):,} trades" in text
    assert "survivorship bias" in text


RECORDED = ("v0-base", "v-2b-orb5", "v-2b-orb30", "v-2c-vwap-pullback", "v-2d-level-breakout")


@pytest.mark.skipif(
    not (all((RUNS / card).is_dir() for card in RECORDED) and (DATA_DIR / "calendar.parquet").is_file()),
    reason="needs the local data and runs",
)
def test_the_rows_of_the_recorded_cards_do_not_change():
    """Except for the luck, which depends on how many trials there are."""
    real = load_settings().trading
    sessions = development_dates(load_calendar(DATA_DIR), real.history)
    trials = [trial for trial in load_trials() if trial.card in RECORDED]
    assert [trial.card for trial in trials] == list(RECORDED)
    text = render(analyse(load_runs(trials, real, sessions), trials, sessions, real))
    published = (REPORTS / REPORT).read_text(encoding="utf-8")
    for card in RECORDED:
        for section in ("Rule", "Costs", "Result", "Runs"):
            assert line(text, f"| `{card}`", section) == line(published, f"| `{card}`", section)


def test_it_warns_about_uncommitted_code():
    assert "Warning: some runs" in render(stage1(variant("v-x", 1, 0.0, commit="def-dirty")))


def test_v0_must_be_in_the_trials():
    with pytest.raises(ValueError, match="no v0-base"):
        analyse([GOOD], [trial_of(GOOD, SESSIONS)], SESSIONS, TRADING, None, FAST)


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


@pytest.mark.parametrize("wrong", [{"daily_sharpe": 0.5}, {"sessions": 7}])
def test_a_run_that_does_not_agree_with_its_trial_is_refused(root, stored, wrong):  # noqa: F811
    runs, (base, other) = stored
    with pytest.raises(ValueError, match="does not agree with its trial"):
        build([base, other.model_copy(update=wrong)], SHORT, frozenset(), root=root, runs=runs)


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
