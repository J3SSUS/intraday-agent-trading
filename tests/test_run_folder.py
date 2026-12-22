"""The run folder: the four files, the columns of the data model, and one decision row per signal."""

import json

import pandas as pd
import pytest
import yaml
from handmade import at
from test_backtest import CARD, DAY1, above, run

from trading_desk.engine.run_folder import DECISION_COLUMNS, TRADE_COLUMNS, git_commit, write_run

STARTED = at(DAY1, "17:00")


@pytest.fixture(scope="module")
def result():
    """Four breakouts: three filled (target, stop, flat_by) and one rejected; then JPM again."""
    changes = {
        "AAPL": {DAY1: above(**{"11h00": {"high": 103.1}})},
        "AMZN": {DAY1: above(**{"12h00": {"low": 99.9}})},
        "BA": {DAY1: above()},
        "JPM": {DAY1: above()},
    }
    return run(changes)


@pytest.fixture(scope="module")
def folder(result, tmp_path_factory):
    runs = tmp_path_factory.mktemp("runs")
    return write_run(result, CARD, DAY1, DAY1, 100_000.0, 1.25, started=STARTED, runs=runs, commit="abc123")


def test_the_folder_is_named_after_the_card_and_the_time(folder):
    assert folder.parent.name == "v0-base"
    assert folder.name == "20240305-170000"
    assert sorted(p.name for p in folder.iterdir()) == [
        "card.yaml",
        "decisions.parquet",
        "run.json",
        "trades.parquet",
    ]


def test_card_yaml_is_the_resolved_card(folder):
    card = yaml.safe_load((folder / "card.yaml").read_text())
    assert card["id"] == "v0-base"
    assert list(card["slots"]) == ["selection", "signal", "context", "exit", "filters", "sizing"]
    assert card == CARD.model_dump(mode="json")


def test_run_json(folder, result):
    run_info = json.loads((folder / "run.json").read_text())
    assert run_info == {
        "card": "v0-base",
        "start": f"{DAY1}",
        "end": f"{DAY1}",
        "git_commit": "abc123",
        "initial_equity": 100_000.0,
        "final_equity": pytest.approx(result.equity[DAY1]),
        "trades": 3,
        "decisions": 4,
        "seconds": 1.25,
    }


def test_trades_have_the_columns_of_the_data_model(folder, result):
    trades = pd.read_parquet(folder / "trades.parquet")
    assert list(trades.columns) == TRADE_COLUMNS
    assert len(trades) == len(result.trades) == 3
    aapl = trades.set_index("symbol").loc["AAPL"]
    assert (aapl["exit_reason"], aapl["resolved_by"]) == ("target", "5min")
    assert aapl["exit_time"] == pd.Timestamp(at(DAY1, "11:00"))
    assert str(trades["exit_time"].dt.tz) == "America/New_York"
    assert trades["r_multiple"].tolist() == pytest.approx((trades["pnl"] / trades["actual_risk"]).tolist())


def test_one_decision_row_for_every_signal(folder, result):
    decisions = pd.read_parquet(folder / "decisions.parquet")
    assert list(decisions.columns) == DECISION_COLUMNS
    assert len(decisions) == len(result.decisions) == 4
    assert decisions["status"].tolist() == ["filled", "filled", "filled", "rejected"]
    jpm = decisions.iloc[-1]
    assert (jpm["symbol"], jpm["risk_outcome"], jpm["shares"]) == ("JPM", "rejected", 0)
    assert list(jpm["risk_reasons"]) == ["max_open_positions"]
    assert list(jpm["filters"]) == []
    assert decisions["requested_shares"].tolist() == [480] * 4


def test_vetoed_and_filtered_rows_keep_empty_risk_columns():
    from trading_desk.engine.backtest import Decision
    from trading_desk.engine.chain import Candidate, FilterResult
    from trading_desk.engine.run_folder import decisions_table
    from trading_desk.slots.base import ContextOut, ExitOut, SignalOut

    signal = SignalOut("AAPL", 101.0, 100.0)
    filtered = Candidate(
        at(DAY1, "09:55"), DAY1, 1, None, signal, ContextOut(True, "none"), ExitOut(100.0, 103.0),
        (FilterResult("fake", False, 0.4, "too low"),), "filtered", None,
    )  # fmt: skip
    vetoed = Candidate(
        at(DAY1, "09:55"), DAY1, 2, 1.5, signal, ContextOut(False, "vix"), None, (), "vetoed", None
    )
    table = decisions_table([Decision(filtered, None, "filtered"), Decision(vetoed, None, "vetoed")])
    rows = table.to_pylist()
    assert rows[0]["filters"] == [{"name": "fake", "passed": False, "probability": 0.4}]
    assert (rows[0]["risk_outcome"], rows[0]["shares"], rows[0]["risk_reasons"]) == (None, None, [])
    assert (rows[1]["stop"], rows[1]["context_reason"], rows[1]["status"]) == (None, "vix", "vetoed")


def test_a_folder_is_never_overwritten(result, tmp_path):
    write_run(result, CARD, DAY1, DAY1, 100_000.0, 1.0, started=STARTED, runs=tmp_path, commit="x")
    with pytest.raises(FileExistsError):
        write_run(result, CARD, DAY1, DAY1, 100_000.0, 1.0, started=STARTED, runs=tmp_path, commit="x")


def test_git_commit_names_a_commit():
    commit = git_commit()
    assert commit == "unknown" or len(commit.removesuffix("-dirty")) == 40


def test_runs_are_ignored_by_git():
    from trading_desk.core.config import ROOT

    assert "/runs/" in (ROOT / ".gitignore").read_text().splitlines()
