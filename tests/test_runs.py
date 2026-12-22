"""Reading a run folder: the four files, and what is refused."""

import json
from datetime import date

import pytest
from handmade import at
from test_backtest import CARD, DAY1, above, run

from trading_desk.core.config import History
from trading_desk.data.history import LockedPeriodError
from trading_desk.data.runs import FILES, load_run
from trading_desk.engine.run_folder import DECISION_COLUMNS, TRADE_COLUMNS, write_run

HISTORY = History(start=date(2016, 7, 1), locked_from=date(2026, 6, 1))


@pytest.fixture(scope="module")
def result():
    return run({"AAPL": {DAY1: above()}, "AMZN": {DAY1: above()}})


@pytest.fixture
def folder(result, tmp_path):
    started = at(DAY1, "17:00")
    return write_run(result, CARD, DAY1, DAY1, 100_000.0, 1.0, started=started, runs=tmp_path, commit="abc")


def edit_info(folder, **changes):
    path = folder / "run.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | changes))


def test_a_run_is_read_as_it_was_written(folder, result):
    stored = load_run(folder, HISTORY)
    assert (stored.start, stored.end) == (DAY1, DAY1)
    assert stored.card == CARD.model_dump(mode="json")
    assert stored.info["git_commit"] == "abc"
    assert list(stored.trades.columns) == TRADE_COLUMNS
    assert list(stored.decisions.columns) == DECISION_COLUMNS
    assert stored.trades["pnl"].tolist() == [t.pnl for t in result.trades]
    assert len(stored.trades) == len(stored.decisions) == 2


@pytest.mark.parametrize("name", FILES)
def test_a_folder_with_a_missing_file_is_rejected(folder, name):
    (folder / name).unlink()
    with pytest.raises(FileNotFoundError, match=name):
        load_run(folder, HISTORY)


def test_a_run_that_reaches_the_locked_period_is_rejected(folder):
    edit_info(folder, end="2026-05-31")
    load_run(folder, HISTORY)
    edit_info(folder, end="2026-06-01")
    with pytest.raises(LockedPeriodError, match="2026-06-01"):
        load_run(folder, HISTORY)


def test_locked_rows_are_rejected_whatever_run_json_says(folder):
    history = History(start=date(2016, 7, 1), locked_from=DAY1)
    edit_info(folder, start="2024-01-02", end="2024-01-31")
    with pytest.raises(LockedPeriodError):
        load_run(folder, history)


def test_files_that_disagree_are_rejected(folder):
    edit_info(folder, trades=3)
    with pytest.raises(ValueError, match="says 3 trades"):
        load_run(folder, HISTORY)
    edit_info(folder, trades=2, start="2024-01-02", end="2024-01-31")
    with pytest.raises(ValueError, match="outside"):
        load_run(folder, HISTORY)


def test_a_run_with_no_trades_is_read(tmp_path):
    empty = write_run(run({}), CARD, DAY1, DAY1, 1.0, 1.0, started=at(DAY1, "17:00"), runs=tmp_path)
    stored = load_run(empty, HISTORY)
    assert stored.trades.empty and stored.decisions.empty
