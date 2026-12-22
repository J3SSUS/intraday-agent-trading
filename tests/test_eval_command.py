"""The stage0 command from start to end: a short stored history, 2 seeds, and no network."""

import shutil
import socket

import pandas as pd
import pytest
from test_engine_command import DAYS, TRADING, backtest, root  # noqa: F401 (root is a fixture)
from test_market_view import stored_bars

from trading_desk.data.bars import bars_path
from trading_desk.data.history import LockedPeriodError
from trading_desk.data.store import write_if_changed
from trading_desk.eval.__main__ import stage0
from trading_desk.eval.report import CHART, REPORT
from trading_desk.eval.tracking import MlflowClient
from trading_desk.eval.trials import TRIALS, load_trials


@pytest.fixture
def places(root, tmp_path, monkeypatch):  # noqa: F811
    """A stored V0 run, SPY's daily bars and dividends, and a network that refuses every connection."""
    for month, part in stored_bars("SPY")[1].groupby(lambda i: f"{DAYS[i]:%Y-%m}"):
        write_if_changed(part, bars_path(root, "1day", "SPY", month))
    dividends = pd.DataFrame({"symbol": ["SPY"], "ex_date": [DAYS[62]], "amount": [1.5]})
    write_if_changed(dividends, root / "dividends.parquet")

    def refuse(*args):
        raise AssertionError(f"tried to use the network: {args[-1]}")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    folder, _, _ = backtest(root, tmp_path / "runs", 0)
    return {
        "folder": folder, "root": root, "reports": tmp_path / "reports", "mlruns": tmp_path / "mlruns",
        "trials": tmp_path / "trials.yaml",
    }  # fmt: skip


def command(places, trading=TRADING):
    lines, places = [], dict(places)
    report, found = stage0(
        places.pop("folder"), trading, seeds=(1, 2), workers=1, bad_sessions=frozenset(),
        warmup_sessions=60, log=lines.append, **places,
    )  # fmt: skip
    return report, found, lines


def test_a_short_run_from_start_to_end_and_again(places):
    real_trials = TRIALS.read_bytes() if TRIALS.exists() else None
    report, found, lines = command(places)
    assert lines[0].endswith("0 seeds already finished, 2 to run")
    assert (report.name, report.with_name(CHART).exists()) == (REPORT, True)
    first = report.read_text()
    assert f"runs/v0-base/{places['folder'].name}" in first and "range of 2 seeds" in first
    [trial] = load_trials(places["trials"])
    assert (trial.card, trial.run, trial.sessions) == ("v0-base", places["folder"].name, 8)
    assert found.deflated.trials == 1

    # As after an interruption: one seed is missing. The report and the trials do not change.
    shutil.rmtree(places["folder"] / "random" / "seed-02")
    again, _, lines = command(places)
    assert lines[0].endswith("1 seeds already finished, 1 to run")
    assert again.read_text() == first
    assert load_trials(places["trials"]) == [trial]

    client = MlflowClient(tracking_uri=f"sqlite:///{places['mlruns'] / 'mlflow.db'}")
    runs = client.search_runs([client.get_experiment_by_name("stage0").experiment_id])
    assert len(runs) == 2 * (1 + 4)  # each report: a parent, V0, SPY and 2 seeds
    assert (TRIALS.read_bytes() if TRIALS.exists() else None) == real_trials  # tests never touch it


def test_another_result_for_v0_stops_before_running_any_seed(places):
    command(places)
    shutil.rmtree(places["folder"] / "random")
    text = places["trials"].read_text()
    places["trials"].write_text(text.replace("sessions: 8", "sessions: 9"))
    with pytest.raises(ValueError, match="another result for v0-base"):
        command(places)
    assert not (places["folder"] / "random").exists()


def test_a_run_in_the_locked_period_is_refused(places):
    history = TRADING.history.model_copy(update={"locked_from": DAYS[67]})
    with pytest.raises(LockedPeriodError):
        command(places, TRADING.model_copy(update={"history": history}))
    assert not places["reports"].exists() and not places["trials"].exists()
