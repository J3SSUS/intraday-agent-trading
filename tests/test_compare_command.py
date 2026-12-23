"""The compare command from start to end: made-up data, temporary folders and no network."""

import socket
import sys

import pytest
from test_compare import VARIANT, commit, places, stored  # noqa: F401 (fixtures)
from test_engine_command import TRADING, root  # noqa: F401 (root is a fixture)
from test_market_view import DAYS

from trading_desk.data.history import LockedPeriodError
from trading_desk.eval import __main__ as command
from trading_desk.eval.bootstrap import Bootstrap
from trading_desk.eval.compare import CompareError
from trading_desk.eval.stage1 import REPORT
from trading_desk.eval.tracking import STAGE1, MlflowClient
from trading_desk.eval.trials import TRIALS, load_trials


@pytest.fixture
def setup(places, tmp_path, monkeypatch):  # noqa: F811
    """The places of `test_compare`, with a copy of the runs, and a network that refuses connections."""

    def refuse(*args):
        raise AssertionError(f"tried to use the network: {args[-1]}")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    runs = tmp_path / "runs"
    (runs / "v0-base").mkdir(parents=True)
    [folder] = (places["runs"] / "v0-base").iterdir()
    (runs / "v0-base" / folder.name).symlink_to(folder)
    return places | {"runs": runs, "reports": tmp_path / "reports", "mlruns": tmp_path / "mlruns"}


def compare(setup, trading=TRADING):
    lines, setup = [], dict(setup)
    report, row = command.compare(
        setup.pop("card"), trading, bad_sessions=frozenset(), warmup_sessions=60,
        bootstrap=Bootstrap(resamples=300), log=lines.append, **setup,
    )  # fmt: skip
    return report, row, lines


def logged(setup):
    client = MlflowClient(tracking_uri=f"sqlite:///{setup['mlruns'] / 'mlflow.db'}")
    return client, client.search_runs([client.get_experiment_by_name(STAGE1).experiment_id])


def test_a_variant_from_start_to_end_and_again(setup, monkeypatch):
    real = TRIALS.read_bytes()
    report, row, lines = compare(setup)
    assert lines[0].startswith("Running v-test over 8 sessions")
    [folder] = (setup["runs"] / "v-test").iterdir()
    base, trial = load_trials(setup["trials"])
    # It is recorded although it does not pass.
    assert not row.comparison.passes
    assert (trial.card, trial.run, trial.sessions) == ("v-test", folder.name, 8)
    assert report == setup["reports"] / REPORT and "| `v-test` |" in report.read_text()
    client, [run] = logged(setup)
    assert (run.info.run_name, run.info.status) == ("v-test", "FINISHED")
    assert (run.data.metrics["passes"], run.data.metrics["trials"]) == (0.0, 2.0)
    assert run.data.metrics["expectancy_r"] == pytest.approx(row.metrics.expectancy_r)
    assert {"improvement_r", "improvement_r_low", "improvement_r_high"} <= set(run.data.metrics)
    assert run.data.params["run"] == folder.name
    assert sorted(f.path for f in client.list_artifacts(run.info.run_id)) == ["card.yaml", "run.json", REPORT]

    # Again: no backtest, the same trials and an identical report.
    def no_backtest(*args, **kwargs):
        raise AssertionError("the backtest ran again")

    monkeypatch.setattr(command, "backtest", no_backtest)
    text, trials = report.read_text(), setup["trials"].read_bytes()
    report.unlink()
    again, _, lines = compare(setup)
    assert lines == [f"v-test already has a trial, no new backtest: {folder}"]
    assert again.read_text() == text and setup["trials"].read_bytes() == trials
    assert TRIALS.read_bytes() == real  # tests never touch it


def test_a_different_result_for_a_recorded_card_is_not_overwritten(setup):
    report, _, _ = compare(setup)
    text = report.read_text()
    base, trial = load_trials(setup["trials"])
    changed = setup["trials"].read_text().replace(f"{trial.daily_sharpe}", "0.5")
    setup["trials"].write_text(changed)
    with pytest.raises(ValueError, match="does not agree with its trial"):
        compare(setup)
    assert setup["trials"].read_text() == changed and report.read_text() == text


def test_a_card_that_changed_after_its_trial_is_refused(setup):
    compare(setup)
    setup["card"].write_text(VARIANT.replace("A test.", "A better story."))
    commit(setup["card"].parent)
    with pytest.raises(CompareError, match="changed after its trial"):
        compare(setup)


@pytest.mark.parametrize("problem", ["card", "locked", "run"])
def test_it_stops_before_the_backtest(setup, monkeypatch, problem):
    monkeypatch.setattr(command, "backtest", lambda *args, **kwargs: pytest.fail("the backtest ran"))
    trading, error = TRADING, CompareError
    if problem == "card":
        setup["card"].write_text(VARIANT + "\n")
    elif problem == "locked":
        history = TRADING.history.model_copy(update={"locked_from": DAYS[67]})
        trading, error = TRADING.model_copy(update={"history": history}), LockedPeriodError
    else:  # another trial, whose run is lost
        entry = "- {card: v-lost, run: 20260101-000000, sessions: 8, daily_sharpe: 0.1}\n"
        setup["trials"].write_text(setup["trials"].read_text() + entry)
        error = FileNotFoundError
    before = setup["trials"].read_bytes()
    with pytest.raises(error):
        compare(setup, trading)
    assert setup["trials"].read_bytes() == before
    assert not setup["reports"].exists() and not setup["mlruns"].exists()


@pytest.mark.parametrize("option", ["--start", "--end"])
def test_there_is_no_option_for_a_shorter_period(monkeypatch, option):
    monkeypatch.setattr(sys, "argv", ["eval", "compare", "variants/v0-base.yaml", option, "2020-01-02"])
    with pytest.raises(SystemExit):
        command.main()


def test_a_refused_card_gives_a_message_and_no_traceback(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["eval", "compare", "variants/v0-base.yaml"])
    with pytest.raises(SystemExit, match="Not run: v0-base is the base"):
        command.main()
