"""MLflow: one parent and its children in a local database, with no network access."""

import os
import socket
from dataclasses import replace

import pytest
from test_report import stage0

from trading_desk.eval.report import CHART, REPORT, write_report
from trading_desk.eval.tracking import EXPERIMENT, MLFLOW_PARENT_RUN_ID, MlflowClient, log_report


@pytest.fixture
def connections(monkeypatch):
    """Every attempt to reach the network. They fail, and MLflow might hide it, so they are noted too."""
    tried = []

    def refuse(self, address):
        tried.append(address)
        raise OSError("no network in this test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", lambda *args, **_: refuse(None, args))
    return tried


@pytest.fixture
def report(tmp_path):
    """A small report whose runs have their two files on disk."""
    found = stage0()
    runs = []
    for i, run in enumerate([found.base, *found.seeds]):
        folder = tmp_path / "runs" / f"run-{i}"
        folder.mkdir(parents=True)
        (folder / "card.yaml").write_text("id: v0-base\n")
        (folder / "run.json").write_text("{}\n")
        runs.append(replace(run, folder=folder))
    return replace(found, base=runs[0], seeds=runs[1:])


def test_one_parent_and_its_children(report, tmp_path, connections):
    path, mlruns = write_report(report, tmp_path / "reports"), tmp_path / "mlruns"
    parent_id = log_report(report, path, path.with_name(CHART), mlruns, commit="fed")
    assert connections == [] and os.environ["MLFLOW_DISABLE_TELEMETRY"] == "true"
    assert sorted(p.name for p in mlruns.iterdir()) == ["artifacts", "mlflow.db"]

    client = MlflowClient(tracking_uri=f"sqlite:///{mlruns / 'mlflow.db'}")
    runs = client.search_runs([client.get_experiment_by_name(EXPERIMENT).experiment_id])
    children = {r.info.run_name: r for r in runs if r.data.tags.get(MLFLOW_PARENT_RUN_ID) == parent_id}
    assert sorted(children) == ["random-seed-01", "random-seed-02", "random-seed-03", "spy", "v0"]
    assert len(runs) == 6 and {r.info.status for r in runs} == {"FINISHED"}

    def files(run_id):
        return sorted(f.path for f in client.list_artifacts(run_id))

    parent = client.get_run(parent_id)
    assert files(parent_id) == [REPORT, CHART]
    assert parent.data.metrics["has_edge"] == float(report.verdict.has_edge)
    assert parent.data.metrics["versus_random_r_low"] == pytest.approx(report.verdict.versus_random.low)
    assert (parent.data.params["resamples"], parent.data.params["git_commit"]) == ("300", "fed")

    v0, spy, seed = children["v0"].data, children["spy"].data, children["random-seed-02"].data
    assert files(children["v0"].info.run_id) == ["card.yaml", "run.json"]
    assert (v0.params["card"], v0.params["git_commit"]) == ("v0-base", "abc")
    assert v0.metrics["sharpe"] == pytest.approx(report.v0.sharpe)
    assert v0.metrics["sharpe_low"] < v0.metrics["sharpe"] < v0.metrics["sharpe_high"]
    assert v0.metrics["trades"] == 60 and "trades_low" not in v0.metrics
    assert set(spy.metrics) == {
        f"{m}{end}" for m in ("net_return", "max_drawdown", "sharpe") for end in ("", "_low", "_high")
    }
    assert seed.params["seed"] == "2"
    assert set(seed.metrics) == {
        "net_return", "max_drawdown", "sharpe", "expectancy_r", "win_rate", "trades"
    }  # fmt: skip


def test_an_interrupted_log_is_marked_as_failed(report, tmp_path):
    path, mlruns = write_report(report, tmp_path / "reports"), tmp_path / "mlruns"
    (report.seeds[1].folder / "run.json").unlink()
    with pytest.raises(OSError):
        log_report(report, path, path.with_name(CHART), mlruns, commit="fed")
    client = MlflowClient(tracking_uri=f"sqlite:///{mlruns / 'mlflow.db'}")
    runs = client.search_runs([client.get_experiment_by_name(EXPERIMENT).experiment_id])
    [parent] = [r for r in runs if MLFLOW_PARENT_RUN_ID not in r.data.tags]
    assert parent.info.status == "FAILED"
