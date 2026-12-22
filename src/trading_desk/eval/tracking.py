"""Log a stage 0 report in MLflow: one parent run, with a child for V0, for SPY and for each seed.

Everything stays on this computer: the runs in `mlruns/mlflow.db` and their files in
`mlruns/artifacts/`. Each report adds a parent run, also when it repeats an earlier one: trials are
counted in `variants/trials.yaml`, never here.
"""

import logging
import os
import time
from dataclasses import asdict
from pathlib import Path

# MLflow sends usage data by default. It has to be turned off before it is imported.
os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"

from mlflow.entities import Metric, Param  # noqa: E402
from mlflow.tracking import MlflowClient  # noqa: E402
from mlflow.utils.mlflow_tags import MLFLOW_PARENT_RUN_ID  # noqa: E402

from trading_desk.core.config import ROOT  # noqa: E402
from trading_desk.data.runs import StoredRun  # noqa: E402
from trading_desk.eval.bootstrap import Interval  # noqa: E402
from trading_desk.eval.metrics import Metrics  # noqa: E402
from trading_desk.eval.report import Stage0  # noqa: E402

MLRUNS = ROOT / "mlruns"
EXPERIMENT = "stage0"
logging.getLogger("mlflow").setLevel(logging.WARNING)  # it announces each step of creating the database


def log_report(s: Stage0, report: Path, chart: Path, folder: Path = MLRUNS, *, commit: str) -> str:
    """Log the report and everything it compares. Returns the id of the parent run.

    `commit` is the code that made the report, read before the report itself changes the working tree.
    """
    folder = folder.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    client = MlflowClient(tracking_uri=f"sqlite:///{folder / 'mlflow.db'}")
    experiment = client.get_experiment_by_name(EXPERIMENT)
    if experiment is None:
        experiment_id = client.create_experiment(EXPERIMENT, (folder / "artifacts").as_uri())
    else:
        experiment_id = experiment.experiment_id

    dates = {"start": s.sessions[0], "end": s.sessions[-1]}
    intervals = {
        "block": s.bootstrap.block,
        "resamples": s.bootstrap.resamples,
        "interval_level": s.bootstrap.level,
    }
    card = {"card": s.base.card["id"], **dates}
    verdict = {
        **_with_interval("expectancy_r", s.verdict.expectancy),
        **_with_interval("versus_random_r", s.verdict.versus_random),
        "has_edge": float(s.verdict.has_edge),
        "deflated_sharpe": s.deflated.probability,
        "trials": s.deflated.trials,
    }

    def log(name: str, params: dict, metrics: dict, files: list[Path], parent: str | None) -> str:
        tags = {MLFLOW_PARENT_RUN_ID: parent} if parent else {}
        run_id = client.create_run(experiment_id, run_name=name, tags=tags).info.run_id
        now = int(time.time() * 1000)
        client.log_batch(
            run_id,
            metrics=[Metric(key, float(value), now, 0) for key, value in metrics.items()],
            params=[Param(key, str(value)) for key, value in params.items()],
        )
        for file in files:
            client.log_artifact(run_id, str(file))
        if parent:
            client.set_terminated(run_id)
        return run_id

    code = {"git_commit": commit}
    seeds = {"seeds": len(s.seeds)}
    parent = log(f"report {s.base.folder.name}", card | code | intervals | seeds, verdict, [], None)
    try:
        v0 = card | {"git_commit": s.base.info["git_commit"]} | intervals
        log("v0", v0, _metrics(s.v0, s.v0_intervals), _files(s.base), parent)
        spy = {"benchmark": "buy-and-hold SPY", **dates} | code | intervals
        log("spy", spy, _metrics(s.spy, s.spy_intervals), [], parent)
        for run, metrics in zip(s.seeds, s.random, strict=True):
            seed = run.info["seed"]
            params = card | {"git_commit": run.info["git_commit"], "seed": seed}
            log(f"random-seed-{seed:02d}", params, _metrics(metrics, {}), _files(run), parent)
        for file in (report, chart):
            client.log_artifact(parent, str(file))
    except BaseException:
        client.set_terminated(parent, "FAILED")
        raise
    client.set_terminated(parent)
    return parent


def _metrics(metrics: Metrics, intervals: dict[str, Interval]) -> dict[str, float]:
    """The metrics that exist (SPY has only three), with `_low` and `_high` where there is an interval."""
    found = {name: value for name, value in asdict(metrics).items() if value is not None}
    for name, interval in intervals.items():
        found |= _with_interval(name, interval)
    return found


def _with_interval(name: str, interval: Interval) -> dict[str, float]:
    return {name: interval.value, f"{name}_low": interval.low, f"{name}_high": interval.high}


def _files(run: StoredRun) -> list[Path]:
    return [run.folder / "card.yaml", run.folder / "run.json"]
