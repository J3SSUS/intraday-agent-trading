"""Running the seeds: a finished one is reused, and an interrupted one is repeated."""

import json

import pandas as pd
import pytest
from test_engine_command import TRADING, backtest, root  # noqa: F401 (root is a fixture)

from trading_desk.data.runs import load_run
from trading_desk.eval.seeds import run_seeds, seed_folder

TABLES = ("trades.parquet", "decisions.parquet")


@pytest.fixture
def base(root, tmp_path):  # noqa: F811
    return load_run(backtest(root, tmp_path, 0)[0], TRADING.history)


def seeds_of(base, root, seeds=(1, 2), workers=1):  # noqa: F811
    lines = []
    found = run_seeds(
        base, TRADING, seeds=seeds, workers=workers, root=root, bad_sessions=frozenset(),
        warmup_sessions=60, log=lines.append,
    )  # fmt: skip
    return found, lines


def contents(folder):
    return {name: (folder / name).read_bytes() for name in TABLES}


def test_a_finished_seed_is_reused_and_an_interrupted_one_is_repeated(base, root):  # noqa: F811
    first, lines = seeds_of(base, root)
    assert [run.info["seed"] for run in first] == [1, 2]
    assert all(len(run.decisions) for run in first)
    assert lines[0].endswith("0 seeds already finished, 2 to run")
    one, two = (seed_folder(base.folder, seed) for seed in (1, 2))
    before, made = contents(two), (one / "run.json").stat().st_mtime_ns

    # Seed 2 stopped while it was being written.
    partial = two.rename(two.with_name(".seed-02.partial"))
    (partial / "trades.parquet").write_bytes(b"half")
    (partial / "run.json").unlink()
    again, lines = seeds_of(base, root)
    assert lines[0].endswith("1 seeds already finished, 1 to run")
    assert (one / "run.json").stat().st_mtime_ns == made
    assert contents(two) == before  # the same seed gives identical files
    assert sorted(p.name for p in two.parent.iterdir()) == ["seed-01", "seed-02"]
    pd.testing.assert_frame_equal(again[1].trades, first[1].trades)


def test_processes_give_the_same_result(base, root):  # noqa: F811
    alone = [contents(run.folder) for run in seeds_of(base, root)[0]]
    (base.folder / "random").rename(base.folder / "alone")
    together = [contents(run.folder) for run in seeds_of(base, root, workers=2)[0]]
    assert together == alone


def test_a_seed_of_another_run_is_not_reused(base, root):  # noqa: F811
    path = seeds_of(base, root, seeds=(1,))[0][0].folder / "run.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"seed": 7}))
    with pytest.raises(ValueError, match="was not made for"):
        seeds_of(base, root, seeds=(1,))
