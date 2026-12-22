"""Run the seeds of random entries inside the folder of the V0 run they are compared with.

`runs/v0-base/<run>/random/seed-01/` to `seed-20/`. A seed is written to a hidden temporary folder and
renamed when complete, so a folder named `seed-NN` is always finished. Finished seeds are reused, and
after an interruption only the missing ones run.
"""

import shutil
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from trading_desk.core.config import Trading, load_bad_sessions
from trading_desk.data.history import development_dates
from trading_desk.data.market_calendar import load_calendar
from trading_desk.data.runs import StoredRun, load_run
from trading_desk.data.store import DATA_DIR
from trading_desk.engine.card import Card
from trading_desk.engine.replay import replay
from trading_desk.engine.run_folder import git_commit, write_files
from trading_desk.eval.random_entries import RandomPlan, RandomSignal, draw_plan, load_marks
from trading_desk.features.market_view import WARMUP_SESSIONS

SEEDS = tuple(range(1, 21))
WORKERS = 4


@dataclass(frozen=True)
class _Job:
    """All that a process needs to run one seed."""

    folder: Path
    plan: RandomPlan
    card: Card
    trading: Trading
    sessions: tuple[date, ...]
    root: Path
    bad_sessions: frozenset[tuple[str, date]]
    warmup_sessions: int
    commit: str


def seed_folder(base: Path, seed: int) -> Path:
    return base / "random" / f"seed-{seed:02d}"


def run_seeds(
    base: StoredRun,
    trading: Trading,
    *,
    seeds: Sequence[int] = SEEDS,
    workers: int = WORKERS,
    root: Path = DATA_DIR,
    bad_sessions: frozenset[tuple[str, date]] | None = None,
    warmup_sessions: int = WARMUP_SESSIONS,
    log: Callable[[str], None] = print,
) -> list[StoredRun]:
    """The run of each seed, in order. Only the ones that are not finished yet are run."""
    if trading.account.initial_equity != base.info["initial_equity"]:
        raise ValueError("the initial equity of config/trading.yaml is not the one of the stored run")
    missing = [seed for seed in seeds if not seed_folder(base.folder, seed).exists()]
    log(f"Random entries: {len(seeds) - len(missing)} seeds already finished, {len(missing)} to run")
    if missing:
        bad_sessions = load_bad_sessions() if bad_sessions is None else bad_sessions
        jobs = _jobs(base, trading, missing, root, bad_sessions, warmup_sessions)
        for done, (folder, seconds) in enumerate(_run_all(jobs, workers), start=1):
            log(f"{folder.name} finished in {seconds:.0f} s ({done} of {len(missing)})")
    return [_load_seed(base, trading, seed) for seed in seeds]


def _jobs(
    base: StoredRun,
    trading: Trading,
    seeds: Sequence[int],
    root: Path,
    bad_sessions: frozenset[tuple[str, date]],
    warmup_sessions: int,
) -> list[_Job]:
    calendar = load_calendar(root)
    sessions = tuple(development_dates(calendar, trading.history, base.start, base.end))
    short = frozenset(calendar.loc[calendar["kind"] == "early_close", "session"])
    marks = load_marks(root, trading.history, base, short)
    card, commit = Card.model_validate(base.card), git_commit()
    return [
        _Job(
            seed_folder(base.folder, seed),
            draw_plan(seed, base.decisions, marks, sessions, short),
            card, trading, sessions, root, bad_sessions, warmup_sessions, commit,
        )
        for seed in seeds
    ]  # fmt: skip


def _run_all(jobs: list[_Job], workers: int):
    """Each seed as it finishes. With one worker, everything runs in this process."""
    if workers == 1:
        yield from map(_run_seed, jobs)
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        running = [pool.submit(_run_seed, job) for job in jobs]
        try:
            for future in as_completed(running):
                yield future.result()
        except BaseException:
            pool.shutdown(cancel_futures=True)  # the seeds that have not started
            raise


def _run_seed(job: _Job) -> tuple[Path, float]:
    began = time.perf_counter()
    result = replay(
        job.card,
        job.trading,
        job.sessions,
        root=job.root,
        bad_sessions=job.bad_sessions,
        warmup_sessions=job.warmup_sessions,
        signal=RandomSignal(job.plan),
    )
    seconds = time.perf_counter() - began
    partial = job.folder.with_name(f".{job.folder.name}.partial")
    if partial.exists():
        shutil.rmtree(partial)  # left by an interruption: nothing else writes there
    write_files(
        partial, result, job.card, job.sessions[0], job.sessions[-1], job.trading.account.initial_equity,
        seconds, commit=job.commit, seed=job.plan.seed,
    )  # fmt: skip
    partial.rename(job.folder)
    return job.folder, seconds


def _load_seed(base: StoredRun, trading: Trading, seed: int) -> StoredRun:
    run = load_run(seed_folder(base.folder, seed), trading.history)
    same = (run.start, run.end, run.card, run.info["initial_equity"], run.info.get("seed"))
    if same != (base.start, base.end, base.card, base.info["initial_equity"], seed):
        raise ValueError(f"{run.folder} was not made for {base.folder}: check it and move it away")
    return run
