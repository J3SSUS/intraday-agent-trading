"""The only reader of a run folder's Parquet files. It refuses a run that reaches the locked period."""

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from trading_desk.core.config import History
from trading_desk.data.history import LockedPeriodError

FILES = ("card.yaml", "run.json", "trades.parquet", "decisions.parquet")


@dataclass(frozen=True)
class StoredRun:
    folder: Path
    card: dict[str, Any]  # the resolved card, as written
    info: dict[str, Any]  # run.json
    start: date
    end: date
    trades: pd.DataFrame
    decisions: pd.DataFrame


def load_run(folder: Path, history: History) -> StoredRun:
    """Read the four files of a run and check that they agree with each other.

    The dates are checked first in `run.json`, before opening any result, and then in the rows.
    """
    missing = [name for name in FILES if not (folder / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{folder} is not a complete run: missing {', '.join(missing)}")
    info = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    start, end = date.fromisoformat(info["start"]), date.fromisoformat(info["end"])
    _refuse_locked(folder, end, history)

    tables = {}
    for name in ("trades", "decisions"):
        table = pd.read_parquet(folder / f"{name}.parquet")
        if len(table) != info[name]:
            raise ValueError(f"{folder}: run.json says {info[name]} {name}, and the file has {len(table)}")
        if len(table):
            first, last = table["session"].min(), table["session"].max()
            _refuse_locked(folder, last, history)
            if first < start or last > end:
                raise ValueError(f"{folder}: {name} go from {first} to {last}, outside {start} to {end}")
        tables[name] = table
    card = yaml.safe_load((folder / "card.yaml").read_text(encoding="utf-8"))
    return StoredRun(folder, card, info, start, end, **tables)


def _refuse_locked(folder: Path, last: date, history: History) -> None:
    if last >= history.locked_from:
        raise LockedPeriodError(
            f"{folder} reaches {last}: data from {history.locked_from} on is for the final evaluation"
        )
