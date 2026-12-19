"""Parquet files under data/, written atomically and only when their content changes."""

import os
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from trading_desk.core.config import ROOT

DATA_DIR = ROOT / "data"


def write_table(table: pa.Table, path: Path) -> None:
    """Write to a temporary file and rename it, so an interrupted run never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, path)


def write_if_changed(df: pd.DataFrame, path: Path) -> bool:
    """Return True if the file was written, False if it already held the same rows."""
    table = pa.Table.from_pandas(df, preserve_index=False).replace_schema_metadata(None)
    if path.exists() and pq.read_table(path).replace_schema_metadata(None).equals(table):
        return False
    write_table(table, path)
    return True
