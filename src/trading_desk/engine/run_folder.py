"""The folder of one backtest run: `runs/<card-id>/<YYYYMMDD-HHMMSS>/`.

- `card.yaml`: the resolved card, with every slot;
- `run.json`: start and end dates, git commit, initial equity and time taken;
- `trades.parquet`: one row per filled entry;
- `decisions.parquet`: one row per signal, whatever became of it.

Times are in New York. Prices are split-adjusted; money is in real US$.
"""

import json
import subprocess
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from trading_desk.core.config import ROOT
from trading_desk.engine.backtest import BacktestResult, Decision, Trade
from trading_desk.engine.card import Card

RUNS = ROOT / "runs"

TRADE_COLUMNS = [
    "session", "symbol", "signal_time", "entry_time", "exit_time", "entry_price", "exit_price", "stop",
    "target", "split_factor", "shares", "exit_reason", "resolved_by", "planned_risk", "actual_risk", "pnl",
    "r_multiple",
]  # fmt: skip
DECISION_COLUMNS = [
    "time", "session", "symbol", "rank", "rel_volume", "reference_price", "reference_stop",
    "context_allow", "context_reason", "stop", "target", "filters", "probability", "requested_shares",
    "risk_outcome", "shares", "risk_reasons", "status",
]  # fmt: skip
FILTER = pa.struct([("name", pa.string()), ("passed", pa.bool_()), ("probability", pa.float64())])


def write_run(
    result: BacktestResult,
    card: Card,
    start: date,
    end: date,
    initial_equity: float,
    seconds: float,
    *,
    started: datetime,
    runs: Path = RUNS,
    commit: str | None = None,
) -> Path:
    """Write the four files of a run and return its folder."""
    folder = runs / card.id / f"{started:%Y%m%d-%H%M%S}"
    write_files(folder, result, card, start, end, initial_equity, seconds, commit=commit)
    return folder


def write_files(
    folder: Path,
    result: BacktestResult,
    card: Card,
    start: date,
    end: date,
    initial_equity: float,
    seconds: float,
    *,
    commit: str | None = None,
    seed: int | None = None,
) -> None:
    """Write the four files in a new folder. Only a run of random entries has a `seed`."""
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "card.yaml").write_text(
        yaml.safe_dump(card.model_dump(mode="json"), sort_keys=False), encoding="utf-8"
    )
    run = {
        "card": card.id,
        "start": f"{start}",
        "end": f"{end}",
        "git_commit": commit if commit is not None else git_commit(),
        "initial_equity": initial_equity,
        "final_equity": result.equity[max(result.equity)] if result.equity else initial_equity,
        "trades": len(result.trades),
        "decisions": len(result.decisions),
        "seconds": round(seconds, 3),
    }
    if seed is not None:
        run["seed"] = seed
    (folder / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    trades_table(result.trades).to_parquet(folder / "trades.parquet", index=False)
    pq.write_table(decisions_table(result.decisions), folder / "decisions.parquet")


def trades_table(trades: list[Trade]) -> pd.DataFrame:
    rows = [{column: getattr(trade, column) for column in TRADE_COLUMNS} for trade in trades]
    return pd.DataFrame(rows, columns=TRADE_COLUMNS)


def decisions_table(decisions: list[Decision]) -> pa.Table:
    rows = [_decision_row(decision) for decision in decisions]
    frame = pd.DataFrame(rows, columns=DECISION_COLUMNS)
    # Empty for a signal that never reached sizing or the risk engine.
    frame = frame.astype({"rank": "int64", "requested_shares": "Int64", "shares": "Int64"})
    filters = pa.array(frame.pop("filters").tolist(), type=pa.list_(FILTER))
    reasons = pa.array(frame.pop("risk_reasons").tolist(), type=pa.list_(pa.string()))
    table = pa.Table.from_pandas(frame, preserve_index=False)
    table = table.append_column("filters", filters).append_column("risk_reasons", reasons)
    return table.select(DECISION_COLUMNS)


def _decision_row(decision: Decision) -> dict:
    candidate, risk = decision.candidate, decision.risk
    signal, exit_, proposal = candidate.signal, candidate.exit, candidate.proposal
    return {
        "time": candidate.time,
        "session": candidate.session,
        "symbol": signal.symbol,
        "rank": candidate.rank,
        "rel_volume": candidate.rel_volume,
        "reference_price": signal.reference_price,
        "reference_stop": signal.reference_stop,
        "context_allow": candidate.context.allow,
        "context_reason": candidate.context.reason,
        "stop": None if exit_ is None else exit_.stop,
        "target": None if exit_ is None else exit_.target,
        "filters": [
            {"name": f.name, "passed": f.passed, "probability": f.probability} for f in candidate.filters
        ],
        "probability": None if proposal is None else proposal.probability,
        "requested_shares": None if proposal is None else proposal.shares,
        "risk_outcome": None if risk is None else risk.outcome,
        "shares": None if risk is None else risk.shares,
        "risk_reasons": [] if risk is None else list(risk.reasons),
        "status": decision.status,
    }


def git_commit() -> str:
    """The commit the code was run from, with "-dirty" when there are uncommitted changes."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        commit = git("rev-parse", "HEAD")
        return f"{commit}-dirty" if git("status", "--porcelain") else commit
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
