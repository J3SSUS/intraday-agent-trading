"""The stage 1 report, `stage-1.md`: V0 and every variant tried, from their run folders.

It is rebuilt whole from `variants/trials.yaml` each time. The text has no date or time of generation,
so the same runs give an identical file.
"""

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import date
from math import isclose
from pathlib import Path

from trading_desk.core.config import Trading
from trading_desk.data.history import development_dates, load_bars
from trading_desk.data.market_calendar import load_calendar
from trading_desk.data.runs import StoredRun, load_run
from trading_desk.data.store import DATA_DIR
from trading_desk.engine.card import AcceptIf
from trading_desk.engine.run_folder import RUNS
from trading_desk.eval.bootstrap import Bootstrap, Interval, session_totals
from trading_desk.eval.compare import BASE
from trading_desk.eval.deflated_sharpe import DeflatedSharpe, deflated_sharpe
from trading_desk.eval.metrics import Metrics, daily_equity, daily_returns, gross_pnl, measure
from trading_desk.eval.report import REPORTS
from trading_desk.eval.text import interval_text, pct, r_text, ratio, table
from trading_desk.eval.trials import Trial, trial_of
from trading_desk.eval.verdict import RULE, Comparison, compare

REPORT = "stage-1.md"
LEVEL_SIGNAL = "level_breakout"  # 2D, the only signal of this stage that reads the pre-market
IN_PLAY = "in_play"  # 1B, the only selection of this stage that changes every day


@dataclass(frozen=True)
class Row:
    run: StoredRun
    metrics: Metrics
    expectancy: Interval  # mean R
    comparison: Comparison | None  # None for V0
    gross_r: float  # mean R before slippage
    stop_distance: float  # median, as a fraction of the entry price
    deflated: DeflatedSharpe

    @property
    def card(self) -> str:
        return self.run.card["id"]


@dataclass(frozen=True)
class PremarketGaps:
    without: int  # stock-days with no pre-market bar
    total: int


@dataclass(frozen=True)
class StocksTraded:
    """Which stocks 1B traded, against the fixed list of V0."""

    different: int
    trades: int
    in_base: int  # trades in a stock of the fixed list


@dataclass(frozen=True)
class Stage1:
    rows: Sequence[Row]  # in the order of the trials
    sessions: Sequence[date]
    premarket: PremarketGaps | None  # only if 2D was run
    in_play: StocksTraded | None  # only if 1B was run
    slippage_pct: float
    bootstrap: Bootstrap


def build(
    trials: Sequence[Trial],
    trading: Trading,
    bad_sessions: Collection[tuple[str, date]],
    *,
    root: Path = DATA_DIR,
    runs: Path = RUNS,
    bootstrap: Bootstrap = RULE,
) -> Stage1:
    """Read the run of every trial and compute the report. Nothing is written."""
    sessions = development_dates(load_calendar(root), trading.history)
    stored = load_runs(trials, trading, sessions, runs)
    reads_premarket = any(run.card["slots"]["signal"]["impl"] == LEVEL_SIGNAL for run in stored)
    premarket = premarket_gaps(root, trading, bad_sessions) if reads_premarket else None
    return analyse(stored, trials, sessions, trading, premarket, bootstrap)


def load_runs(
    trials: Sequence[Trial], trading: Trading, sessions: Sequence[date], runs: Path = RUNS
) -> list[StoredRun]:
    """The run of every trial, in the same order, once checked against it."""
    folders = [runs / trial.card / trial.run for trial in trials]
    missing = [f"{folder}" for folder in folders if not folder.is_dir()]
    if missing:
        raise FileNotFoundError(f"the report needs the run of every trial, missing: {', '.join(missing)}")
    stored = [load_run(folder, trading.history) for folder in folders]
    for run, trial in zip(stored, trials, strict=True):
        _check_same(run, trial, sessions)
    return stored


def analyse(
    runs: Sequence[StoredRun],
    trials: Sequence[Trial],
    sessions: Sequence[date],
    trading: Trading,
    premarket: PremarketGaps | None = None,
    bootstrap: Bootstrap = RULE,
) -> Stage1:
    """`runs` are those of `trials`, in the same order."""
    base = next((run for run in runs if run.card["id"] == BASE), None)
    if base is None:
        raise ValueError(f"the trials have no {BASE} to compare with")
    base_totals = session_totals(base.trades, sessions)
    sharpes = [trial.daily_sharpe for trial in trials]
    slippage = trading.costs.slippage_pct_per_side / 100

    rows = []
    for run in runs:
        trades, initial = run.trades, run.info["initial_equity"]
        returns = daily_returns(daily_equity(trades, sessions, initial), initial)
        if run is base:
            comparison, expectancy = None, bootstrap.of_mean(base_totals, "r")
        else:
            accept_if = AcceptIf(**run.card["accept_if"])
            comparison = compare(base_totals, session_totals(trades, sessions), accept_if, bootstrap)
            expectancy = comparison.expectancy
        rows.append(
            Row(
                run=run,
                metrics=measure(returns, trades),
                expectancy=expectancy,
                comparison=comparison,
                gross_r=float((gross_pnl(trades, slippage) / trades["actual_risk"]).mean()),
                stop_distance=float((1 - trades["stop"] / trades["entry_price"]).median()),
                deflated=deflated_sharpe(returns, sharpes),
            )
        )
    in_play = next((run for run in runs if run.card["slots"]["selection"]["impl"] == IN_PLAY), None)
    stocks = None if in_play is None else stocks_traded(in_play, trading)
    return Stage1(rows, sessions, premarket, stocks, trading.costs.slippage_pct_per_side, bootstrap)


def _check_same(run: StoredRun, trial: Trial, sessions: Sequence[date]) -> None:
    """The folder must hold the result written in the trials, over the whole development period."""
    found = trial_of(run, sessions)
    if (
        (run.start, run.end) != (sessions[0], sessions[-1])
        or (found.card, found.run, found.sessions) != (trial.card, trial.run, trial.sessions)
        or not isclose(found.daily_sharpe, trial.daily_sharpe, rel_tol=1e-9)
    ):
        raise ValueError(f"{run.folder} does not agree with its trial: {trial}")


def stocks_traded(run: StoredRun, trading: Trading) -> StocksTraded:
    symbols = run.trades["symbol"]
    return StocksTraded(symbols.nunique(), len(symbols), int(symbols.isin(list(trading.universe.base)).sum()))


def premarket_gaps(root: Path, trading: Trading, bad_sessions: Collection[tuple[str, date]]) -> PremarketGaps:
    """Usable stock-days of the development period, and how many have no pre-market bar."""
    bars = load_bars(root, trading.history, list(trading.universe.base), "5min")
    days = {
        period: set(found[["symbol", "session"]].drop_duplicates().itertuples(index=False, name=None))
        for period, found in bars.groupby("period")
    }
    usable = days["regular"] - set(bad_sessions)
    return PremarketGaps(len(usable - days.get("premarket", set())), len(usable))


# --- Text ---


def render(s: Stage1) -> str:
    """The whole report in Markdown."""
    parts = [
        "# Stage 1: does any variant improve on base V0?",
        _summary(s),
        "## Rule",
        _rule(s),
        "## Costs",
        _costs(s),
        "## Result",
        _results(s),
        "## Luck",
        _luck(s),
        "## Hypotheses",
        "As written in each card before its run.",
        "\n".join(f"- **`{row.card}`:** {row.run.card['hypothesis']}" for row in s.rows),
    ]
    if s.premarket is not None:
        parts += ["## Pre-market of 2D", _premarket(s.premarket)]
    if s.in_play is not None:
        parts += ["## Stocks of 1B", _stocks(s.in_play)]
    parts += ["## Runs", _runs(s)]
    return "\n\n".join(parts) + "\n"


def _summary(s: Stage1) -> str:
    variants = [row for row in s.rows if row.comparison is not None]
    passed = [f"`{row.card}`" for row in variants if row.comparison.passes]
    if not variants:
        answer = "**No variant has been run yet.**"
    elif passed:
        answer = f"**Passed the rule: {', '.join(passed)}** ({len(passed)} of {len(variants)} variants)."
    else:
        answer = f"**No variant passes the rule** ({len(variants)} run so far)."
    return (
        f"{answer} Trials so far, V0 included: {len(s.rows)}. From {s.sessions[0]} to {s.sessions[-1]}, "
        f"{len(s.sessions):,} sessions."
    )


def _met(condition: bool) -> str:
    return "Met" if condition else "Not met"


def _rule(s: Stage1) -> str:
    rows = []
    for row in s.rows:
        mean, found = interval_text(row.expectancy, r_text), row.comparison
        if found is None:
            rows.append([f"`{row.card}`", mean, "", "", "", "Base"])
            continue
        rows.append(
            [
                f"`{row.card}`",
                mean,
                interval_text(found.improvement, r_text),
                _met(found.improves),
                _met(found.positive),
                "**Passes**" if found.passes else "Does not pass",
            ]
        )
    header = ["Card", "Mean R", "Improvement on V0", "1. Improves", "2. Above zero", "Verdict"]
    thresholds = sorted({row.comparison.min_improvement for row in s.rows if row.comparison})
    minimum = " or ".join(f"{value:g}" for value in thresholds) or "the card's minimum"
    levels = sorted(
        {row.run.card["accept_if"]["ci"] for row in s.rows if row.comparison} | {s.bootstrap.level}
    )
    return "\n\n".join(
        [
            table(header, rows),
            f"1. **Improves:** the mean R is at least {minimum} R above V0's, and the low end of the "
            "interval of the difference is above zero.\n"
            "2. **Above zero:** the low end of the interval of the variant's own mean R is above zero.",
            f"A variant needs both. Intervals are at {' or '.join(f'{100 * v:g}%' for v in levels)}, from "
            f"{s.bootstrap.resamples:,} resamples of blocks of {s.bootstrap.block} sessions, the same ones "
            'for V0 and each variant. Not passing means "not shown to improve", not "equal to V0".',
        ]
    )


def _costs(s: Stage1) -> str:
    rows = [
        [f"`{row.card}`", r_text(row.gross_r), r_text(row.metrics.expectancy_r), f"{row.stop_distance:.2%}"]
        for row in s.rows
    ]
    header = ["Card", "Mean R before slippage", "Mean R", "Median stop distance"]
    return (
        f"{table(header, rows)}\n\nSlippage is {s.slippage_pct}% per side. The stop distance is a "
        "percentage of the entry price: the closer the stop, the more R the same slippage takes."
    )


def _results(s: Stage1) -> str:
    rows = [
        [
            f"`{row.card}`", f"{m.trades:,}", pct(m.net_return), pct(m.max_drawdown), ratio(m.sharpe),
            pct(m.win_rate),
        ]
        for row in s.rows
        for m in [row.metrics]
    ]  # fmt: skip
    return table(["Card", "Trades", "Net return", "Maximum drawdown", "Sharpe, annualized", "Win rate"], rows)


def _luck(s: Stage1) -> str:
    deflated = s.rows[0].deflated
    rows = [[f"`{row.card}`", pct(row.deflated.probability)] for row in s.rows]
    return (
        f"{table(['Card', 'Deflated Sharpe'], rows)}\n\nThe probability that the true Sharpe is above a "
        f"daily {deflated.benchmark:.4f}, the best that luck alone would give after {deflated.trials} "
        f"trial{'s' if deflated.trials > 1 else ''}. It is shown as a warning and does not decide."
    )


def _premarket(gaps: PremarketGaps) -> str:
    return (
        f"{gaps.without:,} of {gaps.total:,} stock-days have no pre-market bar, and there the level is the "
        "previous day's high. A thin pre-market is used as it is. Both are more common in some stocks and "
        "years than in others, so 2D is not exactly the same rule everywhere."
    )


def _stocks(found: StocksTraded) -> str:
    return (
        f"1B traded {found.different:,} different stocks. {found.in_base:,} of its {found.trades:,} trades "
        f"({pct(found.in_base / found.trades)}) were in one of V0's 10 base stocks. A company that changed "
        "its symbol counts once for each.\n\n"
        "Its lists of 500 stocks have a small survivorship bias: some companies that disappeared before "
        "August 2018 are missing."
    )


def _runs(s: Stage1) -> str:
    rows = [
        [f"`{row.card}`", f"`runs/{row.card}/{row.run.folder.name}`", f"`{row.run.info['git_commit']}`"]
        for row in s.rows
    ]
    text = table(["Card", "Folder", "Commit"], rows)
    commits = [row.run.info["git_commit"] for row in s.rows]
    if any(commit.endswith("-dirty") or commit == "unknown" for commit in commits):
        text += "\n\n**Warning: some runs were made with uncommitted changes in the repository.**"
    return text


def write_report(s: Stage1, folder: Path = REPORTS) -> Path:
    text = render(s)  # before touching the current report
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / REPORT
    path.write_text(text, encoding="utf-8")
    return path
