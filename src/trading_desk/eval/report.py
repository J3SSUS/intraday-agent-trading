"""The stage 0 report: `stage-0.md` and its equity chart.

`analyse` computes everything, `render` turns it into text and `draw` into a chart. The text has no
date or time of generation, so the same inputs give an identical file.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, NullLocator

from trading_desk.core.config import ROOT, Trading
from trading_desk.data.runs import StoredRun
from trading_desk.eval.bootstrap import Bootstrap, Interval, session_totals
from trading_desk.eval.deflated_sharpe import DeflatedSharpe, deflated_sharpe
from trading_desk.eval.metrics import (
    Metrics,
    daily_equity,
    daily_returns,
    max_drawdown,
    measure,
    net_return,
    sharpe,
)
from trading_desk.eval.trials import Trial
from trading_desk.eval.verdict import RULE, Verdict, judge

REPORTS = ROOT / "docs" / "reports"
REPORT, CHART = "stage-0.md", "stage-0.png"
OTHER_BLOCKS = (5, 20)
RETURN_METRICS = {"net_return": net_return, "max_drawdown": max_drawdown, "sharpe": sharpe}
TRADE_METRICS = {"expectancy_r": "r", "win_rate": "wins"}  # column of the session totals


@dataclass(frozen=True)
class Stage0:
    base: StoredRun
    seeds: Sequence[StoredRun]
    sessions: Sequence[date]
    equity: pd.DataFrame  # one column per seed, plus v0 and spy, all in US$
    v0: Metrics
    v0_intervals: dict[str, Interval]
    random: Sequence[Metrics]
    spy: Metrics
    spy_intervals: dict[str, Interval]
    verdict: Verdict
    other_blocks: dict[int, Interval]  # V0's mean R with other block lengths
    deflated: DeflatedSharpe
    gross_r: float  # mean R before slippage
    gross_return: float
    slippage: float  # US$, all the trades
    capped: int  # filled trades reduced by the position limit
    risk_taken: pd.Series  # % of the day's starting equity, per trade
    risk_asked: float
    by_year: pd.DataFrame
    by_exit: pd.DataFrame
    slippage_pct: float
    position_pct: float
    bootstrap: Bootstrap


def analyse(
    base: StoredRun,
    seeds: Sequence[StoredRun],
    spy: pd.Series,
    sessions: Sequence[date],
    trading: Trading,
    trials: Sequence[Trial],
    bootstrap: Bootstrap = RULE,
) -> Stage0:
    initial = base.info["initial_equity"]
    trades = base.trades
    if list(spy.index) != list(sessions):
        raise ValueError("SPY does not have the same sessions as the run")

    equity = {"v0": daily_equity(trades, sessions, initial)}
    equity |= {run.info["seed"]: daily_equity(run.trades, sessions, initial) for run in seeds}
    returns = {name: daily_returns(values, initial) for name, values in equity.items()}
    equity["spy"] = initial * (1 + spy).cumprod()

    totals = session_totals(trades, sessions)
    random_totals = [session_totals(run.trades, sessions) for run in seeds]
    intervals = _return_intervals(returns["v0"], bootstrap)
    intervals |= {name: bootstrap.of_mean(totals, column) for name, column in TRADE_METRICS.items()}

    gross = _gross_pnl(trades, trading.costs.slippage_pct_per_side / 100)
    start_of_day = equity["v0"].shift(1, fill_value=initial)
    filled = base.decisions[base.decisions["status"] == "filled"]
    return Stage0(
        base=base,
        seeds=seeds,
        sessions=sessions,
        equity=pd.DataFrame(equity),
        v0=measure(returns["v0"], trades),
        v0_intervals=intervals,
        random=[measure(returns[run.info["seed"]], run.trades) for run in seeds],
        spy=measure(spy),
        spy_intervals=_return_intervals(spy, bootstrap),
        verdict=judge(totals, random_totals, bootstrap),
        other_blocks={n: replace(bootstrap, block=n).of_mean(totals, "r") for n in OTHER_BLOCKS},
        deflated=deflated_sharpe(returns["v0"], [trial.daily_sharpe for trial in trials]),
        gross_r=float((gross / trades["actual_risk"]).mean()),
        gross_return=float(gross.sum() / initial),
        slippage=float((gross - trades["pnl"]).sum()),
        capped=int(filled["risk_reasons"].map(lambda reasons: "max_position_pct" in reasons).sum()),
        risk_taken=100 * trades["actual_risk"] / trades["session"].map(start_of_day),
        risk_asked=base.card["slots"]["sizing"]["risk_pct"],
        by_year=_by_year(totals, random_totals, returns["v0"], spy),
        by_exit=_by_exit(trades),
        slippage_pct=trading.costs.slippage_pct_per_side,
        position_pct=trading.risk.max_position_pct,
        bootstrap=bootstrap,
    )


def _return_intervals(returns: pd.Series, bootstrap: Bootstrap) -> dict[str, Interval]:
    return {name: bootstrap.of_returns(returns, metric) for name, metric in RETURN_METRICS.items()}


def _gross_pnl(trades: pd.DataFrame, slippage: float) -> pd.Series:
    """P&L of the same trades, with the same shares, if every fill had been at the price before slippage."""
    entry, exit_ = trades["entry_price"] / (1 + slippage), trades["exit_price"] / (1 - slippage)
    return trades["shares"] * trades["split_factor"] * (exit_ - entry)


def _by_year(
    totals: pd.DataFrame, random_totals: Sequence[pd.DataFrame], v0: pd.Series, spy: pd.Series
) -> pd.DataFrame:
    years = np.array([day.year for day in totals.index])

    def mean_r(run: pd.DataFrame) -> pd.Series:
        sums = run.groupby(years).sum()
        return sums["r"] / sums["trades"]

    return pd.DataFrame(
        {
            "trades": totals["trades"].groupby(years).sum(),
            "r": mean_r(totals),
            "random_r": pd.concat([mean_r(run) for run in random_totals], axis=1).mean(axis=1),
            "return": (1 + v0).groupby(years).prod() - 1,
            "spy": (1 + spy).groupby(years).prod() - 1,
        }
    )


def _by_exit(trades: pd.DataFrame) -> pd.DataFrame:
    found = trades.groupby("exit_reason").agg(
        trades=("pnl", "size"), r=("r_multiple", "mean"), pnl=("pnl", "sum")
    )
    return found.sort_values("trades", ascending=False)


# --- Text ---


def _pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def _r(value: float) -> str:
    return f"{value:.3f}"


def _ratio(value: float) -> str:
    return f"{value:.2f}"


def _usd(value: float) -> str:
    return f"{'-' if value < 0 else ''}US${abs(value):,.0f}"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = [header, ["---", *["---:"] * (len(header) - 1)], *rows]
    return "\n".join(f"| {' | '.join(line)} |" for line in lines)


METRIC_ROWS: tuple[tuple[str, str, Callable[[float], str]], ...] = (
    ("net_return", "Net return", _pct),
    ("expectancy_r", "Mean R per trade", _r),
    ("max_drawdown", "Maximum drawdown", _pct),
    ("sharpe", "Sharpe, annualized", _ratio),
    ("win_rate", "Win rate", _pct),
    ("trades", "Trades", lambda n: f"{n:,.0f}"),
)


def render(s: Stage0) -> str:
    """The whole report in Markdown."""
    return "\n\n".join(
        [
            "# Stage 0: does base V0 have an edge?",
            _verdict(s),
            "## Results",
            _results(s),
            f"![Equity of V0, random entries and SPY]({CHART})",
            _notes(s),
            "## Costs and risk",
            _costs(s),
            "## Per year",
            _years(s),
            "## Per exit reason",
            _exits(s),
            "## How to read this",
            _caveats(s),
            "## Reproducing it",
            _reproduce(s),
        ]
    ) + "\n"  # fmt: skip


def _verdict(s: Stage0) -> str:
    verdict, versus = s.verdict, s.verdict.versus_random
    if verdict.has_edge:
        answer = "**Yes: V0 meets both conditions of the edge rule.**"
    else:
        answer = "**No: V0 does not meet the edge rule.**"
    if versus.low > 0:
        comparison = "V0 does better than random entries"
    elif versus.high < 0:
        comparison = "V0 does worse than random entries"
    else:
        comparison = "V0 is not distinguishable from random entries with this history"
    low, high = verdict.expectancy.low, verdict.expectancy.high
    side = "above" if low > 0 else "below" if high < 0 else "on both sides of"
    rows = [
        ["1. Mean R above zero", _interval(verdict.expectancy, _r), "Met" if verdict.positive else "Not met"],
        [
            "2. Mean R above random entries",
            _interval(versus, _r),
            "Met" if verdict.beats_random else "Not met",
        ],
    ]
    return "\n\n".join(
        [
            answer,
            _table(["Condition", "Value (90% interval)", "Result"], rows),
            f"The interval of V0's mean R is {side} zero, and {comparison}. A condition is met when the low "
            "end of its interval is above zero. The rule needs both, and was written in `DECISIONS.md` "
            "before any random run.",
            f"**V0's own result was already known when the rule was written** ({_pct(s.v0.net_return)}). "
            "Only the comparison with random entries was unknown.",
        ]
    )


def _interval(found: Interval, text: Callable[[float], str]) -> str:
    return f"{text(found.value)} ({text(found.low)} to {text(found.high)})"


def _results(s: Stage0) -> str:
    rows = []
    for name, label, text in METRIC_ROWS:
        row = [label]
        found = s.v0_intervals.get(name)
        row.append(_interval(found, text) if found else text(getattr(s.v0, name)))
        values = [getattr(metrics, name) for metrics in s.random]
        row.append(f"{text(np.mean(values))} ({text(min(values))} to {text(max(values))})")
        found = s.spy_intervals.get(name)
        row.append(_interval(found, text) if found else "")
        rows.append(row)
    header = [
        "",
        "V0 (90% interval)",
        f"Random entries (range of {len(s.seeds)} seeds)",
        "SPY (90% interval)",
    ]
    return (
        f"From {s.sessions[0]} to {s.sessions[-1]}, {len(s.sessions):,} sessions, starting with "
        f"{_usd(s.base.info['initial_equity'])}.\n\n{_table(header, rows)}"
    )


def _notes(s: Stage0) -> str:
    trials = f"{s.deflated.trials} trial" + ("s" if s.deflated.trials > 1 else "")
    if s.deflated.trials == 1:
        discount = "With only one trial there is nothing to discount, and the benchmark is zero"
    else:
        discount = (
            f"The benchmark is a daily Sharpe of {s.deflated.benchmark:.4f}, what luck alone would give"
        )
    blocks = " and ".join(f"{_interval(i, _r)} with blocks of {n}" for n, i in s.other_blocks.items())
    return "\n".join(
        [
            "- **Random entries** use V0's stocks, exit, sizing, queue and risk limits. Only the reason to "
            "buy changes. Each value is the mean of the seeds.",
            "- **SPY** is bought at the first open and held, with its dividends reinvested. It is a "
            "reference and not a condition: it is always invested, and V0 only for a few hours a day.",
            f"- **Deflated Sharpe:** {_pct(s.deflated.probability)} probability that V0's true Sharpe is "
            f"above the benchmark, after {trials}. {discount}. Random entries and SPY are not trials.",
            f"- **Other block lengths:** V0's mean R is {blocks}. The verdict uses only blocks of 10 "
            "sessions.",
        ]
    )


def _costs(s: Stage0) -> str:
    share = s.capped / s.v0.trades if s.v0.trades else 0.0
    rows = [
        ["Mean R per trade", _r(s.gross_r), _r(s.v0.expectancy_r)],
        ["Net return", _pct(s.gross_return), _pct(s.v0.net_return)],
    ]
    return "\n\n".join(
        [
            _table(["V0", "Before slippage", f"After {s.slippage_pct}% per side"], rows),
            f"Slippage cost {_usd(s.slippage)}. The first column takes the same trades with the same shares: "
            "with more equity, the real run would have bought more.",
            f"**The {s.position_pct:.0f}% position limit reduced {s.capped:,} of {s.v0.trades:,} trades "
            f"({_pct(share)}).** V0 asks to risk {s.risk_asked}% of the account per trade, and really risked "
            f"{s.risk_taken.mean():.2f}% on average (median {s.risk_taken.median():.2f}%). The returns in "
            "US$ therefore depend on the size limit more than on the risk per trade. R does not depend on "
            "the size.",
        ]
    )


def _years(s: Stage0) -> str:
    rows = [
        [f"{year}", f"{y['trades']:,.0f}", _r(y["r"]), _r(y["random_r"]), _pct(y["return"]), _pct(y["spy"])]
        for year, y in s.by_year.iterrows()
    ]
    header = ["Year", "V0 trades", "V0 mean R", "Random mean R", "V0 return", "SPY return"]
    return (
        f"{_table(header, rows)}\n\nThe first and last years may be incomplete. One year has too few trades "
        "to draw conclusions from, and nothing here is used to tune V0."
    )


def _exits(s: Stage0) -> str:
    rows = [
        [f"`{reason}`", f"{e['trades']:,.0f}", _pct(e["trades"] / s.v0.trades), _r(e["r"]), _usd(e["pnl"])]
        for reason, e in s.by_exit.iterrows()
    ]
    return _table(["Exit", "Trades", "Share", "Mean R", "P&L"], rows)


def _caveats(s: Stage0) -> str:
    return "\n".join(
        [
            "- **R** is the profit or loss of a trade divided by the money it risked.",
            f"- **Intervals** come from {s.bootstrap.resamples:,} resamples of blocks of "
            f"{s.bootstrap.block} sessions. V0 and random entries are compared on the same "
            "resampled sessions.",
            "- **The interval of the maximum drawdown is unreliable,** because resampling changes the order "
            "of the days. The verdict does not use it.",
            "- **Drawdowns use the equity at the end of each day,** so falls within a day are not seen.",
            "- **Random entries copy their times and stop distances from V0's signals over the whole "
            "period.** That only shapes the benchmark, and never a decision of V0.",
            "- **The stocks were chosen in 2026** among those still listed and liquid, which favors any "
            "strategy that buys them. Random entries trade the same stocks, so that comparison is fair.",
        ]
    )


def _reproduce(s: Stage0) -> str:
    run = f"runs/{s.base.card['id']}/{s.base.folder.name}"
    commits = sorted({seed.info["git_commit"] for seed in s.seeds})
    lines = [
        f"`uv run python -m trading_desk.eval stage0 {run}`",
        f"- V0: commit `{s.base.info['git_commit']}`\n"
        f"- Random entries: {len(s.seeds)} seeds, commit {', '.join(f'`{c}`' for c in commits)}",
    ]
    if len(commits) > 1:
        lines.append("**Warning: the seeds were not all made with the same commit.**")
    if any(commit.endswith("-dirty") or commit == "unknown" for commit in commits):
        lines.append("**Warning: some seeds were made with code that was not committed.**")
    return "\n\n".join(lines)


# --- Chart ---

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = {"v0": "#257de0", "random": "#f47230", "spy": "#00b894"}


def draw(s: Stage0, path: Path) -> None:
    """Equity on a logarithmic scale, where the same percentage is the same height for the three."""
    seeds = s.equity[[run.info["seed"] for run in s.seeds]]
    days = pd.to_datetime(pd.Index(s.sessions))
    lines = {
        "spy": ("SPY", s.equity["spy"]),
        "random": ("Random entries (mean)", seeds.mean(axis=1)),
        "v0": ("V0", s.equity["v0"]),
    }
    figure = Figure(figsize=(9, 5), dpi=150, facecolor="white", layout="constrained")
    axes = figure.subplots()
    axes.fill_between(
        days, seeds.min(axis=1), seeds.max(axis=1), color=COLORS["random"], alpha=0.18, linewidth=0,
        label=f"Random entries (range of {len(s.seeds)} seeds)",
    )  # fmt: skip
    for name, (label, values) in lines.items():
        axes.plot(days, values, color=COLORS[name], linewidth=1.6, label=label)

    axes.set_yscale("log")
    low, high = s.equity.min().min(), s.equity.max().max()
    nice = [m * 10**e for e in range(2, 9) for m in (1, 2, 3, 5, 7)]
    axes.set_yticks([value for value in nice if low * 0.95 <= value <= high * 1.05])
    axes.yaxis.set_minor_locator(NullLocator())
    axes.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:,.0f}k"))
    axes.grid(axis="y", color=GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    axes.spines[["top", "right", "left"]].set_visible(False)
    axes.spines["bottom"].set_color(GRID)
    axes.tick_params(colors=MUTED, length=0, labelsize=9)
    axes.margins(x=0.01)
    # The names at the end of the lines, pushed apart if two lines end close together.
    ends = sorted((float(np.log(values.iloc[-1])), name) for name, (_, values) in lines.items())
    gap, previous = 0.05 * float(np.log(high / low)), -np.inf
    for height, name in ends:
        previous = max(height, previous + gap)
        text = {"spy": "SPY", "random": "Random", "v0": "V0"}[name]
        axes.annotate(
            f"{text} {np.exp(height) / 1000:,.0f}k", (days[-1], np.exp(previous)), xytext=(6, 0),
            textcoords="offset points", va="center", fontsize=9, color=INK, annotation_clip=False,
        )  # fmt: skip
    axes.set_title("Equity at the end of each session, US$ (log scale)", loc="left", color=INK, fontsize=11)
    axes.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=INK)
    figure.savefig(path)


def write_report(s: Stage0, folder: Path = REPORTS) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    draw(s, folder / CHART)
    path = folder / REPORT
    path.write_text(render(s), encoding="utf-8")
    return path
