"""How the reports write numbers, intervals and tables in Markdown."""

from collections.abc import Callable, Sequence

from trading_desk.eval.bootstrap import Interval


def pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def r_text(value: float) -> str:
    return f"{value:.3f}"


def ratio(value: float) -> str:
    return f"{value:.2f}"


def usd(value: float) -> str:
    return f"{'-' if value < 0 else ''}US${abs(value):,.0f}"


def interval_text(found: Interval, text: Callable[[float], str]) -> str:
    return f"{text(found.value)} ({text(found.low)} to {text(found.high)})"


def table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = [header, ["---", *["---:"] * (len(header) - 1)], *rows]
    return "\n".join(f"| {' | '.join(line)} |" for line in lines)
