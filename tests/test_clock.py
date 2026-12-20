"""The simulated clock, and the rule that nothing else asks for the real time."""

import ast
from datetime import UTC, datetime, timedelta

import pytest

from trading_desk.core.clock import NEW_YORK, SimulatedClock
from trading_desk.core.config import ROOT

START = datetime(2024, 12, 2, 9, 30, tzinfo=NEW_YORK)


def test_time_is_always_in_new_york():
    clock = SimulatedClock(datetime(2024, 12, 2, 14, 30, tzinfo=UTC))
    assert clock.now() == START
    assert clock.now().tzinfo is NEW_YORK
    clock.advance_to(datetime(2024, 12, 2, 14, 35, tzinfo=UTC))
    assert (clock.now().hour, clock.now().minute) == (9, 35)
    assert clock.now().tzinfo is NEW_YORK


def test_offset_follows_daylight_saving():
    assert SimulatedClock(datetime(2024, 7, 1, 13, 30, tzinfo=UTC)).now().hour == 9
    assert SimulatedClock(datetime(2024, 12, 2, 14, 30, tzinfo=UTC)).now().hour == 9


def test_clock_only_moves_when_told_to():
    clock = SimulatedClock(START)
    assert clock.now() == clock.now() == START


def test_clock_cannot_go_back():
    clock = SimulatedClock(START)
    with pytest.raises(ValueError, match="cannot go back"):
        clock.advance_to(START - timedelta(microseconds=1))
    assert clock.now() == START  # a rejected move leaves the time as it was
    clock.advance_to(START)
    assert clock.now() == START


def test_clock_cannot_go_back_in_the_repeated_hour():
    # On November 3, 2024, 01:30 happens twice in New York. fold=1 is the second one.
    first = datetime(2024, 11, 3, 1, 45, tzinfo=NEW_YORK)
    second = datetime(2024, 11, 3, 1, 30, fold=1, tzinfo=NEW_YORK)
    clock = SimulatedClock(first)
    clock.advance_to(second)
    assert clock.now().fold == 1
    with pytest.raises(ValueError, match="cannot go back"):
        clock.advance_to(first)


def test_times_without_a_zone_are_rejected():
    with pytest.raises(ValueError, match="no time zone"):
        SimulatedClock(datetime(2024, 12, 2, 9, 30))
    with pytest.raises(ValueError, match="no time zone"):
        SimulatedClock(START).advance_to(datetime(2024, 12, 2, 9, 35))


def real_time_reads(source: str) -> list[int]:
    """Lines that read the computer's clock. `clock.now()` is allowed: it is the injected one."""
    lines = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found = any(alias.name == "time" for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            found = node.module == "time"
        elif isinstance(node, ast.Attribute) and node.attr in {"now", "today", "utcnow"}:
            owner = ast.unparse(node.value).split(".")[-1]
            found = owner.lower() in {"datetime", "date", "timestamp", "dt"}
        else:
            found = False
        if found:
            lines.append(node.lineno)
    return lines


@pytest.mark.parametrize(
    "source",
    [
        "datetime.now(UTC)",
        "datetime.datetime.utcnow()",
        "date.today()",
        "pd.Timestamp.now()",
        "import time",
        "from time import monotonic",
    ],
)
def test_real_time_reads_are_detected(source):
    assert real_time_reads(source) == [1]


def test_injected_clock_is_allowed():
    assert real_time_reads("from datetime import time\nself.clock.now()\nclock.now()") == []


@pytest.mark.parametrize("package", ["features", "risk"])
def test_engine_packages_never_read_the_real_time(package):
    files = list((ROOT / "src" / "trading_desk" / package).rglob("*.py"))
    assert files
    assert {f.name: lines for f in files if (lines := real_time_reads(f.read_text(encoding="utf-8")))} == {}
