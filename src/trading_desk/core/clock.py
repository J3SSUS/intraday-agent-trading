"""The time every decision is made at. Engine code receives a clock and never asks for the real time."""

from datetime import UTC, datetime
from typing import Protocol
from zoneinfo import ZoneInfo

NEW_YORK = ZoneInfo("America/New_York")


class Clock(Protocol):
    def now(self) -> datetime:
        """The current time, always in New York."""
        ...


class SimulatedClock:
    """A clock for backtests: it stands still until it is moved, and only moves forward."""

    def __init__(self, start: datetime) -> None:
        self._now = _to_utc(start)

    def now(self) -> datetime:
        return self._now.astimezone(NEW_YORK)

    def advance_to(self, moment: datetime) -> None:
        """Move to `moment`. The current time is allowed; an earlier one is an error."""
        new = _to_utc(moment)
        if new < self._now:
            raise ValueError(f"the clock cannot go back from {self.now()} to {new.astimezone(NEW_YORK)}")
        self._now = new


def _to_utc(moment: datetime) -> datetime:
    # Kept in UTC because Python compares two New York times by their wall clock,
    # which is wrong in the hour repeated when daylight saving ends.
    if moment.utcoffset() is None:
        raise ValueError(f"{moment} has no time zone")
    return moment.astimezone(UTC)
