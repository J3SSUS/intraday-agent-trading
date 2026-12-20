"""The interface of each slot and the types it returns.

Slots read data only through a `MarketView`, never bars, files or the clock directly, and keep no state
between bars: the chain counts each stock's entries for the day.
"""

from dataclasses import dataclass
from typing import ClassVar, Literal, Protocol

from pydantic import BaseModel, ConfigDict

from trading_desk.features.market_view import MarketView


class SlotParams(BaseModel):
    """The parameters of an implementation, as written in a card next to `impl`.

    Strict: a misspelled parameter or a value of the wrong type (such as "15" for 15) is an error.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


@dataclass(frozen=True)
class SignalOut:
    symbol: str
    reference_price: float  # close of the signal bar, split-adjusted
    reference_stop: float  # for orb: the middle of the range


@dataclass(frozen=True)
class ContextOut:
    allow: bool
    reason: str


@dataclass(frozen=True)
class ExitOut:
    stop: float
    target: float


@dataclass(frozen=True)
class FilterOut:
    passed: bool
    probability: float | None  # only from filters with provides_probability
    reason: str


class Selection(Protocol):
    """The symbols to watch that day."""

    def symbols(self, view: MarketView) -> tuple[str, ...]: ...


class Signal(Protocol):
    """An entry and its reference stop, or nothing."""

    def check(self, view: MarketView, symbol: str) -> SignalOut | None: ...


class Context(Protocol):
    """Allow or veto per symbol."""

    def check(self, view: MarketView, symbol: str) -> ContextOut: ...


class Exit(Protocol):
    """A stop and a target."""

    def levels(self, view: MarketView, signal: SignalOut) -> ExitOut: ...


class Filter(Protocol):
    """Pass or fail, and a probability only if the filter provides one."""

    provides_probability: ClassVar[bool]

    def check(self, view: MarketView, signal: SignalOut, exit: ExitOut) -> FilterOut: ...


class Sizing(Protocol):
    """A number of shares. It receives the probability but never returns it."""

    kind: ClassVar[Literal["fixed_risk", "prob_scaled"]]

    def shares(
        self,
        view: MarketView,
        signal: SignalOut,
        exit: ExitOut,
        equity: float,
        probability: float | None,
    ) -> int: ...
