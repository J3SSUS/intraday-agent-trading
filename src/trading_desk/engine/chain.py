"""The slot chain: at the close of each 5-min bar, it runs the slots of a card and builds the proposals.

For every symbol of the selection: signal, then context, exit, filters and sizing. A veto or a failed
filter stops the chain for that signal, and the result is kept so that every signal can be recorded.

Two rules belong to the engine, not to the card, so every variant runs under them:

- **The queue.** Signals of the same bar are ordered by the highest `rel_volume`, then alphabetically.
  A signal with no `rel_volume` goes after those that have one.
- **The probability** (the second lock on 6B). Only the chain writes `EntryProposal.probability`: the
  lowest one among the filters that provide it. Sizing receives it but returns only a number of shares.

Slots keep no state, so the chain counts each stock's signals for the day and stops asking once
`max_entries_per_day` is reached. A signal is that day's chance whether or not it becomes an entry.
"""

from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime
from typing import Literal

from trading_desk.core.config import Trading
from trading_desk.engine.card import Card
from trading_desk.features.market_view import MarketView
from trading_desk.risk.models import EntryProposal
from trading_desk.slots import registry
from trading_desk.slots.base import ContextOut, ExitOut, FilterOut, Signal, SignalOut


@dataclass(frozen=True)
class FilterResult:
    name: str
    passed: bool
    probability: float | None
    reason: str


@dataclass(frozen=True)
class Candidate:
    """One signal and what the chain did with it. Only a `proposed` one carries an `EntryProposal`."""

    time: datetime
    session: date
    rank: int  # place in the bar's queue, from 1
    rel_volume: float | None
    signal: SignalOut
    context: ContextOut
    exit: ExitOut | None
    filters: tuple[FilterResult, ...]
    status: Literal["proposed", "vetoed", "filtered"]
    proposal: EntryProposal | None


class Chain:
    """`signal` replaces the card's signal, for a benchmark that no card may name (random entries)."""

    def __init__(self, card: Card, trading: Trading, signal: Signal | None = None) -> None:
        slots = card.slots
        self._selection = registry.build("selection", slots["selection"], trading)
        self._signal = registry.build("signal", slots["signal"], trading) if signal is None else signal
        self._context = registry.build("context", slots["context"], trading)
        self._exit = registry.build("exit", slots["exit"], trading)
        self._filters = [
            (spec["impl"], registry.build("filters", spec, trading)) for spec in slots["filters"]
        ]
        self._sizing = registry.build("sizing", slots["sizing"], trading)
        self._max_per_day = slots["signal"].get("max_entries_per_day", 1)
        self._session: date | None = None
        self._signals_today: Counter[str] = Counter()

    def run(self, view: MarketView, now: datetime, equity: float) -> list[Candidate]:
        """The signals of the bar that has just closed, in queue order."""
        if now.date() != self._session:
            self._session, self._signals_today = now.date(), Counter()
        signals = []
        for symbol in self._selection.symbols(view):
            if self._signals_today[symbol] >= self._max_per_day:
                continue
            signal = self._signal.check(view, symbol)
            if signal is not None:
                self._signals_today[symbol] += 1
                signals.append((view.value(symbol, "rel_volume"), signal))
        signals.sort(key=lambda found: (found[0] is None, -(found[0] or 0.0), found[1].symbol))
        return [
            self._follow(view, now, equity, rank, rel_volume, signal)
            for rank, (rel_volume, signal) in enumerate(signals, start=1)
        ]

    def _follow(
        self, view: MarketView, now: datetime, equity: float, rank: int, rel_volume, signal: SignalOut
    ) -> Candidate:
        found = {"time": now, "session": now.date(), "rank": rank, "rel_volume": rel_volume, "signal": signal}
        context = self._context.check(view, signal.symbol)
        if not context.allow:
            return Candidate(**found, context=context, exit=None, filters=(), status="vetoed", proposal=None)
        exit_ = self._exit.levels(view, signal)
        filters = []
        for name, slot in self._filters:
            out: FilterOut = slot.check(view, signal, exit_)
            # Only a filter that declares it may give a probability.
            probability = out.probability if slot.provides_probability else None
            filters.append(FilterResult(name, out.passed, probability, out.reason))
            if not out.passed:
                return Candidate(
                    **found,
                    context=context,
                    exit=exit_,
                    filters=tuple(filters),
                    status="filtered",
                    proposal=None,
                )
        probabilities = [f.probability for f in filters if f.probability is not None]
        probability = min(probabilities) if probabilities else None
        shares = self._sizing.shares(view, signal, exit_, equity, probability)
        if type(shares) is not int:
            raise TypeError(f"sizing must return a number of shares, got {shares!r}")
        proposal = EntryProposal(
            symbol=signal.symbol,
            shares=shares,
            reference_price=signal.reference_price,
            stop=exit_.stop,
            target=exit_.target,
            split_factor=float(view.bars(signal.symbol)["split_factor"].iloc[-1]),
            sizing=self._sizing.kind,
            probability=probability,
        )
        return Candidate(
            **found, context=context, exit=exit_, filters=tuple(filters), status="proposed", proposal=proposal
        )
