"""The backtest loop: it moves the clock bar by bar and connects the chain, the risk engine and the simulator.

At the close of every 5-min bar of a session, from the first one to `flat_by`:

1. the simulator fills, cancels and exits with the bar that has just finished;
2. the risk engine says whether everything must be closed (the daily loss limit, or `flat_by`);
3. before `flat_by`, the chain runs and the risk engine reviews each proposal in queue order. The
   approved ones go to the simulator, and count at once for the next review (positions, cash, daily
   loss). After the daily loss limit, every signal is rejected as `halted`, but still recorded.

The account is kept in real US$, as the risk engine expects: prices from the bars are multiplied by
their `split_factor`. Equity is carried from day to day, and every day ends with no position open.
Every signal gets one `Decision`, and every filled entry one `Trade`.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta

import pandas as pd

from trading_desk.core.clock import SimulatedClock
from trading_desk.core.config import Trading
from trading_desk.core.session import SessionTimes, session_times
from trading_desk.engine.card import Card
from trading_desk.engine.chain import Candidate, Chain
from trading_desk.execution.simulator import Cancelled, Exited, Filled, MinuteSource, Order, Simulator
from trading_desk.features.market_view import MarketView
from trading_desk.risk.engine import RiskEngine
from trading_desk.risk.models import AccountState, Position, RiskDecision
from trading_desk.slots.base import Signal

BAR = timedelta(minutes=5)


@dataclass
class Decision:
    """What happened to one signal. `status` changes when its entry is filled or cancelled."""

    candidate: Candidate
    risk: RiskDecision | None  # None when vetoed or filtered
    status: str  # vetoed, filtered, rejected, pending, filled, cancelled_gap or cancelled_close_all


@dataclass(frozen=True)
class Trade:
    session: date
    symbol: str
    signal_time: datetime
    entry_time: datetime
    exit_time: datetime
    entry_price: float  # split-adjusted, slippage included
    exit_price: float
    stop: float
    target: float
    split_factor: float
    shares: int
    exit_reason: str
    resolved_by: str
    planned_risk: float  # US$
    actual_risk: float  # US$, from the real fill
    pnl: float  # US$, net of slippage

    @property
    def r_multiple(self) -> float:
        return self.pnl / self.actual_risk


@dataclass
class BacktestResult:
    trades: list[Trade] = field(default_factory=list)
    decisions: list[Decision] = field(default_factory=list)
    equity: dict[date, float] = field(default_factory=dict)  # at the end of each session


class _Day:
    """The account during one session, in real US$."""

    def __init__(self, equity: float, slippage: float) -> None:
        self.start_equity, self.cash, self.realized = equity, equity, 0.0
        self.halted = False
        self.pending: dict[int, Position] = {}  # by id of the Order
        self.open: dict[int, Position] = {}  # by id of the Filled
        self._slippage = slippage

    def state(self, view: MarketView) -> AccountState:
        positions = tuple(replace(p, last_price=_last_close(view, p.symbol)) for p in self.open.values())
        return AccountState(
            self.start_equity, self.cash, self.realized, positions, tuple(self.pending.values()), self.halted
        )

    def approve(self, order: Order, reference_price: float) -> None:
        entry = reference_price * (1 + self._slippage) * order.split_factor
        self.pending[id(order)] = Position(
            order.symbol, order.shares, entry, order.stop * order.split_factor,
            order.target * order.split_factor, reference_price * order.split_factor, order.planned_risk, None,
        )  # fmt: skip

    def fill(self, filled: Filled) -> None:
        order, factor = filled.order, filled.order.split_factor
        del self.pending[id(order)]
        price = filled.price * factor
        self.cash -= order.shares * price
        actual_risk = order.shares * (price - order.stop * (1 - self._slippage) * factor)
        self.open[id(filled)] = Position(
            order.symbol, order.shares, price, order.stop * factor, order.target * factor,
            price, order.planned_risk, actual_risk,
        )  # fmt: skip

    def cancel(self, cancelled: Cancelled) -> None:
        del self.pending[id(cancelled.order)]

    def exit(self, exited: Exited) -> Position:
        position = self.open.pop(id(exited.position))
        price = exited.price * exited.position.order.split_factor
        self.cash += position.shares * price
        self.realized += position.shares * (price - position.entry_price)
        return position


class Backtest:
    """`signal` replaces the card's signal. Everything else is still the card's."""

    def __init__(
        self,
        card: Card,
        trading: Trading,
        calendar: pd.DataFrame,
        bad_sessions: frozenset[tuple[str, date]],
        minutes: MinuteSource | None = None,
        signal: Signal | None = None,
    ) -> None:
        self._trading, self._calendar = trading, calendar
        self._chain = Chain(card, trading, signal)
        self._risk = RiskEngine(trading.risk, trading.costs, bad_sessions)
        self._simulator = Simulator(trading.costs, minutes)
        self._slippage = trading.costs.slippage_pct_per_side / 100

    def run(
        self,
        clock: SimulatedClock,
        view: MarketView,
        sessions: Sequence[date],
        equity: float | None = None,
    ) -> BacktestResult:
        """It starts with `equity`, or with the account's initial one."""
        result = BacktestResult()
        equity = self._trading.account.initial_equity if equity is None else equity
        for session in sessions:
            times = session_times(self._calendar, self._trading.market, session)
            day = _Day(equity, self._slippage)
            self._session(clock, view, times, day, result)
            equity = day.start_equity + day.realized
            result.equity[session] = equity
        return result

    def _session(
        self, clock: SimulatedClock, view: MarketView, times: SessionTimes, day: _Day, result: BacktestResult
    ) -> None:
        orders: dict[int, Decision] = {}  # by id of the Order, until it is filled or cancelled
        now = times.open + BAR
        while now <= times.flat_by:
            clock.advance_to(now)
            self._apply(self._simulator.on_bar_close(view), day, orders, result)
            reason = self._risk.close_all_reason(day.state(view), times, now)
            if reason is not None:
                self._apply(self._simulator.close_all(view, times, now, reason), day, orders, result)
                day.halted = day.halted or reason == "daily_loss"
            # After the daily loss limit the chain still runs: its signals are rejected as "halted".
            if now < times.flat_by:
                self._entries(view, times, now, day, orders, result)
            now += BAR
        if day.open or day.pending or self._simulator.positions or self._simulator.pending:
            raise RuntimeError(f"{times.session}: positions still open after flat_by")

    def _entries(
        self,
        view: MarketView,
        times: SessionTimes,
        now: datetime,
        day: _Day,
        orders: dict[int, Decision],
        result: BacktestResult,
    ) -> None:
        for candidate in self._chain.run(view, now, day.start_equity):
            if candidate.proposal is None:
                result.decisions.append(Decision(candidate, None, candidate.status))
                continue
            decision = self._risk.review(candidate.proposal, day.state(view), times, now)
            if decision.outcome == "rejected":
                result.decisions.append(Decision(candidate, decision, "rejected"))
                continue
            proposal = candidate.proposal
            order = Order(
                proposal.symbol, decision.shares, proposal.stop, proposal.target, now,
                proposal.split_factor, decision.planned_risk,
            )  # fmt: skip
            day.approve(order, proposal.reference_price)
            self._simulator.submit(order)
            orders[id(order)] = Decision(candidate, decision, "pending")
            result.decisions.append(orders[id(order)])

    def _apply(
        self,
        events: list,
        day: _Day,
        orders: dict[int, Decision],
        result: BacktestResult,
    ) -> None:
        for event in events:
            if isinstance(event, Filled):
                day.fill(event)
                orders.pop(id(event.order)).status = "filled"
            elif isinstance(event, Cancelled):
                day.cancel(event)
                orders.pop(id(event.order)).status = event.reason
            elif isinstance(event, Exited):
                position = day.exit(event)
                result.trades.append(_trade(event, position))


def _trade(exited: Exited, position: Position) -> Trade:
    filled, order = exited.position, exited.position.order
    return Trade(
        session=filled.time.date(),
        symbol=order.symbol,
        signal_time=order.signal_time,
        entry_time=filled.time,
        exit_time=exited.time,
        entry_price=filled.price,
        exit_price=exited.price,
        stop=order.stop,
        target=order.target,
        split_factor=order.split_factor,
        shares=order.shares,
        exit_reason=exited.reason,
        resolved_by=exited.resolved_by,
        planned_risk=order.planned_risk,
        actual_risk=position.actual_risk,
        pnl=order.shares * (exited.price - filled.price) * order.split_factor,
    )


def _last_close(view: MarketView, symbol: str) -> float:
    """The last close in real US$."""
    last = view.bars(symbol).iloc[-1]
    return float(last["close"]) * float(last["split_factor"])
