"""The backtest loop over a few handmade days: the account, the three-position limit and flat days."""

import pandas as pd
import pytest
from handmade import TRADED, at, make_calendar, make_view

from trading_desk.core.config import ROOT, load_settings
from trading_desk.engine.backtest import Backtest
from trading_desk.engine.card import load_card

SETTINGS = load_settings().trading
SYMBOLS = ("AAPL", "AMZN", "BA", "JPM")
TRADING = SETTINGS.model_copy(update={"universe": SETTINGS.universe.model_copy(update={"base": SYMBOLS})})
CARD = load_card(ROOT / "variants" / "v0-base.yaml", TRADING)
SLIPPAGE = TRADING.costs.slippage_pct_per_side / 100
DAY1, DAY2 = TRADED[0], TRADED[1]
# The range is 99.5-100.5, so the stop is 100 and, for a close at 101, the target is 103.
BREAKOUT = {"09:50": {"high": 101.5, "close": 101.0}}
ENTRY = 101.0 * (1 + SLIPPAGE)


def above(start="09:55", end="15:55", **change):
    """Bars that stay at 101, above the stop at 100, from `start` to `end`, with one bar changed."""
    times = pd.date_range(f"2024-01-01 {start}", f"2024-01-01 {end}", freq="5min").strftime("%H:%M")
    bars = {t: {"open": 101.0, "high": 101.4, "low": 100.6, "close": 101.0} for t in times}
    for text, fields in change.items():
        bars[text.replace("h", ":")] |= fields
    return BREAKOUT | bars


def run(changes, sessions=(DAY1,)):
    clock, view = make_view(changes, symbols=SYMBOLS)
    return Backtest(CARD, TRADING, make_calendar(), frozenset()).run(clock, view, list(sessions))


@pytest.fixture(scope="module")
def four_signals():
    """Four breakouts on the same bar. AAPL reaches the target, AMZN the stop, BA and JPM stay flat."""
    changes = {
        "AAPL": {DAY1: above(**{"11h00": {"high": 103.1}})},
        "AMZN": {DAY1: above(**{"12h00": {"low": 99.9}})},
        "BA": {DAY1: above(**{"15h50": {"close": 101.2}})},
        "JPM": {DAY1: above()},
    }
    return run(changes)


def test_only_three_positions_are_opened_and_the_fourth_is_rejected(four_signals):
    statuses = {d.candidate.signal.symbol: d.status for d in four_signals.decisions}
    assert statuses == {"AAPL": "filled", "AMZN": "filled", "BA": "filled", "JPM": "rejected"}
    jpm = next(d for d in four_signals.decisions if d.candidate.signal.symbol == "JPM")
    assert jpm.risk.reasons == ("max_open_positions",)
    # No rel_volume in handmade days, so the queue is alphabetical.
    assert [d.candidate.rank for d in four_signals.decisions] == [1, 2, 3, 4]


def test_each_position_is_limited_to_25_percent_of_the_account(four_signals):
    shares = int(25_000 // ENTRY)
    assert {t.shares for t in four_signals.trades} == {shares}
    for decision in four_signals.decisions[:3]:
        assert (decision.risk.outcome, decision.risk.reasons) == ("reduced", ("max_position_pct",))


def test_the_trades_exit_by_target_stop_and_flat_by(four_signals):
    trades = {t.symbol: t for t in four_signals.trades}
    assert {s: (t.exit_reason, t.exit_time) for s, t in trades.items()} == {
        "AAPL": ("target", at(DAY1, "11:00")),
        "AMZN": ("stop", at(DAY1, "12:00")),
        "BA": ("flat_by", at(DAY1, "15:50")),
    }
    for trade in trades.values():
        assert (trade.entry_time, trade.entry_price, trade.signal_time) == (
            at(DAY1, "09:55"),
            pytest.approx(ENTRY),
            at(DAY1, "09:55"),
        )
    shares = int(25_000 // ENTRY)
    assert trades["AAPL"].pnl == pytest.approx(shares * (103.0 * (1 - SLIPPAGE) - ENTRY))
    assert trades["AMZN"].pnl == pytest.approx(shares * (100.0 * (1 - SLIPPAGE) - ENTRY))
    assert trades["BA"].pnl == pytest.approx(shares * (101.2 * (1 - SLIPPAGE) - ENTRY))
    assert trades["AMZN"].actual_risk == pytest.approx(shares * (ENTRY - 100.0 * (1 - SLIPPAGE)))
    assert trades["AMZN"].r_multiple == pytest.approx(-1.0)


def test_the_equity_of_the_day_is_the_start_plus_the_pnl(four_signals):
    pnl = sum(t.pnl for t in four_signals.trades)
    assert four_signals.equity == {DAY1: pytest.approx(TRADING.account.initial_equity + pnl)}


def test_equity_is_carried_to_the_next_day_and_every_day_ends_flat():
    """The second day sizes its position with the equity left by the first."""
    changes = {
        "AAPL": {DAY1: above(**{"10h00": {"low": 99.0}}), DAY2: above()},
        "AMZN": {DAY1: {}, DAY2: {}},
    }
    result = run(changes, sessions=TRADED[:3])
    first, second = result.trades
    assert (first.session, first.exit_reason) == (DAY1, "stop")
    assert (second.session, second.exit_reason) == (DAY2, "flat_by")
    equity = TRADING.account.initial_equity + first.pnl
    assert result.equity[DAY1] == pytest.approx(equity)
    assert second.shares == int(equity * 0.25 // ENTRY)
    assert result.equity[TRADED[2]] == pytest.approx(equity + second.pnl)
    assert all(t.exit_time.date() == t.session for t in result.trades)


def test_a_quiet_day_has_no_decisions_and_keeps_the_equity():
    result = run({}, sessions=TRADED[:2])
    assert (result.trades, result.decisions) == ([], [])
    assert set(result.equity.values()) == {TRADING.account.initial_equity}


def test_after_the_daily_loss_limit_later_signals_are_rejected_and_recorded():
    """Three positions gap down to 91 at 10:30: far more than 2% lost. JPM breaks out at 11:00."""
    gap = {"10h30": {"open": 91.0, "high": 91.4, "low": 90.5, "close": 91.0}}
    changes = {symbol: {DAY1: above(**gap)} for symbol in ("AAPL", "AMZN", "BA")}
    changes["JPM"] = {DAY1: {"11:00": {"high": 101.5, "close": 101.0}}}
    result = run(changes)
    assert {t.exit_reason for t in result.trades} == {"stop"}
    assert [t.exit_price for t in result.trades] == pytest.approx([91.0 * (1 - SLIPPAGE)] * 3)
    jpm = result.decisions[-1]
    assert (jpm.candidate.signal.symbol, jpm.status) == ("JPM", "rejected")
    assert "halted" in jpm.risk.reasons
    assert result.equity[DAY1] == pytest.approx(
        TRADING.account.initial_equity + sum(t.pnl for t in result.trades)
    )
