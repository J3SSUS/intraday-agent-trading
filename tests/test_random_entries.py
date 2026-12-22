"""Random entries: reproducible plans, V0's share of sessions, and no look at the future."""

from collections import Counter
from datetime import time

import pandas as pd
import pytest
from handmade import DAYS, TRADED, at, make_view
from test_backtest import CARD, DAY1, DAY2, SETTINGS, SYMBOLS, TRADING, above, make_calendar, run

from trading_desk.engine.backtest import Backtest
from trading_desk.engine.run_folder import decisions_table, trades_table
from trading_desk.eval.random_entries import (
    Mark,
    RandomPlan,
    RandomSignal,
    draw_plan,
    marks,
    range_widths,
)
from trading_desk.slots import registry

SESSIONS = [d.date() for d in pd.bdate_range("2024-01-02", periods=200)]
SHORT = frozenset(SESSIONS[::20])
LONG_MARK, SHORT_MARK = Mark(time(14, 0), 1.0, False), Mark(time(11, 0), 0.8, True)
TEN = Mark(time(10, 0), 1.5, False)


def v0_signals(**counts):
    """`counts` signals of each stock, on its first sessions."""
    rows = [{"symbol": s, "session": day} for s, n in counts.items() for day in SESSIONS[:n]]
    return pd.DataFrame(rows)


def run_random(entries, changes=None):
    clock, view = make_view(changes or {}, symbols=SYMBOLS)
    signal = RandomSignal(RandomPlan(1, entries))
    return Backtest(CARD, TRADING, make_calendar(), frozenset(), signal=signal).run(clock, view, TRADED)


def signals(result):
    return [d.candidate.signal for d in result.decisions]


def test_a_mark_copies_the_time_and_the_stop_of_a_signal():
    changes = {"AAPL": {DAY1: above()}, "BA": {DAY2: above()}}
    decisions = decisions_table(run(changes, TRADED).decisions).to_pandas()
    days = [day for day in DAYS for _ in range(3)]
    ts = [at(day, t) for day in DAYS for t in ("09:30", "09:35", "09:40")]
    bars = pd.DataFrame({"session": days, "ts": ts, "period": "regular", "high": 100.5, "low": 99.5})
    widths = range_widths(pd.concat([bars.assign(symbol=s) for s in ("AAPL", "BA")]))
    # Close 101, stop 100 (the middle), and a range one dollar wide.
    assert marks(decisions, widths, {DAY2}) == [Mark(time(9, 55), 1.0, False), Mark(time(9, 55), 1.0, True)]
    with pytest.raises(ValueError, match="no range"):
        marks(decisions, widths.drop(("BA", DAY2)), {DAY2})


def test_the_same_seed_gives_the_same_plan():
    signals_, pool = v0_signals(AAPL=80, BA=40), [LONG_MARK, SHORT_MARK, TEN]
    first = draw_plan(1, signals_, pool, SESSIONS, SHORT)
    assert first == draw_plan(1, signals_, pool, SESSIONS, SHORT)
    assert first.entries != draw_plan(2, signals_, pool, SESSIONS, SHORT).entries


def test_each_stock_keeps_v0s_share_of_sessions_on_other_days():
    plan = draw_plan(1, v0_signals(AAPL=80, BA=40), [LONG_MARK, SHORT_MARK], SESSIONS, SHORT)
    assert Counter(symbol for symbol, _ in plan.entries) == {"AAPL": 80, "BA": 40}
    days = {day for symbol, day in plan.entries if symbol == "AAPL"}
    assert days <= set(SESSIONS) and days != set(SESSIONS[:80])


def test_short_sessions_copy_only_from_short_sessions():
    plan = draw_plan(1, v0_signals(AAPL=200), [LONG_MARK, TEN, SHORT_MARK], SESSIONS, SHORT)
    assert {mark for (_, day), mark in plan.entries.items() if day in SHORT} == {SHORT_MARK}
    assert {mark for (_, day), mark in plan.entries.items() if day not in SHORT} == {LONG_MARK, TEN}
    with pytest.raises(ValueError, match="no signal on this kind of session"):
        draw_plan(1, v0_signals(AAPL=200), [LONG_MARK], SESSIONS, SHORT)


def test_it_enters_at_the_marks_time_although_nothing_breaks_out():
    found = run_random({("AAPL", DAY1): TEN})
    assert run({}, TRADED).trades == []  # V0 would not
    [signal] = signals(found)
    # Close 100, and one and a half times a range one dollar wide.
    assert (signal.reference_price, signal.reference_stop) == (100.0, 98.5)
    [trade] = found.trades
    assert (trade.symbol, trade.entry_time) == ("AAPL", at(DAY1, "10:00"))
    assert (trade.stop, trade.target) == (98.5, 103.0)  # V0's exit of 2R


def test_with_no_bar_or_no_range_there_is_no_signal():
    entries = {("AAPL", DAY1): TEN}
    assert signals(run_random(entries, {"AAPL": {DAY1: {"09:55": None}}})) == []
    no_range = {t: None for t in ("09:30", "09:35", "09:40")}
    assert signals(run_random(entries, {"AAPL": {DAY1: no_range}})) == []


def test_changing_later_bars_changes_no_entry():
    entries = {("AAPL", DAY1): TEN, ("BA", DAY1): LONG_MARK, ("JPM", DAY2): TEN}
    # From the bar where AAPL is filled on: its open is the fill, so only the rest of the bar changes.
    crash = {"10:00": {"low": 90.0, "close": 91.0}, "10:05": {"open": 91.0, "low": 80.0, "close": 81.0}}
    before, after = run_random(entries), run_random(entries, {"AAPL": {DAY1: crash}})
    assert signals(before) == signals(after) and len(signals(before)) == 3
    entry = ["symbol", "signal_time", "entry_time", "entry_price", "stop", "target"]
    first, second = (trades_table(r.trades).query("symbol == 'AAPL'") for r in (before, after))
    pd.testing.assert_frame_equal(first[entry], second[entry])
    assert first["exit_reason"].tolist() != second["exit_reason"].tolist()  # the change did matter


def test_no_card_can_name_it():
    with pytest.raises(registry.SlotError, match="unknown impl 'random'"):
        registry.build("signal", {"impl": "random"}, SETTINGS)
