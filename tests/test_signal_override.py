"""A signal that replaces the card's: only the reason to buy changes, and without one nothing does."""

from datetime import date

import pandas as pd
import pytest
from handmade import make_view
from test_backtest import CARD, DAY1, SETTINGS, SYMBOLS, TRADING, above, make_calendar, run

from trading_desk.core.config import ROOT
from trading_desk.data.store import DATA_DIR
from trading_desk.engine.__main__ import run as run_card
from trading_desk.engine.backtest import Backtest
from trading_desk.engine.run_folder import trades_table
from trading_desk.slots.base import SignalOut
from trading_desk.slots.signal.orb import Orb

CHANGES = {"AAPL": {DAY1: above()}, "AMZN": {DAY1: above()}}
JANUARY = ROOT / "runs" / "v0-base" / "20261221-212713"  # made before the engine accepted a signal


def run_with(signal, changes=CHANGES):
    clock, view = make_view(changes, symbols=SYMBOLS)
    return Backtest(CARD, TRADING, make_calendar(), frozenset(), signal=signal).run(clock, view, [DAY1])


class Always:
    """BA at every bar, whatever the price does. It notes how often it is asked."""

    def __init__(self):
        self.asked = 0

    def check(self, view, symbol):
        self.asked += symbol == "BA"
        return SignalOut(symbol, 100.0, 99.0) if symbol == "BA" else None


def test_the_signal_replaces_only_the_cards_signal():
    found = run_with(signal := Always())
    # AAPL and AMZN break out, and are ignored. BA enters once, with the card's exit of 2R.
    assert [(t.symbol, t.stop, t.target) for t in found.trades] == [("BA", 99.0, 102.0)]
    assert len(found.decisions) == signal.asked == 1  # still one signal per stock and day


def test_the_cards_own_signal_passed_by_hand_changes_nothing():
    orb = Orb(Orb.Params(minutes=15, max_entries_per_day=1), TRADING)
    expected = trades_table(run(CHANGES).trades)
    assert len(expected) == 2
    pd.testing.assert_frame_equal(trades_table(run_with(orb).trades), expected)


@pytest.mark.skipif(
    not (JANUARY.is_dir() and (DATA_DIR / "bars" / "1min").is_dir()), reason="needs the local data and run"
)
def test_without_a_signal_january_2020_is_the_stored_run(tmp_path):
    start, end = date(2020, 1, 2), date(2020, 1, 31)
    folder, trades, _ = run_card(ROOT / "variants" / "v0-base.yaml", SETTINGS, start, end, runs=tmp_path)
    assert trades == 91
    for name in ("trades.parquet", "decisions.parquet"):
        pd.testing.assert_frame_equal(pd.read_parquet(folder / name), pd.read_parquet(JANUARY / name))
