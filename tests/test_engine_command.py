"""The backtest command: a short run on a stored history, repeated, gives identical files."""

from datetime import datetime

import pandas as pd
import pytest
from test_market_view import DAYS, stored_bars

from trading_desk.core.clock import NEW_YORK
from trading_desk.core.config import ROOT, load_settings
from trading_desk.data.bars import bars_path
from trading_desk.data.history import LockedPeriodError
from trading_desk.data.market_calendar import build_calendar
from trading_desk.data.store import write_if_changed
from trading_desk.engine.__main__ import run

SETTINGS = load_settings().trading
# 60 sessions of warm-up, then 8 to run, then the locked period.
START, END, LOCKED = DAYS[60], DAYS[67], DAYS[68]
TRADING = SETTINGS.model_copy(
    update={
        "universe": SETTINGS.universe.model_copy(update={"base": ("AAPL", "BA")}),
        "history": SETTINGS.history.model_copy(update={"start": START, "locked_from": LOCKED}),
    }
)
CARD = ROOT / "variants" / "v0-base.yaml"


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    """Prices that rise all day, so the breakout comes in the afternoon and every trade ends at flat_by."""
    folder = tmp_path_factory.mktemp("data")
    calendar = [{"date": f"{d}", "open": "09:30", "close": "16:00"} for d in DAYS]
    write_if_changed(build_calendar(calendar, DAYS[0], DAYS[-1]), folder / "calendar.parquet")
    splits = pd.DataFrame({"symbol": ["NONE"], "ex_date": [DAYS[0]], "ratio": [2.0]})
    write_if_changed(splits, folder / "splits.parquet")
    for symbol in ("AAPL", "BA"):
        for timeframe, bars in zip(("5min", "1day"), stored_bars(symbol), strict=True):
            for month, part in bars.groupby(bars["session"].map(lambda d: f"{d:%Y-%m}")):
                write_if_changed(part, bars_path(folder, timeframe, symbol, month))
    return folder


def backtest(root, runs, minute, start=START, end=END):
    started = datetime(2026, 12, 21, 18, minute, tzinfo=NEW_YORK)
    return run(
        CARD, TRADING, start, end, root=root, runs=runs, bad_sessions=frozenset(),
        warmup_sessions=60, started=started,
    )  # fmt: skip


def test_a_short_run_repeated_gives_identical_trades_and_decisions(root, tmp_path):
    first, trades, seconds = backtest(root, tmp_path, 0)
    second, _, _ = backtest(root, tmp_path, 1)
    assert first != second
    assert trades > 0 and seconds > 0
    for name in ("trades.parquet", "decisions.parquet"):
        pd.testing.assert_frame_equal(pd.read_parquet(first / name), pd.read_parquet(second / name))
    assert (first / "card.yaml").read_text() == (second / "card.yaml").read_text()
    trades_found = pd.read_parquet(first / "trades.parquet")
    assert len(trades_found) == trades
    assert set(trades_found["session"]) <= set(DAYS[60:68])


def test_the_run_uses_the_whole_development_period_by_default(root, tmp_path):
    folder, _, _ = backtest(root, tmp_path, 2, start=None, end=None)
    run_info = pd.read_json(folder / "run.json", typ="series")
    assert (run_info["start"], run_info["end"]) == (f"{START}", f"{END}")


@pytest.mark.parametrize(("start", "end"), [(START, LOCKED), (LOCKED, None), (DAYS[69], DAYS[69])])
def test_a_date_in_the_locked_period_raises(root, tmp_path, start, end):
    with pytest.raises(LockedPeriodError):
        backtest(root, tmp_path, 3, start=start, end=end)
    assert not any(tmp_path.iterdir())
