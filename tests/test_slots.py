"""The V0 slots, their registry, and the rule that slots read data only through MarketView."""

import ast
from types import SimpleNamespace

import pandas as pd
import pytest

from trading_desk.core.config import ROOT, load_settings
from trading_desk.slots import registry
from trading_desk.slots.base import ExitOut, SignalOut
from trading_desk.slots.registry import SlotError

TRADING = load_settings().trading
SLOTS = ROOT / "src" / "trading_desk" / "slots"
FORBIDDEN_MODULES = ("duckdb", "pyarrow", "fastparquet", "trading_desk.data", "trading_desk.core.clock")
FORBIDDEN_NAMES = {"load_bars", "read_parquet", "Clock", "SimulatedClock"}


def view_with_split_factor(factor=1.0):
    """Sizing only reads the split factor of today's last finished bar."""
    return SimpleNamespace(bars=lambda symbol: pd.DataFrame({"split_factor": [factor]}))


def test_slots_read_data_only_through_the_market_view():
    found = []
    for path in SLOTS.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                modules = [node.module or ""]
                found += [f"{path.name}: {a.name}" for a in node.names if a.name in FORBIDDEN_NAMES]
            else:
                if isinstance(node, ast.Name | ast.Attribute):
                    name = node.id if isinstance(node, ast.Name) else node.attr
                    if name in FORBIDDEN_NAMES:
                        found.append(f"{path.name}: {name}")
                continue
            found += [f"{path.name}: {m}" for m in modules if m.startswith(FORBIDDEN_MODULES)]
    assert found == []


def test_fixed_list_gives_the_base_stocks():
    selection = registry.build("selection", {"impl": "fixed_list"}, TRADING)
    assert selection.symbols(None) == TRADING.universe.base


def test_none_allows_every_symbol():
    context = registry.build("context", {"impl": "none"}, TRADING)
    assert context.check(None, "AAPL").allow


@pytest.mark.parametrize(
    ("price", "stop", "target_r", "target"),
    [(100.0, 99.0, 2.0, 102.0), (50.0, 48.5, 2.0, 53.0), (100.0, 99.0, 1.5, 101.5)],
)
def test_fixed_r_puts_the_stop_at_the_reference_and_the_target_at_r_multiples(price, stop, target_r, target):
    exit_ = registry.build("exit", {"impl": "fixed_r", "stop": "reference", "target_r": target_r}, TRADING)
    levels = exit_.levels(None, SignalOut("AAPL", price, stop))
    assert levels.stop == stop
    assert levels.target == pytest.approx(target)


@pytest.mark.parametrize(("split_factor", "shares"), [(1.0, 480), (2.0, 240)])
def test_fixed_risk_counts_slippage_on_both_sides(split_factor, shares):
    """US$500 of risk. With 0.02% per side, a share bought at 100 with a stop at 99 loses US$1.0398."""
    sizing = registry.build("sizing", {"impl": "fixed_risk", "risk_pct": 0.5}, TRADING)
    signal = SignalOut("AAPL", reference_price=100.0, reference_stop=99.0)
    got = sizing.shares(view_with_split_factor(split_factor), signal, ExitOut(99.0, 102.0), 100_000, None)
    assert got == shares
    assert sizing.kind == "fixed_risk"


@pytest.mark.parametrize("stop", [100.1, 101.0, float("nan")])
def test_fixed_risk_gives_no_shares_without_a_loss_per_share(stop):
    sizing = registry.build("sizing", {"impl": "fixed_risk", "risk_pct": 0.5}, TRADING)
    signal = SignalOut("AAPL", reference_price=100.0, reference_stop=stop)
    assert sizing.shares(view_with_split_factor(), signal, ExitOut(stop, 102.0), 100_000, None) == 0


@pytest.mark.parametrize(
    ("slot", "spec", "error"),
    [
        ("exit", {"impl": "atr"}, "unknown impl 'atr'"),
        ("exit", {"stop": "reference"}, "'impl' name"),
        ("exit", {"impl": "fixed_r", "stop": "reference", "target_r": "2"}, "target_r"),
        ("exit", {"impl": "fixed_r", "stop": "reference", "target_r": 0}, "target_r"),
        ("exit", {"impl": "fixed_r", "stop": "middle", "target_r": 2.0}, "stop"),
        ("exit", {"impl": "fixed_r", "target_r": 2.0}, "stop"),
        ("sizing", {"impl": "fixed_risk", "risk_pct": 0.5, "risk": 1}, "risk"),
        ("sizing", {"impl": "fixed_risk", "risk_pct": -0.5}, "risk_pct"),
        ("selection", {"impl": "fixed_list", "symbols": ["AAPL"]}, "symbols"),
    ],
)
def test_wrong_slots_are_rejected_with_a_message_that_names_the_problem(slot, spec, error):
    with pytest.raises(SlotError, match=error):
        registry.validate(slot, spec)
