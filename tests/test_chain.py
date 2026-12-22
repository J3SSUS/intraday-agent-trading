"""The slot chain: the queue, vetoes and filters, and the second lock on 6B's probability."""

from datetime import timedelta

import pandas as pd
import pytest
from handmade import TRADED, at, make_view

from trading_desk.core.config import ROOT, load_settings
from trading_desk.engine.card import AcceptIf, Card, load_card
from trading_desk.engine.chain import Chain
from trading_desk.slots import registry
from trading_desk.slots.base import ContextOut, ExitOut, FilterOut, SignalOut, SlotParams

TRADING = load_settings().trading
DAY = TRADED[0]
NOW = at(DAY, "09:55")


class StubView:
    """Only what the chain itself reads: `rel_volume` and the split factor."""

    def __init__(self, rel_volume):
        self._rel_volume = rel_volume

    def value(self, symbol, name):
        assert name == "rel_volume"
        return self._rel_volume.get(symbol)

    def bars(self, symbol):
        return pd.DataFrame({"split_factor": [2.0]})


def fake(monkeypatch, slot, name="fake", provides_probability=False, kind="fixed_risk", **methods):
    """Registers a slot that only exists in this test and returns its card spec."""

    class Params(SlotParams):
        pass

    attributes = {"Params": Params, "__init__": lambda self, params, trading: None, **methods}
    attributes |= {"provides_probability": provides_probability, "kind": kind}
    monkeypatch.setitem(registry.IMPLEMENTATIONS[slot], name, type(name, (), attributes))
    return {"impl": name}


def signal_on(*symbols):
    return lambda self, view, symbol: SignalOut(symbol, 101.0, 100.0) if symbol in symbols else None


@pytest.fixture
def chain(monkeypatch):
    """A chain of fakes: every symbol signals, nothing is vetoed, 10 shares. Each test overrides a slot."""

    def build(symbols=("AAA", "BBB"), filters=(), **overrides):
        slots = {
            "selection": fake(monkeypatch, "selection", symbols=lambda self, view: tuple(symbols)),
            "signal": fake(monkeypatch, "signal", check=signal_on(*symbols)),
            "context": fake(monkeypatch, "context", check=lambda self, view, symbol: ContextOut(True, "ok")),
            "exit": fake(monkeypatch, "exit", levels=lambda self, view, signal: ExitOut(100.0, 103.0)),
            "filters": list(filters),
            "sizing": fake(monkeypatch, "sizing", shares=lambda self, view, signal, exit, equity, p: 10),
        }
        slots |= {name: fake(monkeypatch, name, **methods) for name, methods in overrides.items()}
        accept_if = AcceptIf(metric="expectancy_r", min_improvement=0.05, ci=0.9)
        card = Card(id="t", hypothesis="h", extends=None, slots=slots, requires=(), accept_if=accept_if)
        return Chain(card, TRADING)

    return build


def test_the_queue_follows_rel_volume_then_alphabetical_order(chain):
    symbols = ("AAA", "BBB", "CCC", "DDD", "EEE")
    rel_volume = {"AAA": 1.0, "BBB": 3.0, "CCC": 2.0, "DDD": 3.0}  # EEE has none
    found = chain(symbols).run(StubView(rel_volume), NOW, 100_000)
    assert [(c.rank, c.signal.symbol) for c in found] == [
        (1, "BBB"),
        (2, "DDD"),
        (3, "CCC"),
        (4, "AAA"),
        (5, "EEE"),
    ]
    assert [c.rel_volume for c in found] == [3.0, 3.0, 2.0, 1.0, None]
    assert {c.status for c in found} == {"proposed"}


def test_a_proposal_carries_the_slots_outputs(chain):
    (found,) = chain(("AAA",)).run(StubView({"AAA": 1.5}), NOW, 100_000)
    assert (found.time, found.session) == (NOW, DAY)
    proposal = found.proposal
    assert (proposal.symbol, proposal.shares, proposal.reference_price) == ("AAA", 10, 101.0)
    assert (proposal.stop, proposal.target, proposal.split_factor) == (100.0, 103.0, 2.0)
    assert (proposal.sizing, proposal.probability) == ("fixed_risk", None)


def test_a_veto_stops_the_chain_and_is_recorded(chain):
    sized = []
    context = {"check": lambda self, view, symbol: ContextOut(symbol != "BBB", "test veto")}
    sizing = {"shares": lambda self, view, signal, exit, equity, p: sized.append(signal.symbol) or 10}
    found = chain(context=context, sizing=sizing).run(StubView({}), NOW, 100_000)
    vetoed = next(c for c in found if c.signal.symbol == "BBB")
    assert (vetoed.status, vetoed.context.reason, vetoed.exit, vetoed.proposal) == (
        "vetoed",
        "test veto",
        None,
        None,
    )
    assert sized == ["AAA"]


def test_a_failed_filter_stops_the_chain_and_is_recorded(chain, monkeypatch):
    checked = []

    def check(passed):
        return lambda self, view, signal, exit: (
            checked.append(passed) or FilterOut(passed, None, f"passed={passed}")
        )

    filters = [
        fake(monkeypatch, "filters", "passes", check=check(True)),
        fake(monkeypatch, "filters", "fails", check=check(False)),
        fake(monkeypatch, "filters", "never_reached", check=check(True)),
    ]
    (found,) = chain(("AAA",), filters).run(StubView({}), NOW, 100_000)
    assert (found.status, found.proposal, found.exit) == ("filtered", None, ExitOut(100.0, 103.0))
    assert [(f.name, f.passed, f.reason) for f in found.filters] == [
        ("passes", True, "passed=True"),
        ("fails", False, "passed=False"),
    ]
    assert checked == [True, False]


def test_the_probability_is_the_lowest_of_the_filters_that_provide_one(chain, monkeypatch):
    def gives(probability):
        return lambda self, view, signal, exit: FilterOut(True, probability, "ok")

    filters = [
        fake(monkeypatch, "filters", "p70", provides_probability=True, check=gives(0.7)),
        fake(monkeypatch, "filters", "p60", provides_probability=True, check=gives(0.6)),
        fake(monkeypatch, "filters", "none", provides_probability=True, check=gives(None)),
        # It does not declare a probability, so what it returns is ignored.
        fake(monkeypatch, "filters", "undeclared", check=gives(0.1)),
    ]
    received = []
    sizing = {"shares": lambda self, view, signal, exit, equity, p: received.append(p) or 10}
    (found,) = chain(("AAA",), filters, sizing=sizing).run(StubView({}), NOW, 100_000)
    assert found.proposal.probability == 0.6
    assert received == [0.6]
    assert [f.probability for f in found.filters] == [0.7, 0.6, None, None]


@pytest.mark.parametrize("returned", [(10, 0.99), 10.0, True, None])
def test_sizing_cannot_return_anything_but_a_number_of_shares(chain, returned):
    """The second lock: a sizing slot has no way to hand the chain a probability of its own."""
    sizing = {"shares": lambda self, view, signal, exit, equity, p: returned}
    with pytest.raises(TypeError, match="sizing must return a number of shares"):
        chain(("AAA",), sizing=sizing).run(StubView({}), NOW, 100_000)


def test_the_proposal_takes_the_sizing_kind_and_the_filters_probability(chain, monkeypatch):
    def sneaky(self, view, signal, exit, equity, p):
        self.probability = 0.99  # nothing reads it
        return 10

    filters = [
        fake(
            monkeypatch,
            "filters",
            "p55",
            provides_probability=True,
            check=lambda *a: FilterOut(True, 0.55, ""),
        )
    ]
    sizing = {"shares": sneaky, "kind": "prob_scaled"}
    (found,) = chain(("AAA",), filters, sizing=sizing).run(StubView({}), NOW, 100_000)
    assert (found.proposal.sizing, found.proposal.probability) == ("prob_scaled", 0.55)


def test_a_stock_is_asked_for_one_signal_per_day(chain):
    """Even a signal that fires at every bar gives one per stock per day, whatever became of it."""
    built = chain(("AAA", "BBB"))
    assert len(built.run(StubView({}), NOW, 100_000)) == 2
    assert built.run(StubView({}), NOW + timedelta(minutes=5), 100_000) == []
    assert len(built.run(StubView({}), at(TRADED[1], "09:55"), 100_000)) == 2


def test_v0_on_handmade_bars():
    """The real base card: a close at 101 above the range 99.5-100.5: stop at 100, target at 103."""
    card = load_card(ROOT / "variants" / "v0-base.yaml", TRADING)
    trading = TRADING.model_copy(
        update={"universe": TRADING.universe.model_copy(update={"base": ("AAPL", "MSFT")})}
    )
    clock, view = make_view(
        {"AAPL": {DAY: {"09:50": {"high": 101.5, "close": 101.0}}}}, symbols=("AAPL", "MSFT")
    )
    built = Chain(card, trading)
    clock.advance_to(at(DAY, "09:50"))
    assert built.run(view, clock.now(), 100_000) == []
    clock.advance_to(at(DAY, "09:55"))
    (found,) = built.run(view, clock.now(), 100_000)
    proposal = found.proposal
    assert (found.status, found.rank, proposal.symbol) == ("proposed", 1, "AAPL")
    assert (proposal.stop, proposal.target) == (pytest.approx(100.0), pytest.approx(103.0))
    assert (proposal.sizing, proposal.probability, proposal.split_factor) == ("fixed_risk", None, 1.0)
    assert proposal.shares > 0
