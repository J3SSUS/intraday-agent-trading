"""Loading and validating variant cards."""

import logging

import pytest
import yaml

from trading_desk.core.config import ROOT, load_settings
from trading_desk.engine.card import VARIANTS, CardError, load_card
from trading_desk.slots import registry
from trading_desk.slots.base import SlotParams
from trading_desk.slots.registry import SLOT_NAMES

TRADING = load_settings().trading
BASE = yaml.safe_load((VARIANTS / "v0-base.yaml").read_text())


def write_card(folder, card, name=None):
    path = folder / f"{name or card['id']}.yaml"
    path.write_text(yaml.safe_dump(card))
    return path


def changed(**changes):
    """The base card with some fields or slots changed; a value of None removes it."""
    card = {**BASE, "slots": dict(BASE["slots"])}
    for key, value in changes.items():
        target = card["slots"] if key in SLOT_NAMES or key == "exits" else card
        if value is None:
            del target[key]
        else:
            target[key] = value
    return card


def test_the_base_card_loads_with_six_slots():
    card = load_card(ROOT / "variants" / "v0-base.yaml", TRADING)
    assert card.id == "v0-base"
    assert list(card.slots) == ["selection", "signal", "context", "exit", "filters", "sizing"]
    assert card.slots["filters"] == []
    assert card.slots["sizing"] == {"impl": "fixed_risk", "risk_pct": 0.5}
    assert card.accept_if.metric == "expectancy_r"


@pytest.mark.parametrize(
    ("card", "error"),
    [
        (changed(hypothesis=None), "hypothesis"),
        (changed(hypothesis="  "), "hypothesis"),
        (changed(accept_if=None), "accept_if"),
        (changed(exit={"impl": "atr"}), "exit: unknown impl 'atr'"),
        (changed(signal={"impl": "orb", "minutes": "15", "max_entries_per_day": 1}), "signal orb: minutes"),
        (changed(exit={"impl": "fixed_r", "stop": "reference", "target_r": "2"}), "exit fixed_r: target_r"),
        (changed(sizing={"impl": "fixed_risk", "risk_pct": 0.75}), "risk_pct 0.75 is above"),
        (changed(filters=None), "missing slots \\['filters'\\]"),
        (changed(filters={"impl": "none"}), "filters must be a list"),
        (changed(filters=[{"impl": "ml"}]), "filters: unknown impl 'ml'"),
        (changed(exits={"impl": "fixed_r"}), "unknown slots \\['exits'\\]"),
        (changed(accept_if={"metric": "profit", "min_improvement": 0.05, "ci": 0.9}), "accept_if.metric"),
        (changed(accept_if={"metric": "sharpe", "min_improvement": 0.05, "ci": 1.5}), "accept_if.ci"),
        (changed(owner="me"), "owner"),
    ],
)
def test_wrong_cards_are_rejected_with_a_message_that_names_the_problem(tmp_path, card, error):
    with pytest.raises(CardError, match=error):
        load_card(write_card(tmp_path, card), TRADING)


def test_the_id_must_match_the_file_name(tmp_path):
    with pytest.raises(CardError, match="id 'v0-base' does not match the file name 'v0-copy'"):
        load_card(write_card(tmp_path, BASE, name="v0-copy"), TRADING)


def test_the_error_names_the_file(tmp_path):
    with pytest.raises(CardError, match="^v0-base.yaml: "):
        load_card(write_card(tmp_path, changed(hypothesis=None)), TRADING)


def test_risk_pct_follows_the_configured_limit(tmp_path):
    """A tighter limit in the config rejects a card that the design's limit would allow."""
    tighter = TRADING.model_copy(
        update={"risk": TRADING.risk.model_copy(update={"max_loss_per_trade_pct": 0.25})}
    )
    with pytest.raises(CardError, match="risk_pct 0.5 is above risk.max_loss_per_trade_pct 0.25"):
        load_card(write_card(tmp_path, BASE), tighter)
    assert load_card(write_card(tmp_path, changed(sizing={"impl": "fixed_risk", "risk_pct": 0.25})), tighter)


# extends and requires

WIDER_EXIT = {"impl": "fixed_r", "stop": "reference", "target_r": 3.0}


def child(card_id="v-child", extends="v0-base", **fields):
    """A card that extends another one and lists only what changes."""
    return {
        "id": card_id,
        "hypothesis": "A change against the base.",
        "extends": extends,
        "slots": {},
        "accept_if": BASE["accept_if"],
        **fields,
    }


def test_a_card_that_extends_the_base_resolves_to_six_slots(tmp_path):
    write_card(tmp_path, BASE)
    card = load_card(write_card(tmp_path, child(slots={"exit": WIDER_EXIT})), TRADING)
    assert list(card.slots) == list(SLOT_NAMES)
    assert card.slots["exit"] == WIDER_EXIT
    assert {name: card.slots[name] for name in SLOT_NAMES if name != "exit"} == {
        name: BASE["slots"][name] for name in SLOT_NAMES if name != "exit"
    }
    assert card.extends == "v0-base"


def test_a_chain_of_extends_is_resolved_in_order(tmp_path):
    write_card(tmp_path, BASE)
    write_card(tmp_path, child("v-middle", slots={"exit": WIDER_EXIT}))
    sizing = {"impl": "fixed_risk", "risk_pct": 0.25}
    card = load_card(write_card(tmp_path, child("v-last", "v-middle", slots={"sizing": sizing})), TRADING)
    assert card.slots["exit"] == WIDER_EXIT
    assert card.slots["sizing"] == sizing
    assert card.slots["signal"] == BASE["slots"]["signal"]


class FakeFilter:
    """A filter that only exists in these tests; the real ones come in E5."""

    class Params(SlotParams):
        pass

    provides_probability = False


@pytest.fixture
def fake_filter(monkeypatch):
    monkeypatch.setitem(registry.IMPLEMENTATIONS["filters"], "fake", FakeFilter)


def test_filters_replaces_the_list_of_the_extended_card(tmp_path, fake_filter):
    write_card(tmp_path, BASE)
    write_card(tmp_path, child("v-parent", slots={"filters": [{"impl": "fake"}, {"impl": "fake"}]}))
    card = load_card(
        write_card(tmp_path, child("v-one", "v-parent", slots={"filters": [{"impl": "fake"}]})), TRADING
    )
    assert card.slots["filters"] == [{"impl": "fake"}]
    card = load_card(write_card(tmp_path, child("v-none", "v-parent", slots={"filters": []})), TRADING)
    assert card.slots["filters"] == []


@pytest.mark.parametrize(
    ("cards", "error"),
    [
        ([child("v-self", "v-self")], "^v-self.yaml: extends forms a cycle: v-self -> v-self$"),
        (
            [child("v-a", "v-b"), child("v-b", "v-a")],
            "^v-a.yaml: v-b.yaml: extends forms a cycle: v-a -> v-b -> v-a$",
        ),
    ],
)
def test_a_cycle_in_extends_is_an_error(tmp_path, cards, error):
    for card in cards:
        write_card(tmp_path, card)
    with pytest.raises(CardError, match=error):
        load_card(tmp_path / f"{cards[0]['id']}.yaml", TRADING)


def test_a_missing_extended_card_is_an_error(tmp_path):
    with pytest.raises(CardError, match="extends: no card 'v0-base' in"):
        load_card(write_card(tmp_path, child()), TRADING)


def test_a_missing_card_in_requires_is_an_error(tmp_path):
    write_card(tmp_path, BASE)
    with pytest.raises(CardError, match="^v-child.yaml: requires: no card 'v-5d' in"):
        load_card(write_card(tmp_path, child(requires=["v-5d"])), TRADING)
    write_card(tmp_path, child("v-5d"))
    assert load_card(write_card(tmp_path, child(requires=["v-5d"])), TRADING).requires == ("v-5d",)


def test_the_extended_card_is_validated_in_the_result(tmp_path):
    """The child's slots are checked once merged: an unknown slot or a wrong parameter is still caught."""
    write_card(tmp_path, BASE)
    with pytest.raises(CardError, match="unknown slots \\['exits'\\]"):
        load_card(write_card(tmp_path, child(slots={"exits": WIDER_EXIT})), TRADING)
    with pytest.raises(CardError, match="risk_pct 0.75 is above"):
        load_card(
            write_card(tmp_path, child(slots={"sizing": {"impl": "fixed_risk", "risk_pct": 0.75}})), TRADING
        )


def test_changing_two_slots_logs_a_warning(tmp_path, caplog):
    write_card(tmp_path, BASE)
    sizing = {"impl": "fixed_risk", "risk_pct": 0.25}
    with caplog.at_level(logging.WARNING, logger="trading_desk.engine.card"):
        load_card(write_card(tmp_path, child(slots={"exit": WIDER_EXIT, "sizing": sizing})), TRADING)
    assert "v-child changes 2 slots against v0-base: ['exit', 'sizing']" in caplog.text


def test_one_changed_slot_or_a_repeated_one_logs_nothing(tmp_path, caplog):
    """A slot copied unchanged from the extended card does not count as a change."""
    write_card(tmp_path, BASE)
    slots = {"exit": WIDER_EXIT, "sizing": BASE["slots"]["sizing"]}
    with caplog.at_level(logging.WARNING, logger="trading_desk.engine.card"):
        load_card(write_card(tmp_path, child(slots=slots)), TRADING)
    assert caplog.text == ""


# The first lock on 6B


class FakeProbabilityFilter(FakeFilter):
    provides_probability = True


class FakeProbScaled:
    """A prob_scaled sizing that only exists in these tests; the 6B formula comes in E9.4."""

    class Params(SlotParams):
        pass

    kind = "prob_scaled"


@pytest.fixture
def fake_6b(monkeypatch, fake_filter):
    monkeypatch.setitem(registry.IMPLEMENTATIONS["filters"], "fake_probability", FakeProbabilityFilter)
    monkeypatch.setitem(registry.IMPLEMENTATIONS["sizing"], "fake_prob_scaled", FakeProbScaled)


@pytest.mark.parametrize("filters", [[], [{"impl": "fake"}], [{"impl": "fake"}, {"impl": "fake"}]])
def test_prob_scaled_without_a_filter_that_provides_a_probability_is_rejected(tmp_path, fake_6b, filters):
    card = changed(sizing={"impl": "fake_prob_scaled"}, filters=filters)
    with pytest.raises(CardError, match="fake_prob_scaled is prob_scaled and needs a filter that provides"):
        load_card(write_card(tmp_path, card), TRADING)


@pytest.mark.parametrize(
    "filters", [[{"impl": "fake_probability"}], [{"impl": "fake"}, {"impl": "fake_probability"}]]
)
def test_prob_scaled_with_a_filter_that_provides_a_probability_loads(tmp_path, fake_6b, filters):
    card = load_card(
        write_card(tmp_path, changed(sizing={"impl": "fake_prob_scaled"}, filters=filters)), TRADING
    )
    assert card.slots["sizing"] == {"impl": "fake_prob_scaled"}


def test_the_lock_applies_to_the_resolved_card(tmp_path, fake_6b):
    """A child that drops the probability filter of the card it extends is rejected."""
    write_card(tmp_path, BASE)
    slots = {"sizing": {"impl": "fake_prob_scaled"}, "filters": [{"impl": "fake_probability"}]}
    write_card(tmp_path, child("v-6b", slots=slots))
    with pytest.raises(CardError, match="^v-no-filter.yaml: sizing fake_prob_scaled is prob_scaled"):
        load_card(write_card(tmp_path, child("v-no-filter", "v-6b", slots={"filters": []})), TRADING)
