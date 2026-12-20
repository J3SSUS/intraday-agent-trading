"""Loading and validating variant cards."""

import pytest
import yaml

from trading_desk.core.config import ROOT, load_settings
from trading_desk.engine.card import VARIANTS, CardError, load_card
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
