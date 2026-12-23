"""The cards of E4: each one changes only the signal of V0, and is judged by the same threshold."""

import pytest

from trading_desk.core.config import ROOT, load_settings
from trading_desk.engine.card import load_card

TRADING = load_settings().trading
VARIANTS = ROOT / "variants"
SIGNALS = {
    "v-2b-orb5": {"impl": "orb", "minutes": 5, "max_entries_per_day": 1},
    "v-2b-orb30": {"impl": "orb", "minutes": 30, "max_entries_per_day": 1},
    "v-2c-vwap-pullback": {
        "impl": "vwap_pullback",
        "trend_bars": 6,
        "stop_bars": 3,
        "max_entries_per_day": 1,
    },
    "v-2d-level-breakout": {"impl": "level_breakout", "max_entries_per_day": 1},
}


@pytest.mark.parametrize("card_id", SIGNALS)
def test_it_changes_only_the_signal(card_id):
    v0 = load_card(VARIANTS / "v0-base.yaml", TRADING)
    card = load_card(VARIANTS / f"{card_id}.yaml", TRADING)
    assert card.slots["signal"] == SIGNALS[card_id] != v0.slots["signal"]
    assert card.slots | {"signal": v0.slots["signal"]} == v0.slots
    assert (card.id, card.extends, card.requires) == (card_id, "v0-base", ())
    accept = card.accept_if
    assert (accept.metric, accept.min_improvement, accept.ci) == ("expectancy_r", 0.05, 0.90)


@pytest.mark.parametrize("card_id", SIGNALS)
def test_its_hypothesis_is_the_one_in_the_spec(card_id):
    spec = (ROOT / "specs" / "04-comparator-signal-variants.md").read_text(encoding="utf-8")
    assert f'hypothesis: "{load_card(VARIANTS / f"{card_id}.yaml", TRADING).hypothesis}"' in spec
