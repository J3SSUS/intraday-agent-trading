"""The cards of E4: each one changes one slot of V0, and is judged by the same threshold."""

import pytest

from trading_desk.core.config import ROOT, load_settings
from trading_desk.engine.card import CardError, load_card
from trading_desk.slots import registry
from trading_desk.slots.selection.in_play import InPlay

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


IN_PLAY = VARIANTS / "v-1b-in-play.yaml"


def test_1b_changes_only_the_selection():
    v0 = load_card(VARIANTS / "v0-base.yaml", TRADING)
    card = load_card(IN_PLAY, TRADING)
    assert card.slots["selection"] == {
        "impl": "in_play",
        "top": 10,
        "min_price": 50.0,
        "opening_minutes": 15,
        "lookback_sessions": 14,
    }
    assert card.slots | {"selection": v0.slots["selection"]} == v0.slots
    assert (card.id, card.extends, card.requires) == ("v-1b-in-play", "v0-base", ())
    assert card.accept_if == v0.accept_if


def test_1b_is_the_card_written_in_the_spec():
    spec = (ROOT / "specs" / "05-stocks-in-play-champion.md").read_text(encoding="utf-8")
    assert f"```yaml\n{IN_PLAY.read_text(encoding='utf-8')}```" in spec


def test_the_download_selects_with_the_values_of_the_card():
    """The download uses the defaults, so another value here would ask for bars that are not stored."""
    card = load_card(IN_PLAY, TRADING)
    assert registry.validate("selection", card.slots["selection"]) == InPlay.Params()


@pytest.mark.parametrize(
    ("written", "changed"),
    [("opening_minutes: 15", "opening_minutes: 30"), ("lookback_sessions: 14", "lookback_sessions: 20")],
)
def test_1b_rejects_values_that_the_stored_bars_do_not_cover(tmp_path, written, changed):
    text = IN_PLAY.read_text(encoding="utf-8")
    assert written in text
    (tmp_path / IN_PLAY.name).write_text(text.replace(written, changed))
    (tmp_path / "v0-base.yaml").write_text((VARIANTS / "v0-base.yaml").read_text(encoding="utf-8"))
    with pytest.raises(CardError, match=changed.split(":")[0]):
        load_card(tmp_path / IN_PLAY.name, TRADING)
