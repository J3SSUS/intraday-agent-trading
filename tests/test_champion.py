"""The champion file: which card E5 builds on."""

from datetime import date

import pytest
from pydantic import ValidationError

from trading_desk.core.config import ROOT, load_settings
from trading_desk.engine.card import load_card
from trading_desk.eval.champion import load_champion
from trading_desk.eval.trials import Trial, record_trial

TEXT = 'card: v-good\nprovisional: false\nsince: 2026-12-28\nreason: "It passed."\n'


@pytest.fixture
def trials(tmp_path):
    path = tmp_path / "trials.yaml"
    record_trial(Trial(card="v-good", run="20261228-120000", sessions=10, daily_sharpe=0.1), path)
    return path


def write(folder, text):
    path = folder / "champion.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_it_reads_the_card(tmp_path, trials):
    found = load_champion(write(tmp_path, TEXT), trials)
    assert (found.card, found.provisional) == ("v-good", False)
    assert (found.since, found.reason) == (date(2026, 12, 28), "It passed.")


def test_a_card_with_no_trial_is_rejected(tmp_path, trials):
    path = write(tmp_path, TEXT.replace("v-good", "v-untried"))
    with pytest.raises(ValueError, match="v-untried has no entry in trials.yaml"):
        load_champion(path, trials)


def test_a_missing_field_is_rejected(tmp_path, trials):
    path = write(tmp_path, TEXT.replace("provisional: false\n", ""))
    with pytest.raises(ValidationError, match="provisional"):
        load_champion(path, trials)


def test_the_champion_of_the_repo_is_v0_and_provisional():
    found = load_champion()
    assert (found.card, found.provisional) == ("v0-base", True)
    assert load_card(ROOT / "variants" / f"{found.card}.yaml", load_settings().trading).id == found.card
