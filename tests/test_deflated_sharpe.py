"""The deflated Sharpe against its authors' example, and the list of trials."""

from math import sqrt

import numpy as np
import pytest

from trading_desk.eval.deflated_sharpe import deflated_sharpe, expected_maximum, probabilistic_sharpe
from trading_desk.eval.metrics import daily_sharpe
from trading_desk.eval.trials import HEADER, Trial, load_trials, record_trial

V0 = Trial(card="v0-base", run="20261221-212729", sessions=2491, daily_sharpe=-0.030293452)


@pytest.mark.parametrize(
    ("trials", "skewness", "kurtosis", "expected"),
    [(100, -3, 10, 0.9004), (46, -3, 10, 0.9505), (88, 0, 3, 0.9505)],
)
def test_the_example_of_the_paper(trials, skewness, kurtosis, expected):
    """Bailey and López de Prado (2014), "A numerical example", pages 9 and 10 of the July 31, 2014 version.

    https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf
    An annualized Sharpe of 2.5 over 1,250 days, with 250 days per year and a variance of 1/2 among trials.
    """
    benchmark = expected_maximum(0.5 / 250, trials)
    if trials == 100:
        assert benchmark == pytest.approx(0.1132, abs=5e-5)
    found = probabilistic_sharpe(2.5 / sqrt(250), benchmark, 1250, skewness=skewness, kurtosis=kurtosis)
    assert found == pytest.approx(expected, abs=5e-5)


@pytest.fixture
def returns():
    return np.random.default_rng(5).normal(0.0005, 0.01, 1_000)


def test_one_trial_discounts_nothing(returns):
    found = deflated_sharpe(returns, [float(daily_sharpe(returns))])
    assert (found.benchmark, found.trials) == (0.0, 1)
    assert found.probability > 0.5  # a positive Sharpe
    assert deflated_sharpe(-returns, [0.0]).probability == pytest.approx(1 - found.probability, abs=0.01)


def test_more_trials_lower_the_probability(returns):
    own = float(daily_sharpe(returns))
    few = deflated_sharpe(returns, [own, 0.0])
    many = deflated_sharpe(returns, [own, 0.0] * 20)
    assert 0 < few.benchmark < many.benchmark
    assert deflated_sharpe(returns, [own]).probability > few.probability > many.probability
    with pytest.raises(ValueError, match="at least one trial"):
        deflated_sharpe(returns, [])


def test_a_trial_is_recorded_once(tmp_path):
    path = tmp_path / "trials.yaml"
    assert load_trials(path) == []
    assert record_trial(V0, path) == [V0]
    text = path.read_text()
    assert text.startswith(HEADER)
    assert record_trial(V0, path) == load_trials(path) == [V0]
    assert path.read_text() == text


def test_another_card_is_added_after_the_first(tmp_path):
    path = tmp_path / "trials.yaml"
    other = V0.model_copy(update={"card": "2b-orb-30"})
    record_trial(V0, path)
    assert record_trial(other, path) == load_trials(path) == [V0, other]


@pytest.mark.parametrize("change", [{"daily_sharpe": 0.1}, {"sessions": 21}, {"run": "20270101-000000"}])
def test_a_different_value_for_a_card_is_an_error_and_changes_nothing(tmp_path, change):
    path = tmp_path / "trials.yaml"
    record_trial(V0, path)
    text = path.read_text()
    with pytest.raises(ValueError, match="another result for v0-base"):
        record_trial(V0.model_copy(update=change), path)
    assert path.read_text() == text


def test_a_card_listed_twice_is_an_error(tmp_path):
    path = tmp_path / "trials.yaml"
    record_trial(V0, path)
    entry = path.read_text().removeprefix(HEADER)
    path.write_text(HEADER + entry + entry)
    with pytest.raises(ValueError, match="more than once: v0-base"):
        load_trials(path)
