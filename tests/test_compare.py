"""What stops the compare command before its backtest, and what it says."""

import shutil
import subprocess

import pytest
from test_engine_command import CARD, END, START, TRADING, backtest, root  # noqa: F401 (root is a fixture)
from test_market_view import DAYS

from trading_desk.data.history import LockedPeriodError
from trading_desk.data.runs import load_run
from trading_desk.eval.compare import CompareError, check
from trading_desk.eval.trials import record_trial, trial_of

VARIANT = """\
id: v-test
hypothesis: "A test."
extends: v0-base
slots:
  signal: {impl: orb, minutes: 30, max_entries_per_day: 1}
accept_if: {metric: expectancy_r, min_improvement: 0.05, ci: 0.90}
"""


def git(folder, *args):
    subprocess.run(
        ["git", "-c", "user.name=test", "-c", "user.email=test@example.com", *args],
        cwd=folder, check=True, capture_output=True,
    )  # fmt: skip


def commit(folder):
    git(folder, "add", ".")
    git(folder, "-c", "commit.gpgsign=false", "commit", "--no-verify", "-m", "cards")


@pytest.fixture(scope="module")
def stored(root, tmp_path_factory):  # noqa: F811
    """V0's run over the whole development period of the test."""
    runs = tmp_path_factory.mktemp("runs")
    folder, _, _ = backtest(root, runs, 0)
    return runs, folder


@pytest.fixture
def places(root, stored, tmp_path):  # noqa: F811
    """A repository of its own with V0's card and a variant, both committed, and V0's trial."""
    cards = tmp_path / "variants"
    cards.mkdir()
    shutil.copy(CARD, cards)
    (cards / "v-test.yaml").write_text(VARIANT)
    git(cards, "init")
    commit(cards)
    runs, folder = stored
    trials = tmp_path / "trials.yaml"
    record_trial(trial_of(load_run(folder, TRADING.history), DAYS[60:68]), trials)
    return {"card": cards / "v-test.yaml", "root": root, "runs": runs, "trials": trials}


def checked(places, trading=TRADING):
    places = dict(places)
    return check(places.pop("card"), trading, **places)


def test_a_committed_card_gets_the_run_of_v0_and_the_whole_period(places, stored):
    found = checked(places)
    assert found.card.id == "v-test" and found.card.slots["signal"]["minutes"] == 30
    assert found.base.folder == stored[1] and found.base.card["id"] == "v0-base"
    assert found.sessions == DAYS[60:68]
    assert (found.base.start, found.base.end) == (START, END)


def test_a_card_that_is_not_committed_is_refused(places):
    new = places["card"].with_name("v-new.yaml")
    new.write_text(VARIANT.replace("v-test", "v-new"))
    with pytest.raises(CompareError, match="v-new.yaml is not committed"):
        checked(places | {"card": new})
    git(new.parent, "add", ".")  # staged is not committed
    with pytest.raises(CompareError, match="v-new.yaml is not committed"):
        checked(places | {"card": new})
    commit(new.parent)
    assert checked(places | {"card": new}).card.id == "v-new"


@pytest.mark.parametrize("staged", [False, True])
def test_a_card_with_uncommitted_changes_is_refused(places, staged):
    places["card"].write_text(VARIANT.replace("A test.", "Another hypothesis."))
    if staged:
        git(places["card"].parent, "add", ".")
    with pytest.raises(CompareError, match="v-test.yaml has uncommitted changes"):
        checked(places)


def test_a_card_outside_git_is_refused(places, tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    shutil.rmtree(places["card"].parent / ".git")
    with pytest.raises(CompareError, match="not committed"):
        checked(places)


def test_v0_is_not_compared_with_itself(places):
    with pytest.raises(CompareError, match="v0-base is the base"):
        checked(places | {"card": places["card"].with_name("v0-base.yaml")})


def test_another_metric_is_refused(places):
    places["card"].write_text(VARIANT.replace("metric: expectancy_r", "metric: sharpe"))
    commit(places["card"].parent)
    with pytest.raises(CompareError, match="accept_if uses sharpe"):
        checked(places)


def test_v0_must_have_a_trial_and_its_folder(places, tmp_path):
    with pytest.raises(CompareError, match="no run of v0-base"):
        checked(places | {"trials": tmp_path / "none.yaml"})
    with pytest.raises(CompareError, match="run of v0-base in trials.yaml is missing"):
        checked(places | {"runs": tmp_path / "none"})


def test_v0_must_cover_the_same_sessions(places, root, tmp_path):  # noqa: F811
    folder, _, _ = backtest(root, tmp_path / "short", 0, end=DAYS[66])
    with pytest.raises(CompareError, match=f"covers other sessions: {START} to {DAYS[66]}"):
        checked(places | {"runs": folder.parent.parent})
    text = places["trials"].read_text()
    places["trials"].write_text(text.replace("sessions: 8", "sessions: 7"))
    with pytest.raises(CompareError, match="covers other sessions"):
        checked(places)


def test_a_run_of_v0_in_the_locked_period_is_refused(places):
    history = TRADING.history.model_copy(update={"locked_from": DAYS[67]})
    with pytest.raises(LockedPeriodError):
        checked(places, TRADING.model_copy(update={"history": history}))
