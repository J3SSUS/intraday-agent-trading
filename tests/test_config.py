import copy
from datetime import date, time

import pytest
import yaml
from pydantic import ValidationError

from trading_desk.core.config import (
    LLM,
    ROOT,
    Keys,
    Risk,
    Trading,
    load_bad_sessions,
    load_in_play_skip,
    load_keys,
    load_settings,
)

KEY_NAMES = [name.upper() for name in Keys.model_fields]


@pytest.fixture
def trading():
    return yaml.safe_load((ROOT / "config/trading.yaml").read_text())


@pytest.fixture
def llm():
    return yaml.safe_load((ROOT / "config/llm.yaml").read_text())


@pytest.fixture
def no_keys(monkeypatch):
    for name in KEY_NAMES:
        monkeypatch.delenv(name, raising=False)


def test_the_repo_config_matches_the_design():
    s = load_settings()
    assert len(s.trading.universe.base) == 10
    assert s.trading.market.last_entry == time(15, 30)
    assert s.trading.market.flat_by == time(15, 55)
    assert s.trading.risk == Risk(
        max_loss_per_trade_pct=0.5, max_daily_loss_pct=2.0, max_open_positions=3, max_position_pct=25.0
    )
    assert s.trading.account.initial_equity == 100_000
    assert s.trading.history.start == date(2016, 7, 1)
    assert s.trading.history.locked_from == date(2026, 6, 1)
    assert s.llm.daily_cap_usd == 0.20
    assert s.llm.monthly_cap_usd == 10


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("max_loss_per_trade_pct", 0.51),
        ("max_daily_loss_pct", 2.1),
        ("max_open_positions", 4),
        ("max_position_pct", 26),
        ("max_loss_per_trade_pct", 0),
        ("max_loss_per_trade_pct", float("nan")),
    ],
)
def test_risk_limits_cannot_be_loosened(trading, name, value):
    trading["risk"][name] = value
    with pytest.raises(ValidationError, match=name):
        Trading.model_validate(trading)


def test_risk_limits_can_be_tightened(trading):
    trading["risk"]["max_loss_per_trade_pct"] = 0.25
    assert Trading.model_validate(trading).risk.max_loss_per_trade_pct == 0.25


@pytest.mark.parametrize(
    ("section", "change"),
    [
        ("risk", {"max_daily_los_pct": 1}),
        ("market", {"last_entry": "15:45"}),
        ("market", {"flat_by": "15:59"}),
        ("market", {"flat_by": "15:00"}),
        ("market", {"timezone": "America/New_Yrok"}),
        ("universe", {"base": ["AAPL", "AAPL"]}),
        ("universe", {"base": ["aapl"]}),
        ("universe", {"base": []}),
        ("history", {"locked_from": date(2026, 6, 2)}),
        ("history", {"locked_from": date(2016, 7, 1)}),
    ],
)
def test_bad_settings_are_rejected(trading, section, change):
    trading[section].update(change)
    with pytest.raises((ValidationError, KeyError)):
        Trading.model_validate(trading)


@pytest.mark.parametrize("value", [-1, 0, float("nan"), float("inf"), "a lot"])
def test_initial_equity_must_be_a_positive_amount(trading, value):
    trading["account"]["initial_equity"] = value
    with pytest.raises(ValidationError, match="initial_equity"):
        Trading.model_validate(trading)


def test_initial_equity_is_required(trading):
    del trading["account"]["initial_equity"]
    with pytest.raises(ValidationError, match="initial_equity"):
        Trading.model_validate(trading)
    del trading["account"]
    with pytest.raises(ValidationError, match="account"):
        Trading.model_validate(trading)


def test_settings_are_immutable():
    with pytest.raises(ValidationError):
        load_settings().trading.risk.max_open_positions = 1


def test_switching_provider_takes_one_line(llm):
    switched = copy.deepcopy(llm)
    switched["provider"] = "anthropic"
    assert LLM.model_validate(llm).get("fast").model.startswith("gpt-")
    assert LLM.model_validate(switched).get("fast").model.startswith("claude-")


def test_the_selected_provider_needs_both_tiers(llm):
    del llm["models"]["openai"]["strong"]
    with pytest.raises(ValidationError, match="strong"):
        LLM.model_validate(llm)


def test_cost_uses_prices_per_million_tokens(llm):
    fast = LLM.model_validate(llm).get("fast")
    assert fast.cost(1_000_000, 0) == pytest.approx(fast.input)
    assert fast.cost(488, 128) == pytest.approx(0.0001128)


def test_keys_come_from_the_file_and_the_environment_wins(tmp_path, monkeypatch, no_keys):
    env = tmp_path / ".env"
    env.write_text("OPENAI_API_KEY=from-file\nFRED_API_KEY=from-file\nANTHROPIC_API_KEY=\n")
    monkeypatch.setenv("FRED_API_KEY", "from-environment")
    keys = load_keys(env)
    assert keys.require("openai_api_key") == "from-file"
    assert keys.require("fred_api_key") == "from-environment"
    assert keys.anthropic_api_key is None


def test_a_missing_key_names_the_variable(tmp_path, no_keys):
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        load_keys(tmp_path / ".env").require("openai_api_key")


def test_keys_are_never_printed(tmp_path, no_keys):
    env = tmp_path / ".env"
    env.write_text("OPENAI_API_KEY=very-secret\n")
    keys = load_keys(env)
    assert "very-secret" not in f"{keys} {keys!r} {keys.model_dump_json()}"


def write_bad_sessions(root, text):
    (root / "config").mkdir(exist_ok=True)
    (root / "config" / "bad_sessions.yaml").write_text(text)
    return root


@pytest.mark.parametrize("day", [date(2021, 10, 25), date(2023, 1, 24)])
def test_the_reviewed_bad_sessions(day):
    bad = load_bad_sessions()
    assert {symbol for symbol, session in bad if session == day} == {"BA", "JNJ", "JPM", "WMT", "XOM"}
    assert ("AAPL", day) not in bad


def test_an_empty_list_of_bad_sessions_is_allowed(tmp_path):
    assert load_bad_sessions(write_bad_sessions(tmp_path, "[]")) == frozenset()


@pytest.mark.parametrize(
    ("text", "error"),
    [
        ("- {session: 2021-10-25, symbols: [BA]}", "reason"),
        ("- {session: 2021-10-25, symbols: [BA], reason: ''}", "reason"),
        ("- {session: 2021-13-45, symbols: [BA], reason: x}", "session|month"),
        ("- {session: 2021-10-24, symbols: [BA], reason: x}", "not a weekday"),
        ("- {session: 2021-10-25, symbols: [], reason: x}", "symbols"),
        ("- {session: 2021-10-25, symbols: [ba], reason: x}", "invalid symbols"),
        ("- {session: 2021-10-25, symbols: [BA, BA], reason: x}", "duplicated symbols"),
        ("- {session: 2021-10-25, symbol: BA, reason: x}", "symbol"),
        ("", "tuple"),
        (
            "- {session: 2021-10-25, symbols: [BA], reason: x}\n"
            "- {session: 2021-10-25, symbols: [BA, XOM], reason: y}",
            "more than once.*BA 2021-10-25",
        ),
    ],
)
def test_malformed_bad_sessions_are_rejected(tmp_path, text, error):
    with pytest.raises(ValueError, match=error):
        load_bad_sessions(write_bad_sessions(tmp_path, text))


def test_a_missing_bad_sessions_file_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_bad_sessions(tmp_path)


def write_in_play_skip(root, text):
    (root / "config").mkdir(exist_ok=True)
    (root / "config" / "in_play_skip.yaml").write_text(text)
    return root


def test_the_sessions_that_1b_skips():
    assert load_in_play_skip() == {date(2021, 10, 25), date(2023, 1, 24)}


def test_the_unusable_sessions_of_v0_do_not_change():
    symbols = ("BA", "JNJ", "JPM", "WMT", "XOM")
    days = (date(2021, 10, 25), date(2023, 1, 24))
    assert load_bad_sessions() == {(symbol, day) for symbol in symbols for day in days}


def test_an_empty_list_of_skipped_sessions_is_allowed(tmp_path):
    assert load_in_play_skip(write_in_play_skip(tmp_path, "[]")) == frozenset()


@pytest.mark.parametrize(
    ("text", "error"),
    [
        ("- {session: 2021-10-25}", "reason"),
        ("- {session: 2021-10-25, reason: ''}", "reason"),
        ("- {session: 2021-10-24, reason: x}", "not a weekday"),
        ("- {session: 2021-10-25, symbols: [BA], reason: x}", "symbols"),
        ("", "tuple"),
        (
            "- {session: 2021-10-25, reason: x}\n- {session: 2021-10-25, reason: y}",
            "more than once.*2021-10-25",
        ),
    ],
)
def test_malformed_skipped_sessions_are_rejected(tmp_path, text, error):
    with pytest.raises(ValueError, match=error):
        load_in_play_skip(write_in_play_skip(tmp_path, text))


def test_a_missing_file_of_skipped_sessions_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_in_play_skip(tmp_path)
