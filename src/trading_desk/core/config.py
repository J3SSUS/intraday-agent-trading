"""Settings from config/*.yaml and keys from .env, validated on load."""

import os
import re
from datetime import date, time
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

import yaml
from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator

ROOT = Path(__file__).resolve().parents[3]


class _Strict(BaseModel):
    """Immutable, and a misspelled setting is an error instead of being ignored.

    Input values are left out of error messages, so a bad key never ends up in a log.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


class Universe(_Strict):
    base: tuple[str, ...] = Field(min_length=1)

    @field_validator("base")
    @classmethod
    def _valid_symbols(cls, symbols: tuple[str, ...]) -> tuple[str, ...]:
        # YAML 1.1 reads an unquoted ON as a boolean, which pydantic already rejects as a string.
        bad = [s for s in symbols if not re.fullmatch(r"[A-Z]{1,5}(\.[A-Z])?", s)]
        if bad:
            raise ValueError(f"invalid symbols: {bad}")
        if len(set(symbols)) != len(symbols):
            raise ValueError("duplicated symbols")
        return symbols


class Market(_Strict):
    timezone: str
    bar_minutes: Literal[5]
    last_entry: time
    flat_by: time
    short_session_flat_minutes_before_close: int = Field(ge=5)

    @field_validator("timezone")
    @classmethod
    def _known_timezone(cls, name: str) -> str:
        ZoneInfo(name)
        return name

    @model_validator(mode="after")
    def _times_in_order(self) -> "Market":
        if not time(9, 30) < self.last_entry <= time(15, 30):
            raise ValueError("last_entry must be after 09:30 and no later than 15:30")
        if not self.last_entry < self.flat_by <= time(15, 55):
            raise ValueError("flat_by must be after last_entry and no later than 15:55")
        # On an early close, the last entry keeps its distance to the close (core/session.py).
        entry_minutes = 16 * 60 - (self.last_entry.hour * 60 + self.last_entry.minute)
        if self.short_session_flat_minutes_before_close >= entry_minutes:
            raise ValueError("short_session_flat_minutes_before_close must leave flat_by after last_entry")
        return self


class Costs(_Strict):
    slippage_pct_per_side: float = Field(ge=0, le=1)
    commission: float = Field(ge=0)


class Risk(_Strict):
    """The upper bounds are the design's limits: a config file can only tighten them."""

    max_loss_per_trade_pct: float = Field(gt=0, le=0.5)
    max_daily_loss_pct: float = Field(gt=0, le=2.0)
    max_open_positions: int = Field(ge=1, le=3)
    max_position_pct: float = Field(gt=0, le=25.0)


class History(_Strict):
    """The locked period can start earlier, never later: that would release locked data."""

    start: date
    locked_from: date = Field(le=date(2026, 6, 1))

    @model_validator(mode="after")
    def _dates_in_order(self) -> "History":
        if self.start >= self.locked_from:
            raise ValueError("history.start must be before locked_from")
        return self


class Trading(_Strict):
    universe: Universe
    market: Market
    costs: Costs
    risk: Risk
    history: History


Provider = Literal["openai", "anthropic"]
Tier = Literal["fast", "strong"]


class LLMModel(_Strict):
    model: str = Field(min_length=1)
    input: float = Field(gt=0, description="US$ per million input tokens")
    output: float = Field(gt=0, description="US$ per million output tokens")
    options: dict[str, Any] = {}

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.input + output_tokens * self.output) / 1_000_000


class LLM(_Strict):
    provider: Provider
    models: dict[Provider, dict[Tier, LLMModel]]
    daily_cap_usd: float = Field(gt=0)
    monthly_cap_usd: float = Field(gt=0)

    @model_validator(mode="after")
    def _provider_has_both_tiers(self) -> "LLM":
        missing = {"fast", "strong"} - set(self.models.get(self.provider, {}))
        if missing:
            raise ValueError(f"{self.provider} has no model for: {sorted(missing)}")
        return self

    def get(self, tier: Tier) -> LLMModel:
        return self.models[self.provider][tier]


class Keys(_Strict):
    """API keys. Printing this object shows asterisks, never the values."""

    alpaca_api_key: SecretStr | None = None
    alpaca_secret_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    fred_api_key: SecretStr | None = None

    def require(self, name: str) -> str:
        """Return a key, or fail with the name of the variable to fill in."""
        value = getattr(self, name)
        if value is None:
            raise RuntimeError(f"{name.upper()} is missing: add it to .env (see .env.example)")
        return value.get_secret_value()


class Settings(_Strict):
    trading: Trading
    llm: LLM
    keys: Keys


def _read_yaml(path: Path) -> Any:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_keys(env_file: Path) -> Keys:
    """Read keys from .env. Real environment variables win; empty values count as missing."""
    values = {**dotenv_values(env_file), **os.environ}
    found = {name: (values.get(name.upper()) or "").strip() for name in Keys.model_fields}
    return Keys(**{name: value for name, value in found.items() if value})


def load_settings(root: Path = ROOT) -> Settings:
    return Settings(
        trading=Trading.model_validate(_read_yaml(root / "config" / "trading.yaml")),
        llm=LLM.model_validate(_read_yaml(root / "config" / "llm.yaml")),
        keys=load_keys(root / ".env"),
    )
