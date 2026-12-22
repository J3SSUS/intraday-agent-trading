"""Variant cards: a validated YAML file with the hypothesis, the six slots and the acceptance threshold.

A card is rejected with a message that names the file and the problem: a missing field, an unknown
`impl`, a parameter of the wrong type, an `id` that does not match the file name, a `risk_pct` above
`risk.max_loss_per_trade_pct`, or `prob_scaled` sizing with no filter that provides a probability.

A card that `extends` another one lists only the slots it changes and resolves into a complete card.
The extended card and every card in `requires` are looked up in the card's own folder, `variants/`.
"""

import logging
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from trading_desk.core.config import ROOT, Trading
from trading_desk.slots import registry
from trading_desk.slots.registry import SLOT_NAMES, SlotError

log = logging.getLogger(__name__)

VARIANTS = ROOT / "variants"
CardId = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
# The trading metrics of the design (section "Metrics"): the only ones a threshold can name.
Metric = Literal["net_return", "expectancy_r", "max_drawdown", "sharpe", "win_rate"]


class CardError(ValueError):
    """A card that cannot be loaded."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class AcceptIf(_Strict):
    """The threshold a variant must beat, written before it is run. Validated here, applied in E4.1."""

    metric: Metric
    min_improvement: float = Field(gt=0, allow_inf_nan=False)
    ci: float = Field(gt=0, lt=1)


class CardFile(_Strict):
    """A card as written in its file: with `extends`, only the slots that change."""

    id: str = CardId
    hypothesis: str = Field(min_length=1, pattern=r"\S")
    extends: str | None = CardId
    slots: dict[str, Any]
    requires: tuple[str, ...] = ()
    accept_if: AcceptIf


class Card(_Strict):
    """A complete card: every slot validated, `filters` as a list."""

    id: str
    hypothesis: str
    extends: str | None
    slots: dict[str, Any]
    requires: tuple[str, ...]
    accept_if: AcceptIf


def load_card(path: Path, trading: Trading) -> Card:
    """Read and validate one card, resolving its chain of `extends` into a complete card."""
    return _resolve(Path(path), trading, chain=())


def _resolve(path: Path, trading: Trading, chain: tuple[str, ...]) -> Card:
    try:
        card = _read(path)
        chain = (*chain, card.id)
        for required in card.requires:
            _card_path(path.parent, required, "requires")
        if card.extends is None:
            slots = card.slots
        else:
            if card.extends in chain:
                raise CardError(f"extends forms a cycle: {' -> '.join((*chain, card.extends))}")
            parent = _resolve(_card_path(path.parent, card.extends, "extends"), trading, chain)
            slots = _apply(card, parent)
        return _validate(card, slots, trading)
    except (CardError, SlotError) as error:
        raise CardError(f"{path.name}: {error}") from None


def _card_path(folder: Path, card_id: str, field: str) -> Path:
    path = folder / f"{card_id}.yaml"
    if not path.is_file():
        raise CardError(f"{field}: no card {card_id!r} in {folder.name}/")
    return path


def _apply(card: CardFile, parent: Card) -> dict[str, Any]:
    """The parent's slots with the card's on top; `filters` replaces the whole list."""
    changed = [name for name in card.slots if card.slots[name] != parent.slots.get(name)]
    if len(changed) > 1:
        log.warning("%s changes %d slots against %s: %s", card.id, len(changed), parent.id, changed)
    return {**parent.slots, **card.slots}


def _read(path: Path) -> CardFile:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise CardError(f"not valid YAML: {error}") from None
    try:
        card = CardFile.model_validate(raw)
    except ValidationError as error:
        raise CardError(_problems(error)) from None
    if card.id != path.stem:
        raise CardError(f"id {card.id!r} does not match the file name {path.stem!r}")
    return card


def _validate(card: CardFile, slots: dict[str, Any], trading: Trading) -> Card:
    slots = _check_slots(slots, trading)
    return Card(**card.model_dump(exclude={"slots", "accept_if"}), slots=slots, accept_if=card.accept_if)


def _check_slots(slots: dict[str, Any], trading: Trading) -> dict[str, Any]:
    unknown = sorted(set(slots) - set(SLOT_NAMES))
    missing = [name for name in SLOT_NAMES if name not in slots]
    if unknown:
        raise CardError(f"unknown slots {unknown}, the slots are {list(SLOT_NAMES)}")
    if missing:
        raise CardError(f"missing slots {missing}")
    if not isinstance(slots["filters"], list):
        raise CardError(f"filters must be a list, got {slots['filters']!r}")
    for name in SLOT_NAMES:
        for spec in slots[name] if name == "filters" else [slots[name]]:
            registry.validate(name, spec)
    _check_probability(slots)
    risk_pct = registry.validate("sizing", slots["sizing"]).model_dump().get("risk_pct")
    limit = trading.risk.max_loss_per_trade_pct
    if risk_pct is not None and risk_pct > limit:
        raise CardError(f"sizing risk_pct {risk_pct} is above risk.max_loss_per_trade_pct {limit}")
    return {name: slots[name] for name in SLOT_NAMES}


def _check_probability(slots: dict[str, Any]) -> None:
    """The first lock on 6B: `prob_scaled` sizing needs a filter that provides a probability.

    The second lock, in the chain, lets only the filters set the probability a sizing receives.
    """
    sizing = registry.implementation("sizing", slots["sizing"]["impl"])
    if sizing.kind == "prob_scaled" and not any(map(registry.provides_probability, slots["filters"])):
        raise CardError(
            f"sizing {slots['sizing']['impl']} is prob_scaled and needs a filter that provides a probability"
        )


def _problems(error: ValidationError) -> str:
    return "; ".join(f"{'.'.join(map(str, e['loc'])) or 'card'}: {e['msg']}" for e in error.errors())
