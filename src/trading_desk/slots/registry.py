"""Maps each `impl` name of a card to its class, and validates its parameters.

Each implementation has a `Params` model and is built with its validated parameters and the trading
settings. Filters also declare whether they provide a probability (`provides_probability`).
"""

from collections.abc import Mapping
from typing import Any, Literal, get_args

from pydantic import ValidationError

from trading_desk.core.config import Trading
from trading_desk.slots.base import SlotParams
from trading_desk.slots.context.none import NoContext
from trading_desk.slots.exit.fixed_r import FixedR
from trading_desk.slots.selection.fixed_list import FixedList
from trading_desk.slots.selection.in_play import InPlay
from trading_desk.slots.signal.level_breakout import LevelBreakout
from trading_desk.slots.signal.orb import Orb
from trading_desk.slots.signal.vwap_pullback import VwapPullback
from trading_desk.slots.sizing.fixed_risk import FixedRisk

SlotName = Literal["selection", "signal", "context", "exit", "filters", "sizing"]
SLOT_NAMES: tuple[SlotName, ...] = get_args(SlotName)

IMPLEMENTATIONS: dict[SlotName, dict[str, type]] = {
    "selection": {"fixed_list": FixedList, "in_play": InPlay},
    "signal": {"orb": Orb, "vwap_pullback": VwapPullback, "level_breakout": LevelBreakout},
    "context": {"none": NoContext},
    "exit": {"fixed_r": FixedR},
    "filters": {},
    "sizing": {"fixed_risk": FixedRisk},
}


class SlotError(ValueError):
    """A slot of a card that names an unknown implementation or has wrong parameters."""


def implementation(slot: SlotName, impl: str) -> type:
    known = IMPLEMENTATIONS[slot]
    if impl not in known:
        raise SlotError(f"{slot}: unknown impl {impl!r}, choose one of {sorted(known)}")
    return known[impl]


def validate(slot: SlotName, spec: Mapping[str, Any]) -> SlotParams:
    """The parameters of one slot (`{impl: ..., ...}`), validated by its implementation."""
    if not isinstance(spec, Mapping) or not isinstance(spec.get("impl"), str):
        raise SlotError(f"{slot}: expected a mapping with an 'impl' name, got {spec!r}")
    params = {key: value for key, value in spec.items() if key != "impl"}
    cls = implementation(slot, spec["impl"])
    try:
        return cls.Params.model_validate(params)
    except ValidationError as error:
        problems = "; ".join(
            f"{'.'.join(map(str, e['loc'])) or 'parameters'}: {e['msg']}" for e in error.errors()
        )
        raise SlotError(f"{slot} {spec['impl']}: {problems}") from None


def build(slot: SlotName, spec: Mapping[str, Any], trading: Trading) -> Any:
    """An instance of the implementation named in `spec`, with its validated parameters."""
    params = validate(slot, spec)
    return implementation(slot, spec["impl"])(params, trading)


def provides_probability(spec: Mapping[str, Any]) -> bool:
    """Whether the filter named in `spec` gives a probability."""
    return bool(implementation("filters", spec["impl"]).provides_probability)
