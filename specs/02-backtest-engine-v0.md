# SPEC 02 — Backtest engine and base V0: slots, cards and simulator

> **Status:** Implemented
> **Depends on:** SPEC 01 (clock, session times, market view and risk engine)
> **Backlog:** E3, tasks E3.3, E3.4, E3.6 and E3.7
> **Date:** 2026-12-20
> **Objective:** Run the base variant V0 end to end in backtest mode, from a validated YAML card through the six slots, the risk engine and a simulator that uses 1-min bars to settle stop-or-target, and save every trade and decision of the run.

Paths such as `engine/card.py` are relative to `src/trading_desk/`, except `variants/`, `config/` and `runs/`.

## Scope

**In:**

- **Slot interfaces** (`slots/base.py`): one interface per slot, and the types each one returns.
  - Selection returns the symbols to watch that day.
  - Signal returns an entry and its reference stop.
  - Context returns allow or veto per symbol.
  - Exit returns a stop and a target.
  - Each filter returns pass or fail and an optional probability.
  - Sizing returns a number of shares.
  - Slots receive only a `MarketView`, never bars, files or the clock directly.
- **A registry of implementations** (`slots/registry.py`): it maps each `impl` name of a card to its class and validates its parameters. Each filter declares whether it provides a probability (`provides_probability`).
- **The V0 implementations**, one folder per slot as in the design: `fixed_list` (1A), `orb` (2A, 15 min, a close above the range, at most one entry per stock per day), `none` (3A), `fixed_r` (4A, reference stop and 2R target), an empty filter list (5A) and `fixed_risk` (6A, 0.5%).
- **YAML cards** (`engine/card.py`): a validated loader for `id`, `hypothesis`, `extends`, `slots`, `filters`, `requires` and `accept_if`.
  - `extends` takes the other card's slots and applies only the changed ones. The result is a complete card.
  - The loader warns when a card changes more than one slot against the card it extends.
  - Every card listed in `requires` must exist in `variants/`.
  - `prob_scaled` sizing is rejected unless at least one filter provides a probability.
- **`variants/v0-base.yaml`:** the base card.
- **The slot chain** (`engine/chain.py`): at the close of each 5-min bar, it runs the slots in order and builds the `EntryProposal`.
  - The probability in the proposal comes only from the filters, and is the lowest one if several provide it. Sizing cannot set it.
  - When there are more signals than free positions, the highest `rel_volume` goes first, then alphabetical order. This is a rule of the engine, the same for every variant.
- **The simulator** (`execution/simulator.py`):
  - **Entry:** at the open of the next bar, with 0.02% slippage per side. If that open is already below the stop or above the target, the entry is cancelled and recorded with its reason.
  - **Stop and target:** checked inside each bar, including the entry bar. If a 5-min bar touches both, the 1-min bars of that bar say which came first. If there are no 1-min bars, or a single 1-min bar touches both, the stop is assumed.
  - **A gap through the stop:** the exit is at the worse of the stop and the bar's open, less slippage.
  - **Forced close:** at the close of the 15:50 bar, or of the 12:50 bar on 13:00 closes, less slippage.
  - **Daily loss:** checked at each bar close with closing prices. When it is reached, everything closes at the next open.
  - The 1-min bars never change a signal, and the simulator reads a bar only once the clock has passed its end.
- **The backtest loop** (`engine/backtest.py`): it moves the clock bar by bar, keeps the account (equity carried from day to day), asks the risk engine before every entry and every close, and feeds the simulator.
- **The command** `uv run python -m trading_desk.engine backtest variants/v0-base.yaml`, with optional `--start` and `--end`, by default the whole development period. It prints the run folder, the number of trades and the time taken.
- **The run folder** `runs/<card-id>/<date-time>/`, in `.gitignore`, with `trades.parquet`, `decisions.parquet`, the resolved `card.yaml` and `run.json`.
- **Tests:** each slot, the card loader, the chain's ordering and the 6B guard, the simulator's fills with handmade bars, and a short run of V0 end to end.

**Out of scope (for future specs):**

- Random entries, buy-and-hold SPY, metrics, MLflow and the stage 0 report (E3.8 to E3.11): spec 03.
- Applying `accept_if` and comparing a card against the champion (E4.1). This spec only validates the field.
- Every other variant, including re-entering the same stock on the same day. That one would be its own variant with a hypothesis.
- Real probability filters (5B, 5C, 5D) and the 6B sizing formula (E5, E9.4). The 6B guard is tested with a fake filter.
- Trailing stops (4C), replay and live modes, and orders to Alpaca (E6).
- Any download, or changes to the stored data, `load_bars`, `MarketView` or `RiskEngine`.

## Data model

### The base card

```yaml
# variants/v0-base.yaml
id: v0-base
hypothesis: "Baseline: 15-min opening range breakout on the 10 fixed stocks, 2R target, 0.5% risk."
extends: null
slots:
  selection: {impl: fixed_list}              # the stocks of universe.base in config/trading.yaml
  signal:    {impl: orb, minutes: 15, max_entries_per_day: 1}
  context:   {impl: none}
  exit:      {impl: fixed_r, stop: reference, target_r: 2.0}
  filters:   []                              # every filter must pass
  sizing:    {impl: fixed_risk, risk_pct: 0.5}
requires: []
accept_if: {metric: expectancy_r, min_improvement: 0.05, ci: 0.90}   # validated, applied in E4.1
```

A card that extends another one lists only what changes:

```yaml
id: v-4b-atr-exit
extends: v0-base
hypothesis: "..."
slots:
  exit: {impl: atr, ...}
```

Card rules:

- `id` matches the file name, and `hypothesis` is required.
- `filters` replaces the whole list of the extended card. It is not merged.
- `risk_pct` above `risk.max_loss_per_trade_pct` is rejected on load.
- A chain of `extends` is resolved in order, and a cycle is an error.

### Slot outputs

```python
@dataclass(frozen=True)
class SignalOut:
    symbol: str
    reference_price: float            # close of the signal bar, split-adjusted
    reference_stop: float             # for orb: the middle of the range

@dataclass(frozen=True)
class ContextOut:
    allow: bool
    reason: str

@dataclass(frozen=True)
class ExitOut:
    stop: float
    target: float

@dataclass(frozen=True)
class FilterOut:
    passed: bool
    probability: float | None         # only from filters with provides_probability
    reason: str
```

### Slot interfaces

```python
class Selection(Protocol):
    def symbols(self, view: MarketView) -> tuple[str, ...]: ...

class Signal(Protocol):
    def check(self, view: MarketView, symbol: str) -> SignalOut | None: ...

class Context(Protocol):
    def check(self, view: MarketView, symbol: str) -> ContextOut: ...

class Exit(Protocol):
    def levels(self, view: MarketView, signal: SignalOut) -> ExitOut: ...

class Filter(Protocol):
    provides_probability: ClassVar[bool]
    def check(self, view: MarketView, signal: SignalOut, exit: ExitOut) -> FilterOut: ...

class Sizing(Protocol):
    kind: ClassVar[Literal["fixed_risk", "prob_scaled"]]
    def shares(self, view: MarketView, signal: SignalOut, exit: ExitOut,
               equity: float, probability: float | None) -> int: ...
```

- Slots keep no state between bars. The chain counts each stock's entries for the day.
- Sizing receives the probability but does not return it. The chain writes it into `EntryProposal.probability`.

### Run folder

`runs/<card-id>/<YYYYMMDD-HHMMSS>/`:

| File | Content |
|---|---|
| `card.yaml` | The resolved card, with every slot |
| `run.json` | Start and end dates, git commit, initial equity and time taken |
| `trades.parquet` | One row per filled entry |
| `decisions.parquet` | One row per signal, including vetoed, filtered, rejected and cancelled ones |

`trades.parquet`:

| Column | Meaning |
|---|---|
| `session`, `symbol` | |
| `signal_time`, `entry_time`, `exit_time` | New York time |
| `entry_price`, `exit_price`, `stop`, `target` | Split-adjusted, slippage included in the fills |
| `split_factor` | Price × `split_factor` is the price that traded |
| `shares` | |
| `exit_reason` | `stop`, `target`, `flat_by` or `daily_loss` |
| `resolved_by` | `5min`, `1min` or `assumed_stop`, when one bar touched both |
| `planned_risk`, `actual_risk` | US$. The actual one uses the real fill |
| `pnl` | US$, net of slippage |
| `r_multiple` | `pnl / actual_risk` |

`decisions.parquet`:

| Column | Meaning |
|---|---|
| `time`, `session`, `symbol`, `rank` | `rank` is the place in the day's queue by `rel_volume` |
| `rel_volume`, `reference_price`, `reference_stop` | |
| `context_allow`, `context_reason` | |
| `stop`, `target` | |
| `filters` | A list of the name, the result and the probability of each filter |
| `probability` | The one passed to the risk engine |
| `requested_shares`, `risk_outcome`, `shares`, `risk_reasons` | From `RiskDecision` |
| `status` | `filled`, `vetoed`, `filtered`, `rejected`, `cancelled_gap` or `cancelled_close_all` |

### Conventions

- **Initial equity:** a new key, `account.initial_equity: 100000`, in `config/trading.yaml`. Equity is carried from day to day.
- **Prices** are split-adjusted, as returned by `load_bars`. Money (P&L, risk, equity) is in real US$.
- **The signal fires only on the first close above the range of the day.** If that signal does not become an entry (vetoed, filtered, rejected or cancelled), there is no other chance that day.

## Implementation plan

Each step is one commit, includes its tests, and leaves `uv run pytest` and `uv run ruff check .` passing.

**Before the code**

1. Write the rules of this spec in `DECISIONS.md`, as the project's rules require:
   - the signal queue by `rel_volume`;
   - one entry per stock per day, on the first close above the range;
   - cancelling an entry that opens past its stop or target;
   - the exit at the worse of the stop and the open on a gap;
   - equity carried from day to day;
   - the two locks on 6B's probability.

**Slots**

2. `slots/base.py`: the output types and the six interfaces. Add `account.initial_equity` to `config/trading.yaml` and its loader in `core/config.py`. Tests: an error on a missing or negative value.
3. `slots/registry.py` and the simple V0 slots: `fixed_list`, `none`, `fixed_r` and `fixed_risk`. Tests: `fixed_r` puts the target at 2R above the reference price, and `fixed_risk` gives the right shares with slippage on both sides.
4. The `orb` signal. Tests with handmade bars:
   - nothing before 09:45, or when `or15_high` is `None`;
   - it fires on the first close above the range;
   - it does not fire again later that day, even after a close below and a new close above;
   - the reference stop is the middle of the range.

**Cards**

5. `engine/card.py` and `variants/v0-base.yaml`: load and validate a card. Tests:
   - `v0-base` loads;
   - a missing `hypothesis`, an unknown `impl`, a wrong parameter, an `id` that does not match the file name, and `risk_pct` above the limit are rejected.
6. `extends` and `requires`. Tests:
   - a card that extends `v0-base` resolves to six slots;
   - `filters` replaces the list;
   - a cycle is an error, as is a missing card in `requires`;
   - changing two slots logs a warning.
7. The first lock on 6B. Tests with a fake filter: `prob_scaled` without a filter that provides a probability is rejected, and with one it loads.

**Chain**

8. `engine/chain.py`: at a bar close, run the slots for every symbol and return the proposals in queue order. Tests:
   - the queue follows `rel_volume`, then alphabetical order;
   - a veto or a failed filter stops the chain and is recorded;
   - the probability is the lowest of the filters', and sizing cannot set it (the second lock).

**Simulator**

9. `execution/simulator.py`: entry at the next open with slippage, and cancellation when that open is past the stop or the target. Tests with handmade bars.
10. Stop and target inside 5-min bars, including the entry bar, and the exit on a gap through the stop. Tests: a stop, a target, and a gap that opens below the stop.
11. Resolving a 5-min bar that touched both with 1-min bars, read by month through `load_bars`. Tests:
    - the 1-min bars put the target first;
    - they put the stop first;
    - a single 1-min bar touches both;
    - the 1-min bars are missing.
    The last two assume the stop.
12. Forced close at the close of the 15:50 bar (12:50 on 13:00 closes), and the close of everything at the next open after the daily loss limit. Tests: a normal day, a short session and a day that reaches 2%.

**Backtest**

13. `engine/backtest.py`: the loop. It moves the clock bar by bar, keeps the account, asks `RiskEngine` before every entry and every close, and passes approved entries to the simulator. Test: a run of a few handmade days that checks the account, the three-position limit and the end of every day with no position open.
14. The run folder: `card.yaml`, `run.json`, `trades.parquet` and `decisions.parquet`, and `runs/` added to `.gitignore`. Test: the columns of the data model, and one decision row for every signal.
15. `engine/__main__.py`: the `backtest` command with `--start` and `--end`. Test: a short run on stored data, which is repeated and gives identical trades.

**Close**

16. Run V0 over the whole development period, with no downloads. Record in `DECISIONS.md`:
    - the time taken;
    - the number of signals and trades;
    - the count per `status` and per `exit_reason`;
    - how often the 1-min bars settled a bar, and how often the stop was assumed.
    No returns or other metrics: those are spec 03.
17. Update the card example in `docs/technical-design.md` (`extends`, `max_entries_per_day`), and tick E3.3, E3.4, E3.6 and E3.7 in the local task list if their "done when" is met.

## Acceptance criteria

**Slots**

- [ ] No slot imports `load_bars`, DuckDB, Parquet or the clock: it reads data only through `MarketView`. A test checks the imports of `slots/`.
- [ ] `orb` gives no signal before 09:45 or when `or15_high` is `None`.
- [ ] `orb` fires on the first 5-min close above `or15_high` and never again that day for that stock.
- [ ] `orb`'s reference stop is the middle of the 15-min range.
- [ ] `fixed_r` puts the stop at the reference stop and the target at 2R above the reference price.

**Cards**

- [ ] `variants/v0-base.yaml` loads and resolves to six slots.
- [ ] A card without `hypothesis`, with an unknown `impl`, with a parameter of the wrong type, or whose `id` does not match its file name is rejected with a message that names the problem.
- [ ] `risk_pct` above `risk.max_loss_per_trade_pct` is rejected on load.
- [ ] A card with `extends: v0-base` and only `exit` resolves to the base's other five slots and its own exit.
- [ ] A cycle in `extends`, or a card in `requires` that does not exist in `variants/`, is an error.
- [ ] A card that changes two slots against the card it extends logs a warning.

**The 6B probability**

- [ ] A card with `prob_scaled` sizing and no filter that provides a probability is rejected on load.
- [ ] The `EntryProposal` probability is the lowest one among the filters, and a sizing slot that tries to set one cannot change it.

**Chain**

- [ ] With four signals on the same bar and two free positions, the two with the highest `rel_volume` go to the risk engine first. Ties go in alphabetical order.
- [ ] Every signal has exactly one row in `decisions.parquet`, whatever its `status`.
- [ ] A signal that does not become an entry does not fire again that day.

**Simulator**

- [ ] The entry is at the open of the bar after the signal, plus 0.02%.
- [ ] An entry whose open is below the stop or above the target is not filled and has `status` `cancelled_gap`.
- [ ] A bar that opens below the stop exits at its open less 0.02%, not at the stop.
- [ ] When a 5-min bar touches both, the 1-min bars decide which came first, and `resolved_by` is `1min`.
- [ ] With no 1-min bars, or a 1-min bar that touches both, the exit is at the stop and `resolved_by` is `assumed_stop`.
- [ ] Removing every 1-min bar changes no signal and no entry, only how some exits are settled.
- [ ] Every position is closed at the close of the 15:50 bar, or the 12:50 bar on a 13:00 close, less 0.02%, with `exit_reason` `flat_by`.
- [ ] After a bar closes with a 2% daily loss, every position closes at the next open with `exit_reason` `daily_loss`, and nothing else is bought that day.

**Backtest**

- [ ] No entry is filled without an approved `RiskDecision`, and the filled shares equal the approved ones.
- [ ] Open and pending positions never exceed 3, and no position is open at the end of any day.
- [ ] Each day's `day_start_equity` equals the previous one plus that day's P&L.
- [ ] `r_multiple` equals `pnl / actual_risk` for every trade.
- [ ] Running the same card on the same dates twice gives identical `trades.parquet` and `decisions.parquet`.
- [ ] A date from 2026-06-01 on in `--start` or `--end` raises `LockedPeriodError`.

**Close**

- [ ] `uv run python -m trading_desk.engine backtest variants/v0-base.yaml` runs the whole development period without network access and writes `card.yaml`, `run.json`, `trades.parquet` and `decisions.parquet`.
- [ ] The time taken and the counts per `status`, `exit_reason` and `resolved_by` are in `DECISIONS.md`.
- [ ] `uv run pytest` and `uv run ruff check .` pass.

## Decisions

**Base V0**

- **Yes:** one entry per stock per day. The base must be the simplest version, so that each change can be measured against it.
- **No:** re-entering after a stop. A breakout that falls back to the middle of the range has failed, and re-entering is a hypothesis of its own. If it is ever tried, it is a variant with its own card. The parameter `max_entries_per_day` already exists for it.
- **Yes:** the signal fires only on the first close above the range. The breakout is a moment: buying an hour later, at a higher price, is another trade.
- **No:** letting the signal fire again while the close stays above the range. It would turn "no free position" into "buy later and higher".
- **Yes:** a close above the range, not a touch. A touch inside the bar is often a spike that reverses, and the entry is at the next open anyway.

**Signal queue**

- **Yes:** the highest `rel_volume` first, then alphabetical order. It is deterministic and uses a value already in `MarketView`.
- **No:** random order with a seed. It adds noise to every comparison.
- **No:** the order of the list in `config/trading.yaml`. It is arbitrary and would always favor the same stocks.
- **Yes:** the queue is a rule of the engine, not of the card, so every variant competes under the same rule.

**Cards**

- **Yes:** `extends` with only the slots that change, resolved into a complete card that is saved with each run. A mistake in a copied slot cannot slip in unnoticed.
- **No:** complete cards for every variant. Six slots copied by hand each time, and a wrong copy changes two things without warning.
- **Yes:** a warning, not an error, when a card changes more than one slot. Pairs that only make sense together (4D with 2D, 6B with a filter) are allowed by the design.
- **Yes:** `filters` replaces the list of the extended card. Merging lists would hide which filters a card uses.
- **Yes:** `requires` is checked against `variants/`. A typing mistake must not go unnoticed.
- **Yes:** `accept_if` is validated now and applied in E4.1. The card format is settled once.

**The 6B probability**

- **Yes:** two locks. On load, `prob_scaled` needs a filter that provides a probability. While running, only the chain writes the probability, taken from the filters. A sizing slot cannot invent one to risk 0.75%.
- **Yes:** the lowest probability when several filters give one. It is the most prudent estimate.
- **No:** the average of the probabilities. One optimistic filter would raise the risk.

**Simulator**

- **Yes:** cancel an entry whose open is already past the stop or the target. That trade's plan no longer makes sense.
- **No:** entering and exiting at once. It would count trades that a real bracket order would not have made.
- **Yes:** on a gap through the stop, the exit is at the worse of the stop and the open. A stop order fills at the market price, not at its own.
- **Yes:** when the stop and the target are touched in the same bar and the 1-min bars cannot tell, assume the stop. It is the pessimistic choice, already in the design.
- **Yes:** the entry bar can hit the stop or the target. The position is open from its open.
- **Yes:** the forced close at the close of the 15:50 bar, which is the price at 15:55.
- **Yes:** the daily loss is checked at each bar close and acts at the next open. It is the same rhythm as the live bot.
- **Yes:** 1-min bars are read by month, through `load_bars`. Loading the 10.7 million at once would take memory for nothing.

**Account and output**

- **Yes:** equity carried from day to day. It is what would really happen, and spec 03 needs an equity curve for the drawdown and the Sharpe.
- **No:** US$100,000 every day. Days would be independent, but the drawdown would not be real.
- **Yes:** `account.initial_equity` in `config/trading.yaml`. No amount is written in the code.
- **Yes:** Parquet files in `runs/`, outside git. They are read with the same tools as the bars, and MLflow (spec 03) can record them later.
- **No:** results in SQLite. SQLite is for the live bot (E6).

**Code**

- **Yes:** slots keep no state between bars. The chain counts entries. Each bar can then be tested alone, and the same slots work in live mode.
- **Yes:** one folder per slot, as in the design's repository structure.
- **Yes:** the simulator reads a bar only once the clock has passed its end, like everything else in a backtest.

## Risks

| Risk | Mitigation |
|---|---|
| A slot reads future data through a back door, and the backtest looks better than it is | Slots receive only `MarketView`. A test checks the imports of `slots/`. The simulator reads a bar only after the clock has passed its end |
| The 1-min bars leak into a buy decision | The criterion "removing every 1-min bar changes no signal and no entry" is tested |
| Assuming the stop when the bars cannot tell makes results look worse than they were | It is the pessimistic side, on purpose. `resolved_by` records how often it happens, and the count goes into `DECISIONS.md` |
| The 25% position limit reduces most V0 trades, which then risk much less than 0.5% | `planned_risk` and `risk_reasons` are saved for every trade. Spec 03 reports how often it happens |
| Most signals arrive at the same time, at 09:50, and the queue decides who trades | The `rank` of each signal is saved. Spec 03 can check whether the queue biases the result |
| A breakout bar with a very wide range gives a far stop and a tiny position | The risk engine sizes it as it is. The decision is saved, and no minimum is invented now |
| The full run is too slow to repeat many times | The market view costs 34 s to load. The time of the first full run is recorded, and the loop is optimized only if it is a problem |
| 1-min bars take too much memory | They are loaded by month and only for stocks with an open position |
| A future variant needs a field that the card does not have | Adding a field to the schema is a change to this spec's format, recorded in `DECISIONS.md` |
| Equity carried from day to day makes later years weigh more in money | R multiples do not depend on equity. Spec 03 reports both |

## What is **not** in this spec

- Random entries, buy-and-hold SPY, metrics, MLflow and the stage 0 report (spec 03).
- Applying `accept_if` and comparing against a champion (E4.1).
- Every variant other than V0, including re-entering the same stock on the same day.
- Real probability filters and the 6B sizing formula (E5, E9.4).
- Trailing stops, replay and live modes, and orders to Alpaca (E6).
- Downloads, or changes to the stored data, `load_bars`, `MarketView` or `RiskEngine`.

Each of those goes in its own spec.
