# SPEC 01 — Engine foundations: clock, indicators and risk engine

> **Status:** Implemented
> **Depends on:** None (reuses the E2 data layer: `data/history.py` and `core/config.py`)
> **Backlog:** E3, tasks E3.1, E3.2 and E3.5
> **Date:** 2026-12-18
> **Objective:** Build the clock, indicators and risk engine that every later backtest will use, so that no decision sees future data and no order breaks the risk limits.

**Before approval:** the 6B exception to the fixed risk limits must be recorded in `DECISIONS.md`.

Paths such as `core/clock.py` are relative to `src/trading_desk/`.

## Scope

**In:**

- **Clock** (`core/clock.py`): a clock interface and a simulated clock that only moves forward. No other engine code asks for the real time.
- **Session times** (`core/session.py`): open, close, last entry and flat-by time of each session, from the stored calendar. On 13:00 closes, the last entry is 12:30 and everything is closed by 12:55.
- **Unusable sessions** (`config/bad_sessions.yaml`): a reviewed list of stock and date. It starts with October 25, 2021 for BA, JNJ, JPM, WMT and XOM. Those stocks do not trade that day, and every indicator skips it and uses earlier valid sessions.
- **Indicators** (`features/indicators.py`): opening range (5, 15 and 30 min), VWAP, daily ATR(14), relative volume (14 sessions), EMA(20) on 15-min bars, SMA(50) on daily bars and RSI(14) on 5-min bars.
- **Levels** (`features/levels.py`): previous day's close and high, 5-day high and pre-market high with its number of bars.
- **Market view** (`features/market_view.py`): the only way for slots to read bars, indicators and levels. Each value has the time from which it can be used, and the view returns only what is available at the clock's time.
- **Risk engine** (`risk/engine.py`): approves, reduces or rejects an entry, always with a reason. It also says when every position must be closed: daily loss limit or flat-by time.
- **The 6B exception:** up to 0.75% risk per trade, only for `prob_scaled` sizing with a filter's probability. It is fixed in the risk engine's code.
- **What the next specs need** (`risk/models.py`): the types for a proposed entry, the risk decision and the account state, including the planned risk and the actual risk after the fill.
- **Tests:** known values for each indicator, a truncation test against look-ahead, and property tests with `hypothesis` for the risk engine.

**Out of scope (for future specs):**

- Slot interfaces, YAML cards, simulator and V0 base (E3.3, E3.4, E3.6, E3.7): spec 02.
- Choosing which signals go first when there are more signals than free positions: spec 02.
- Random entries, SPY comparison, metrics, MLflow and report (E3.8 to E3.11): spec 03.
- The live clock, live bars and orders to Alpaca (E6).
- The sizing formula of 6B and its card (E9.4). This spec only sets its limit.
- Trailing stops (4C) and the intraday SPY volatility used by 5F.
- Any download, including 1-min bars.
- Any change to the stored data, `load_bars` or `development_dates`.

## Data model

Nothing is saved to disk. The only new data file is the reviewed list of unusable sessions:

```yaml
# config/bad_sessions.yaml
- session: 2021-10-25
  symbols: [BA, JNJ, JPM, WMT, XOM]
  reason: Alpaca has only the 09:30 bar, and the daily bar is truncated.
```

Clock and session:

```python
class Clock(Protocol):
    def now(self) -> datetime: ...          # always America/New_York

class SimulatedClock:                       # advance_to() raises if time goes backwards
    ...

@dataclass(frozen=True)
class SessionTimes:
    session: date
    open: datetime
    close: datetime
    last_entry: datetime                    # 15:30, or 12:30 on a 13:00 close
    flat_by: datetime                       # 15:55, or 12:55 on a 13:00 close
```

Values of the market view, all `None` when they cannot be computed:

| Name | Usable from |
|---|---|
| `or5_high`, `or5_low`, `or15_high`, `or15_low`, `or30_high`, `or30_low` | 09:35, 09:45 and 10:00 |
| `vwap`, `rel_volume`, `rsi14_5m` | The end of each 5-min bar |
| `ema20_15m` | The end of each 15-min bar |
| `atr14`, `sma50`, `prev_close`, `prev_high`, `high_5d` | 04:00 of the session, from earlier sessions only |
| `premarket_high`, `premarket_bars` | 09:46 |

Risk engine:

```python
@dataclass(frozen=True)
class EntryProposal:
    symbol: str
    shares: int                             # requested by the sizing slot
    reference_price: float                  # close of the signal bar
    stop: float | None
    target: float | None
    split_factor: float
    sizing: Literal["fixed_risk", "prob_scaled"]
    probability: float | None = None

@dataclass(frozen=True)
class Position:                             # also used for approved entries not filled yet
    symbol: str
    shares: int
    entry_price: float
    stop: float
    target: float
    last_price: float
    planned_risk: float                     # US$, when approved
    actual_risk: float | None               # US$, from the real fill; None until filled

@dataclass(frozen=True)
class AccountState:
    day_start_equity: float
    cash: float
    realized_pnl: float                     # today
    positions: tuple[Position, ...]
    pending: tuple[Position, ...]
    halted: bool                            # the daily loss limit was reached today

@dataclass(frozen=True)
class RiskDecision:
    outcome: Literal["approved", "reduced", "rejected"]
    shares: int
    planned_risk: float
    reasons: tuple[str, ...]                # e.g. "max_position_pct", "after_last_entry"

CloseAllReason = Literal["daily_loss", "flat_by"]
```

Conventions:

- **Prices:** `EntryProposal` uses split-adjusted prices, like `load_bars`. The risk engine multiplies them by `split_factor` in one place. `Position` and `AccountState` are in real US dollars.
- **Risk per share:** (reference price + slippage) − (stop − slippage).
- **Limits** are percentages of `day_start_equity`.
- **Pending entries** count as open positions for every limit.
- **6B limit:** 1.5 times `max_loss_per_trade_pct`, never above 0.75%. Without a probability, the proposal is rejected.
- **Relative volume:** the average uses the last 14 valid sessions that were open at that time of day. A missing bar counts as zero volume.
- **VWAP** starts at 09:30, without the pre-market.
- **Warm-up:** 100 sessions are loaded before the first backtest date by default. It is a parameter: with less history, the indicators that need more are `None`.

## Implementation plan

Each step is one commit, includes its tests, and leaves `uv run pytest` and `uv run ruff check .` passing.

**Time**

1. `core/clock.py`: `Clock` and `SimulatedClock`. Tests: New York time, and an error when time goes backwards.
2. `core/session.py`: `SessionTimes` from the stored calendar and `config/trading.yaml`. Tests: a normal day, a 13:00 close and a daylight saving change.
3. `config/bad_sessions.yaml` and its validated loader in `core/config.py`. Tests: the five stocks of October 25, 2021, and an error on a malformed entry.

**Indicators:** plain functions that receive bars and return values with the time from which they can be used.

4. `features/indicators.py`: opening range and VWAP. Tests: values worked out by hand, and no range when one of its bars is missing.
5. ATR(14) and SMA(50) on daily bars. Tests: known values, and a bad session is skipped.
6. EMA(20) on 15-min bars and RSI(14) on 5-min bars, continuing across days. Tests: known values.
7. Relative volume against the last 14 valid sessions at the same time of day. Tests: a short session and a missing bar.
8. `features/levels.py`: previous close and high, 5-day high and pre-market high. Tests: an empty pre-market, a thin one, and the day after a bad session.

**Market view**

9. `features/market_view.py`: loads bars through `load_bars`, with 100 warm-up sessions by default, and returns only what is usable at the clock's time. Tests: the 09:30 bar appears at 09:35 and pre-market levels at 09:46.
10. Truncation test: cut the bars at several times, recompute everything, and check that the values already visible do not change. Include a deliberately cheating indicator that the test must catch.

**Risk engine**

11. `risk/models.py`: the types of the data model. `risk/engine.py`: basic rejections (no stop or target, prices in the wrong order, late entry, bad session, position already open, three positions).
12. Size limits: risk per trade, 25% per stock and available cash. They reduce the number of shares, and zero shares is a rejection. Tests: a split-adjusted price gives the right real size.
13. Daily loss: reject an entry that could take the day past 2%, and report when everything must be closed (`daily_loss` or `flat_by`).
14. The 6B exception, fixed in code. Tests: rejected without a probability, never above 0.75%, and `fixed_risk` never above 0.5%.
15. Property tests with `hypothesis`: random accounts, proposals and times never produce an approved entry that breaks a limit.

**Close**

16. Run the market view over the stored development data of the 10 stocks and SPY, with no downloads. Record the time taken and the share of missing values per indicator in `DECISIONS.md`.
17. Update the 6B rule in `CLAUDE.md` and `docs/technical-design.md`, and tick E3.1, E3.2 and E3.5 in the local task list if their "done when" is met.

## Acceptance criteria

**Time**

- [ ] `SimulatedClock.advance_to()` raises an error when the new time is earlier than the current one.
- [ ] On a 13:00 close, `last_entry` is 12:30 and `flat_by` is 12:55. On a normal day they are 15:30 and 15:55.
- [ ] Outside `core/clock.py`, no module in `features/` or `risk/` reads the real time. A test checks it.

**No look-ahead**

- [ ] The bar stamped 09:30 is not visible at 09:34:59 and is visible at 09:35.
- [ ] `premarket_high` is `None` at 09:45 and available at 09:46.
- [ ] `or15_high` is `None` at 09:40 and available at 09:45.
- [ ] Values already visible do not change when later bars are removed, and the same test fails for a deliberately cheating indicator.
- [ ] Loading dates from 2026-06-01 on through the market view raises `LockedPeriodError`.

**Indicators and gaps**

- [ ] Every indicator and level matches a test with known values.
- [ ] On October 25, 2021, BA, JNJ, JPM, WMT and XOM are not tradable, and the other five base stocks are.
- [ ] On October 26, 2021, `prev_high` and `prev_close` of those five stocks come from October 22.
- [ ] With no pre-market bars, `premarket_high` is `None` and `premarket_bars` is 0.
- [ ] With a missing bar in the first 15 minutes, `or15_high` and `or15_low` are `None` all day.
- [ ] With too little history, an indicator is `None`, never a partial value.

**Risk engine** (property tests, at least 1,000 random cases each)

- [ ] No approved entry lacks a stop below its price or a target above it.
- [ ] No entry is approved after `last_entry`, on an unusable session, or for a stock with an open or pending position.
- [ ] Open and pending positions never exceed 3.
- [ ] The planned risk never exceeds 0.5% for `fixed_risk`, or 0.75% for `prob_scaled`. Without a probability, `prob_scaled` is rejected.
- [ ] No approved position exceeds 25% of the day's starting equity or the available cash.
- [ ] An entry is rejected if hitting every stop would take the day's loss past 2%.
- [ ] At a 2% daily loss, open losses included, the engine orders closing everything. While `halted` is true, it approves nothing.
- [ ] From `flat_by` on, the engine orders closing everything.
- [ ] With US$100,000 and a 1% stop distance, slippage included, a US$500 risk request is reduced to a position of at most US$25,000, and the decision records a planned risk of about US$250.
- [ ] For a stock with `split_factor` 4, the size uses the price that really traded.
- [ ] A config value looser than a limit is rejected on load.

**Close**

- [ ] The market view runs over the development period for the 10 stocks and SPY without network access, and the time and missing values are in `DECISIONS.md`.
- [ ] `uv run pytest` and `uv run ruff check .` pass.

## Decisions

**No look-ahead**

- **Yes:** compute each indicator once and give every value the time from which it can be used. The truncation test guards against mistakes.
- **No:** cut the data and recompute on every bar. Simpler, but slow over about 2 million decision points.

**Data**

- **Yes:** a reviewed list of unusable sessions, `config/bad_sessions.yaml`. Every indicator skips them.
- **No:** detecting bad days automatically. It needs a threshold and could drop days that were real but unusual.
- **Yes:** `prev_high` and `high_5d` from regular-session 5-min bars, and ATR and SMA from daily bars.
- **Yes:** `prev_close` from daily bars (decided during step 8). 5E compares it with the SMA(50), which uses the same closes.
- **Yes:** an empty pre-market gives `None`, and a thin one gives its high with the number of bars. Each variant decides whether to trust it.
- **No:** a minimum number of pre-market bars for everyone. It would be chosen now, without measuring it.
- **Yes:** 100 warm-up sessions by default, as a parameter. The 1B universe stores only about 60, so some of its values may be `None`.

**Indicators**

- **Yes:** Wilder's formula for ATR and RSI. It is the usual definition.
- **Yes:** EMA and RSI continue from previous days. Restarting every morning would leave the 20-bar EMA without a value until 14:30.
- **Yes:** relative volume compares the volume since 09:30 with the average at the same time of day over 14 valid sessions.
- **No:** comparing with the average volume of a full day. Mornings would always look quiet.
- **Yes:** no opening range when one of its bars is missing.

**Risk**

- **Yes:** reduce the shares when a position exceeds 25% of the account, and record the real risk. Any stop closer than 2% reaches this limit at 0.5% risk.
- **No:** rejecting those entries. Many trades with a close stop would be lost.
- **Yes:** open losses count toward the 2% daily limit, and reaching it closes everything.
- **Yes:** reject an entry if hitting every stop would take the day past 2%.
- **No:** counting only closed trades. The limit would react too late.
- **Yes:** size with the close of the signal bar plus slippage on both sides, and record the actual risk after the fill.
- **No:** sizing with the next open. It is not known when a live order is sent.
- **Yes:** up to 0.75% risk for variant 6B only, fixed in the engine's code. It is an exception to "no variant changes the risk engine", recorded in `DECISIONS.md`.
- **No:** lowering 6B to 0.5%. The user chose to keep the value in the original design.
- **Yes:** tightening the per-trade limit in the config tightens 6B's limit in proportion.
- **Yes:** approved entries that are not filled yet count as open positions.
- **Yes:** the last entry on 13:00 closes is 12:30.
- **No:** skipping those sessions. The design trades them.
- **Yes:** one position per stock, in whole shares.
- **Yes:** the risk engine keeps no state of its own: it receives the account and returns a decision. Tests are simpler, and the live bot can recover after a restart (E6.12).

## Risks

| Risk | Mitigation |
|---|---|
| An indicator sees the future by mistake and the backtest looks better than it is | The truncation test, with a cheating indicator it must catch. Slots read data only through the market view |
| The price jumps past a stop, so the loss exceeds 0.5% per trade or 2% per day | It cannot be fully avoided. The actual risk is recorded next to the planned one, and results use the actual one |
| The 25% limit reduces most trades, so they risk much less than 0.5% | Every reduction is recorded with its reason. Spec 03 reports how often it happens |
| The 6B exception opens the door to looser limits elsewhere | The 0.75% is a constant in the engine, requires `prob_scaled` and a probability, and has its own tests |
| Another session turns out to be unusable | Adding it to `config/bad_sessions.yaml` is enough. It is written in `DECISIONS.md`, and earlier results are run again |
| ATR, EMA and RSI change slightly with the first loaded date | 100 warm-up sessions make the difference negligible. Compared runs use the same dates |
| Live IEX volume distorts VWAP and relative volume compared with the SIP backtest | Known limitation of the free plan, already in the design. It is measured in the paper weeks |

## What is **not** in this spec

- Slots, YAML cards, the simulator and the V0 base (spec 02).
- The order in which competing signals are served (spec 02).
- Random entries, SPY comparison, metrics, MLflow and the report (spec 03).
- Live clock, live bars and orders (E6).
- The sizing formula of 6B (E9.4), trailing stops and intraday SPY volatility.
- Downloads, or changes to the stored data and its readers.

Each of those goes in its own spec.
