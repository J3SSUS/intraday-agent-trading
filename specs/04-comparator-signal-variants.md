# SPEC 04 — Comparator and signal variants 2B, 2C and 2D

> **Status:** Implemented
> **Depends on:** SPEC 01 (market view and risk engine), SPEC 02 (backtest engine and cards), SPEC 03 (metrics, intervals, trials and MLflow)
> **Backlog:** E4, tasks E4.1, E4.3, E4.4 and E4.5
> **Date:** 2026-12-22
> **Objective:** Measure four signal cards (2B with 5 and 30 minutes, 2C and 2D) against base V0 with one command that applies a rule written before any of them is run.

**Before approval,** these must be recorded in `DECISIONS.md`:

- Every E4 variant is measured against V0, not against the current champion as the design says. The champion is chosen once, at the end of E4.
- The rule to pass, with 90% intervals. Both conditions are needed:
  1. The mean R improves on V0's by at least `min_improvement` (0.05), and the low end of the interval of the difference is above zero.
  2. The variant's mean R is above zero: the low end of its interval is above zero.
- The deflated Sharpe is shown with every trial counted, but it does not decide.
- The exact rules of 2C (trend, pullback and rebound) and 2D (a cross of the level, and what happens with a missing or thin pre-market).
- A trial found to come from a code error is replaced by hand, with a note in `DECISIONS.md`, and still counts as one.

Paths such as `eval/compare.py` are relative to `src/trading_desk/`, except `config/`, `docs/`, `variants/`, `runs/` and `mlruns/`.

## Scope

**In:**

- **The comparator** (`eval/compare.py`), with one command: `uv run python -m trading_desk.eval compare variants/<card>.yaml`. In this order, it:
  1. rejects the card if it is not committed or has uncommitted changes;
  2. finds V0's run through `variants/trials.yaml`, and checks that both cover the same sessions;
  3. runs the card's backtest over the whole development period, with no option for a shorter one;
  4. applies the rule and records the trial in `variants/trials.yaml`, whether it passes or not;
  5. updates the results table and logs the run in MLflow.
- **The rule to pass** (`eval/verdict.py`): the improvement on V0 and the positive mean R, each reported separately. V0 and the variant are compared on the same resampled sessions.
- **2B, opening range of 5 and 30 minutes:** two cards. `orb` already accepts both values, so there is no new signal code.
- **2C, pullback to VWAP in a trend** (`slots/signal/vwap_pullback.py`). It fires on the first 5-min bar of the day that meets all three:
  - Trend: each of the 6 previous bars closed above the VWAP known at its own close.
  - Pullback: the bar's low is at or below the VWAP at its close.
  - Rebound: the bar closes above that VWAP.

  The reference stop is the low of the last 3 bars, including this one. The earliest signal is at 10:05. If any of the 6 bars is missing, there is no signal.
- **2D, key level breakout** (`slots/signal/level_breakout.py`):
  - The level is the higher of the previous day's high and the pre-market high.
  - It fires on the first cross from 09:50 on: the previous bar closed at or below the level, and this one closes above it. Earlier crosses do not count and do not use up the day's chance.
  - The reference stop is the low of the bar that crosses.
  - With no pre-market bars, the level is the previous day's high. A thin pre-market is used as it is. With no previous day's high, there is no signal.
- **A no look-ahead test for 2D:** changing the pre-market bars does not change anything decided before 09:46.
- **The results table** (`docs/reports/stage-1.md`), in git, with V0 and one row per variant. It includes the result before slippage, the typical stop distance, the deflated Sharpe with every trial, and for 2D how many stock-days had no pre-market.
- **The four runs** and their results in `DECISIONS.md`, whatever they are.

**Out of scope (for future specs):**

- 1B, the final verdict of E4 and choosing the champion (SPEC 05).
- Random entries for a variant that passes (SPEC 05, before naming it champion).
- A minimum stop distance. It would be a separate variant, with its own hypothesis.
- Combining variants, or trying other values of their parameters.
- Any change to V0, its exit, its sizing, the risk engine or the simulator.
- The locked period (E12).

## Data model

### Cards (`variants/`)

The four extend `v0-base` and change only the signal. They share `accept_if: {metric: expectancy_r, min_improvement: 0.05, ci: 0.90}`, and `requires` is empty.

```yaml
# v-2b-orb5.yaml
hypothesis: "Entering on the breakout of the first 5 minutes catches more of the day's move than waiting 15, enough to pay for the higher slippage in R of a closer stop."
slots:
  signal: {impl: orb, minutes: 5, max_entries_per_day: 1}

# v-2b-orb30.yaml
hypothesis: "A 30-min range gives fewer false breakouts than a 15-min one, and its wider stop lowers the slippage in R."
slots:
  signal: {impl: orb, minutes: 30, max_entries_per_day: 1}

# v-2c-vwap-pullback.yaml
hypothesis: "In a stock that has held above its VWAP for 30 minutes, buying the first pullback to it gives a better entry price than buying a breakout."
slots:
  signal: {impl: vwap_pullback, trend_bars: 6, stop_bars: 3, max_entries_per_day: 1}

# v-2d-level-breakout.yaml
hypothesis: "Crossing the higher of yesterday's high and the pre-market high draws more buyers than crossing the opening range, because more traders watch that level."
slots:
  signal: {impl: level_breakout, max_entries_per_day: 1}
```

- `09:50` is a constant of `level_breakout`, not a parameter: the pre-market is not known before 09:46.
- `max_entries_per_day` accepts only 1, as in `orb`.

### Trials (`variants/trials.yaml`)

The format does not change: `card`, `run`, `sessions` and `daily_sharpe`. After this spec it has 5 entries. If the card already has an entry, the command does not run the backtest again: it rebuilds the table from the recorded run.

### Result of a comparison (`eval/verdict.py`)

```python
@dataclass(frozen=True)
class Comparison:
    improvement: Interval     # the variant's mean R minus V0's, on the same resampled sessions
    expectancy: Interval      # the variant's mean R
    min_improvement: float    # from the card's accept_if

    # improves: improvement.value >= min_improvement and improvement.low > 0
    # positive: expectancy.low > 0
    # passes:   improves and positive
```

The interval level comes from the card's `ci`. Blocks (10 sessions), resamples (10,000) and seed are those of SPEC 03. For now the command accepts only `expectancy_r` as the metric, and rejects any other before running.

### Results table (`docs/reports/stage-1.md`)

One row for V0 and one per variant, in the order of `trials.yaml`:

| Group | Columns |
|---|---|
| Rule | mean R and its interval, improvement on V0 and its interval, each condition, verdict |
| Costs | mean R before slippage, median stop distance as % of the price |
| Result | trades, net return, maximum drawdown, Sharpe, win rate |
| Luck | deflated Sharpe with every trial counted |

Below the table: each hypothesis as written in its card, the stock-days of 2D with no pre-market, and the commit of each run. No generation date, as in SPEC 03.

## Implementation plan

Each step leaves the tests passing and the existing commands working. The user makes the commits.

1. **The comparison rule** (`eval/verdict.py`). `Comparison` and the function that builds it from the session totals of V0 and the variant, reusing `Bootstrap.of_difference` and `Bootstrap.of_mean`. Tests: V0 against itself improves by exactly 0; a case for each condition failing alone; one that passes.
2. **Checks before running** (`eval/compare.py`). The card is committed and unchanged, it is not `v0-base`, its metric is `expectancy_r`, and V0's run folder exists and covers the whole development period. Each failure stops the command with a clear message, before the backtest.
3. **The results table** (`eval/stage1.py`). It builds `docs/reports/stage-1.md` from every trial's run folder, reusing the metrics and the before-slippage calculation of SPEC 03. If a run folder is missing, it says which one and leaves the current report untouched.
4. **The `compare` command** (`eval/__main__.py`). It joins the steps: checks, backtest, rule, trial, table and MLflow. If the card already has a trial, it skips the backtest and rebuilds the table. An end-to-end test uses made-up data and temporary folders, so it never writes to the real `trials.yaml`.
5. **The two 2B cards.** Tests: both load and change only the signal, and `orb` with 5 and 30 minutes fires where expected on hand-made bars.
6. **Commit, and run 2B.** First `v-2b-orb5`, then `v-2b-orb30`. Check by hand that the table agrees with the run folders. An error in the comparator is fixed here, before there are new signals.
7. **2C** (`slots/signal/vwap_pullback.py`, its registry entry and its card). It checks the bar that just closed first, and looks at the earlier bars only if that one qualifies, to keep the backtest fast. Tests on hand-made bars: it fires; each of the three conditions missing; a missing bar; only the first signal of the day; the reference stop.
8. **2D** (`slots/signal/level_breakout.py`, its registry entry and its card). Tests on hand-made bars: a cross at 09:50; already above the level at 09:50; a cross at 09:45 followed by another later; no pre-market; no previous day's high; the reference stop. Plus the no look-ahead test.
9. **Commit, and run 2C and 2D.** Whatever 2B gave, their cards and rules stay as written in this spec.
10. **Close.** Results in `DECISIONS.md`, tasks E4.1, E4.3, E4.4 and E4.5 ticked in the backlog, and the new command in `CLAUDE.md`.

## Acceptance criteria

**Comparator**

- [ ] `uv run python -m trading_desk.eval compare variants/<card>.yaml` runs the backtest, applies the rule, records the trial, updates the table and logs the run in MLflow, with no network access.
- [ ] It stops before the backtest, with a message that names the problem, if the card is not committed, has uncommitted changes, is `v0-base` or names another metric, or if V0's run is missing or covers other sessions.
- [ ] It has no option for a shorter period, and never reads a date from June 1, 2026 on.
- [ ] V0 compared with itself, in a test, gives an improvement of exactly 0.
- [ ] A variant passes only if both conditions hold. Tests cover each one failing alone.
- [ ] A variant that fails is recorded in `variants/trials.yaml` too.
- [ ] Running it again for a recorded card runs no backtest, leaves `trials.yaml` unchanged and gives an identical table.
- [ ] A different result for a recorded card is never overwritten.

**Signals**

- [ ] `orb` with 5 and 30 minutes uses the high, low and middle of its own range.
- [ ] 2C fires only when trend, pullback and rebound all hold, never before 10:05, and never if one of the 6 previous bars is missing.
- [ ] 2C's reference stop is the lowest low of the last 3 bars, including the signal bar.
- [ ] 2D never fires before 09:50, nor at 09:50 if the previous bar had already closed above the level.
- [ ] 2D fires on a later cross after an early one at 09:45, and its reference stop is the low of the bar that crosses.
- [ ] With no pre-market, 2D uses the previous day's high. With no previous day's high, it does not fire.
- [ ] Changing the pre-market bars of a day changes no value or decision before 09:46 of that day.
- [ ] 2C and 2D give at most one signal per stock per day.

**V0 unchanged**

- [ ] V0's run of January 2020 stays identical to `runs/v0-base/20261221-212713`.
- [ ] V0's card, exit, sizing, risk engine and simulator have no changes.

**Results**

- [ ] The four cards ran over the 2,491 sessions of the development period, and `variants/trials.yaml` has 5 entries.
- [ ] This spec, with the four hypotheses, is in a commit earlier than the first run, and each card is in a commit earlier than its own run.
- [ ] `docs/reports/stage-1.md` has V0 and the four variants, with every column of the data model and each condition of the rule shown separately.
- [ ] The table states the number of trials, and the deflated Sharpe uses all 5.

**Close**

- [ ] The rules listed under "Before approval" are in `DECISIONS.md` in a commit earlier than the first run.
- [ ] The four results are in `DECISIONS.md`, whatever they are.
- [ ] `uv run pytest` and `uv run ruff check .` pass.

## Decisions

**The rule**

- **Yes:** measure every E4 variant against V0, and choose the champion at the end. The order of the runs then has no effect on the verdicts.
- **No:** compare with the current champion, as the design says. If 2B won first, 2C would face a different bar than if it had run before.
- **Yes:** also require a mean R above zero. V0 loses 0.039 R per trade, so improving by 0.05 R could leave almost nothing.
- **Yes:** `min_improvement` applies to the measured improvement, and its interval must be above zero.
- **No:** require the low end of the interval to reach 0.05 R. A true improvement of 0.05 R would almost never pass.
- **Yes:** show the deflated Sharpe without deciding by it. It warns about luck, and the locked period (E12) is the final check.

**The command**

- **Yes:** it takes the card and does everything in one step. Nobody can look at a result without recording the trial through this command.
- **No:** take the folder of a finished run, as `stage0` does.
- **Yes:** require the card to be committed. Git then shows that the hypothesis came before the result.
- **Yes:** a trial that came from a code error is replaced by hand, with a note in `DECISIONS.md`, and counts as one. The hypothesis did not change.
- **No:** random entries for each variant. They take about 40 minutes per card, and the rule already asks to beat V0 and to make money. A variant that passes faces them in SPEC 05.

**Signals**

- **Yes:** define 2C's trend with the VWAP of the last 30 minutes. It uses only the day's data and is easy to explain.
- **No:** the 20-bar average on 15-min bars. It carries over from the previous day, and 5E already uses it as a filter.
- **Yes:** 2C's pullback and rebound happen in the same bar.
- **Yes:** 2D needs a cross. Buying at 09:50 a stock that is already above the level is not a breakout.
- **Yes:** with no pre-market, use the previous day's high, and use a thin pre-market as it is: its prices are real trades.
- **No:** a minimum number of pre-market bars. It would be one more number chosen without evidence.
- **No:** skip the days with no pre-market. BA, JNJ and WMT would lose many days of 2016.
- **No:** a minimum stop distance. It would change two things at once. The table shows the result before slippage, so a bad signal and a high cost can be told apart.

**Order of work**

- **Yes:** one spec for the comparator and the three signal variants, and another for 1B, which needs its own download and a list of stocks that changes every month.
- **Yes:** 2B goes first. It needs no new signal code, so it tests the comparator before 2C and 2D exist.
- **Yes:** the four hypotheses are fixed in this spec. The result of 2B cannot change those of 2C and 2D.

## Risks

| Risk | Mitigation |
|---|---|
| Close stops make slippage take most of the result, above all in 2B with 5 minutes, 2C and 2D | The table shows the mean R before slippage and the median stop distance. A variant is not adjusted after seeing them |
| With four variants, one may pass by luck | Every trial is counted, the deflated Sharpe is shown, a passing variant faces random entries in SPEC 05, and the locked period is the final check |
| A variant has few trades, so its interval is too wide to decide | The table shows the number of trades and the interval. The verdict is then "not shown to improve", not "equal to V0" |
| 2D reads the pre-market before it would be known live | `MarketView` hides it until 09:46, the signal starts at 09:50, and a test checks it |
| The pre-market differs between stocks and years, so 2D is not the same rule everywhere | The report gives the stock-days with no pre-market, and says that thin ones are used as they are |
| V0's run folder is only on this computer | Its run name is in `trials.yaml`. If it is lost, V0 can be run again with the same result, because the engine is deterministic |
| 2C reads the day's earlier bars at every close and slows the backtest | It checks the bar that just closed first, and stops there if that bar does not qualify |
| The runs are made with different versions of the code | The table gives the commit of each run |
| Results are seen with `engine backtest`, without recording the trial | The variants are run only with `compare`. This is a rule of work, not a lock in the code |
| The same history has now been used for V0 and four variants | Expected in this stage. That is why the period from June 1, 2026 on stays locked |

## What is **not** in this spec

- 1B, the final verdict of E4, choosing the champion, and random entries for a variant that passes (SPEC 05).
- A minimum stop distance, combined variants or other parameter values.
- Changes to V0, its exit, its sizing, the risk engine or the simulator.
- The locked period (E12).

Each of those goes in its own spec.
