# SPEC 05 — 1B stocks in play, E4 verdict and champion

> **Status:** Implemented
> **Depends on:** SPEC 01 (market view and risk engine), SPEC 02 (backtest engine and cards), SPEC 03 (metrics and random entries), SPEC 04 (comparator and rule to pass)
> **Backlog:** E4, tasks E4.2 and E4.6
> **Date:** 2026-12-28
> **Objective:** Measure whether trading the 10 stocks with the most unusual opening volume each day improves on V0's fixed list, and close E4 by naming a champion.

**Before approval,** these must be recorded in `DECISIONS.md`:

- The selection rule of 1B: at 09:45, the 10 stocks of the month's 500 with the highest relative volume from 09:30 to 09:45, among those priced at US$50 or more.
- 1B does not trade on October 25, 2021 or January 24, 2023, and those days do not count in its volume averages.
- 1B does not skip a stock on the day of a spin-off or special dividend. This replaces the rule written in E2.6: 1B uses only the day's own prices, and only volume from earlier days.
- 1B downloads only what it needs, in two steps, instead of the 5-min bars of all 500 stocks.
- How the champion is chosen: 1B must pass the rule of spec 04 and then beat random entries on its own stocks. Otherwise V0 stays as provisional champion, and work goes on to E5.
- The locked period is not used until the later search for a profitable strategy is finished. This moves the final evaluation (E12) after that search.

Paths such as `eval/champion.py` are relative to `src/trading_desk/`, except `config/`, `data/in_play/`, `data/bars/`, `data/universe/`, `docs/`, `variants/` and `runs/`.

## Scope

**In:**

- **The download** (`uv run python -m trading_desk.data in-play`), resumable and only for the development period. Nothing from June 1, 2026 on is requested. Two steps:
  1. The 5-min bars from 09:30 to 09:45 of each month's 500 stocks, for that month and the 14 sessions before it.
  2. For the stocks selected each day: the regular-session 5-min bars of that day and the 14 sessions before it, and the 1-min bars of that day.
- **The selection rule** (`slots/selection/in_play.py`). Once a day, at 09:45:
  - Relative volume is the volume from 09:30 to 09:45 divided by its average over the 14 earlier sessions, adjusted for splits.
  - A stock needs opening bars today and in all 14 earlier sessions.
  - Its last price at 09:45, as it really traded, must be US$50 or more.
  - The 10 with the highest relative volume are watched for the rest of the day. Ties go in alphabetical order. If fewer qualify, only those are watched.
  - The download and the backtest use the same function, so they cannot select different stocks.
- **Unusable days:** 1B does not trade on October 25, 2021 or January 24, 2023. Its averages skip both and use earlier sessions.
- **The engine with a list of stocks that changes:** a card with this selection runs month by month, loading only that month's selected stocks. Equity is carried over as before. V0 and the other cards keep their current path.
- **The card** `variants/v-1b-in-play.yaml`. It extends V0 and changes only the selection.
- **A no look-ahead test:** changing any bar after 09:45 does not change that day's selection, and nothing is selected before 09:45.
- **The run of 1B** with the existing `compare` command. It adds the trial and its row in `docs/reports/stage-1.md`, with how many different stocks were traded and how often they were base stocks.
- **The verdict of E4** in `DECISIONS.md`, with a table of the five variants.
- **The champion** (`variants/champion.yaml`), with its card and whether it is provisional.
- **Only if 1B passes the rule of spec 04:** random entries on the stocks that 1B selected each day, with 20 seeds. 1B becomes champion only if the low end of the 90% interval of its mean R minus the random one is above zero.

**Out of scope (for future specs):**

- 1C, or any use of news in the selection.
- Other values of the rule: number of stocks, minimum price, opening minutes or days in the average.
- Combining 1B with the signals of spec 04.
- The full 5-min history of the 500 stocks.
- Momentum, rebound and the search for a profitable strategy.
- Any change to V0, its signal, exit, sizing, queue, risk engine or simulator.
- Filters, the ML model and calibration (E5).
- Live selection and live data (E6).
- The locked period (E12).

## Data model

### Card (`variants/v-1b-in-play.yaml`)

```yaml
id: v-1b-in-play
hypothesis: "Stocks trading far more than usual in the first 15 minutes have a reason to move that day, so their breakouts of the opening range go further than those of 10 fixed stocks."
extends: v0-base
slots:
  selection: {impl: in_play, top: 10, min_price: 50.0, opening_minutes: 15, lookback_sessions: 14}
requires: []
accept_if: {metric: expectancy_r, min_improvement: 0.05, ci: 0.90}
```

`opening_minutes` accepts only 15 and `lookback_sessions` only 14: the stored data covers nothing else.

### Downloaded bars (`data/in_play/`, not in git)

| File | Content |
|---|---|
| `opening/<month>.parquet` | 5-min bars from 09:30 to 09:45 of the month's 500 stocks, for the month and the 14 usable sessions before it |
| `5min/<month>.parquet` | Regular-session bars of the stocks selected in the month: each selected day and the 14 usable sessions before it |
| `1min/<month>.parquet` | Regular-session bars of each selected stock, only on the day it was selected |

- The columns are those of `data/bars.py`, plus `symbol`. Prices are raw, and splits are applied when reading.
- `symbol` is the one the company had when the month's list was made, as in `data/universe/`.
- Each file records the last session it covers, so a finished month is not requested again.
- The selection is not stored. It is calculated from `opening/`, and a selected stock with no bars in `5min/` is an error, never skipped in silence.
- They are read only through `data/history.py`, which refuses the locked period.

### Days that 1B does not trade (`config/in_play_skip.yaml`)

```yaml
- session: 2021-10-25
  reason: Alpaca has only the 09:30 bar for several stocks, and it is not known for how many of the 500.
- session: 2023-01-24
  reason: The NYSE opened without its opening auction, which affected most of its stocks.
```

It is separate from `config/bad_sessions.yaml`, which lists stocks one by one and also applies to V0.

### Selection

```python
@dataclass(frozen=True)
class Opening:               # one stock at 09:45
    symbol: str
    rel_volume: float        # volume from 09:30 to 09:45 / its average over the 14 earlier sessions
    last_price: float        # real US$, not split-adjusted
```

`MarketView` gets one new method, `openings()`. It returns the day's `Opening` list from 09:45 on, and nothing before that. The `in_play` slot filters by price, sorts and takes the first 10.

This is not the `rel_volume` that orders the queue: that one keeps changing during the day, and does not change in this spec.

### Champion (`variants/champion.yaml`)

```yaml
card: v0-base
provisional: true            # it did not show an edge: it is only the base for E5
since: 2026-12-28            # the date of the verdict
reason: "No E4 variant passed the rule."
```

The values shown are those for the case where 1B does not pass. `eval/champion.py` reads the file and rejects a card with no entry in `variants/trials.yaml`.

### Unchanged

`variants/trials.yaml`, the run folder and the trade and decision tables keep their format. After this spec there are 6 trials.

## Implementation plan

Each step includes its tests and leaves `uv run pytest`, `uv run ruff check .` and the existing commands working. The user makes the commits.

**Before the code**

1. **Decisions.** Check that the six decisions listed at the top of this spec are in `DECISIONS.md`, and update `docs/technical-design.md` where they change it (1B, and the final evaluation after the later search).

**Data and selection**

2. **Skipped days** (`config/in_play_skip.yaml` and its loader). Tests: both days are read, and V0's unusable sessions do not change.
3. **Opening bars** (`data/in_play.py`): download `opening/`, and its reader in `data/history.py`. Tests with a fake client: an interrupted download continues, a finished month is not requested again, and locked dates are refused.
4. **Relative volume and selection** (`features/indicators.py` and `slots/selection/in_play.py`): one function for the download and the backtest. Tests on hand-made bars: a split inside the 14 sessions, a missing session, a skipped day, the US$50 limit in real prices, a tie, and fewer than 10 stocks.
5. **Bars of the selected stocks:** download `5min/` and `1min/`, with their readers. Test: every selected stock has its day and its 14 earlier sessions.
6. **Download everything** with `uv run python -m trading_desk.data in-play`. First one month, to measure time and size, then the rest. Check that base stocks have the same bars as in `data/bars/`, and write the result in `DECISIONS.md`.

**Engine**

7. **`MarketView.openings()`.** Tests: nothing before 09:45, and changing any later bar does not change the list.
8. **Month by month** (`engine/replay.py`): a card with `in_play` loads each month's selected stocks and carries equity over. Tests: two months in a row on made-up data, no trades on skipped days, a selected stock with no bars is an error, and V0's January 2020 run stays identical.
9. **The card** `variants/v-1b-in-play.yaml` and its registry entry. Tests: it loads, changes only the selection, and rejects other values of `opening_minutes` and `lookback_sessions`.

**Run and verdict**

10. **The report** (`eval/stage1.py`): the 1B row, how many different stocks were traded and how often they were base stocks. Test: the rows of the five recorded cards do not change.
11. **Commit, and run 1B once** with `uv run python -m trading_desk.eval compare variants/v-1b-in-play.yaml`. Before it, time January 2020 without looking at its returns. After it, check some trades by hand against the bars.
12. **Only if 1B passes:** adapt `eval/random_entries.py` and `eval/seeds.py` to draw among the stocks selected each day, commit, and run the 20 seeds. If it does not pass, this step is skipped and that is written down.
13. **The champion** (`variants/champion.yaml` and `eval/champion.py`). Tests: it reads the card, and rejects one with no trial.
14. **Close.** The result of 1B and the verdict of E4 in `DECISIONS.md`, whatever they are; the new command in `CLAUDE.md`; the status in `README.md`; and E4.2 and E4.6 ticked in the backlog.

## Acceptance criteria

**Data**

- [ ] `uv run python -m trading_desk.data in-play` downloads the opening bars and the bars of the selected stocks. Running it again writes no files.
- [ ] After an interruption, it requests only what is missing.
- [ ] No file in `data/in_play/` has a bar from June 1, 2026 on, and its readers raise `LockedPeriodError` for those dates.
- [ ] Every selected stock has its 5-min bars for that day and the 14 usable sessions before it.
- [ ] When a base stock is selected, its 5-min and 1-min bars are identical to those in `data/bars/`.

**Selection**

- [ ] Nothing is selected before 09:45, and the list does not change during the day.
- [ ] Changing any bar after 09:45 does not change that day's selection.
- [ ] At most 10 stocks are selected per day, all from that month's list and with a real price of US$50 or more at 09:45.
- [ ] A stock without opening bars today or in any of the 14 usable sessions before is not selected.
- [ ] A split inside the 14 sessions does not change the relative volume.
- [ ] 1B has no signals on October 25, 2021 or January 24, 2023, and neither day counts in an average.
- [ ] The download and the backtest select the same stocks every day.

**Engine**

- [ ] Equity at the start of each month is the one at the end of the month before.
- [ ] A selected stock with no stored bars stops the run with an error that names it.
- [ ] V0's run of January 2020 stays identical to `runs/v0-base/20261221-212713`.
- [ ] V0's card, signal, exit, sizing, queue, risk engine and simulator have no changes.

**Run of 1B**

- [ ] This spec and the card are in a commit earlier than the run.
- [ ] 1B ran once with `compare`, with no network access, over the 2,491 sessions of the development period.
- [ ] `variants/trials.yaml` has 6 entries, and the first 5 did not change.
- [ ] `docs/reports/stage-1.md` has the 1B row with each condition shown separately, how many different stocks were traded and how often they were base stocks.
- [ ] The deflated Sharpe uses the 6 trials.

**Verdict and champion**

- [ ] If 1B passes the rule, its 20 random seeds ran, and the comparison and its interval are in `DECISIONS.md`. If it does not, `DECISIONS.md` says that they were not needed.
- [ ] `variants/champion.yaml` names 1B only if it met the rule and beat random entries. Otherwise it names `v0-base`, with `provisional: true`.
- [ ] Reading a champion with no entry in `variants/trials.yaml` is an error.

**Close**

- [ ] The six decisions listed under "Before approval" are in `DECISIONS.md` in a commit earlier than the run.
- [ ] The result of 1B and the verdict of E4, with its five variants, are in `DECISIONS.md`, whatever they are.
- [ ] `uv run pytest` and `uv run ruff check .` pass.

## Decisions

**Scope**

- **Yes:** one spec for what is left of E4. The new data and engine path can only be checked by running 1B, and the verdict is short.
- **No:** momentum, rebound or other strategies here. That search comes after the ML model and the agents.

**Selection**

- **Yes:** 10 stocks, as many as V0 watches. Only which stocks changes.
- **No:** 20 stocks. It would also change how many signals compete for the 3 positions.
- **Yes:** select once, at 09:45. V0's signal cannot fire before its 15-min range ends, so no entry is lost.
- **No:** add stocks that become active later in the day. It would be another rule, with its own hypothesis.
- **Yes:** compare the opening volume with the same 15 minutes of earlier days. The open always trades more than the rest of the day.
- **Yes:** a minimum of US$50, the rule used for the base stocks. One cent is then at most 0.02% of the price, the simulated slippage.
- **No:** US$5, the minimum of the day-trader-skill scanner. A one-cent tick would cost up to ten times the simulated slippage.
- **Yes:** require all 14 earlier sessions. A new listing has no usual volume to compare with.

**Data**

- **Yes:** download in two steps. The opening bars decide which stocks need the rest.
- **No:** the full 5-min history of the 500 stocks, about 7 hours and 4 to 6 GB. Nothing in E4 needs it.
- **Yes:** 1B skips October 25, 2021 and January 24, 2023 completely. They are 2 of 2,491 sessions, and which of the 500 stocks are affected is not known.
- **No:** add those days to `config/bad_sessions.yaml`. It would change V0, whose result is already recorded.
- **Yes:** trade on days of spin-offs and special dividends, which replaces the rule of E2.6. 1B uses no price from earlier days, and Alpaca's list of events has shown errors.
- **Yes:** calculate the selection each time instead of storing it. A stored list could stop matching the rule.

**Engine**

- **Yes:** load month by month. Symbols are the ones of each month's list, and about ten years of changing stocks would not fit well in memory at once.
- **Yes:** V0 and the other cards keep their current path, so their recorded results stay valid.

**Verdict**

- **Yes:** the same rule as the other E4 variants, against V0. Changing it for the last one would make the verdicts not comparable.
- **Yes:** write the random-entries test now, and code it only if 1B passes. It takes 20 runs and cannot rescue a variant that failed.
- **Yes:** draw random entries among the stocks 1B selected that day. It isolates the entry signal; the comparison with V0 already measures the selection.
- **Yes:** if 1B does not pass, V0 is a provisional champion. E5 needs a base to measure its filters, not a proof that V0 makes money.
- **No:** stop the project, or adjust a variant, because none passed. The goal now is to build the ML model and the agents.
- **Yes:** the champion lives in `variants/champion.yaml`, so E5 reads it from code.
- **Yes:** the locked period waits until the later search for a profitable strategy ends. Used now, it could not judge that strategy.

## Risks

| Risk | Mitigation |
|---|---|
| Real slippage is higher than 0.02% in stocks with unusual activity, so 1B looks better than it is | The US$50 minimum keeps the tick small, and the report shows the mean R before slippage. If 1B passes, the verdict states this limit |
| High opening volume often comes from a buyout offer: the price barely moves again, and a very close stop makes slippage weigh more | The report gives the median stop distance. No filter is added after seeing it: it would be a new variant |
| The downloaded data has errors not seen before, as in the splits of E2.6 | Base stocks are checked against `data/bars/`. An error is corrected only if shown in the data, never because of its effect on the result, and is written in `DECISIONS.md` |
| An error is found after the run | The rule of spec 04: the trial is replaced by hand, with a note, and still counts as one |
| A company changes symbol or record during the month, and its bars stop | It is no longer selected once its opening bars are missing. The number of cases is written with the download result |
| A stock is halted after being selected, and a position cannot be closed on time | The simulator's current rules apply. If a day ends with an open position the run stops with an error, and the rule for that case is written before running again |
| Some companies that disappeared before August 2018 are missing from the monthly lists | Already declared in E2.6 as a small bias. The report repeats it |
| The download takes much longer than estimated | One month is measured first. It can be stopped and continued |
| Six trials on the same history make a lucky result more likely | The deflated Sharpe counts all six, a variant that passes faces random entries, and the locked period stays unused |

## What is **not** in this spec

- 1C, news, or other values of the selection rule.
- Combining 1B with other signals.
- The full 5-min history of the 500 stocks.
- Momentum, rebound or the search for a profitable strategy.
- Changes to V0, the risk engine or the simulator.
- Filters, the ML model and calibration (E5), and live trading (E6).
- The locked period (E12).

Each of those goes in its own spec.
