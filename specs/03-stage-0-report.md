# SPEC 03 — Stage 0 report: comparisons, metrics and MLflow

> **Status:** Implemented.
> **Depends on:** SPEC 01 (market view and risk engine), SPEC 02 (backtest engine, cards and run folder)
> **Backlog:** E3, tasks E3.8, E3.9, E3.10 and E3.11
> **Date:** 2026-12-21
> **Objective:** Produce, with one command, a reproducible report that says whether base V0 has an edge over random entries, with buy-and-hold SPY as a reference.

**Before approval,** these must be recorded in `DECISIONS.md`:

- MLflow stores its runs in local SQLite (`mlruns/mlflow.db`), instead of the files named in the design.
- The rule for "the base has an edge", written before any random run: with 90% intervals, both V0's mean R and its difference against random entries are above zero.
- How random entries are drawn, and that they and SPY do not count as trials.
- The SPY dividend of June 15, 2018 (US$1.2456), added from a reviewed file.

Paths such as `eval/metrics.py` are relative to `src/trading_desk/`, except `config/`, `docs/`, `variants/`, `runs/` and `mlruns/`.

## Scope

**In:**

- **Reading a run** (`data/runs.py`): the only reader of a run folder's Parquet files, so the rule "only `data/` reads Parquet" stays as it is. It rejects a run that reaches the locked period.
- **Daily equity:** rebuilt from `trades.parquet` and the calendar. Sessions with no trades count as a 0% return. V0 is not run again.
- **Random entries** (`eval/random_entries.py`): a signal that never looks at whether the price is rising.
  - Each stock fires on a random share of its sessions, equal to V0's share for that stock.
  - The time and the stop distance, in widths of the 15-min range, are copied together from a random V0 signal. On 13:00 closes, they come from V0's signals on short sessions.
  - Exit, sizing, queue, risk engine and simulator are V0's own.
  - 20 fixed seeds, 4 at a time. Finished seeds are kept and reused.
- **One change to the engine:** `Backtest` and `Chain` accept a signal object that replaces the card's. Random entries are not in the slot registry, so no card can use them.
- **Buy-and-hold SPY** (`eval/benchmark.py`): bought at the first open and sold at the last close, with 0.02% slippage per side and dividends reinvested.
- **The missing SPY dividend** (`config/dividends_review.yaml`): added when dividends are read, with its sources.
- **Metrics** (`eval/metrics.py`): net return, expectancy in R, maximum drawdown, Sharpe, win rate and number of trades. SPY has no R, win rate or number of trades.
- **Intervals** (`eval/bootstrap.py`): 90%, from 10,000 resamples of blocks of 10 sessions with a fixed seed. V0 and random entries are compared on the same resampled sessions.
- **Deflated Sharpe** (`eval/deflated_sharpe.py`) and the list of trials (`variants/trials.yaml`), which starts with V0.
- **The verdict** (`eval/verdict.py`): the two conditions of the rule, each reported separately.
- **MLflow** (`eval/tracking.py`): V0, each random seed, SPY and the report are logged in `mlruns/mlflow.db`.
- **The report** (`docs/reports/stage-0.md`), in git, with an equity chart. Besides the metrics, it states:
  - V0's result before slippage;
  - how often the 25% position limit reduced a trade, and the risk really taken;
  - results per year and per exit reason;
  - the number of trials, and that V0's result was known before this spec.
- **The command** `uv run python -m trading_desk.eval stage0 <run folder>`. If it is interrupted, it continues with the missing seeds.
- **The result in `DECISIONS.md`,** whatever it is.

**Out of scope (for future specs):**

- Comparing a variant with the champion and applying `accept_if` (E4.1).
- Any new variant, or any change to V0, its card or the risk limits.
- Tuning V0 with what the report shows.
- The locked period (E12).
- Making the engine faster.
- Agent metrics and calibration (E5, E7).
- The MLflow server, the model registry and the dashboard (E6).
- Interest on cash, taxes and variable slippage.

## Data model

### Files added to git

```yaml
# config/dividends_review.yaml
- symbol: SPY
  ex_date: 2018-06-15
  amount: 1.2456            # US$ per share, as published, rounded to 4 decimals
  sources:
    - https://www.digrin.com/stocks/detail/SPY/
    - https://www.slickcharts.com/symbol/SPY/dividend
```

An entry that is also in the downloaded table is an error, so a dividend is never counted twice.

```yaml
# variants/trials.yaml: one entry per card tried. Random entries and SPY are not trials.
- card: v0-base
  run: 20261221-212729
  sessions: 2491
  daily_sharpe: <written by the command>    # not annualized
```

The command adds the entry if the card has none. An existing entry with a different value is an error, never overwritten.

### Random entries

```python
@dataclass(frozen=True)
class Mark:                      # copied from one V0 signal
    time: time                   # New York time of the signal
    stop_widths: float           # (reference price - stop) / width of the 15-min range
    short_session: bool

@dataclass(frozen=True)
class RandomPlan:                # everything is drawn before the run starts
    seed: int
    entries: Mapping[tuple[str, date], Mark]
```

At the mark's time, the signal gives the bar's close as reference price, and as reference stop that close minus `stop_widths` times the width of that day's range. With no range or no bar at that time, there is no signal.

Runs go inside the folder of the V0 run they are compared with:

`runs/v0-base/20261221-212729/random/seed-01/` to `seed-20/`

Each has the four files of SPEC 02, and `run.json` also has `seed`. A seed is written to a temporary folder and renamed when complete, so a half-written one is never reused.

### Results

```python
@dataclass(frozen=True)
class Metrics:
    net_return: float            # 0.10 is +10%, over the whole period
    max_drawdown: float          # positive: 0.35 is a 35% fall from the peak
    sharpe: float                # annualized
    expectancy_r: float | None   # None for SPY
    win_rate: float | None
    trades: int | None

@dataclass(frozen=True)
class Interval:
    value: float
    low: float                   # 5th percentile
    high: float                  # 95th percentile

@dataclass(frozen=True)
class Verdict:
    expectancy: Interval         # V0's mean R
    versus_random: Interval      # V0's mean R minus the random one
    positive: bool               # expectancy.low > 0
    beats_random: bool           # versus_random.low > 0
    has_edge: bool               # both
```

### MLflow

Experiment `stage0`, in `mlruns/mlflow.db`, with files in `mlruns/artifacts/`. One parent run per report, and one child run for V0, for SPY and for each seed.

| Logged as | Content |
|---|---|
| Parameters | Card id, dates, git commit, seed, block length, resamples, interval level |
| Metrics | The six metrics, with `_low` and `_high` where there is an interval |
| Files | `card.yaml`, `run.json`, and on the parent run the report and its chart |

### Conventions

- **Daily return:** the day's P&L divided by the equity at the start of that day.
- **Sharpe:** mean over standard deviation of daily returns, times √252, with no risk-free rate.
- **Drawdown:** measured on equity at the end of each session, starting from the initial equity.
- **Win:** a trade with `pnl` above zero.
- **Random entries:** each metric is the mean of the 20 seeds, shown with the lowest and highest seed. For the difference in R, each resample draws the sessions and also the seeds.
- **SPY:** dividends are reinvested at the close of the ex-date.
- **Deflated Sharpe:** uses daily, non-annualized values and plain (not excess) kurtosis. With one trial, its benchmark is zero.
- **The report has no date or time of generation,** so the same inputs give an identical file.

## Implementation plan

Each step is one commit, includes its tests, and leaves `uv run pytest` and `uv run ruff check .` passing.

**Before the code**

1. `DECISIONS.md`: check that the four decisions listed at the top of this spec are recorded, and add any that is missing. State that V0's result was already known. Update the MLflow line in `docs/technical-design.md`.

**Inputs**

2. `data/runs.py`: read a run folder. Tests: a run that reaches the locked period is rejected, and so is a folder with a missing file.
3. `config/dividends_review.yaml` and a dividend reader in `data/history.py`. Tests: June 2018 is present, a duplicate is an error, and locked dates are refused.

**Metrics**

4. `eval/metrics.py`: daily equity and the six metrics. Tests: values worked out by hand, sessions with no trades, and V0's final equity equal to the one in `run.json`.
5. `eval/benchmark.py`: buy-and-hold SPY. Tests: a handmade case with one dividend, slippage and a split.
6. `eval/bootstrap.py`: block resampling and 90% intervals. Tests: same seed, same result; a series compared with itself gives a difference of zero; coverage is close to 90% on simulated data.
7. `eval/deflated_sharpe.py` and the reader and writer of `variants/trials.yaml`. Tests: a worked example from a cited source; one trial uses a benchmark of zero; a different value for an existing card is an error.

**Random entries**

8. `Backtest` and `Chain` accept a signal that replaces the card's. Test: without one, January 2020 gives the same trades as before the change.
9. `eval/random_entries.py`: the marks, the plan of each seed and the signal. Tests: same seed, same plan; each stock keeps V0's share of sessions; changing later bars changes no entry.
10. Run the seeds, 4 processes at a time, each in a temporary folder renamed when complete. Tests on a short range: an interrupted seed is repeated, and a finished one is reused.

**Report**

11. `eval/verdict.py`: the two conditions of the edge rule. Tests: the four combinations.
12. `eval/report.py`: `stage-0.md` and its chart, with `matplotlib` added. Test: the same inputs give an identical Markdown file.
13. `eval/tracking.py`: the MLflow runs, with `mlflow` added. Test: a temporary database holds one parent and its child runs, with no network access.
14. `eval/__main__.py`: the `stage0` command. Test: a short run from start to end with 2 seeds.

**Close**

15. Time one full seed and check its memory. If 4 at a time do not fit in 16 GB, use fewer. Then run the 20 seeds (rough estimate: 40 minutes) and write the report.
16. Write the result in `DECISIONS.md`, whatever it is. Update the status in `README.md`, and tick E3.8 to E3.11 in the local task list if their "done when" is met.

## Acceptance criteria

**Inputs**

- [ ] Only `data/` reads Parquet files: the existing test passes without a new exception.
- [ ] Reading a run whose dates reach 2026-06-01 raises `LockedPeriodError`.
- [ ] The SPY dividends of the development period include June 15, 2018 (US$1.2456), exactly once.

**Metrics**

- [ ] V0's equity rebuilt from `trades.parquet` ends at the `final_equity` of `run.json`, within US$0.01.
- [ ] The daily series has one value for each of the 2,491 sessions, including those with no trades.
- [ ] The six metrics match values worked out by hand on a small example.
- [ ] Every V0 metric except the number of trades has a 90% interval.
- [ ] The deflated Sharpe matches a worked example from a source cited in the test.
- [ ] With one trial, the deflated Sharpe uses a benchmark of zero, and the report says that nothing was discounted.
- [ ] `variants/trials.yaml` has one entry, V0. Running the command again does not add another.

**Random entries**

- [ ] The same seed gives identical `trades.parquet` and `decisions.parquet`.
- [ ] Changing the bars after an entry's signal does not change that entry.
- [ ] Before the risk engine, each stock's share of sessions with a signal is within 3 percentage points of V0's, on average over the 20 seeds.
- [ ] No card can name the random signal: `impl: random` is rejected on load.
- [ ] Without a replacement signal, the engine gives a `trades.parquet` identical to the stored January 2020 run (`runs/v0-base/20261221-212713`).
- [ ] After an interruption, the command runs only the seeds that are missing.

**Report**

- [ ] `uv run python -m trading_desk.eval stage0 runs/v0-base/20261221-212729` writes `docs/reports/stage-0.md` and its chart, with no network access.
- [ ] Running it again gives an identical `stage-0.md`.
- [ ] The report shows V0, random entries and SPY side by side, with their intervals or seed ranges.
- [ ] The report states V0's net return (-33.6%), its mean R before and after slippage, and how often the 25% limit reduced a trade.
- [ ] The report states the number of trials, the number of seeds and that V0's result was known before this spec.
- [ ] The report gives each condition of the edge rule separately, and then the verdict.
- [ ] MLflow has one parent run with 22 child runs: V0, SPY and 20 seeds. Each has its parameters and metrics.

**Close**

- [ ] The edge rule is in `DECISIONS.md` in a commit earlier than the first random run.
- [ ] The result is in `DECISIONS.md`, whatever it is.
- [ ] `uv run pytest` and `uv run ruff check .` pass.

## Decisions

**Random entries**

- **Yes:** draw the stock and the session, and copy the time and the stop distance from a V0 signal. Only the reason to buy changes, and both sides pay similar costs in R.
- **No:** the same stocks and days as V0 at another time. Those days are already known to have broken upwards, which would favor random entries.
- **No:** a uniform time and a fixed stop. It would mix the effect of the signal with the effect of the hour.
- **Yes:** the random signal stays out of the slot registry. It is a benchmark, not a variant, and no card should use it by mistake.
- **Yes:** the real engine for random entries. A faster, separate simulator could differ from V0's and spoil the comparison.
- **Yes:** 20 seeds. One could be lucky, and 100 would take over 3 hours for a small gain, since each seed already has thousands of trades.

**Statistics**

- **Yes:** 90% intervals, the level already in the cards' `accept_if`.
- **Yes:** resample blocks of 10 sessions. Trades of the same day resemble each other, so resampling them one by one would give intervals that are too narrow.
- **Yes:** the same resampled sessions for V0 and random entries. Market days affect both, and pairing them removes that noise.
- **Yes:** the edge needs a positive mean R and a positive difference against random entries. Beating random while losing money is not an edge.
- **No:** SPY as a condition. It is always invested and V0 only for a few hours a day. It is shown as a reference.
- **Yes:** the rule is applied although V0's result was already known. Only its comparison with random entries was unknown when the rule was written, and the report says so.
- **Yes:** trials are counted in `variants/trials.yaml`, in git. Counting MLflow runs would inflate the number with repetitions, and the count would be lost with the database.

**Data and tools**

- **Yes:** read V0's stored run. The engine is deterministic, so running it again adds nothing.
- **Yes:** the reader of runs lives in `data/`. The rule about Parquet does not need another exception.
- **Yes:** the missing dividend in a reviewed file. Written into the downloaded table, the next download would remove it.
- **Yes:** MLflow on local SQLite, its default since version 3.7. The file store named in the design is being phased out.
- **Yes:** the report in `docs/reports/`, in git. `runs/` and `mlruns/` stay local.
- **Yes:** one command that continues after an interruption. The seeds take a long time, and the task asks for a single command.
- **No:** a generation date in the report. It would make identical results look different.

## Risks

| Risk | Mitigation |
|---|---|
| The difference against random entries is too small to detect with this history | The report shows the interval and says "not distinguishable from random", not "equal to random" |
| Copying times and stop distances from V0's signals uses the whole period | It only shapes the benchmark, never a decision of V0. The report says so |
| The position limit makes results depend on the size cap more than on the risk per trade | The report gives the real risk per trade and how often the limit acted. R does not depend on the size |
| Daily equity hides falls within a day | The report says that the maximum drawdown uses end-of-day values |
| The interval of the maximum drawdown is unreliable, because resampling changes the order of the days | It is shown with that warning, and the verdict does not use it |
| The 10-session block is a choice | The report also gives the interval of the mean R with blocks of 5 and 20. The verdict uses only 10 |
| Four processes at a time use too much memory | One seed is measured first, and fewer run at once if needed |
| The change to the engine alters V0 | The January 2020 run must stay identical |
| A stored seed was made with different code | `run.json` keeps the commit, and the report warns if the seeds do not share one |
| The dividend from secondary sources is rounded | Four decimals change SPY's return by a negligible amount |

## What is **not** in this spec

- Comparing variants with the champion and applying `accept_if` (E4.1).
- New variants, or changes to V0, its card or the risk limits.
- Tuning V0 with what the report shows.
- The locked period (E12).
- A faster engine, agent metrics, calibration, the MLflow server or the dashboard.

Each of those goes in its own spec.
