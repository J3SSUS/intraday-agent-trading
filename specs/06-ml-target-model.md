# SPEC 06 — ML model 5D: how much will a signal earn?

> **Status:** Draft
> **Depends on:** SPEC 01 (market view), SPEC 02 (simulator and run folders), SPEC 03 (intervals and MLflow), SPEC 05 (champion and 1B data)
> **Backlog:** E5, tasks E5.4, E5.5 and the 5D part of E5.6
> **Date:** 2026-12-28
> **Objective:** Find out whether an ML model, chosen among three algorithms, can tell which of the champion's signals earn more, and whether the best ones make money.

**Before approval,** these must be recorded in `DECISIONS.md`:

- 5D is chosen among a linear model, Random Forest and LightGBM, instead of being LightGBM from the start. A constant is the reference.
- The model predicts the net result of the signal in R, and not the probability of reaching the target. A probe with data up to 2023 showed that how a trade ends is easy to predict and says little about what it earns. The filter's threshold, and the probability that 6B needs, are settled in the next spec.
- It learns from every signal of the champion that arrived in time to enter, each simulated on its own, and not only from the ones that were filled.
- Optuna is added as a dependency: 50 trials per algorithm, scored by the squared error over 6 yearly folds, 2018 to 2023.
- January 2024 to May 2026 is set aside and evaluated once, with the chosen model. This is not the locked period, which stays unused.
- The model is useful only if, on that stretch, both are met with the whole 90% interval above zero:
  1. The mean R of its best-valued signals minus that of the rest.
  2. The mean R of its best-valued signals.

  The best-valued ones are those above a cut fixed with earlier data: the one that leaves 20% of the 2018 to 2023 predictions above it.
- The two probes of December 28, 2026 and their 9 combinations. They already used the years 2018 to 2023.

Paths such as `ml/dataset.py` are relative to `src/trading_desk/`, except `docs/`, `runs/`, `mlruns/`, `variants/` and `data/universe/`.

## Scope

**In:**

- **One command,** `uv run python -m trading_desk.ml`, with three steps:
  1. `dataset`: builds the table of signals, with their result and features.
  2. `select`: tunes and compares the models with signals up to 2023 only.
  3. `final`: trains the chosen model on everything up to 2023 and evaluates it on January 2024 to May 2026. It refuses to run a second time.
- **The signals:** those in the champion's recorded run, found through `variants/champion.yaml` and `variants/trials.yaml`. Signals after the last entry time are left out.
- **The result of each signal** (net R, and whether it ended at the target, the stop or neither), from the existing simulator with its costs, as if it were the only position. A signal cancelled by a gap at the open is left out and counted.
- **28 features,** all known at the close of the signal bar and defined below: 16 about the signal, the trend, volatility, levels and the market, and 12 about direction, strength and cost.
- **Both possible champions:** the same features for V0 and 1B. If 1B wins, its daily bars come from `data/universe/`.
- **A no look-ahead test:** changing any bar after a signal does not change its features.
- **Four candidates:** a constant, a linear model, Random Forest and LightGBM. All of them predict R.
- **Two comparisons that are not candidates:**
  - A simple rule, the widest stop: what a filter would do without any model, since a wide stop pays less slippage in R.
  - A logistic regression with fixed parameters that predicts how the signal ends. It gives the probabilities, with their Brier score and calibration curve.
- **Tuning:** 50 Optuna trials for each of the three algorithms, with a fixed seed. Each trial is scored by its mean squared error over 6 folds that validate on 2018 to 2023 and train on everything earlier, with 10 empty sessions in between.
- **The single evaluation:** the two conditions above, with their intervals, and the same numbers for the widest stop.
- **What it leaves:**
  - `docs/reports/ml-5d.md`, in git: the four candidates, the final evaluation, also by year, and which features weigh most.
  - `runs/ml/<date>/`, local: the models with their training dates, and the predictions for every signal from 2018 on, always from a model trained on earlier data.
  - Every trial in MLflow.
- **The result** in `DECISIONS.md`, whatever it is.

**Out of scope (for future specs):**

- Using the model as a filter, the threshold it will use and any backtest with it (SPEC 07).
- 5B, 5C, 5E, 5F and the verdict of E5.
- Sizing by probability (6B).
- Other algorithms, neural networks or combining models.
- More features, news, or pre-market data, which 1B does not have.
- The symbol or the year as features.
- Retraining as time passes, and live predictions (E6).
- Any change to the engine, the simulator, the risk engine or the cards.
- The locked period (E12).

## Data model

### A run of the model (`runs/ml/<YYYYMMDD-HHMMSS>/`, not in git)

| File | Written by | Content |
|---|---|---|
| `signals.parquet` | `dataset` | One row per signal: its result and its features |
| `dataset.json` | `dataset` | Champion card and run, commit, and how many signals were left out and why |
| `selection.json` | `select` | Best parameters and fold scores of each candidate, the chosen one and its cut |
| `models/<year>.joblib`, `models/final.joblib` | `select`, `final` | The chosen model of each fold, and the final one |
| `predictions.parquet` | `select`, `final` | The predictions for every signal from 2018 on |

They are read only through `data/ml_runs.py`, which refuses the locked period.

### Signals (`signals.parquet`)

- **Key:** `session`, `symbol`, `signal_time`.
- **Result:** `r_multiple` is the net result in R, what the model predicts. `outcome` is `target`, `stop` or `neither`. Neither is ever a feature.

| Feature | Definition, at the close of the signal bar |
|---|---|
| `minutes_since_open` | Minutes since 09:30 |
| `stop_distance` | 1 - reference stop / close |
| `breakout_in_range` | (close - `or15_high`) / (`or15_high` - `or15_low`) |
| `rel_volume` | The one of the market view |
| `vwap_dist`, `ema20_15m_dist`, `sma50_dist` | close / value - 1 |
| `rsi14_5m` | The one of the market view |
| `atr_pct` | `atr14` / close |
| `range_in_atr` | (`or15_high` - `or15_low`) / `atr14` |
| `gap_in_atr` | (first open of the day - `prev_close`) / `atr14` |
| `prev_high_dist`, `high_5d_dist` | close / level - 1 |
| `spy_change` | SPY's last close / its first open of the day - 1 |
| `spy_volatility` | Standard deviation of SPY's 5-min returns since the open |
| `vix_prev` | VIX close of the previous session |
| `strength_vs_spy` | Change of the stock since the open - that of SPY |
| `peers_up`, `peers_change` | Share of the other stocks watched that day that are above their open, and their mean change since it |
| `bar_volume` | Volume of the signal bar / mean of the day's earlier bars |
| `bar_close_place` | (close - low) / (high - low) of the signal bar |
| `bar_size_in_risk` | (high - low) of the signal bar / risk, where risk is close - reference stop |
| `range_direction` | (close at 09:45 - first open) / (`or15_high` - `or15_low`) |
| `room_to_prev_high` | (`prev_high` - close) / risk |
| `yesterday_change`, `month_change` | Change of the daily close in the last day, and in the last 20 |
| `spy_vwap_dist` | SPY's last close / its VWAP - 1 |
| `cost_in_risk` | Slippage of both sides x close / risk |

A value that cannot be computed is empty. LightGBM takes it as it is. The linear model and Random Forest use the median of their own training data.

### Candidates (`ml/models.py`)

| Candidate | Tuned by Optuna |
|---|---|
| `constant` | Nothing: the mean R of the training data |
| `linear` | Elastic net: `alpha` 0.0001 to 10 (log), `l1_ratio` 0 to 1. Features are standardized |
| `random_forest` | `n_estimators` 200 to 1,000, `max_depth` 2 to 20, `min_samples_leaf` 5 to 1,000 (log), `max_features` 0.1 to 1, `max_samples` 0.3 to 1 |
| `lightgbm` | `learning_rate` 0.005 to 0.3 (log), `n_estimators` 50 to 1,500 (log), `num_leaves` 2 to 255 (log), `max_depth` 2 to 12, `min_child_samples` 5 to 1,000 (log), `feature_fraction` 0.3 to 1, `bagging_fraction` 0.4 to 1, `lambda_l1` and `lambda_l2` 0.0001 to 100 (log), `min_split_gain` 0 to 1 |

The three algorithms also tune `half_life_years`: 1, 2, 4 or none. It gives recent signals more weight in training: with 2, one from two years earlier counts half. None gives them all the same weight. It is measured back from the last training session.

The ranges are wide on purpose, so the data decides how simple each model is. The report marks any chosen value that sits at the edge of its range.

The logistic regression of the comparison is not tuned: `C` 0.01, standardized features and no other weights.

### Predictions (`predictions.parquet`)

`session`, `symbol`, `signal_time`, `split` (`validation` or `final`), `trained_through`, `predicted_r`, `p_target`, `p_stop` and `p_neither`. The three probabilities come from the logistic regression.

- 2018 to 2023 come from the fold that did not see that year. The cut is the 80th percentile of these `predicted_r`.
- January 2024 on comes from the final model.

### The single evaluation (`docs/reports/ml-5d.json`, in git)

It records the champion, the run, the commit, the chosen model, its cut and its scores. If the file exists, `final` refuses to run, whatever the folder.

### Unchanged

The cards, `variants/trials.yaml`, the run folders of the engine and their formats.

## Implementation plan

Each step includes its tests and leaves `uv run pytest`, `uv run ruff check .` and the existing commands working. The user makes the commits.

**Before the code**

1. **Decisions.** Check that the decisions listed at the top of the spec are in `DECISIONS.md`, and update `docs/technical-design.md`. Check that `variants/champion.yaml` exists.
2. **Dependencies.** Add `scikit-learn`, `lightgbm` and `optuna`. Test: the three import on this Mac.

**Signals**

3. **Results** (`ml/outcomes.py`): each signal goes alone through the existing simulator. Tests: target, stop, neither and a gap. For signals that V0 filled, exit reason and R match its recorded trades, except on days closed by the daily loss limit.
4. **Features** (`ml/features.py`), read through the market view. Tests: each one against a value worked out by hand, and changing any later bar changes none.
5. **1B's daily bars** from `data/universe/`, without touching the engine. Test: the same 28 features come out for a V0 card and a 1B card.
6. **The `dataset` step** (`ml/__main__.py`), with its files and the reader `data/ml_runs.py`. Tests: signals after the last entry time are left out and counted, and locked dates are refused.

**Models**

7. **Folds** (`ml/folds.py`). Tests: 6 folds, 10 empty sessions before each validation year, and no session on both sides.
8. **Candidates** (`ml/models.py`). Tests: the same seed gives the same result, medians come only from the training data, and the probabilities of the logistic regression add up to 1.
9. **The `select` step:** Optuna, MLflow, the choice and its cut. Tests: it never reads a signal from 2024 on, it finds a planted pattern, and on pure noise the final evaluation says "no advantage".
10. **The `final` step and the report** (`ml/report.py`). Tests on made-up data: both conditions, their intervals, the widest stop, and a second run is refused.

**Run and close**

11. **Commit, build the real dataset, and time 3 trials of each algorithm** without looking at their scores. If all 900 fits would take more than 3 hours, stop and decide with the user.
12. **Run `select`,** and write down the chosen model before going on.
13. **Commit, and run `final` once,** after the user confirms.
14. **Close.** The result in `DECISIONS.md`, whatever it is; the new command in `CLAUDE.md`; the status in `README.md`; and E5.4 and E5.5 ticked in the backlog. E5.6 stays open: 5B and 5C are missing.

## Acceptance criteria

**Signals**

- [ ] `dataset` finds the champion's run through `variants/champion.yaml` and `variants/trials.yaml`, and works with a V0 card and with a 1B card.
- [ ] Every signal of that run is in `signals.parquet`, or counted in `dataset.json` with the reason it was left out.
- [ ] For the signals that the champion filled, the exit and R match its recorded trades, except on days closed by the daily loss limit.
- [ ] Changing any bar after a signal does not change its features.
- [ ] No signal is from June 1, 2026 on, and the reader raises `LockedPeriodError` for those dates.

**Selection**

- [ ] `select` never reads a signal from January 1, 2024 on.
- [ ] There are 6 folds, 2018 to 2023. Each one trains only on earlier sessions, with 10 empty ones before its validation year.
- [ ] Each algorithm has exactly 50 trials, all of them in MLflow.
- [ ] Running `select` again on the same signals gives the same choice and the same scores.
- [ ] The parameter ranges are those of this spec, in a commit earlier than the run.
- [ ] `selection.json` has the four candidates with their score in each fold, whichever wins.

**Final evaluation**

- [ ] The chosen model and its parameters were written down before `final` ran.
- [ ] `final` ran once, and a second attempt is refused, also from another folder.
- [ ] The final model was trained only on sessions up to 2023, without the last 10.
- [ ] The cut was fixed with predictions up to 2023, and is in `selection.json` before `final` runs.
- [ ] The report gives both conditions separately, each with its 90% interval, and the same numbers for the widest stop.
- [ ] The report gives the Brier score and the calibration curve of the logistic regression.
- [ ] The report says "useful" only if both conditions are met, and "no advantage" otherwise.
- [ ] The report says how many configurations were tried, and which features weigh most.

**Output for SPEC 07**

- [ ] Every usable signal from 2018 on has one row in `predictions.parquet`.
- [ ] Each row has its predicted R and three probabilities that add up to 1, and `trained_through` is earlier than its session.

**Close**

- [ ] The engine, the simulator, the risk engine and the cards have no changes, and `variants/trials.yaml` has no new entries.
- [ ] The decisions listed under "Before approval" are in `DECISIONS.md` in a commit earlier than `select`.
- [ ] The result is in `DECISIONS.md`, whatever it is.
- [ ] `uv run pytest` and `uv run ruff check .` pass.

## Decisions

**Scope**

- **Yes:** the model alone, with no filter. Whether something can be predicted and whether that improves the trades are two questions. If the answer to the first is no, SPEC 07 can leave 5D out.
- **Yes:** the champion is read from `variants/champion.yaml`. The same code works whether V0 or 1B wins.
- **No:** wait for 1B's result to write this spec. The features exist for both.

**Goal and signals**

- **Yes:** predict R. In the probes, on 2018 to 2023, the models that predicted the ending beat a constant by far. Yet with the same features and the same kind of model, predicting R separated the good trades better all four times.
- **No:** choose by how well the ending is predicted. A wide range or little time left makes both the target and the stop unlikely: easy to predict, and of little use to a filter.
- **Yes:** keep the ending as a comparison. 5D's calibration (E5.6) and 6B need probabilities.
- **Yes:** every signal, also the rejected ones. Most were rejected because three positions were already open, not because they were worse, and they add almost 50% more data.

**Features**

- **Yes:** the same 28 for V0 and 1B.
- **Yes:** keep the 12 added in the second probe, although their gain was not clear. The tuning decides how much to use them, and choosing features by hand after seeing results would be one more trial.
- **No:** the symbol or the year. The model could memorize them, and neither helps with a new stock or a new year.
- **No:** the pre-market high. 1B has no pre-market bars.

**Models and tuning**

- **Yes:** three algorithms, from simple to complex, against a constant. LightGBM alone would not show whether its complexity is needed.
- **No:** XGBoost or CatBoost. They are too similar to LightGBM, and would only add trials.
- **Yes:** 50 trials for each algorithm. With a signal this weak, a longer search mostly fits noise.
- **Yes:** wide ranges, from very simple models to complex ones. The folds decide, not a guess made beforehand.
- **Yes:** tune how much recent signals weigh. The market changes, and the folds show whether forgetting old years helps.
- **No:** change the ranges after seeing the scores of 2024 onward.
- **Yes:** yearly folds in order of time. Random folds would train on the future.
- **No:** nested validation. The final stretch decides, and it is equally clean without it, with about a third of the fits.
- **Yes:** 10 empty sessions between training and validation, the length of the blocks used for the intervals.
- **Yes:** choose by the squared error of R over every signal. The result of the best 20% alone depends on few trades and is much noisier.

**Final evaluation**

- **Yes:** January 2024 to May 2026, about 24% of V0's signals. From 2025 on there would be too few for a precise answer.
- **Yes:** once, with a record in git that prevents a second time.
- **Yes:** two conditions, as in E4. Being better than the rest is not enough if the best ones still lose money.
- **Yes:** the best 20%, the share used in the probes. It is not tuned.
- **Yes:** fix the cut with earlier data. Live, nobody knows how the year will rank its signals.
- **No:** require the model to beat the widest stop. It is shown next to it, so that a gain that only comes from paying less slippage is visible.
- **Yes:** if no algorithm beats the constant in the folds, the best of the three is still evaluated, and the report shows both results. Only the final stretch decides the verdict.

**Storage**

- **Yes:** a command instead of a notebook. It can be tested, and it repeats the same way.
- **Yes:** the trials stay out of `variants/trials.yaml`. They are model configurations, not strategies, and the report gives their number.

## Risks

| Risk | Mitigation |
|---|---|
| The model finds nothing useful, because the breakout signal is weak | It is a valid result and is reported as such. SPEC 07 then leaves 5D out |
| The probes chose this goal after seeing 2018 to 2023, and theirs was the best of 9 combinations | Those years do not decide. 2024 onward was not loaded in the probes |
| The best 20% of the final stretch are about 700 signals: a small gain may not be told apart from luck | The interval says so, and "no advantage" means "not shown", not "proven absent" |
| The cut leaves more or less than 20% of the final signals above it | The report gives the real share |
| V0's overall results from 2024 to 2026 were known before this spec | The model never sees them, and its features, ranges and rule are fixed before the run. The report says it |
| The predictions of 2018 to 2023 look better than they are: those years chose the model | They are marked as `validation`. SPEC 07 must base its verdict on 5D on 2024 onward |
| SPEC 07 will use 2024 to 2026 again, so that stretch will not be new for the filter | SPEC 07 has to declare it. The locked period stays unused for the end |
| Signals of the same day move together, so there is less evidence than rows | The interval resamples blocks of 10 sessions, not single signals |
| A feature uses something not yet known | They are read through the market view, and a test changes the later bars |
| The market changes, and a model trained up to 2023 ages | The report gives the improvement by year. Retraining is for later |
| With 1B, spin-offs distort the values that use earlier days, such as the gap | Such days are few and are not corrected by hand. The report gives the most extreme values |
| With 1B, recent listings have no 50-day average | The value is left empty, and the report counts them |
| With 1B, some signals are missing or the daily bars do not match the 5-min ones | The `dataset` step counts every signal left out, with its reason |
| With wide ranges and up to 11 parameters, 50 trials do not find the best values, or fit noise | Each trial is scored over six different years, and the final stretch decides. The report shows how the best score improved trial by trial |
| The 900 fits take too long | Three trials of each algorithm are timed first |
| Results change with another version of a library | The versions are fixed in `uv.lock`, and the seed and commit are stored with the run |

## What is **not** in this spec

- The model as a filter, its threshold, or a backtest with it.
- 5B, 5C, 5E, 5F and the verdict of E5.
- Sizing by probability.
- Other algorithms or features.
- Changes to the engine, the simulator, the risk engine or the cards.
- Live predictions and retraining.
- The locked period (E12).

Each of those goes in its own spec.
