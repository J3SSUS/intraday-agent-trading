# Stage 0: does base V0 have an edge?

**No: V0 does not meet the edge rule.**

| Condition | Value (90% interval) | Result |
| --- | ---: | ---: |
| 1. Mean R above zero | -0.039 (-0.058 to -0.020) | Not met |
| 2. Mean R above random entries | 0.014 (-0.002 to 0.030) | Not met |

The interval of V0's mean R is below zero, and V0 is not distinguishable from random entries with this history. A condition is met when the low end of its interval is above zero. The rule needs both, and was written in `DECISIONS.md` before any random run.

**V0's own result was already known when the rule was written** (-33.6%). Only the comparison with random entries was unknown.

## Results

From 2016-07-01 to 2026-05-29, 2,491 sessions, starting with US$100,000.

|  | V0 (90% interval) | Random entries (range of 20 seeds) | SPY (90% interval) |
| --- | ---: | ---: | ---: |
| Net return | -33.6% (-54.5% to -3.5%) | -49.6% (-63.1% to -35.4%) | 323.2% (79.8% to 877.7%) |
| Mean R per trade | -0.039 (-0.058 to -0.020) | -0.053 (-0.070 to -0.040) |  |
| Maximum drawdown | 37.6% (21.9% to 57.4%) | 52.4% (41.8% to 64.9%) | 33.8% (17.7% to 44.2%) |
| Sharpe, annualized | -0.48 (-0.98 to -0.00) | -0.81 (-1.18 to -0.50) | 0.92 (0.42 to 1.47) |
| Win rate | 40.9% (40.0% to 41.8%) | 40.9% (40.0% to 41.8%) |  |
| Trades | 10,076 | 10,780 (10,665 to 10,853) |  |

![Equity of V0, random entries and SPY](stage-0.png)

- **Random entries** use V0's stocks, exit, sizing, queue and risk limits. Only the reason to buy changes. Each value is the mean of the seeds.
- **SPY** is bought at the first open and held, with its dividends reinvested. It is a reference and not a condition: it is always invested, and V0 only for a few hours a day.
- **Deflated Sharpe:** 6.8% probability that V0's true Sharpe is above the benchmark, after 1 trial. With only one trial there is nothing to discount, and the benchmark is zero. Random entries and SPY are not trials.
- **Other block lengths:** V0's mean R is -0.039 (-0.058 to -0.019) with blocks of 5 and -0.039 (-0.057 to -0.021) with blocks of 20. The verdict uses only blocks of 10 sessions.

## Costs and risk

| V0 | Before slippage | After 0.02% per side |
| --- | ---: | ---: |
| Mean R per trade | 0.036 | -0.039 |
| Net return | 46.9% | -33.6% |

Slippage cost US$80,522. The first column takes the same trades with the same shares: with more equity, the real run would have bought more.

**The 25% position limit reduced 9,917 of 10,076 trades (98.4%).** V0 asks to risk 0.5% of the account per trade, and really risked 0.17% on average (median 0.14%). The returns in US$ therefore depend on the size limit more than on the risk per trade. R does not depend on the size.

## Per year

| Year | V0 trades | V0 mean R | Random mean R | V0 return | SPY return |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2016 | 485 | -0.106 | -0.119 | -5.2% | 7.9% |
| 2017 | 1,026 | -0.021 | -0.042 | 0.9% | 21.7% |
| 2018 | 1,026 | -0.052 | -0.087 | -7.8% | -4.5% |
| 2019 | 1,004 | -0.072 | -0.059 | -7.2% | 31.1% |
| 2020 | 1,006 | -0.005 | -0.041 | 3.1% | 18.5% |
| 2021 | 1,006 | -0.006 | -0.059 | -1.3% | 28.6% |
| 2022 | 1,012 | -0.097 | -0.054 | -14.2% | -18.2% |
| 2023 | 1,051 | -0.059 | -0.052 | -5.5% | 26.2% |
| 2024 | 1,014 | 0.019 | -0.017 | -0.2% | 24.9% |
| 2025 | 1,030 | -0.060 | -0.051 | -5.3% | 17.7% |
| 2026 | 416 | 0.051 | -0.005 | 4.1% | 11.2% |

The first and last years may be incomplete. One year has too few trades to draw conclusions from, and nothing here is used to tune V0.

## Per exit reason

| Exit | Trades | Share | Mean R | P&L |
| --- | ---: | ---: | ---: | ---: |
| `stop` | 4,806 | 47.7% | -1.000 | -US$620,026 |
| `flat_by` | 3,327 | 33.0% | 0.303 | US$156,456 |
| `target` | 1,943 | 19.3% | 1.754 | US$429,969 |

## How to read this

- **R** is the profit or loss of a trade divided by the money it risked.
- **Intervals** come from 10,000 resamples of blocks of 10 sessions. V0 and random entries are compared on the same resampled sessions.
- **The interval of the maximum drawdown is unreliable,** because resampling changes the order of the days. The verdict does not use it.
- **Drawdowns use the equity at the end of each day,** so falls within a day are not seen.
- **Random entries copy their times and stop distances from V0's signals over the whole period.** That only shapes the benchmark, and never a decision of V0.
- **The stocks were chosen in 2026** among those still listed and liquid, which favors any strategy that buys them. Random entries trade the same stocks, so that comparison is fair.

## Reproducing it

`uv run python -m trading_desk.eval stage0 runs/v0-base/20261221-212729`

- V0: commit `3c78b7127e08e37911ca96204b097d291267bf6f`
- Random entries: 20 seeds, commit `28cf427939720fdc68b46f43f51b284a7a78faaf`
