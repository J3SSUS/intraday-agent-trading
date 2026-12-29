# Stage 1: does any variant improve on base V0?

**No variant passes the rule** (5 run so far). Trials so far, V0 included: 6. From 2016-07-01 to 2026-05-29, 2,491 sessions.

## Rule

| Card | Mean R | Improvement on V0 | 1. Improves | 2. Above zero | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: |
| `v0-base` | -0.039 (-0.058 to -0.020) |  |  |  | Base |
| `v-2b-orb5` | -0.059 (-0.077 to -0.040) | -0.020 (-0.036 to -0.004) | Not met | Not met | Does not pass |
| `v-2b-orb30` | -0.031 (-0.052 to -0.011) | 0.007 (-0.007 to 0.022) | Not met | Not met | Does not pass |
| `v-2c-vwap-pullback` | -0.332 (-0.349 to -0.314) | -0.293 (-0.316 to -0.269) | Not met | Not met | Does not pass |
| `v-2d-level-breakout` | -0.126 (-0.149 to -0.104) | -0.088 (-0.113 to -0.063) | Not met | Not met | Does not pass |
| `v-1b-in-play` | -0.025 (-0.043 to -0.006) | 0.014 (-0.009 to 0.037) | Not met | Not met | Does not pass |

1. **Improves:** the mean R is at least 0.05 R above V0's, and the low end of the interval of the difference is above zero.
2. **Above zero:** the low end of the interval of the variant's own mean R is above zero.

A variant needs both. Intervals are at 90%, from 10,000 resamples of blocks of 10 sessions, the same ones for V0 and each variant. Not passing means "not shown to improve", not "equal to V0".

## Costs

| Card | Mean R before slippage | Mean R | Median stop distance |
| --- | ---: | ---: | ---: |
| `v0-base` | 0.036 | -0.039 | 0.56% |
| `v-2b-orb5` | 0.029 | -0.059 | 0.47% |
| `v-2b-orb30` | 0.036 | -0.031 | 0.62% |
| `v-2c-vwap-pullback` | -0.003 | -0.332 | 0.12% |
| `v-2d-level-breakout` | 0.046 | -0.126 | 0.25% |
| `v-1b-in-play` | 0.016 | -0.025 | 1.28% |

Slippage is 0.02% per side. The stop distance is a percentage of the entry price: the closer the stop, the more R the same slippage takes.

## Result

| Card | Trades | Net return | Maximum drawdown | Sharpe, annualized | Win rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| `v0-base` | 10,076 | -33.6% | 37.6% | -0.48 | 40.9% |
| `v-2b-orb5` | 11,843 | -50.0% | 54.7% | -0.84 | 38.4% |
| `v-2b-orb30` | 8,865 | -26.7% | 31.8% | -0.38 | 43.0% |
| `v-2c-vwap-pullback` | 10,261 | -61.6% | 61.7% | -4.20 | 31.2% |
| `v-2d-level-breakout` | 7,630 | -32.4% | 34.8% | -0.99 | 36.4% |
| `v-1b-in-play` | 8,848 | -49.1% | 54.3% | -0.54 | 42.7% |

## Luck

| Card | Deflated Sharpe |
| --- | ---: |
| `v0-base` | 0.0% |
| `v-2b-orb5` | 0.0% |
| `v-2b-orb30` | 0.0% |
| `v-2c-vwap-pullback` | 0.0% |
| `v-2d-level-breakout` | 0.0% |
| `v-1b-in-play` | 0.0% |

The probability that the true Sharpe is above a daily 0.1203, the best that luck alone would give after 6 trials. It is shown as a warning and does not decide.

## Hypotheses

As written in each card before its run.

- **`v0-base`:** Baseline: 15-min opening range breakout on the 10 fixed stocks, 2R target, 0.5% risk.
- **`v-2b-orb5`:** Entering on the breakout of the first 5 minutes catches more of the day's move than waiting 15, enough to pay for the higher slippage in R of a closer stop.
- **`v-2b-orb30`:** A 30-min range gives fewer false breakouts than a 15-min one, and its wider stop lowers the slippage in R.
- **`v-2c-vwap-pullback`:** In a stock that has held above its VWAP for 30 minutes, buying the first pullback to it gives a better entry price than buying a breakout.
- **`v-2d-level-breakout`:** Crossing the higher of yesterday's high and the pre-market high draws more buyers than crossing the opening range, because more traders watch that level.
- **`v-1b-in-play`:** Stocks trading far more than usual in the first 15 minutes have a reason to move that day, so their breakouts of the opening range go further than those of 10 fixed stocks.

## Pre-market of 2D

159 of 24,900 stock-days have no pre-market bar, and there the level is the previous day's high. A thin pre-market is used as it is. Both are more common in some stocks and years than in others, so 2D is not exactly the same rule everywhere.

## Stocks of 1B

1B traded 895 different stocks. 139 of its 8,848 trades (1.6%) were in one of V0's 10 base stocks. A company that changed its symbol counts once for each.

Its lists of 500 stocks have a small survivorship bias: some companies that disappeared before August 2018 are missing.

## Runs

| Card | Folder | Commit |
| --- | ---: | ---: |
| `v0-base` | `runs/v0-base/20261221-212729` | `3c78b7127e08e37911ca96204b097d291267bf6f` |
| `v-2b-orb5` | `runs/v-2b-orb5/20261222-213943` | `3866b624fdb675ee0cfd32a72a63acc9c381d29f` |
| `v-2b-orb30` | `runs/v-2b-orb30/20261222-215531` | `7169e3188c4f8cea91f4f05f04417fd690ff1599` |
| `v-2c-vwap-pullback` | `runs/v-2c-vwap-pullback/20261222-221209` | `b8dfd22b3707fbf79552e3c3974d34b8cb90346e` |
| `v-2d-level-breakout` | `runs/v-2d-level-breakout/20261222-221848` | `593a9288376780edcc2a770b60bc5b5b8e78627d` |
| `v-1b-in-play` | `runs/v-1b-in-play/20261228-225524` | `a3092e57605c917defa08a6f27906b8cf30fdf2a` |
