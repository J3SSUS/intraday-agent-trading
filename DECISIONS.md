# Decisions and results

Every change to the scope, the rules or a variant is written down here before it is applied.

## E0: check results (December 18, 2026)

E0 is the first block of work: checking the design's assumptions against real data. The scripts are in `scripts/spikes/`. Every request was read-only.

| Check | Result | Consequence |
|---|---|---|
| E0.1 Account | Paper, active, US$100,000 | Done |
| E0.2 OpenAI models | The key has access to `gpt-6-luna` and `gpt-6.2-sol` | Done |
| E0.3 Pre-market on IEX | SPY: 0 of 66 bars. AAPL: 10 of 66, starting at 08:15 (December 16, 2026) | IEX is not usable for pre-market levels |
| E0.4 SIP history | Works. Per bar, IEX records a median of 2.75% of SIP volume for SPY and 5.33% for AAPL, and the share varies widely (from 0.29% to 5.61% for SPY) | Backtests use SIP. Live IEX volume cannot be compared with SIP history |
| E0.4b Same-day SIP | Rejects requests for data 14 minutes old or newer; accepts 16 minutes or older | Makes delayed pre-market data possible (decision 1) |
| E0.5 Years of history | SIP: 5-min and 1-min bars in 2016, 2018, 2020 and 2024, with coverage of 99.3% or more; nothing in March 2015. IEX: nothing in March 2020, available in March 2021. Sample: March of each year, AAPL, JPM and XOM | Backtests start in 2016. The simulator can use 1-min bars |
| E0.6 Delisted stocks | There are bars for TWTR, ATVI, SIVB and FRC up to the point they stopped trading. SIVB and FRC are not found when looked up in the asset list | Building the 1B universe from the asset list alone would miss some delisted stocks. It must be completed, or the bias declared |
| E0.7 News | 629 stories in 30 days for 10 stocks (21 per day, 40 at most). All with body and summary. 200 requests per minute. The stream accepted the subscription | Enough for the agent. Still to do: see a story arrive through the stream |
| E0.9 Calendar | Includes holidays and 13:00 closes for 2026 and 2027 | Used as is |
| E0.11 VIX and macro | FRED answered the automated CSV download with a 403, and it was not retried. Cboe publishes the daily VIX since 1990, with no key. The FRED API, with a free key, returns the release dates of CPI, employment, PPI, GDP, PCE and retail sales since 2016. On December 18, 2026 it had no 2027 dates for any of them yet | Done. The live bot must refresh the dates daily and log a warning when a release has no upcoming date, instead of assuming there is none |
| E0.12 day-trader-skill | MIT license, standard library only. The scanner uses Yahoo and the Nasdaq Trader lists; the simulation uses Yahoo (60 days of 5-min bars) | Replace the download with Alpaca. Details below |
| E0.13 News card | `gpt-6-luna`, 10 real stories (one per stock): 10 of 10 cards valid, with the right story id. Average 488 input and 128 output tokens, 2.3 s, US$0.00011 per story; US$0.0011 in total | At 21 stories per day, about US$0.05 per month. The cards read as reasonable, but this is not an accuracy measurement: the sample had no earnings story and no veto. Only OpenAI was tested |

**E0.12 details** (commit `3d0f4ef`):
- The scanner looks for opening range breakouts and daily patterns. It filters by minimum price and volume, but **does not compute relative volume**, which is the central idea of 1B: that has to be written.
- The simulation runs 10,000 repetitions with random past bars from a similar time of day (±2 positions) and a fixed seed. If a bar touches both the stop and the target, it counts as the stop. It needs at least 20 full sessions.

## Decisions (December 18, 2026)

1. **Pre-market from delayed SIP data.** 2D and 4D use SIP pre-market levels, requested at 09:46 ET, with the same source in backtest and live. Consequence: 2D enters from 09:50 instead of 09:35.
2. **VIX from Cboe** instead of FRED. Macro dates stay on FRED, with a free key.
3. **1-minute bars in the simulator only,** to find out whether the stop or the target was touched first.
4. **Repo name:** `intraday-agent-trading`. The project is still called Trading Desk, and the package `trading_desk`.
5. **Interchangeable LLM provider, OpenAI first.** The code asks for `fast` or `strong`, and `config/llm.yaml` defines the provider and the model. LangChain's `init_chat_model` replaces the `anthropic` SDK, because it works for both and LangGraph was already in the design. Provider and model are part of the variant: they do not change in the middle of a measurement. The daily summary no longer uses the Batch API.
6. **Always the lowest possible LLM cost.** Every role uses the cheapest model; a more expensive one has to earn its place in the evals. Daily cap of US$0.20 in code and an initial balance of US$5 on OpenAI.
7. **The repository is in English:** documents, code, comments and file names.
8. **New `business` catalyst in the news card,** for contracts, products, partnerships and operations. In E0.13, 5 of 10 stories fell into "none", and some of them were real business news.

## E0.14: the 10 base stocks (approved December 18, 2026)

**The list:** AAPL, MSFT, META, AMZN, TSLA, JPM, JNJ, XOM, BA and WMT.

Ranking by today's dollar volume alone would favor stocks already known to have done well: MU, NVDA and AMD are among the leaders now, but ranked 107, 89 and 549 in early 2016. The rule used instead:

1. Dollar volume rank measured in January to June 2016. Still in the top 100 in June to November 2026.
2. A price of at least US$50 in March 2016, so that a one-cent tick is at most 0.02%, the simulated slippage. This leaves out BAC and GE.
3. About one news story per day or more, so the news agent has something to read. This leaves out GOOGL (no stories returned) and PG.
4. The highest 2016 rank in each of 8 sectors, plus the next two by 2016 rank regardless of sector (MSFT and TSLA).

Data quality is not a limiting factor: in the sampled months, SIP coverage is 99.2% or more (the low is March 2020, when the whole market was halted), and IEX coverage in October and November 2026 is 99.7% or more for the 10 stocks.

Consequences: backtests start in July 2016, after the period used to choose the stocks. Some bias remains, because the stocks had to be still listed and liquid in 2026; random entries on the same stocks are the fair comparison. Half of the list is large technology-related companies that tend to move together.

## E1: repository setup (December 18, 2026)

- **Risk limits live in two places on purpose.** `config/trading.yaml` holds the values, and the code holds the maximums. A config change can tighten a limit, never loosen it.
- **Paper trading is not a setting.** There is no option to turn it off in the config.
- **LLM libraries are an optional group** (`uv sync --group agents`), because stages 0 to 2 do not use them.

## E0.15: LLM budget (December 18, 2026)

US$10 per month, enforced in code next to the US$0.20 daily cap. The expected spending is still US$1 to US$4. The budget can grow, but only for a measured reason: an estimate of the extra cost and an eval showing what it buys, written here first.

## E2: historical data (December 18, 2026)

**Splits and dividends: raw bars, adjusted when they are read.** Bars are stored as they traded, and splits and cash dividends go in separate tables.

- **Why not download adjusted bars:** every new split or dividend rewrites the whole past, so stored months would no longer match new ones and a second download would change files. Dividend adjustment also moves past prices away from the levels that traders actually saw.
- **How it works:** the reader restates earlier bars in the share units of the last session requested, and ignores later splits. It also returns `split_factor`: price × `split_factor` is the price that really traded, which is what position sizes must use.
- **Dividends do not change the bars.** The bot never holds overnight, so it never collects one. They are needed only for buy-and-hold SPY, which would otherwise look worse than it was.
- **Check:** for the 10 stocks and SPY, the splits listed by Alpaca (AAPL, AMZN, TSLA twice and WMT) match the ones implied by comparing raw and split-adjusted daily closes since 2016. META includes its history as FB.
- **Known gap:** Alpaca has no SPY dividend for March 2016 or June 2018, and its dividend-adjusted bars miss them too. March 2016 is before the backtests start. June 2018 must be added from another source before comparing against buy-and-hold SPY (E3.8).

**After-hours bars are not stored.** Nothing uses them. Pre-market (04:00 to 09:30 ET) and the regular session are.

**FOMC dates are a reviewed list** in `config/fomc.yaml`, because the Fed has no API. It marks the two emergency cuts of March 2020 as unscheduled, since nobody could know those dates in advance.

**The locked period starts on June 1, 2026** (`history.locked_from`, which replaces `locked_months`). A fixed date does not move as days go by. It covers a little over 6 months as of today, and everything after it is locked too. Development goes from July 1, 2016 to May 29, 2026, the last session before it.

- The code rejects a later date, so locked data cannot be released by editing the config.
- `development_dates` in `src/trading_desk/data/history.py` is the only source of dates, and the readers go through it. Locked dates raise an error unless `final_evaluation=True`, reserved for E12. A test checks that no other package reads Parquet files. The one exception, added on December 21, 2026 in spec 02, is `src/trading_desk/engine/run_folder.py`: it writes the results of a run (`trades.parquet`, `decisions.parquet`) and never reads them, and a test checks that it has no reading call.
- The quality report does cover the locked period, but reads only bar times, never prices or volume.
- **Limitation:** the base stocks were chosen partly on their dollar volume in June to November 2026 (E0.14), so this period is not fully independent of the selection. Random entries on the same stocks remain the fair comparison.

**Result of the download** (January 4, 2016 to December 17, 2026, 2,756 sessions): 30,316 daily bars and 3,453,930 5-min bars in 136 MB, in 11 minutes. DuckDB loads the 5-min bars of the development period (3.1 million) in 3 seconds. A second full download left all 2,909 files identical.

| Check | Daily | 5-min, regular session | 5-min, pre-market |
|---|---|---|---|
| Missing | None | At most 0.4% per symbol and year; none from 2024 on | 0% to 94% per symbol and year |
| Duplicated or out of session | None | None | None |

- **October 25, 2021 is unusable for BA, JNJ, JPM, WMT and XOM.** Alpaca has only the 09:30 bar, also in 1-min bars, and its daily bar is truncated too (7% to 16% of the usual volume). Counting missing bars does not reveal the bad daily bar. The engine (E3) must skip that day for those stocks and not take the next day's "yesterday" levels from it.
- **Other gaps in the regular session are small:** the four market-wide halts of March 2020, 19 bars of TSLA on August 7, 2018, 12 bars of WMT and XOM on January 26, 2022, and a few bars on six other days.
- **Pre-market gaps mostly mean that nobody traded,** not lost data. In 2016 BA, JNJ and WMT miss over 90% of the bars, and 187 stock-days have no pre-market at all. 2D and 4D must handle a missing or thin pre-market high. The difference between stocks and years also makes them uneven to compare.
- **Overnight trading started on December 6, 2026.** Alpaca now sends bars from 21:00 to 04:00. They are counted in the report but not stored.
- **Macro dates from FRED include revisions,** so some years show 13 or 14 dates for a monthly release. On December 18, 2026, CPI, employment, PPI and retail sales had no upcoming date.
- **1-min bars were downloaded later** (December 20, 2026, below). Estimate at this point: 0.45 GB for the regular session or 0.8 GB with pre-market, in 15 to 25 minutes or more.

## E2.6: the 1B universe (December 18, 2026)

**Two steps instead of daily bars for every stock.** First, monthly bars of every symbol, which give each month's dollar volume (average price × volume) and so the 500 stocks of the following month. Then, daily bars only for the stocks that were ever in the 500.

**Symbols come from what traded at the time, not from today's asset list.** Alpaca's list lacks TWTR, ATVI, SIVB, FRC, SBNY and VMW, and some symbols were reused (FB is another security today). FINRA's daily short volume files list every symbol traded each day, from August 1, 2018 on: each month uses the files of its first session and of the next month's. Earlier files are not available, so for January 2016 to July 2018 every combination of one to four letters is looked up in Alpaca on five dates, six months apart, which finds the companies that later disappeared. Longer symbols and share classes come from Alpaca's asset lists and the first FINRA file. Every request says which date its symbols belong to (`asof`).

**How the 500 are chosen** (written before building the lists):

- The list of a month is the 500 stocks with the highest dollar volume in the previous month. Nothing from the month itself is used. Lists go from July 2016 on.
- **Only stocks:** funds, ETNs, preferred shares, warrants, when-issued shares and exchange test symbols are left out. SPACs stay: they trade as common shares. Alpaca's names identify most of them; `config/universe_review.yaml` holds the reviewed exceptions.
- **A stock must have traded on the last day of the previous month,** under the symbol it had that day. Without this rule, 111 entries in ten years were companies already bought or renamed (MRKT in August 2016, FB instead of META in July 2022), which nobody could have bought under that symbol.
- **A reused symbol is not given its current name.** ULTI was Ultimate Software and is now an ETF. A name counts only for the last uninterrupted run of months in which the symbol traded; earlier runs count as stocks unless the reviewed list says otherwise.
- **Daily bars** are stored per list: the month itself plus the three months before it (about 60 sessions, enough for the 50-day average and the ATR), under the symbol each company had when it was chosen. This replaces "daily bars of every stock that was ever in the 500": it avoids joining companies that shared a symbol and follows a company through a change of name.

**Result** (December 18, 2026): 126 lists of 500 stocks, July 2016 to December 2026, with 5.27 million daily bars in 181 MB. 1,825 different stocks go through the lists of the development period, and 385 of their symbols are no longer in Alpaca's asset list. A second run left all 497 files identical. `load_universe` gives only what was known before the open of a day, and refuses the locked period.

- **Company records:** Alpaca sometimes gives a company a new record in mid-month (BABA, LMT), which cuts its bars. They are joined only if they continue on the next session at a similar price: in July 2020, CZR went from one company to another overnight.
- **Alpaca's split list has errors.** Checked against prices from April 2016 to May 2026, six entries were not splits (spin-offs of NVS, TGNA, UTX and EQT, the IR merger, a DB rights issue) and five were missing (UA, WCN, BTI, DWDP, AZN). They are corrected in `config/universe_review.yaml`. Splits in the locked period were not checked against prices.
- **Spin-offs and special dividends are not adjusted.** On those days (WYN, DPS, IAC, BHVN, DD and others) the previous day's levels mean nothing. 1B must skip a stock on the day of such a gap.
- **28 entries never trade in their month** and others stop during it, because the company was bought or failed. This is correct: it was not known when the list was made. They use a place in the 500.
- **204 of 59,500 entries have fewer than 50 earlier sessions,** mostly recent listings. Indicators that need more must leave them out.
- **Remaining survivorship bias:** small. Before August 2018, a company with a five-letter symbol or a share class that disappeared and is missing from Alpaca's lists would not be found.
- **1B will also need 5-min bars of these stocks.** Rough estimate: 7 hours and 4 to 6 GB. To be decided in E4.

## Exception to the fixed risk limits: variant 6B (December 19, 2026)

**Variant 6B alone may risk up to 0.75% of the account per trade.** Everything else stays at 0.5%. This is an exception to "no variant changes the risk engine", decided by the user to keep the value in the original design. The alternative, capping 6B at 0.5%, was recommended and rejected.

- **Fixed in the risk engine's code,** not in the config or the variant's card. It applies only to `prob_scaled` sizing with a probability from a filter (5B, 5C or 5D). Without a probability, the entry is rejected.
- **The config can only tighten it.** The limit is 1.5 times `max_loss_per_trade_pct`, never above 0.75%.
- **The other limits do not change for 6B:** 25% of the account per position, three positions and 2% daily loss.

## E3: the market view over the development period (December 20, 2026)

The view was walked every 5 minutes, from 09:35 to the time when everything is closed, for the 10 base stocks and SPY: 2,491 sessions (July 1, 2016 to May 29, 2026), 2.1 million points and 35 million values, with the network blocked. The missing values are those of a second run, after January 24, 2023 was added to the unusable sessions (below).

- **Time:** 34 seconds to load the bars and compute everything, and 225 seconds to walk it, reading all 17 values at every point. It peaks at 2.2 GB of memory. A backtest pays the 34 seconds on each run.
- **No value was visible before its time.**
- **Missing values,** counted only from the time when each one can exist:

| Value | Missing | Why |
|---|---|---|
| `or15_high`, `or15_low`, `or30_high`, `or30_low` | 0.12% | The market-wide halts of March 9, 12 and 16, 2020, for every stock |
| `premarket_high` | 0.58% | Nobody traded before the open: 63 days of JNJ, 54 of BA, 31 of WMT, 6 of JPM and 5 of XOM |
| The other 12 | 0% | |

- **Not tradable:** 770 points, five stocks on October 25, 2021 and on January 24, 2023.
- **A value that is present can still be weak:** a pre-market high may come from a single bar. `premarket_bars` gives the number.

**January 24, 2023 is unusable for BA, JNJ, JPM, WMT and XOM,** the five base stocks listed on the NYSE. A manual error at the exchange made most of its stocks open without their opening auction, and about 4,341 trades in 251 symbols were cancelled. The stored bars still show the effect: the first bar of XOM falls to 99.23 after a previous close of 112.76, and the one of WMT reaches 151.89, when the rest of the day never passed 144.00. The Nasdaq stocks and SPY look normal.

- The reports found name WMT and XOM, not BA, JNJ and JPM. Those three are included because their first bar also has prices far from the rest of the morning.
- It was added before any strategy result was seen, because of the data and not of its effect on a result.
- **1B must review this day for its own stocks:** the error affected most of the NYSE, not only these five.
- Source: the SEC settlement with the NYSE (https://www.sec.gov/files/litigation/admin/2026/34-104934.pdf) and press reports of January 2023.

## E2: 1-min bars (December 20, 2026)

**Only the 10 base stocks, and only the regular session.** The simulator is their only user: they say whether the stop or the target was touched first inside a 5-min bar. Every position opens after 09:30 and is closed the same day, so the pre-market is not needed, and SPY is never traded. They do not change any signal or indicator.

They have their own command, `uv run python -m trading_desk.data minutes`, because they take longer than the rest of the download.

**Result** (January 4, 2016 to December 18, 2026): 10,706,787 bars in 363 MB, in 9 minutes.

- **They match the 5-min bars exactly.** Over the development period, the 1.93 million regular-session 5-min bars were rebuilt from the 1-min ones: the same bars exist, with the same open, high, low, close and volume.
- **Missing:** 0.06% of the minutes, at most 0.7% per stock and year. None are duplicated or out of session. A third are from October 25, 2021, already unusable. The rest are mostly the halts of March 2020, the gaps known from the 5-min bars, and minutes in which nobody traded.
- **The simulator must not read a missing minute as lost data:** inside a 5-min bar that exists, it only means that there was no trade.

## E3: backtest engine and base V0 (December 20, 2026)

Rules of spec 02 (`specs/02-backtest-engine-v0.md`), written before the code.

- **Signal queue.** When a bar gives more signals than there are free positions, the highest `rel_volume` goes first, then alphabetical order. It is a rule of the engine, the same for every variant, not a field of the card. Random order would add noise to every comparison, and the order of the config list would always favor the same stocks. The `rank` of each signal is saved.
- **One entry per stock per day, on the first close above the range.** V0's `orb` fires only on the first 5-min close above `or15_high`. If that signal does not become an entry (vetoed, filtered, rejected or cancelled), there is no other chance that day for that stock. Re-entering, or firing again while the close stays above the range, would be a variant with its own hypothesis (`max_entries_per_day` already exists for it).
- **An entry that opens past its stop or target is cancelled.** The entry is at the open of the next bar; if that open is already below the stop or above the target, nothing is filled and the decision is recorded as `cancelled_gap`. Entering and exiting at once would count trades that a real bracket order would not have made.
- **A gap through the stop exits at the worse of the stop and the open,** less 0.02% slippage. A stop order fills at the market price, not at its own.
- **The target exits at the target less 0.02% slippage, even on a gap above it** (user's decision, December 21, 2026). A real limit order would fill at the better open, but the backtest does not take that gain: erring against the strategy is safer than erring for it, and an intraday gap above the target is rare.
- **Stop-or-target with 1-min bars is compared in real prices** (price × `split_factor`). `load_bars` adjusts each month of 1-min bars to the end of that month, while the 5-min bars are adjusted to the end of the run, so adjusted prices from the two could be in different share units after a split.
- **Equity is carried from day to day,** starting from `account.initial_equity` in `config/trading.yaml` (US$100,000). Each day's `day_start_equity` is the previous one plus that day's P&L. Resetting to US$100,000 every day would make the drawdown unreal.
- **One change to `MarketView`, for speed only** (user's approval, December 21, 2026), although spec 02 leaves `MarketView` out of scope. `bars()` sorted every earlier session on each call, even when only today's bars were asked for; that took about 40% of a backtest. It now does so only when `sessions` is above 1. The result is identical: the market view tests, the repeated-run test and a comparison of January 2020 against the run before the change check it.
- **Two locks on 6B's probability,** so that no sizing slot can reach the 0.75% limit on its own:
  1. On load, a card with `prob_scaled` sizing is rejected unless at least one filter provides a probability.
  2. While running, only the chain writes `EntryProposal.probability`, taken from the filters: the lowest one if several give it. Sizing receives the probability but cannot set it.
- **`max_entries_per_day` accepts only 1 for now.** `orb` fires only on the first close above the range, so any other value would load and be silently ignored. A card with 2 is rejected on load until a re-entry variant, with its own hypothesis, defines what a second entry means.

**Result of V0 over the development period** (December 21, 2026; July 1, 2016 to May 29, 2026; commit `3c78b71`): `uv run python -m trading_desk.engine backtest variants/v0-base.yaml` ran with no network access in 7.8 minutes (470 s), and wrote the four files of the run folder. No returns or other metrics here: those are spec 03.

- **14,852 signals and 10,076 trades,** on 2,473 sessions.
- **Status:** 10,076 `filled` and 4,776 `rejected`, of which 4,632 for `max_open_positions`, 183 `after_last_entry`, 2 `max_position_pct` and 2 `max_daily_loss_pct`. No `cancelled_gap` and no `cancelled_close_all`: no entry opened past its stop or target, and the daily loss limit was never reached.
- **Exit reason:** 4,806 `stop`, 3,327 `flat_by` and 1,943 `target`. No `daily_loss`.
- **Resolved by:** 10,073 `5min`, 3 `1min` and no `assumed_stop`. Only 3 bars touched both the stop and the target, and the 1-min bars settled all 3 (all `target`).
- **For spec 03:** the 25% position limit reduced 9,917 of the 10,076 trades (98%). V0 almost never risks the 0.5% its sizing asks for, so its results reflect the position limit more than the risk per trade.

## E3: how V0 is judged (December 21, 2026)

Rules of spec 03 (`specs/03-stage-0-report.md`), written before the code and before any random run.

**V0's result was already known when these rules were written:** US$100,000 became US$66,398 (-33.6%), with a mean of about -0.04 R per trade. Only its comparison with random entries was unknown. The first condition below was therefore already unlikely to be met, and the report says so.

- **The rule for "the base has an edge".** Both conditions are needed, with 90% intervals (from the 5th to the 95th percentile):
  1. V0's mean R is above zero: the low end of its interval is above zero.
  2. V0's mean R minus that of random entries is above zero: the low end of that interval is above zero.

  Beating random entries while losing money is not an edge. The intervals come from 10,000 resamples of blocks of 10 sessions with a fixed seed, using the same resampled sessions for V0 and random entries. SPY is shown as a reference and is not a condition: it is always invested, and V0 only for a few hours a day.
- **How random entries are drawn.** Each stock fires on a random share of its sessions, equal to V0's share for that stock. The time and the stop distance, in widths of the 15-min range, are copied together from a random V0 signal; on 13:00 closes, from V0's signals on short sessions. Exit, sizing, queue, risk engine and simulator are V0's own. There are 20 fixed seeds.
- **Random entries and SPY do not count as trials.** They are benchmarks, not strategies that could be chosen. The trials used by the deflated Sharpe are the cards listed in `variants/trials.yaml`, which starts with V0 alone.
- **The missing SPY dividend of June 15, 2018 is US$1.2456 per share,** added from a reviewed file, `config/dividends_review.yaml`. Written into the downloaded table, the next download would remove it. The amount is rounded to four decimals and comes from two secondary sources: https://www.digrin.com/stocks/detail/SPY/ and https://www.slickcharts.com/symbol/SPY/dividend. This closes the gap noted in E2 for the development period.
- **MLflow stores its runs in local SQLite,** `mlruns/mlflow.db`, instead of the files named in the design. SQLite is its default since version 3.7, and the file store is being phased out. There is still no server.

**Result of stage 0** (December 21, 2026; report in `docs/reports/stage-0.md`; July 1, 2016 to May 29, 2026, 2,491 sessions; random entries run at commit `28cf427`, after the rule above was committed in `04e6504`): **base V0 has no edge.** Neither condition of the rule is met.

| Condition | Value | 90% interval | Result |
|---|---|---|---|
| V0's mean R above zero | -0.039 | -0.058 to -0.020 | Not met |
| V0's mean R minus the random one above zero | 0.014 | -0.002 to 0.030 | Not met |

| | V0 | Random entries (mean and range of 20 seeds) | SPY |
|---|---|---|---|
| Net return | -33.6% | -49.6% (-63.1% to -35.4%) | 323.2% |
| Mean R per trade | -0.039 | -0.053 (-0.070 to -0.040) | |
| Maximum drawdown | 37.6% | 52.4% (41.8% to 64.9%) | 33.8% |
| Sharpe, annualized | -0.48 | -0.81 (-1.18 to -0.50) | 0.92 |

- **V0 loses money, and that is not noise:** the whole interval of its mean R is below zero.
- **Against random entries it is not distinguishable with this history.** V0 lost less than each of the 20 seeds, but the interval of the difference includes zero. The rule was written first, so it is not relaxed now.
- **Costs weigh more than the signal.** Before slippage, V0's mean is 0.036 R and its return 46.9%, with the same trades and shares. Slippage of 0.02% per side takes about 0.075 R from each trade.
- **V0 really risked 0.17% of the account per trade on average,** not the 0.5% it asks for, because the 25% position limit reduced 98.4% of its trades.
- **Trials so far: 1.** The deflated Sharpe gives V0 a 6.8% probability of a true Sharpe above zero, with nothing to discount yet.
- **V0 stays as it is.** It is the base that variants are measured against, not a strategy to trade. Any change suggested by this report would be a new variant, with its hypothesis and threshold written first, and would count as a trial.

## E4: how the signal variants are judged (December 22, 2026)

Rules of spec 04 (`specs/04-comparator-signal-variants.md`), written before the code and before any variant is run. V0's result was already known.

- **Every E4 variant is measured against V0,** not against the current champion as the design says. The champion is chosen once, at the end of E4, so the order of the runs has no effect on the verdicts.
- **The rule to pass.** Both conditions are needed, with 90% intervals:
  1. The mean R improves on V0's by at least `min_improvement` (0.05), and the low end of the interval of the difference is above zero.
  2. The variant's mean R is above zero: the low end of its interval is above zero.

  V0 loses 0.039 R per trade, so improving by 0.05 R could leave almost nothing. Blocks, resamples and seed are those of spec 03, and V0 and the variant are compared on the same resampled sessions.
- **The deflated Sharpe is shown with every trial counted, but it does not decide.** It warns about luck, and the locked period is the final check.
- **2C, pullback to VWAP in a trend.** It fires on the first 5-min bar of the day that meets all three:
  - Trend: each of the 6 previous bars closed above the VWAP known at its own close.
  - Pullback: the bar's low is at or below the VWAP at its close.
  - Rebound: the bar closes above that VWAP.

  The reference stop is the low of the last 3 bars, including this one. The earliest signal is at 10:05. If any of the 6 bars is missing, there is no signal.
- **2D, key level breakout.** The level is the higher of the previous day's high and the pre-market high. It fires on the first cross from 09:50 on: the previous bar closed at or below the level, and this one closes above it. Earlier crosses do not count and do not use up the day's chance. The reference stop is the low of the bar that crosses. With no pre-market bars, the level is the previous day's high. A thin pre-market is used as it is. With no previous day's high, there is no signal.
- **A trial found to come from a code error is replaced by hand,** with a note in this file, and still counts as one: the hypothesis did not change.

**Results of the four signal variants** (December 22, 2026; report in `docs/reports/stage-1.md`; July 1, 2016 to May 29, 2026, 2,491 sessions): **none passes the rule.** Neither condition is met by any of them.

| Card | Mean R (90% interval) | Improvement on V0 (90% interval) | Mean R before slippage | Median stop distance | Trades | Net return |
|---|---|---|---|---|---|---|
| V0, for reference | -0.039 (-0.058 to -0.020) | | 0.036 | 0.56% | 10,076 | -33.6% |
| 2B, 5 minutes | -0.059 (-0.077 to -0.040) | -0.020 (-0.036 to -0.004) | 0.029 | 0.47% | 11,843 | -50.0% |
| 2B, 30 minutes | -0.031 (-0.052 to -0.011) | 0.007 (-0.007 to 0.022) | 0.036 | 0.62% | 8,865 | -26.7% |
| 2C, pullback to VWAP | -0.332 (-0.349 to -0.314) | -0.293 (-0.316 to -0.269) | -0.003 | 0.12% | 10,261 | -61.6% |
| 2D, key level breakout | -0.126 (-0.149 to -0.104) | -0.088 (-0.113 to -0.063) | 0.046 | 0.25% | 7,630 | -32.4% |

- **Three are worse than V0, and one cannot be told apart from it.** For 2B with 5 minutes, 2C and 2D the whole interval of the difference is below zero. For 2B with 30 minutes it includes zero.
- **All of them lose money after costs:** the whole interval of each mean R is below zero.
- **Close stops make slippage decisive.** It takes about 0.33 R per trade from 2C and 0.17 R from 2D, against 0.075 R from V0. 2C has nothing to lose it from: before slippage its mean is about zero.
- **2D's 0.046 R before slippage is not evidence of a better signal.** That difference with V0 has no interval, and the rule does not use it.
- **Nothing is adjusted after seeing this.** A minimum stop distance would be a new variant, with its hypothesis and threshold written first, and would count as a trial.
- **Trials so far: 5.** The deflated Sharpe is 0.0% for every card, V0 included. 2C's Sharpe is so far from the others that it raises the benchmark for all of them.
- **In 2D, when the previous bar is missing, the last one that traded is used.** The rule above did not say it. It was settled before the run: a missing bar almost always means that nobody traded.
- **159 of the 24,900 usable stock-days of the development period have no pre-market,** and there 2D used the previous day's high.
- **The champion was not chosen here.** That needed 1B: see "E4: result of 1B and verdict".

## Quick tests of two multi-day strategies (December 28, 2026)

Rules written before the script and before any result. The order of work does not change: 1B, the ML model and the agents come first, and the search for a profitable strategy comes later. These two tests only say whether a strategy held for several days deserves a spec then.

**Why several days:** costs take about 0.07 R from an intraday trade with a stop at 0.56%. On larger moves they weigh much less.

**They are not variants.** They hold overnight, have no stops and use neither the engine nor the risk engine, so nothing here can trade, not even in paper. A strategy that passes would need its own scope decision, risk rules and spec.

**Common rules**

- **Data:** the monthly lists of 500 stocks and their stored daily bars, July 1, 2016 to May 29, 2026. The locked period is not read.
- **Costs:** 0.02% per side, also for the 500 used as a benchmark.
- **Dividends:** not stored for the 500, so they are left out of both strategies and both benchmarks. SPY with dividends is shown as a reference.
- **A stock that stops trading** is sold at its last close, and its share stays in cash until the planned exit. One with no bar on the entry day is not bought, and its share stays in cash.
- **Every holding starts and ends within a month,** because the stored bars of a list end with its month.
- **Suspicious prices:** daily moves above +100% or below -60% in stocks held are listed. A price is corrected only if it is shown to be a data error, never because of its effect on the result.

**Test A, momentum.** Hypothesis: the strongest stocks of the last three months keep beating the rest for a month.

- On the first session of each month, rank the 500 by their change from the first to the last close of the three previous calendar months. Stocks without a bar on the first of those sessions are left out.
- Buy the top 50 in equal parts at that day's open, and sell at the last close of the month. The night between months is not held.
- Benchmark: all 500 in equal parts, over the same hours.

**Test B, rebound.** Hypothesis: a stock in an uptrend that falls sharply recovers part of the fall within a week.

- Signal at the close: down 10% or more in 3 sessions, and still above its 50-session average.
- Buy at the next open and sell at the close of the fifth session held. There are no entries in the last four sessions of a month.
- Capital is split into five equal parts, one per entry day. Each stock gets an equal share of its part, 10% of it at most, and the rest stays in cash. A stock that signals again is bought again.
- Benchmark: all 500 in equal parts, bought and sold at the same times and with the same amount of capital.

**A test passes if both are met:**

1. Its mean daily return minus that of the 500 is above zero: the low end of the 90% interval is above zero (10,000 resamples of blocks of 21 sessions, seed of spec 03).
2. Its net return is higher than that of buy-and-hold SPY without dividends.

One version of each, with no adjustments after seeing the result. Passing is a reason to write a spec, not evidence of an edge. Both count as trials whatever the result, here and not in `variants/trials.yaml`, which only holds cards run by the engine.

**One addition to the data layer:** `load_universe_month` in `trading_desk.data.history` reads a whole month of a list, which `load_universe` cannot do because it stops before a given day. It refuses the locked period too.

**Results** (December 28, 2026; `scripts/spikes/quick_multiday.py`; 2,491 sessions): **neither test passes.** Neither condition is met by either of them.

| | Net return | Per year | Maximum drawdown | Sharpe, annualized |
|---|---|---|---|---|
| A, momentum | 128.1% | 8.7% | 75.1% | 0.43 |
| The 500, same hours as A | 123.5% | 8.5% | 38.6% | 0.51 |
| B, rebound | -36.9% | -4.6% | 67.1% | -0.23 |
| The 500, same times and capital as B | 18.9% | 1.8% | 10.2% | 0.40 |
| SPY without dividends | 261.2% | 13.9% | 34.2% | 0.82 |
| SPY with dividends | 323.2% | 15.7% | 33.8% | 0.92 |

- **Mean daily return minus that of the 500, times 252:** A 2.9% (90% interval -8.1% to 14.6%), B -5.4% (-12.4% to 1.8%).
- **A makes money, but the choice of stocks is not shown to add anything:** it ends almost level with the 500, with twice their drawdown.
- **B loses:** 3,677 buys with a mean of -0.14% and 46.4% winners, using 12.5% of the capital on average.
- **SPY has one advantage:** it is held through every night, while A skips the night between months. This only affects the second condition.
- **Prices:** nothing was corrected. The four most suspicious cases that were looked at (MLGO, SBET, EH, VTIQ) came with very high volume.
- **Check:** both tests were recalculated with separate code for May 2017, June 2020, March 2023 and June 2025, with the same results.
- **Trials so far: 7,** the five cards and these two. The deflated Sharpe of the reports counts only the cards.
- **This rejects these two versions, not every momentum or rebound strategy.** Trying other lookbacks or thresholds now would be choosing after seeing the result.

## E4: 1B and how the champion is chosen (December 28, 2026)

Rules of spec 05 (`specs/05-stocks-in-play-champion.md`), written before its code and before 1B is run. The results of V0 and of the four signal variants were already known.

1. **The selection rule of 1B.** At 09:45, the 10 stocks of the month's 500 with the highest relative volume from 09:30 to 09:45, among those priced at US$50 or more.
   - Relative volume is the volume of those 15 minutes divided by its average over the 14 earlier sessions, adjusted for splits.
   - The price is the last one at 09:45, as it really traded.
   - A stock without opening bars today or in any of the 14 sessions is left out. Ties go in alphabetical order. If fewer than 10 qualify, only those are watched.
   - The list does not change during the day.
   - This rule takes the place of the day-trader-skill scanner, which does not compute relative volume.
2. **1B does not trade on October 25, 2021 or January 24, 2023,** and those days do not count in its volume averages, which use earlier sessions instead. Both have wrong or missing bars, and which of the 500 stocks are affected is not known. V0's unusable sessions do not change. This settles the review of January 24, 2023 left open for 1B.
3. **1B does not skip a stock on the day of a spin-off or special dividend.** This replaces the rule written in E2.6. 1B uses only the day's own prices, and only volume from earlier days. Alpaca's list of events has also shown errors.
4. **1B downloads only what it needs, in two steps,** instead of the 5-min bars of all 500 stocks. First the bars from 09:30 to 09:45 of the 500. Then, for the stocks selected each day, the 5-min bars of that day and the 14 sessions before it, and the 1-min bars of that day. This closes the question left open in E2.6.
5. **How the champion is chosen.** 1B must pass the rule of spec 04 and then beat random entries on the stocks it selected each day: with 20 seeds, the low end of the 90% interval of its mean R minus the random one must be above zero. Otherwise V0 stays as provisional champion, and work goes on to E5. Provisional means that it is the base for measuring filters, not that it has an edge.
6. **The locked period is not used until the later search for a profitable strategy is finished.** This moves the final evaluation (E12) after that search. Used before, the period could not judge the strategy found.

## Two probes before the ML model (December 28, 2026)

Two quick notebooks to see whether V0's signals carry anything a model can learn, before approving spec 06: `scripts/spikes/ml_probe.ipynb` and `scripts/spikes/ml_probe_improve.ipynb`. They used V0's recorded signals up to December 29, 2023, with six yearly folds (2018 to 2023), fixed parameters and no tuning. No bar from 2024 on was loaded.

- **How a trade ends is easy to predict, and says little about what it earns.** A logistic regression and LightGBM beat a constant probability in every year, with an AUC of 0.75 for "neither the target nor the stop". Yet the 20% of trades they valued most still lost money: -0.051 R and -0.016 R. What they mostly see is that a wide range or little time left makes both exits unlikely.
- **Predicting R directly works better.** With every signal that arrived in time, 11,125 of them, 9 combinations of goal, features and model were compared. The best one, LightGBM with 28 features, gave its top 20% a mean of 0.059 R (90% interval 0.007 to 0.111), against -0.066 R for the rest. The difference is 0.125 R (0.072 to 0.178), in favor of the top group in all six years.
- **It is not only the slippage saved with a wide stop.** Taking the 20% with the widest stop gives 0.002 R.
- **This is not evidence of an edge.** It is the best of 9 combinations, the 20% was cut with the whole year already known, and there was no account and no limit of three positions.
- **What it changes:** spec 06 predicts R instead of the ending, and its rule asks for the best signals to earn more than the rest and to make money.
- **Consequence:** the years 2018 to 2023 have already been used to choose the goal of the model. Only January 2024 to May 2026 can judge it.
- **Check:** the simulation of single signals gives the same exit as V0's run in 99.93% of its 7,616 trades, and the same R in those.

## E4: the bars of 1B (December 28, 2026)

Downloaded with `uv run python -m trading_desk.data in-play` for the 119 months of the development period, in a little under two hours: 1.0 GB in 357 files (0.19 GB of opening bars, 0.61 GB of 5-min bars and 0.26 GB of 1-min bars). Running it again wrote no files. Nothing here looks at any trading result.

- **The selection:** 10 stocks on each of the 2,489 days that 1B trades, 24,890 in all. They are 1,068 different symbols, and only 375 of the selections (1.5%) are base stocks of V0. No day has fewer than 10. On a typical day 499 of the 500 stocks can be ranked, and 371 of those are at US$50 or more.
- **Nothing is missing:** every selected stock has its 5-min bars for that day and the 14 usable sessions before it, and its 1-min bars for that day. No bar is from the locked period, outside the session or repeated.
- **Same bars as V0's:** 623,381 bars of base stocks were compared with `data/bars/`. All the 5-min and 1-min bars of the selected stocks are identical. One opening bar differs: BA, January 26, 2022, 09:35. Alpaca now has one more trade in it, of 100 shares, with the same open, high, low and close. BA was not selected in the months that use that bar, and the two files are left as they are.
- **March 2020 has fewer stocks to choose from.** On March 16 the whole market was halted seconds after the open, and only 315 stocks traded before 09:45. The others have no opening bar that day, so by the rule they cannot be selected that day or in the 14 sessions after it, through April 3. There were still at least 165 stocks at US$50 or more to choose from.
- **Stocks that stop during a month:** 47 of the 59,500 entries have no opening bar in their month, and 130 stop before its last three sessions, because the company was bought, failed or changed its record. They are no longer selected from then on.
- **About 60 selections lack one of their three opening bars,** almost half of them in the halts of March 2020. The rule accepts them, but V0's signal needs the three bars, so there will be no entry in those.

## E4: result of 1B and verdict (December 28, 2026)

**1B does not pass the rule.** Neither condition is met. It ran once, from commit `a3092e5`, over the 2,491 sessions from July 1, 2016 to May 29, 2026. The report is in `docs/reports/stage-1.md`.

| | V0 | 1B |
|---|---|---|
| Mean R (90% interval) | -0.039 (-0.058 to -0.020) | -0.025 (-0.043 to -0.006) |
| Improvement on V0 (90% interval) | | 0.014 (-0.009 to 0.037) |
| Mean R before slippage | 0.036 | 0.016 |
| Median stop distance | 0.56% | 1.28% |
| Exits at target, at stop, by time | 19%, 48%, 33% | 13%, 38%, 49% |
| Trades | 10,076 | 8,848 |
| Net return | -33.6% | -49.1% |
| Maximum drawdown | 37.6% | 54.3% |

- **1B cannot be told apart from V0,** and it loses money after costs.
- **Its hypothesis is not supported.** It said that breakouts in these stocks go further. Fewer of them reached the target than in V0, and almost half were closed by time. Its smaller loss in R fits its wider stops, which make slippage weigh less: before slippage its mean is lower than V0's. That last difference has no interval.
- **It loses more money than V0 with a better mean R** because it risks more per trade: a median of US$222, against US$114.
- **It traded 895 different stocks.** Only 139 of its 8,848 trades (1.6%) were in one of V0's base stocks.
- **Survivorship bias:** some companies that disappeared before August 2018 are missing from the lists.
- **Check:** all 8,848 trades were rebuilt from the stored bars with separate code. Signal, entry, stop, target, exit and R are the same in all of them.
- **The random entries of 1B were not needed.** They were only for a 1B that passed, so step 12 of spec 05 was skipped.

**Verdict of E4: none of the five variants passes.**

| Variant | Improvement on V0 (90% interval) | Against V0 |
|---|---|---|
| 1B, stocks in play | 0.014 (-0.009 to 0.037) | Cannot be told apart |
| 2B, 5 minutes | -0.020 (-0.036 to -0.004) | Worse |
| 2B, 30 minutes | 0.007 (-0.007 to 0.022) | Cannot be told apart |
| 2C, pullback to VWAP | -0.293 (-0.316 to -0.269) | Worse |
| 2D, key level breakout | -0.088 (-0.113 to -0.063) | Worse |

- **V0 is the provisional champion,** in `variants/champion.yaml`. It is the base on which E5 measures its filters. It has not shown an edge.
- **The whole interval of the mean R is below zero for the six cards.** Changing which stocks are traded or when to enter was not enough to pay the costs.
- **Trials so far: 6 cards,** the ones that the deflated Sharpe counts, and the two multi-day tests. The deflated Sharpe is 0.0% for every card.
- **Nothing is adjusted after seeing this.** Another minimum price, number of stocks or stop would be a new variant, with its hypothesis and threshold written first.
