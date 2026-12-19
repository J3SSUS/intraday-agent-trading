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
