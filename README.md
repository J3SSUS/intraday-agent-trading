# Trading Desk: a variant lab for intraday trading with agents

_Status: stages 0 and 1 done (December 28, 2026). **V0 has no edge:** it loses money after costs and is not distinguishable from random entries ([stage 0 report](docs/reports/stage-0.md)). **None of the five selection and signal variants passes the rule** ([stage 1 report](docs/reports/stage-1.md)), so V0 stays as a provisional champion: the base for the next stage, not a strategy that makes money. Next: filters, starting with an ML model (stage 2). Nothing trades yet, not even in paper._

**Technical details, diagrams and costs:** [docs/technical-design.md](docs/technical-design.md). **Decisions and check results:** [DECISIONS.md](DECISIONS.md).

![Full architecture and variants](docs/architecture.svg)

## What it is

An intraday trading bot built as a **lab**: there is a base architecture, and every idea (a news filter, an ML model, a simulation, a debate between agents) comes in as a **variant**. Each variant is measured against the base under the same rules. Only the ones that improve it make it into the final architecture.

**What sets it apart from other projects:** most show a system and a favorable backtest. This one shows **how much each piece contributes**, including the ones that contribute nothing, with a method designed to avoid fooling ourselves.

**Priority:** learning to build and evaluate a complete system. Profitability is measured honestly, but not promised.

## Scope

- US stocks, 5-minute bars, long only, no margin.
- Everything is closed by 15:55 ET (or before the close on short sessions).
- Paper trading only (simulated). If it ever uses real money, every order will need human approval.

## Base architecture

The system is a chain of **slots**. Each slot has a fixed interface and several interchangeable implementations. A variant is defined in a configuration file that says which implementation to use in each slot.

```mermaid
flowchart LR
    U[1 · Selection<br/>which stocks do I watch today?] --> S[2 · Signal<br/>is there an entry?]
    S --> C[3 · Context<br/>does anything invalidate it?]
    C --> X[4 · Exit<br/>stop and target]
    X --> P[5 · Filters<br/>do I let it through?]
    P --> Z[6 · Sizing<br/>how much do I risk?]
    Z --> R{Risk engine<br/>fixed, not a variant}
    R --> O[Paper order]
    O --> J[(Log)]
    R --> J
    C --> J
```

**The base (V0)** is deliberately simple:

| Slot | Base implementation |
|---|---|
| Selection | 10 fixed high-volume stocks |
| Signal | 15-min opening range breakout |
| Context | None |
| Exit | The signal's reference stop (in the base, the middle of the range), 2R target, close at 15:55 |
| Filters | None |
| Sizing | Fixed risk of 0.5% of the account |

Two **benchmarks** run alongside the base:
- Buy-and-hold SPY.
- **Random entries** with the same exit and risk rules. If a variant does not beat random, it has no edge.

### A single engine

The same code processes the data in three modes: **backtest** (years of history), **replay** (a past day at real speed, to test the whole system) and **live** (paper). This avoids the common mistake of the backtest and the live bot doing different things.

## Variants

Each one answers a question. The ones marked with ★ are what most sets this project apart.

### 1 · Selection

| Variant | Question |
|---|---|
| 1A Fixed stocks (base) | — |
| 1B Relative volume ("stocks in play") | Does trading only stocks with unusual interest improve the breakout? Searches within the 500 stocks with the highest dollar volume, a list recalculated monthly using past data only |
| 1C ★ Relative volume + catalyst | Same as 1B, but the news agent explains **why** the stock is moving (earnings, merger, analyst or no cause). Does the type of catalyst matter? Uses an LLM, so it is measured in paper from stage 3 |

### 2 · Signal

| Variant | Question |
|---|---|
| 2A 15-min breakout (base) | — |
| 2B 5- and 30-min breakout | Does the length of the range matter? |
| 2C Pullback to VWAP in a trend | Does a pullback entry work better than a breakout? |
| 2D Key level breakout | Entry when a 5-min bar closes above the previous day's or pre-market high (whichever is higher), from 09:50 to 15:30 ET. Do the levels everyone watches work better than the opening range? |

### 3 · Context (LLM agents)

| Variant | Question |
|---|---|
| 3A No context (base) | — |
| 3B News agent with veto | Does vetoing on negative news or same-day earnings improve the result? |
| 3C Multi-agent debate | Do several agents arguing decide better than one? Is it worth the cost? |
| 3D ★ **The LLM trades** (shadow only) | An agent sees indicators and news every 30 min and decides for itself whether to buy, with its own stop and target. Who decides better, an LLM or the rules? |

For 3B and 3C, two more things are measured: the **veto value** (each vetoed trade is followed in shadow until it closes: how much loss did it avoid, or how much profit did it miss?) and the **cost versus value** (how much the result improves per dollar of tokens).

3D does not change a single slot: it replaces signal, context, filters and exit. That is why it is compared against the full champion, always runs in shadow and would only be allowed to trade by human decision.

### 4 · Exit

| Variant | Question |
|---|---|
| 4A 2R target (base) | — |
| 4B Volatility-based stop and target (ATR) | Does adapting to the day's volatility help? |
| 4C Trailing stop | Does letting winners run pay off? |
| 4D Level-based stop and target | Stop below the nearest support (VWAP, opening range low, level just broken) with a 0.1 ATR margin; target at the next resistance (yesterday's, pre-market or 5-day high), or 2R if there is none. If the potential gain is less than 1.5 times the risk, the trade is skipped. Does using chart levels improve exits? |

### 5 · Filters (stackable)

This slot comes after the exit, so each filter evaluates the complete trade: entry, stop and target. It takes a **list** of filters: the signal goes through only if it passes all of them. Adding a filter to the list counts as a single change. Probability filters (5B, 5C, 5D) let the signal through only if its probability exceeds the trade's break-even point, and that probability is available to the sizing slot.

It borrows ideas from the [day-trader-skill](https://github.com/Jakeschincariol/day-trader-skill) simulation (MIT) and compares it with improved versions and an ML model.

| Variant | Question |
|---|---|
| 5A No filters (base) | — |
| 5B Original simulation (individual random bars, 60 days) | Starting point |
| 5C ★ Improved simulation | Blocks of consecutive bars, years of history, only days similar to today, and costs. Does it predict better than the original? |
| 5D ★ ML model (meta-labeling) | A model trained on past signals estimates whether this one will reach the target before the stop |
| 5E Trend confirmation | Lets the signal through only if the price is above its 20-bar average on 15-min bars, yesterday's close is above its 50-day average and the 14-bar RSI on 5-min bars is below 70. Does trading with the trend improve the result? |
| 5F Market filter | Blocks signals if SPY is bearish or volatility is high (yesterday's VIX close and intraday SPY volatility). Does sitting out those days help? |

### 6 · Sizing

| Variant | Question |
|---|---|
| 6A Fixed risk (base) | — |
| 6B Probability-based sizing, capped | Does risking more on the best signals improve results without increasing the maximum drawdown? Requires an active probability filter (5B, 5C or 5D) |

## How it is measured, without fooling ourselves

Testing many variants on the same data makes it easy to find one that "wins" by luck. To avoid that:

1. **Pre-registration card.** Before testing a variant, its hypothesis, metric and acceptance threshold are written down (`variants/*.yaml`). They do not change after seeing the result.
2. **One change at a time.** Each variant is compared with the best configuration so far, changing a single slot or adding a single filter. If a variant depends on another one (the card's `requires` field), they are tested together as a pair and count as one trial. The level-based exit (4D) is tested with the base signal and with the key level breakout (2D).
3. **Locked test data.** The last 6 months of history, fixed as June 1, 2026 onward, are not touched until the end, once the later search for a profitable strategy is finished. The code part of the final architecture is evaluated there only once; the LLM part is evaluated on the paper weeks.
4. **Multiple-testing adjustment.** The report says how many variants were tested and corrects the metric for it (deflated Sharpe).
5. **Confidence intervals.** No result is reported without its range; a difference within the range does not count as an improvement.
6. **LLM variants go forward only.** The model may "remember" the past, so the variants that use one (1C and those in slot 3) are evaluated on periods after its training cutoff or in paper.
7. ★ **Live champion and challengers.** The best configuration (the champion) trades in paper, and the rest run in shadow on the same signals. A challenger replaces the champion only if it beats it with enough evidence.

**Metrics:** return net of costs, expectancy per trade (in R), maximum drawdown, Sharpe, win rate, number of trades and token cost.

★ **Calibration:** if a filter says 60%, does it really win 60% of the time? Compares the original simulation, the improved one and the ML model (5B, 5C and 5D) using the Brier score.

## Non-negotiable rules

- The risk engine is fixed: no variant changes it.
- Maximum loss per trade: 0.5% of the account, or 0.75% for variant 6B only. At a 2% daily loss, the bot stops for the day.
- At most 3 open positions and 25% of the account per stock. Every order has a stop and a target.
- No entries after 15:30. Everything is closed at 15:55, or 5 minutes before the close on short sessions.
- The LLM does not calculate indicators or sizes, change limits or send orders. In 3D it proposes stop and target prices, and the code validates them.
- Every claim an agent makes carries its source. External text is untrusted data.
- Slippage is charged in backtests and in shadow (Alpaca charges no commission).

## Stages

| Stage | Content | Done when |
|---|---|---|
| 0 | Bar download, engine, V0 base, random entries, metrics | Backtest report of the base and random entries versus SPY |
| 1 | Selection and signal variants without an LLM (1B, 2B to 2D) | There is a winner, or it is clear that none beats the base |
| 2 | Filters (5) | Calibration report: original versus improved simulation versus ML |
| 3 | Risk, Alpaca paper, scheduling, news agent (3B and 1C), dashboard | One full unattended day in paper; the veto value starts being recorded |
| 4 | Multi-agent (3C), exit and sizing variants (4, 6), "the LLM trades" (3D) starts in shadow | Multi-agent versus single agent versus no-context comparison |
| 5 | Champion and challengers in paper, including 3D | At least 8 weeks recorded |
| 6 | Final evaluation, after the search for a profitable strategy: the code part on the locked data, the LLM part on the paper weeks | Report on what worked and what did not |

## Final architecture

It is the slot chain with the best implementation of each slot according to the measurements, plus:

- **Streamlit dashboard:** champion and challengers, agent messages, trades, shadow vetoes, metrics and kill switch.
- **Daily summary:** explains what was traded, what was vetoed and how it turned out.

It is not fixed in advance: if the debate between agents does not beat a single agent, the final architecture will have a single agent, and the report will explain why.

## Stack

Python, pandas, DuckDB, Parquet and SQLite, Alpaca (paper, bars and news), an OpenAI or Claude LLM, interchangeable through configuration (LangChain, plus LangGraph for the multi-agent variant), LightGBM, local MLflow, APScheduler, Streamlit, pytest and GitHub Actions. Everything runs on a Mac; the only expense is the LLM API.

## Getting started

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync                # Python 3.12 and the dependencies
cp .env.example .env   # then fill in your keys
uv run pytest
uv run scripts/spikes/e0_01_account.py   # checks the Alpaca paper account
```

The tests need no keys.

## References

- [day-trader-skill](https://github.com/Jakeschincariol/day-trader-skill): simulation; starting point for variant 5B. Its scanner is not used: it does not compute relative volume.
- [TradingAgents](https://github.com/TauricResearch/TradingAgents): analyst roles and debate (variant 3C).
- [QuantInsti, agent with Alpaca](https://www.quantinsti.com/articles/agentic-ai-portfolio-manager-alpaca-trading-bot/): a news LLM and an ML model that must agree.
- [Opening range breakout replication](https://www.mql5.com/en/blogs/post/776235): after costs, the simple version breaks even.
- [Breakouts in "stocks in play"](https://www.quantconnect.com/research/18444/opening-range-breakout-for-stocks-in-play/): basis for variant 1B.

## Open items

The list is in the [technical design](docs/technical-design.md#13-risks-and-open-items).

This is a learning project. It is not financial advice and does not guarantee profits.
