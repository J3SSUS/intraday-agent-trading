"""Quick tests of momentum and rebound over several days. Rules: DECISIONS.md, December 28, 2026.

uv run python scripts/spikes/quick_multiday.py
"""

import numpy as np
import pandas as pd

from trading_desk.core.config import ROOT, load_bad_sessions, load_settings
from trading_desk.data.history import development_dates, load_bars, load_universe_month
from trading_desk.data.market_calendar import load_calendar
from trading_desk.eval.benchmark import buy_and_hold, spy_returns
from trading_desk.eval.bootstrap import Bootstrap
from trading_desk.eval.metrics import max_drawdown, net_return, sharpe

DATA = ROOT / "data"
TOP, HOLD, FALL, AVERAGE, MAX_SHARE = 50, 5, -0.10, 50, 0.10


def holding(opens, closes, symbols, share, first, last, cost):
    """Daily returns from the open of `first` to the close of `last`, with `share` of the money in each stock."""
    entry = opens.iloc[first].reindex(symbols).dropna()
    path = closes.iloc[first : last + 1][entry.index].ffill()
    path = path.fillna(entry)  # an open but no close yet: worth what was paid
    worth = path / (entry * (1 + cost))
    worth.iloc[-1] *= 1 - cost
    value = 1 - share * len(entry) + share * worth.sum(axis=1)
    moves = path / path.shift(1).fillna(entry) - 1
    return value / value.shift(1, fill_value=1.0) - 1, moves


def main() -> None:
    trading = load_settings().trading
    history, cost = trading.history, trading.costs.slippage_pct_per_side / 100
    dates = development_dates(load_calendar(DATA), history)
    bad = load_bad_sessions()
    names = ["momentum", "momentum_500", "rebound", "rebound_500"]
    daily = pd.DataFrame(0.0, index=dates, columns=names)
    invested, buys, odd = pd.Series(0.0, index=dates), [], []

    for month in sorted({f"{d:%Y-%m}" for d in dates}):
        lists, bars = load_universe_month(DATA, history, month)
        everyone = lists["symbol"].tolist()
        bars = bars[[key not in bad for key in zip(bars["symbol"], bars["session"], strict=True)]]
        opens = bars.pivot(index="session", columns="symbol", values="open")
        closes = bars.pivot(index="session", columns="symbol", values="close")
        days = list(closes.index)
        start = next(i for i, d in enumerate(days) if f"{d:%Y-%m}" == month)
        end = len(days) - 1

        def add(name, symbols, share, first, last, part=1.0, *, days=days, opens=opens, closes=closes):
            returns, moves = holding(opens, closes, symbols, share, first, last, cost)
            daily.loc[returns.index, name] += part * returns
            if not name.endswith("_500"):
                for (day, symbol), move in moves.stack().items():
                    if move > 1 or move < -0.6:
                        odd.append((name, day, symbol, round(move, 2)))
            return returns

        before = closes.iloc[:start]
        change = (before.ffill().iloc[-1] / before.iloc[0] - 1).dropna()
        top = change.sort_values(ascending=False, kind="stable").index[:TOP].tolist()
        add("momentum", top, 1 / TOP, start, end)
        add("momentum_500", everyone, 1 / len(everyone), start, end)

        for first in range(start, end - HOLD + 2):
            known = closes.iloc[:first]
            now = known.iloc[-1]
            fell = now / known.iloc[-4] - 1 <= FALL
            average = known.tail(AVERAGE).mean().where(known.tail(AVERAGE).count() == AVERAGE)
            chosen = now.index[fell & (now > average)].tolist()
            if not chosen:
                continue
            share = min(1 / len(chosen), MAX_SHARE)
            used, last = share * len(chosen), first + HOLD - 1
            returns = add("rebound", chosen, share, first, last, 1 / HOLD)
            add("rebound_500", everyone, used / len(everyone), first, last, 1 / HOLD)
            invested.loc[returns.index] += used / HOLD
            got = closes.iloc[first : last + 1][chosen].ffill().iloc[-1] * (1 - cost)
            buys.extend((got / (opens.iloc[first][chosen] * (1 + cost)) - 1).dropna())

    spy_bars = load_bars(DATA, history, ["SPY"], "1day")
    none = pd.DataFrame({"ex_date": [], "amount": []})
    daily["spy"] = buy_and_hold(spy_bars, none, trading.costs.slippage_pct_per_side)
    daily["spy_dividends"] = spy_returns(DATA, history, trading.costs, dates[0], dates[-1])
    assert not daily.isna().any().any()

    years = len(dates) / 252
    print(f"{dates[0]} to {dates[-1]}, {len(dates)} sessions")
    for name in daily:
        r = daily[name].to_numpy()
        net = float(net_return(r))
        print(
            f"{name:14} net {net:8.1%}  yearly {(1 + net) ** (1 / years) - 1:6.1%}"
            f"  drawdown {float(max_drawdown(r)):6.1%}  sharpe {float(sharpe(r)):5.2f}"
        )
    rule = Bootstrap(block=21)
    for name in ("momentum", "rebound"):
        gap = (daily[name] - daily[f"{name}_500"]).to_numpy()
        found = rule.of_returns(gap, lambda x: x.mean(axis=-1) * 252)
        beats = net_return(daily[name].to_numpy()) > net_return(daily["spy"].to_numpy())
        print(f"{name}: minus the 500, per year {found.value:.1%} ({found.low:.1%} to {found.high:.1%})")
        print(f"  condition 1 {found.low > 0}, condition 2 {bool(beats)}")
    buys = np.array(buys)
    print(f"rebound: {len(buys)} buys, mean {buys.mean():.2%}, median {np.median(buys):.2%}", end="")
    print(f", winners {(buys > 0).mean():.1%}, capital in use {invested.mean():.1%}")
    print("suspicious moves:", *sorted(set(odd)), sep="\n  ")
    print(((1 + daily).groupby([d.year for d in dates]).prod() - 1).map("{:.1%}".format).to_string())


if __name__ == "__main__":
    main()
