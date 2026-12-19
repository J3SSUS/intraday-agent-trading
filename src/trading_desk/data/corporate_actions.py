"""Splits and cash dividends, kept apart from the raw bars."""

from datetime import date
from pathlib import Path

import pandas as pd

from trading_desk.data.http import HttpClient
from trading_desk.data.store import write_if_changed

URL = "https://data.alpaca.markets/v1/corporate-actions"
PRICES = ["open", "high", "low", "close", "vwap"]


def download_corporate_actions(
    client: HttpClient, root: Path, symbols: list[str], start: date, end: date
) -> dict[str, bool]:
    params = {
        "symbols": ",".join(symbols),
        "types": "forward_split,reverse_split,cash_dividend",
        "start": start.isoformat(),
        "end": end.isoformat(),
        "limit": 1000,
    }
    found: dict[str, list[dict]] = {}
    while True:
        page = client.get(URL, params).json()
        for kind, items in page["corporate_actions"].items():
            found.setdefault(kind, []).extend(items)
        if not page.get("next_page_token"):
            break
        params = {**params, "page_token": page["next_page_token"]}

    splits = [
        (x["symbol"], x["ex_date"], x["new_rate"] / x["old_rate"])
        for x in found.get("forward_splits", []) + found.get("reverse_splits", [])
    ]
    dividends = [(x["symbol"], x["ex_date"], float(x["rate"])) for x in found.get("cash_dividends", [])]
    return {
        "splits": write_if_changed(_table(splits, "ratio"), root / "splits.parquet"),
        "dividends": write_if_changed(_table(dividends, "amount"), root / "dividends.parquet"),
    }


def _table(rows: list[tuple], value: str) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["symbol", "ex_date", value]).astype({value: "float64"})
    df["ex_date"] = pd.to_datetime(df["ex_date"]).dt.date
    return df.sort_values(["symbol", "ex_date", value]).reset_index(drop=True)


def adjust_for_splits(bars: pd.DataFrame, splits: pd.DataFrame, as_of: date) -> pd.DataFrame:
    """Restate earlier bars in the share units of `as_of`.

    Splits after `as_of` are ignored, so the result never depends on something not yet known.
    `split_factor` is kept: price * split_factor is the price that really traded that day.
    """
    out = bars.copy()
    factor = pd.Series(1.0, index=out.index)
    for s in splits[splits["ex_date"] <= as_of].itertuples():
        factor[(out["symbol"] == s.symbol) & (out["session"] < s.ex_date)] *= s.ratio
    out[PRICES] = out[PRICES].div(factor, axis=0)
    out["volume"] = out["volume"] * factor
    out["split_factor"] = factor
    return out
