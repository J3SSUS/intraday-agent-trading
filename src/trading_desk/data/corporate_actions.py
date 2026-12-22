"""Splits and cash dividends, kept apart from the raw bars."""

from datetime import date
from pathlib import Path

import pandas as pd

from trading_desk.data.http import HttpClient
from trading_desk.data.store import write_if_changed

URL = "https://data.alpaca.markets/v1/corporate-actions"
PRICES = ["open", "high", "low", "close", "vwap"]


def _fetch(
    client: HttpClient, types: str, start: date, end: date, symbols: list[str] | None
) -> dict[str, list[dict]]:
    params = {"types": types, "start": start.isoformat(), "end": end.isoformat(), "limit": 1000}
    if symbols:
        params["symbols"] = ",".join(symbols)
    found: dict[str, list[dict]] = {}
    while True:
        page = client.get(URL, params).json()
        for kind, items in page["corporate_actions"].items():
            found.setdefault(kind, []).extend(items)
        if not page.get("next_page_token"):
            return found
        params = {**params, "page_token": page["next_page_token"]}


def _splits(found: dict[str, list[dict]]) -> pd.DataFrame:
    rows = [
        (x["symbol"], x["ex_date"], x["new_rate"] / x["old_rate"])
        for x in found.get("forward_splits", []) + found.get("reverse_splits", [])
    ]
    return _table(rows, "ratio")


def download_corporate_actions(
    client: HttpClient, root: Path, symbols: list[str], start: date, end: date
) -> dict[str, bool]:
    found = _fetch(client, "forward_split,reverse_split,cash_dividend", start, end, symbols)
    dividends = [(x["symbol"], x["ex_date"], float(x["rate"])) for x in found.get("cash_dividends", [])]
    return {
        "splits": write_if_changed(_splits(found), root / "splits.parquet"),
        "dividends": write_if_changed(_table(dividends, "amount"), root / "dividends.parquet"),
    }


def correct_splits(splits: pd.DataFrame, review: dict[str, list]) -> pd.DataFrame:
    """Alpaca lists some spin-offs as splits, and misses a few splits."""
    wrong = {(symbol, day) for symbol, day in review["not_splits"]}
    keep = [(s, d) not in wrong for s, d in zip(splits["symbol"], splits["ex_date"], strict=True)]
    missing = pd.DataFrame(review["missing_splits"], columns=["symbol", "ex_date", "ratio"])
    both = pd.concat([splits[keep], missing]).drop_duplicates(["symbol", "ex_date"])
    return both.sort_values(["symbol", "ex_date"]).reset_index(drop=True)


def download_market_splits(
    client: HttpClient, root: Path, start: date, end: date, review: dict[str, list]
) -> bool:
    """Splits of every symbol, for the 1B universe, with the reviewed corrections."""
    found = _fetch(client, "forward_split,reverse_split", start, end, None)
    return write_if_changed(correct_splits(_splits(found), review), root / "universe" / "splits.parquet")


def _table(rows: list[tuple], value: str) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["symbol", "ex_date", value]).astype({value: "float64"})
    df["ex_date"] = pd.to_datetime(df["ex_date"]).dt.date
    return df.sort_values(["symbol", "ex_date", value]).reset_index(drop=True)


def add_reviewed_dividends(dividends: pd.DataFrame, review: list[dict]) -> pd.DataFrame:
    """Alpaca misses a few dividends. One that is already there is an error, so none is counted twice."""
    for entry in review:
        if not entry["sources"] or entry["amount"] <= 0:
            raise ValueError(f"a reviewed dividend needs a positive amount and its sources: {entry}")
    missing = _table([(x["symbol"], x["ex_date"], x["amount"]) for x in review], "amount")
    both = pd.concat([dividends, missing], ignore_index=True)
    # Alpaca may list two payments on one day, so only the reviewed ones have to be unique.
    keys = list(zip(both["symbol"], both["ex_date"], strict=True))
    repeated = sorted({f"{s} {d}" for s, d in keys[len(dividends) :] if keys.count((s, d)) > 1})
    if repeated:
        raise ValueError(f"reviewed dividends that are already in the table: {', '.join(repeated)}")
    return both.sort_values(["symbol", "ex_date", "amount"]).reset_index(drop=True)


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
