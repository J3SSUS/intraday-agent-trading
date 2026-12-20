"""The 1B universe: which symbols traded each month, and how much money changed hands.

Symbols come from what traded at the time, so companies that later disappeared are included. Each
request carries the date its symbols belong to, because some symbols were reused.
"""

import re
import string
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from itertools import batched, product
from pathlib import Path

import pandas as pd

from trading_desk.data.http import HttpClient
from trading_desk.data.market_calendar import finished_sessions
from trading_desk.data.store import write_if_changed

BARS_URL = "https://data.alpaca.markets/v2/stocks/bars"
ASSETS_URL = "https://paper-api.alpaca.markets/v2/assets"
FINRA_URL = "https://cdn.finra.org/equity/regsho/daily/CNMSshvol{day:%Y%m%d}.txt"
FINRA_START = "2018-08"  # first month with files
PROBE_MONTHS = ("2016-01", "2016-07", "2017-01", "2017-07", "2018-01")
BATCH = 1000
MIN_SYMBOLS = 5000  # about 7,700 traded in 2016 and more later


def is_plain(symbol: str) -> bool:
    """Common shares and funds. Leaves out preferred shares, warrants and units with suffixes."""
    return re.fullmatch(r"[A-Z]{1,5}(\.[A-Z])?", symbol) is not None


def parse_finra(text: str) -> set[str]:
    rows = (line.split("|") for line in text.splitlines()[1:])
    symbols = {r[1].replace("/", ".") for r in rows if len(r) >= 5}
    return {s for s in symbols if is_plain(s)}


def every_short_symbol() -> list[str]:
    return ["".join(c) for n in range(1, 5) for c in product(string.ascii_uppercase, repeat=n)]


def month_days(sessions: pd.DataFrame) -> dict[str, tuple[date, date]]:
    """First and last finished session of each month."""
    by_month = sessions["session"].groupby(sessions["session"].map(lambda d: f"{d:%Y-%m}"))
    return {m: (days.min(), days.max()) for m, days in by_month}


def fetch_many(
    client: HttpClient,
    symbols: Iterable[str],
    timeframe: str,
    start: date,
    end: date,
    asof: date | None,
) -> pd.DataFrame:
    """Raw SIP bars of many symbols. Symbols that do not exist are ignored by Alpaca."""
    rows = []
    for batch in batched(sorted(symbols), BATCH):
        params = {
            "symbols": ",".join(batch),
            "timeframe": timeframe,
            # A monthly bar is dated the 1st, which is often before the first session.
            "start": (start.replace(day=1) if timeframe == "1Month" else start).isoformat(),
            "end": end.isoformat(),
            "feed": "sip",
            "adjustment": "raw",
            "limit": 10_000,
        }
        if asof:
            params["asof"] = asof.isoformat()
        while True:
            page = client.get(BARS_URL, params).json()
            for symbol, bars in (page.get("bars") or {}).items():
                rows += [(symbol, b["t"][:10], b["o"], b["h"], b["l"], b["c"], b["v"], b["vw"]) for b in bars]
            if not page.get("next_page_token"):
                break
            params = {**params, "page_token": page["next_page_token"]}
    df = pd.DataFrame(rows, columns=["symbol", "session", "open", "high", "low", "close", "volume", "vwap"])
    df["session"] = pd.to_datetime(df["session"]).dt.date
    return df.sort_values(["symbol", "session"]).reset_index(drop=True)


def monthly_path(root: Path, month: str) -> Path:
    return root / "universe" / "monthly" / f"{month}.parquet"


def _symbols_file(root: Path, name: str, fetch: Callable[[], set[str]]) -> set[str]:
    """Symbol lists are saved, so an interrupted run does not ask for them again."""
    path = root / "universe" / "symbols" / f"{name}.parquet"
    if not path.exists():
        found = sorted(fetch())
        if not found:
            raise RuntimeError(f"no symbols found for {name}")
        write_if_changed(pd.DataFrame({"symbol": found}), path)
    return set(pd.read_parquet(path)["symbol"])


def download_monthly(
    alpaca: HttpClient,
    public: HttpClient,
    root: Path,
    calendar: pd.DataFrame,
    now: datetime,
    workers: int = 4,
    log: Callable[[str], None] = print,
) -> int:
    """Dollar volume of every symbol in each finished month. Returns the months written."""
    today_month = f"{now:%Y-%m}"
    days = {m: d for m, d in month_days(finished_sessions(calendar, now)).items() if m < today_month}
    todo = [m for m in days if not monthly_path(root, m).exists()]

    def finra(day: date) -> set[str]:
        return _symbols_file(
            root, f"finra-{day}", lambda: parse_finra(public.get(FINRA_URL.format(day=day)).text)
        )

    def probe(month: str) -> set[str]:
        first, last = days[month]

        def ask() -> set[str]:
            return set(fetch_many(alpaca, every_short_symbol(), "1Month", first, last, last)["symbol"])

        return _symbols_file(root, f"probe-{month}", ask)

    early: set[str] = set()
    with ThreadPoolExecutor(workers) as pool:
        if any(m < FINRA_START for m in todo):
            for month, found in zip(PROBE_MONTHS, pool.map(probe, PROBE_MONTHS), strict=True):
                log(f"probe {month}: {len(found):,} symbols")
                early |= found
            assets = [
                a["symbol"]
                for status in ("active", "inactive")
                for a in alpaca.get(ASSETS_URL, {"status": status, "asset_class": "us_equity"}).json()
                if a["exchange"] != "OTC"
            ]
            early |= {s for s in assets if is_plain(s)} | finra(days[FINRA_START][0])

        first_sessions = finished_sessions(calendar, now)["session"]

        def run(month: str) -> int:
            first, last = days[month]
            if month < FINRA_START:
                symbols = early
            else:
                following = first_sessions[first_sessions > last]
                symbols = finra(first) | (finra(following.iloc[0]) if len(following) else set())
            # The symbols of the last day: a list is made with what is known when the month ends.
            df = fetch_many(alpaca, symbols, "1Month", first, last, last)
            if len(df) < MIN_SYMBOLS:
                raise RuntimeError(f"{month}: only {len(df)} symbols, the download is incomplete")
            df = df.assign(dollar_volume=df["vwap"] * df["volume"])[["symbol", "dollar_volume", "volume"]]
            write_if_changed(df.reset_index(drop=True), monthly_path(root, month))
            log(f"{month}: {len(df):,} symbols traded, of {len(symbols):,} asked for")
            return 1

        return sum(pool.map(run, todo))


# The 500th stock has never been below position 700 with funds included. It must be a single batch:
# Alpaca drops the old symbol of a renamed company only when both are in the same request and the
# dates include the day of the change.
CANDIDATES = BATCH


def active_path(root: Path, month: str) -> Path:
    return root / "universe" / "active" / f"{month}.parquet"


def download_active(
    client: HttpClient, root: Path, calendar: pd.DataFrame, now: datetime, workers: int = 4
) -> int:
    """Which of the largest symbols of each month traded on its last day. Returns the months written.

    Alpaca also answers for symbols that stopped trading during the month, because the company was
    bought or changed its name. Nobody could buy them under that symbol the following month.
    """
    days = month_days(finished_sessions(calendar, now))
    months = sorted(p.stem for p in (root / "universe" / "monthly").glob("*.parquet"))

    def run(month: str) -> int:
        first, last = days[month]
        top = pd.read_parquet(monthly_path(root, month)).nlargest(CANDIDATES, "dollar_volume")
        bars = fetch_many(client, top["symbol"], "1Day", first - timedelta(days=7), last, last)
        traded = bars[bars["session"] == last].reset_index(drop=True)
        if traded.empty:
            raise RuntimeError(f"{month}: no symbol traded on {last}")
        twice = traded[traded.duplicated(["open", "high", "low", "close", "volume"], keep=False)]
        if len(twice):
            raise RuntimeError(f"{month}: the same company twice: {sorted(twice['symbol'])}")
        return int(write_if_changed(traded[["symbol"]], active_path(root, month)))

    with ThreadPoolExecutor(workers) as pool:
        return sum(pool.map(run, [m for m in months if not active_path(root, m).exists()]))


SIZE = 500
LOOKBACK_MONTHS = 3
SAME_COMPANY_MOVE = 1.5  # largest overnight change accepted when joining two records of a symbol
FIRST_LIST = "2016-07"
FUND_EXCHANGES = {"ARCA", "BATS"}
_FUND_NAME = re.compile(
    r"\b(ETFs?|ETNs?|iShares|ProShares|Direxion|SPDR|Vanguard|Invesco|WisdomTree|VanEck|GraniteShares"
    r"|Global X|First Trust Exchange|MicroSectors|Index Fund|Fund|Funds|Grayscale|iPath|VelocityShares"
    r"|ADRhedged|Warrants?|Rights?|Preferred|Perpetual|Depositary Shares representing a 1/\d+\w*)\b",
    re.I,
)


def previous_month(month: str, n: int = 1) -> str:
    return str(pd.Period(month) - n)


def looks_like_fund(name: str, exchange: str) -> bool:
    return exchange in FUND_EXCHANGES or _FUND_NAME.search(name) is not None


def last_run_start(months_traded: list[str]) -> str:
    """First month of the last uninterrupted run. Before it, the symbol may have been someone else's."""
    start = months_traded[-1]
    for month in reversed(months_traded[:-1]):
        if month != previous_month(start):
            break
        start = month
    return start


def download_names(client: HttpClient, root: Path) -> bool:
    rows = {}
    for status in ("inactive", "active"):  # the active one wins when a symbol has both
        for a in client.get(ASSETS_URL, {"status": status, "asset_class": "us_equity"}).json():
            rows[a["symbol"]] = (a["symbol"], a["name"] or "", a["exchange"])
    df = pd.DataFrame(sorted(rows.values()), columns=["symbol", "name", "exchange"])
    return write_if_changed(df, root / "universe" / "names.parquet")


def build_lists(root: Path, review: dict[str, list[str]], size: int = SIZE) -> pd.DataFrame:
    """Columns: month, rank, symbol, dollar_volume (of the previous month)."""
    monthly = {p.stem: pd.read_parquet(p) for p in sorted((root / "universe" / "monthly").glob("*.parquet"))}
    names = pd.read_parquet(root / "universe" / "names.parquet").set_index("symbol")
    funds = {s for s, r in names.iterrows() if looks_like_fund(r["name"], r["exchange"])}
    funds -= set(review["stocks"])
    traded: dict[str, list[str]] = {}
    for month, df in monthly.items():
        for symbol in df["symbol"]:
            if symbol in funds:
                traded.setdefault(symbol, []).append(month)
    fund_since = {s: last_run_start(months) for s, months in traded.items()}
    not_stocks = set(review["not_stocks"])

    lists = []
    for month in (str(pd.Period(m) + 1) for m in monthly):
        if month < FIRST_LIST:
            continue
        base = previous_month(month)
        active = set(pd.read_parquet(active_path(root, base))["symbol"])
        df = monthly[base]
        df = df[df["symbol"].isin(active)].sort_values(["dollar_volume", "symbol"], ascending=[False, True])
        is_fund = df["symbol"].map(lambda s, base=base: s in not_stocks or fund_since.get(s, "9999") <= base)
        top = df[~is_fund].head(size)
        lists.append(
            pd.DataFrame(
                {
                    "month": month,
                    "rank": range(1, len(top) + 1),
                    "symbol": top["symbol"].to_numpy(),
                    "dollar_volume": top["dollar_volume"].to_numpy(),
                }
            )
        )
    return pd.concat(lists, ignore_index=True)


def daily_path(root: Path, month: str) -> Path:
    return root / "universe" / "daily" / f"{month}.parquet"


def download_daily(
    client: HttpClient,
    root: Path,
    calendar: pd.DataFrame,
    lists: pd.DataFrame,
    review: dict[str, list],
    now: datetime,
    workers: int = 4,
    log: Callable[[str], None] = print,
) -> int:
    """Raw daily bars of each list: its month and the months before it. Returns the files written."""
    sessions = finished_sessions(calendar, now)["session"].tolist()
    following = dict(zip(sessions, sessions[1:], strict=False))
    days = month_days(finished_sessions(calendar, now))
    members = {m: set(g["symbol"]) for m, g in lists.groupby("month") if m in days}

    def run(month: str) -> int:
        path, last = daily_path(root, month), days[month][1]
        if path.exists():
            stored = pd.read_parquet(path, columns=["symbol", "session"])
            if stored["session"].max() == last and set(stored["symbol"]) == members[month]:
                return 0
        chosen_on = days[previous_month(month)][1]
        first = days[previous_month(month, LOOKBACK_MONTHS)][0]
        df = fetch_many(client, members[month], "1Day", first, last, chosen_on)
        for symbol, first_day in review["first_days"]:
            df = df[(df["symbol"] != symbol) | (df["session"] >= first_day)]
        missing = members[month] - set(df["symbol"])
        if missing:
            raise RuntimeError(f"{month}: no daily bars for {sorted(missing)}")
        # Alpaca sometimes gives a company a new record during the month, and the bars asked for with
        # the earlier date stop there. The rest is added only if it starts on the very next session and
        # at a similar price: CZR went from one company to another overnight, in July 2020.
        final = df.groupby("symbol").last()
        ended = final.loc[final["session"] < last, "session"]
        if len(ended):
            rest = fetch_many(client, ended.index, "1Day", days[month][0], last, last)
            rest = rest[rest["session"] > rest["symbol"].map(ended)]
            joined = []
            for symbol, bar in rest.groupby("symbol").first().iterrows():
                move = bar["open"] / final.loc[symbol, "close"]
                next_day = bar["session"] == following[ended[symbol]]
                if next_day and 1 / SAME_COMPANY_MOVE < move < SAME_COMPANY_MOVE:
                    joined.append(symbol)
            df = pd.concat([df, rest[rest["symbol"].isin(joined)]])
            df = df.sort_values(["symbol", "session"]).reset_index(drop=True)
        changed = write_if_changed(df, path)
        log(f"{month}: {len(df):,} daily bars")
        return int(changed)

    with ThreadPoolExecutor(workers) as pool:
        return sum(pool.map(run, sorted(members)))
