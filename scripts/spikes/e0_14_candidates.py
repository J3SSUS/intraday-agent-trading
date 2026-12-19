"""E0.14, step 2: data quality of the candidates that were liquid in both periods.

Run e0_14_rank.py first. SIP coverage is sampled (March and September, 2016 to 2026).
"""
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from statistics import median
from zoneinfo import ZoneInfo

from _alpaca import DATA, PAPER, get

NY = ZoneInfo("America/New_York")
SECTORS = {
    "AAPL": "Technology", "MSFT": "Technology", "NVDA": "Technology", "META": "Communication", "GOOGL": "Communication",
    "AMZN": "Consumer discretionary", "TSLA": "Consumer discretionary", "HD": "Consumer discretionary",
    "JPM": "Financials", "BAC": "Financials", "V": "Financials", "JNJ": "Health care", "UNH": "Health care", "LLY": "Health care",
    "XOM": "Energy", "CVX": "Energy", "BA": "Industrials", "CAT": "Industrials", "GE": "Industrials",
    "WMT": "Consumer staples", "PG": "Consumer staples",
}
rank = json.loads((Path(__file__).resolve().parents[2] / "data/e0_14_rank.json").read_text())["rank"]
cal, _ = get(f"{PAPER}/v2/calendar", start="2016-01-01", end="2026-12-16")


def minutes(hhmm):
    return int(hhmm[:2]) * 60 + int(hhmm[3:5])


SESSION = {c["date"]: (minutes(c["open"]), minutes(c["close"])) for c in cal}



def month_stats(job):
    """Coverage, daily ranges and median price per stock for one feed and month."""
    feed, month = job
    by_day, token = {s: defaultdict(list) for s in SECTORS}, None
    while True:
        p = dict(symbols=",".join(SECTORS), timeframe="5Min", start=f"{month}-01T00:00:00Z", end=f"{month}-30T23:59:00Z",
                 feed=feed, limit=10000)
        if token:
            p["page_token"] = token
        j, _ = get(f"{DATA}/v2/stocks/bars", **p)
        for s, page in (j.get("bars") or {}).items():
            for b in page:
                t = datetime.fromisoformat(b["t"].replace("Z", "+00:00")).astimezone(NY)
                d = t.date().isoformat()
                if d in SESSION and SESSION[d][0] <= t.hour * 60 + t.minute < SESSION[d][1]:
                    by_day[s][d].append(b)
        token = j.get("next_page_token")
        if not token:
            break
    want = sum((c - o) // 5 for d, (o, c) in SESSION.items() if d.startswith(month) and d[8:] <= "30")
    out = {}
    for s, days in by_day.items():
        ranges = [(max(x["h"] for x in v) - min(x["l"] for x in v)) / v[0]["o"] for v in days.values()]
        price = median(x["c"] for v in days.values() for x in v) if days else None
        out[s] = (sum(map(len, days.values())) / want, ranges, price)
    return feed, month, out


def news_per_day(s):
    n, token = 0, None
    while True:
        p = dict(symbols=s, start="2026-11-01T00:00:00Z", end="2026-12-01T00:00:00Z", limit=50)
        if token:
            p["page_token"] = token
        j, _ = get(f"{DATA}/v1beta1/news", **p)
        n += len(j["news"])
        token = j.get("next_page_token")
        if not token:
            return s, n / 30


months = [f"{y}-{m}" for y in range(2016, 2027) for m in ("03", "09")]
jobs = [("sip", m) for m in months] + [("iex", m) for m in ("2026-10", "2026-11")]
with ThreadPoolExecutor(6) as pool:
    news = dict(pool.map(news_per_day, SECTORS))
    stats = list(pool.map(month_stats, jobs))

res = {s: dict(sip=[], iex=[], rng=[], p16=None) for s in SECTORS}
for feed, m, out in stats:
    for s, (cov, ranges, price) in out.items():
        res[s][feed].append((cov, m))
        if feed == "sip":
            res[s]["rng"] += ranges
            if m == "2016-03":
                res[s]["p16"] = price

print("stock sector                  rank16 rank26 price16 tick%  SIP worst month      IEX now  range/day news/day")
for s, r in sorted(res.items(), key=lambda kv: (SECTORS[kv[0]], rank["2016"][kv[0]])):
    w = min(r["sip"])
    print(f"{s:<5} {SECTORS[s]:<23} {rank['2016'][s]:>5} {rank['2026'][s]:>6} {r['p16']:>7.0f} {1 / r['p16']:>5.2f} "
          f"{w[0]:>8.1%} ({w[1]}) {sum(c for c, _ in r['iex']) / 2:>8.1%} {median(r['rng']):>8.2%} {news[s]:>7.1f}")
