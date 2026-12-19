"""E0.5: first year with 5-min and 1-min bars. Sample: March of each year, regular hours."""
from collections import Counter
from datetime import datetime
from zoneinfo import ZoneInfo

from _alpaca import bars

NY = ZoneInfo("America/New_York")
for feed, years in (("sip", (2015, 2016, 2018, 2020, 2024)), ("iex", (2016, 2018, 2020, 2021, 2024))):
    for year in years:
        for s in ("AAPL", "JPM", "XOM"):
            res = []
            for timeframe, total in (("5Min", 78), ("1Min", 390)):
                try:
                    b = bars(s, f"{year}-03-01T00:00:00Z", f"{year}-03-31T23:59:00Z", timeframe, feed)
                except RuntimeError as e:
                    res.append(f"{timeframe}: {e}")
                    continue
                days = Counter()
                for x in b:
                    t = datetime.fromisoformat(x["t"].replace("Z", "+00:00")).astimezone(NY)
                    if (9, 30) <= (t.hour, t.minute) < (16, 0):
                        days[t.date()] += 1
                cov = sum(days.values()) / (len(days) * total) if days else 0
                res.append(f"{timeframe}: {len(days)} days, coverage {cov:.1%}")
            print(feed, year, s, "|", " | ".join(res), flush=True)
