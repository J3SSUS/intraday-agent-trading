"""E0.9: holidays and early closes in the calendar."""
from datetime import date, timedelta

from _alpaca import PAPER, get

for year in (2026, 2027):
    c, _ = get(f"{PAPER}/v2/calendar", start=f"{year}-01-01", end=f"{year}-12-31")
    days = {x["date"] for x in c}
    d, holidays = date(year, 1, 1), []
    while d.year == year:
        if d.weekday() < 5 and d.isoformat() not in days:
            holidays.append(d.isoformat())
        d += timedelta(days=1)
    print(year, len(c), "sessions | holidays:", holidays)
    print("   early closes:", [(x["date"], x["close"]) for x in c if x["close"] != "16:00"])
