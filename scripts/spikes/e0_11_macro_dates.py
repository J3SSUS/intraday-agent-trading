"""E0.11: macro release dates from the FRED API. Needs a free key. Never prints it."""
import os
import re
from datetime import date
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=True)
KEY = os.getenv("FRED_API_KEY", "")
if not KEY:
    raise SystemExit("FRED_API_KEY is empty in .env")
print("Key format (32 lowercase letters and digits):", "OK" if re.fullmatch(r"[a-z0-9]{32}", KEY) else f"WRONG, {len(KEY)} characters")

RELEASES = {10: "CPI", 50: "Employment Situation", 46: "PPI", 53: "GDP", 54: "Personal Income and Outlays", 9: "Retail Sales"}


def fred(path, **params):
    try:
        r = requests.get(f"https://api.stlouisfed.org/fred/{path}", timeout=30,
                         params={**params, "api_key": KEY, "file_type": "json"})
    except requests.RequestException as e:
        raise SystemExit(f"Connection error: {type(e).__name__}") from None  # the full message would include the key
    if not r.ok:
        raise SystemExit(f"HTTP {r.status_code}: {r.text[:200].replace(KEY, '***')}")
    return r.json()


for rid, label in RELEASES.items():
    name = fred("release", release_id=rid)["releases"][0]["name"]
    dates = [d["date"] for d in fred("release/dates", release_id=rid, realtime_start="2016-01-01", realtime_end="9999-12-31",
                                     include_release_dates_with_no_data="true", limit=10000)["release_dates"]]
    future = [d for d in dates if d > date.today().isoformat()]
    print(f"{label} ({name}): {len(dates)} dates since {min(dates, default=None)}, {len(future)} upcoming, next {future and min(future)}")
