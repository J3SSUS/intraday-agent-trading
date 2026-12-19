"""E0.11 (alternative): daily VIX published by Cboe, no key needed."""
import csv
import io

import requests

r = requests.get("https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv", timeout=60)
print("HTTP", r.status_code)
r.raise_for_status()
f = list(csv.reader(io.StringIO(r.text)))
print("Columns:", f[0], "| rows:", len(f) - 1)
print("First:", f[1], "| last:", f[-1])
