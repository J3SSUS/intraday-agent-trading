"""E0.11: daily VIX from FRED, without a key. FRED answered 403; see e0_11_vix_cboe.py."""
import csv
import io

import requests

r = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv", params={"id": "VIXCLS"}, timeout=60)
r.raise_for_status()
f = list(csv.reader(io.StringIO(r.text)))
print("Columns:", f[0], "| rows:", len(f) - 1, "| empty:", sum(not x[1] for x in f[1:]))
print("First:", f[1], "| last:", f[-1])
r = requests.get("https://api.stlouisfed.org/fred/releases/dates", params={"file_type": "json"}, timeout=30)
print("Release dates without a key:", r.status_code, r.text[:200])
