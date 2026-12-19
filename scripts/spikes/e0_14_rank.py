"""E0.14, step 1: rank US stocks by dollar volume in early 2016 and now.

Ranking only by today's volume would pick stocks we already know did well (look-ahead bias).
"""
import json
import re
from pathlib import Path

from _alpaca import DATA, PAPER, get

PERIODS = {"2016": ("2016-01-01", "2016-06-30"), "2026": ("2026-06-01", "2026-11-30")}
assets, _ = get(f"{PAPER}/v2/assets", status="active", asset_class="us_equity")
fund = re.compile(r"\b(ETF|ETN|Fund|Index|Trust|Shares|ProShares|iShares|SPDR|Direxion|Vanguard|Notes?|Warrants?|Units?)\b", re.I)
names = {a["symbol"]: a["name"] for a in assets
         if a["tradable"] and a["exchange"] in ("NYSE", "NASDAQ") and re.fullmatch(r"[A-Z]{1,5}(\.[A-Z])?", a["symbol"])}
print("Active NYSE and Nasdaq symbols:", len(names))

volume = {p: {} for p in PERIODS}
symbols = sorted(names)
for p, (start, end) in PERIODS.items():
    for i in range(0, len(symbols), 200):
        token = None
        while True:
            q = dict(symbols=",".join(symbols[i:i + 200]), timeframe="1Month", start=start, end=end, feed="sip",
                     adjustment="raw", limit=10000)
            if token:
                q["page_token"] = token
            j, _ = get(f"{DATA}/v2/stocks/bars", **q)
            for s, b in (j.get("bars") or {}).items():
                volume[p][s] = volume[p].get(s, 0) + sum(x["v"] * x["vw"] for x in b)
            token = j.get("next_page_token")
            if not token:
                break

rank = {p: {s: k + 1 for k, s in enumerate(sorted(v, key=v.get, reverse=True))} for p, v in volume.items()}
DAYS = {"2016": 126, "2026": 126}  # approximate trading days per period
for p in PERIODS:
    print(f"\nTop 45 in {p} (US$ billions per day) [rank in the other period]")
    other = "2026" if p == "2016" else "2016"
    for s in sorted(volume[p], key=volume[p].get, reverse=True)[:45]:
        print(f"{rank[p][s]:>3} {s:<6} {volume[p][s] / DAYS[p] / 1e9:6.2f} [{rank[other].get(s, '-')}] {'(fund?) ' if fund.search(names[s]) else ''}{names[s][:45]}")
out = Path(__file__).resolve().parents[2] / "data/e0_14_rank.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps({"names": names, "volume": volume, "rank": rank}))
