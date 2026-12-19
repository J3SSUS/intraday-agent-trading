"""E0.4b: how recent a SIP request can be on the free plan.

Run on a market day, between 04:30 and 20:00 ET.
"""
from datetime import datetime, timedelta, timezone

from _alpaca import bars

now = datetime.now(timezone.utc)
print("Now (UTC):", f"{now:%Y-%m-%d %H:%M}")
for minutes in (0, 5, 10, 14, 16, 20, 30):
    end = now - timedelta(minutes=minutes)
    try:
        b = bars("SPY", f"{end - timedelta(hours=1):%Y-%m-%dT%H:%M:%SZ}", f"{end:%Y-%m-%dT%H:%M:%SZ}")
        print(f"up to {minutes} min ago: {len(b)} bars, last {b[-1]['t'] if b else None}")
    except RuntimeError as e:
        print(f"up to {minutes} min ago: {e}")
