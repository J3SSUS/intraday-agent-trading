"""Read-only Alpaca requests for the E0 checks. Never prints the keys."""
import os
import threading
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=True)
DATA = "https://data.alpaca.markets"
PAPER = "https://paper-api.alpaca.markets"
_s = requests.Session()
_s.headers.update({
    "APCA-API-KEY-ID": os.environ["ALPACA_API_KEY"],
    "APCA-API-SECRET-KEY": os.environ["ALPACA_SECRET_KEY"],
})


_lock = threading.Lock()
_next = 0.0


def _pace():
    """Space requests across threads to stay under the free plan's 200 per minute."""
    global _next
    with _lock:
        now = time.monotonic()
        wait = max(0.0, _next - now)
        _next = now + wait + 60 / 190
    time.sleep(wait)


def get(url, **params):
    """Return (json, headers). Retries only when the rate limit is reached."""
    for _ in range(5):
        _pace()
        r = _s.get(url, params=params, timeout=30)
        if r.status_code != 429:
            break
        time.sleep(max(1, int(r.headers.get("X-RateLimit-Reset", 0)) - time.time()))
    if not r.ok:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
    return r.json(), r.headers


def bars(symbol, start, end, timeframe="5Min", feed="sip", **extra):
    out, token = [], None
    while True:
        p = dict(timeframe=timeframe, start=start, end=end, feed=feed, limit=10000, **extra)
        if token:
            p["page_token"] = token
        j, _ = get(f"{DATA}/v2/stocks/{symbol}/bars", **p)
        out += j.get("bars") or []
        token = j.get("next_page_token")
        if not token:
            return out
