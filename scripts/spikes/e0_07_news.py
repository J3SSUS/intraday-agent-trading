"""E0.7: one month of news for 10 stocks, fields, rate limit and streaming access."""
import json
import os
from collections import Counter

from _alpaca import DATA, get
from websockets.sync.client import connect

S = "AAPL,MSFT,NVDA,AMZN,META,TSLA,JPM,XOM,UNH,AMD".split(",")
stories, token = [], None
while True:
    p = dict(symbols=",".join(S), start="2026-11-16T00:00:00Z", end="2026-12-16T00:00:00Z", limit=50,
             include_content="true")
    if token:
        p["page_token"] = token
    j, h = get(f"{DATA}/v1beta1/news", **p)
    stories += j["news"]
    token = j.get("next_page_token")
    if not token:
        break
days = Counter(n["created_at"][:10] for n in stories)
by_symbol = Counter(s for n in stories for s in n["symbols"] if s in S)
print("Stories:", len(stories), "| per day:", round(len(stories) / 30, 1), "| max in one day:", max(days.values(), default=0))
print("By stock:", dict(by_symbol))
print("Fields:", sorted(stories[0]) if stories else None)
print("Sources:", Counter(n["source"] for n in stories))
n = max(len(stories), 1)
print(f"With body: {sum(bool(x.get('content')) for x in stories) / n:.0%} | with summary: {sum(bool(x.get('summary')) for x in stories) / n:.0%}")
print("Limit per minute:", h.get("X-RateLimit-Limit"))
with connect("wss://stream.data.alpaca.markets/v1beta1/news", open_timeout=15) as ws:
    print("stream:", ws.recv(timeout=10))
    ws.send(json.dumps({"action": "auth", "key": os.environ["ALPACA_API_KEY"], "secret": os.environ["ALPACA_SECRET_KEY"]}))
    print("stream:", ws.recv(timeout=10))
    ws.send(json.dumps({"action": "subscribe", "news": ["*"]}))
    print("stream:", ws.recv(timeout=10))
