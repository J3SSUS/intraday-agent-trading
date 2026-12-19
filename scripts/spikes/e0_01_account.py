"""E0.1: confirm that the keys in .env belong to an Alpaca paper account.

Usage: uv run --no-project --python 3.12 --with alpaca-py --with python-dotenv scripts/spikes/e0_01_account.py
Never prints the keys.
"""
import os
from pathlib import Path

from alpaca.common.exceptions import APIError
from alpaca.trading.client import TradingClient
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=True)

for name in ("ALPACA_API_KEY", "ALPACA_SECRET_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "FRED_API_KEY"):
    print(f"{name}: {'set' if os.getenv(name) else 'EMPTY'}")

key, secret = os.getenv("ALPACA_API_KEY"), os.getenv("ALPACA_SECRET_KEY")
if not (key and secret):
    raise SystemExit("The Alpaca keys are missing from .env")

# paper=True points to paper-api.alpaca.markets, which rejects the keys of a live account.
client = TradingClient(key, secret, paper=True)
try:
    account = client.get_account()
except APIError as e:
    raise SystemExit(f"Alpaca paper rejected the keys: {e}")

print(f"Paper connection: OK · status: {account.status.value}")
print(f"Cash: {account.cash} {account.currency} · equity: {account.equity}")
print(f"Trading blocked: {account.trading_blocked}")
clock = client.get_clock()
print(f"Market open: {clock.is_open} · next open: {clock.next_open}")
