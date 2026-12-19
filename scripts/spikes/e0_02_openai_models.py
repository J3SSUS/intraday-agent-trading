"""E0.2: models available to the OpenAI key. Listing them costs nothing."""
import os
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=True)
r = requests.get("https://api.openai.com/v1/models", timeout=30,
                 headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"})
if not r.ok:
    raise SystemExit(f"HTTP {r.status_code}: {r.json().get('error', {}).get('code')}")
print("\n".join(sorted(m["id"] for m in r.json()["data"] if m["id"].startswith("gpt"))))
