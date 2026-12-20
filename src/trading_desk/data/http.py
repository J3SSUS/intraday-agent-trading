"""HTTP GET with a shared rate limit, retries, and errors that never show a key."""

import threading
import time
from collections.abc import Callable
from typing import Any

import requests

RETRY_STATUS = {429, 500, 502, 503, 504}


class RateLimiter:
    """Spaces calls evenly across threads, so there are no bursts at the start of a minute."""

    def __init__(
        self,
        per_minute: int,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._interval = 60 / per_minute
        self._clock, self._sleep = clock, sleep
        self._lock = threading.Lock()
        self._next = 0.0

    def wait(self) -> None:
        with self._lock:
            now = self._clock()
            turn = max(now, self._next)
            self._next = turn + self._interval
        if turn > now:
            self._sleep(turn - now)


class HttpClient:
    """`secrets` are removed from error messages. Query parameters are never shown."""

    def __init__(
        self,
        headers: dict[str, str] | None = None,
        secrets: tuple[str, ...] = (),
        per_minute: int = 180,  # Alpaca's free plan allows 200
        session: Any = None,
        sleep: Callable[[float], None] = time.sleep,
        attempts: int = 5,
    ) -> None:
        self._session = session or requests.Session()
        self._headers = headers or {}
        self._secrets = secrets
        self._limiter = RateLimiter(per_minute, sleep=sleep)
        self._sleep = sleep
        self._attempts = attempts

    def get(self, url: str, params: dict[str, Any] | None = None) -> Any:
        problem = ""
        for attempt in range(self._attempts):
            if attempt:
                self._sleep(2**attempt)
            self._limiter.wait()
            try:
                r = self._session.get(url, params=params, headers=self._headers, timeout=60)
            except requests.RequestException as e:
                problem = type(e).__name__  # the full message can include the URL and its key
                continue
            if r.status_code == 200:
                return r
            problem = f"HTTP {r.status_code}: {self._redact(r.text[:200])}"
            if r.status_code not in RETRY_STATUS:
                break
        raise RuntimeError(f"GET {url} failed. {problem}")

    def _redact(self, text: str) -> str:
        for secret in self._secrets:
            text = text.replace(secret, "***")
        return text
