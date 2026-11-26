"""Small rate-limited, cached HTTP GET helper for free public data APIs.

Used by keyless vendors (GDELT, Arctic Shift, Bluesky) that ask clients to be
gentle. Sends a generic User-Agent, spaces requests per host, retries once on
HTTP 429 after the server's reset hint, and caches responses briefly so parallel
tool calls inside one analysis do not hit the API twice for the same URL.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Optional

GENERIC_USER_AGENT = "verumtrade-data-client/1.0"
MAX_RETRY_WAIT_SECONDS = 20.0


class PoliteHttpError(RuntimeError):
    pass


class PoliteHttpThrottled(PoliteHttpError):
    pass


class PoliteHttpClient:
    def __init__(
        self,
        *,
        min_interval_seconds: float,
        cache_ttl_seconds: float = 900.0,
        timeout_seconds: float = 30.0,
        retry_wait_seconds: float = 6.0,
        session: Any = None,
    ) -> None:
        self.retry_wait_seconds = float(retry_wait_seconds)
        self.min_interval_seconds = float(min_interval_seconds)
        self.cache_ttl_seconds = float(cache_ttl_seconds)
        self.timeout_seconds = float(timeout_seconds)
        self._session = session
        self._lock = threading.Lock()
        self._last_request = 0.0
        self._cache: dict[str, tuple[float, int, str]] = {}

    @property
    def session(self):
        if self._session is None:
            import requests

            self._session = requests.Session()
        return self._session

    def _wait_turn(self) -> None:
        wait = self.min_interval_seconds - (time.monotonic() - self._last_request)
        if wait > 0:
            time.sleep(wait)
        self._last_request = time.monotonic()

    def _retry_after(self, response) -> float:
        headers = getattr(response, "headers", {}) or {}
        for name in ("Retry-After", "X-RateLimit-Reset"):
            try:
                return min(float(headers.get(name)), MAX_RETRY_WAIT_SECONDS)
            except (TypeError, ValueError):
                continue
        return self.retry_wait_seconds

    def get_text(
        self,
        url: str,
        params: Optional[dict] = None,
        *,
        throttled: Optional[Callable[[str], bool]] = None,
    ) -> str:
        """GET ``url``; ``throttled(text)`` flags HTTP-200 throttle notices to retry, not cache."""
        from urllib.parse import urlencode

        key = url + ("?" + urlencode(sorted((params or {}).items())) if params else "")
        now = time.monotonic()
        cached = self._cache.get(key)
        if cached and now - cached[0] < self.cache_ttl_seconds:
            return cached[2]

        # One request at a time per client keeps us inside per-host rate rules.
        with self._lock:
            cached = self._cache.get(key)
            if cached and time.monotonic() - cached[0] < self.cache_ttl_seconds:
                return cached[2]
            response = None
            for attempt in range(2):
                self._wait_turn()
                response = self.session.get(
                    url,
                    params=params,
                    headers={"User-Agent": GENERIC_USER_AGENT, "Accept": "application/json, text/plain, */*"},
                    timeout=self.timeout_seconds,
                )
                status = int(getattr(response, "status_code", 200) or 200)
                body = str(getattr(response, "text", "") or "")
                was_throttled = status == 429 or bool(throttled and throttled(body))
                if was_throttled and attempt == 0:
                    time.sleep(self._retry_after(response))
                    continue
                break
            status = int(getattr(response, "status_code", 200) or 200)
            text = str(getattr(response, "text", "") or "")
            if status == 429 or (throttled and throttled(text)):
                raise PoliteHttpThrottled(f"Rate limited by {url}: {text[:160]}")
            if status >= 400:
                raise PoliteHttpError(f"HTTP {status} from {url}: {text[:200]}")
            self._cache[key] = (time.monotonic(), status, text)
            return text

    def get_json(
        self,
        url: str,
        params: Optional[dict] = None,
        *,
        throttled: Optional[Callable[[str], bool]] = None,
    ) -> Any:
        import json

        text = self.get_text(url, params, throttled=throttled)
        if not text.strip():
            return {}
        try:
            return json.loads(text)
        except ValueError as exc:
            raise PoliteHttpError(f"Non-JSON response from {url}: {text[:200]}") from exc
