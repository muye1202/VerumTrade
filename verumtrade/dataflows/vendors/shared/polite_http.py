"""Small rate-limited, cached HTTP GET helper for free public data APIs.

Used by keyless vendors (GDELT, Arctic Shift, Bluesky) that ask clients to be
gentle. One client per host is shared by every caller in the process, so:

* request starts are spaced by ``min_interval_seconds`` across all threads;
* at most ``max_in_flight`` requests are open at once;
* a throttle reply is retried at most ``max_attempts - 1`` times, then the client
  enters a cooldown and fails fast (``PoliteHttpThrottled``) until it ends, so a
  throttled source costs one request per run rather than ~40 s of retries;
* responses are cached in memory and, when ``disk_cache_name`` is set, on disk
  under ``<data_cache_dir>/polite_http/<name>/`` for ``cache_ttl_seconds``. The
  cooldown is stored there too, so the next process also skips a throttled host.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

GENERIC_USER_AGENT = "verumtrade-data-client/1.0"
MAX_RETRY_WAIT_SECONDS = 20.0


class PoliteHttpError(RuntimeError):
    pass


class PoliteHttpThrottled(PoliteHttpError):
    pass


def _cache_root() -> Optional[Path]:
    try:
        from verumtrade.dataflows.config import get_config

        base = get_config().get("data_cache_dir")
    except Exception:
        base = None
    return Path(base) / "polite_http" if base else None


class PoliteHttpClient:
    def __init__(
        self,
        *,
        min_interval_seconds: float,
        cache_ttl_seconds: float = 900.0,
        timeout_seconds: float = 30.0,
        retry_wait_seconds: float = 6.0,
        max_attempts: int = 2,
        max_in_flight: int = 1,
        cooldown_seconds: float = 0.0,
        disk_cache_name: Optional[str] = None,
        retry_after_headers: tuple[str, ...] = ("Retry-After", "X-RateLimit-Reset"),
        session: Any = None,
    ) -> None:
        self.retry_after_headers = tuple(retry_after_headers)
        self.retry_wait_seconds = float(retry_wait_seconds)
        self.min_interval_seconds = float(min_interval_seconds)
        self.cache_ttl_seconds = float(cache_ttl_seconds)
        self.timeout_seconds = float(timeout_seconds)
        self.max_attempts = max(1, int(max_attempts))
        self.cooldown_seconds = float(cooldown_seconds)
        self.disk_cache_name = disk_cache_name
        self._session = session
        self._spacing_lock = threading.Lock()
        self._slots = threading.BoundedSemaphore(max(1, int(max_in_flight)))
        self._last_request = 0.0
        self._cooldown_until = 0.0  # wall-clock seconds
        self._cache: dict[str, tuple[float, int, str]] = {}

    @property
    def session(self):
        if self._session is None:
            import requests

            self._session = requests.Session()
        return self._session

    # -- spacing and cooldown -------------------------------------------------

    def _wait_turn(self) -> None:
        with self._spacing_lock:
            wait = self.min_interval_seconds - (time.monotonic() - self._last_request)
            if wait > 0:
                time.sleep(wait)
            self._last_request = time.monotonic()

    def _disk_dir(self) -> Optional[Path]:
        if not self.disk_cache_name:
            return None
        root = _cache_root()
        return root / self.disk_cache_name if root else None

    def cooldown_remaining(self) -> float:
        until = self._cooldown_until
        folder = self._disk_dir()
        if folder is not None:
            try:
                until = max(until, float((folder / "cooldown_until").read_text().strip()))
            except (OSError, ValueError):
                pass
        return max(0.0, until - time.time())

    def _start_cooldown(self) -> None:
        if self.cooldown_seconds <= 0:
            return
        self._cooldown_until = time.time() + self.cooldown_seconds
        folder = self._disk_dir()
        if folder is not None:
            try:
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "cooldown_until").write_text(f"{self._cooldown_until:.0f}")
            except OSError:
                pass

    def _clear_cooldown(self) -> None:
        if not self._cooldown_until and self._disk_dir() is None:
            return
        self._cooldown_until = 0.0
        folder = self._disk_dir()
        if folder is not None:
            try:
                (folder / "cooldown_until").unlink()
            except OSError:
                pass

    def reset(self) -> None:
        """Forget cached responses and any cooldown (tests, or after a network change)."""
        self._cache.clear()
        self._cooldown_until = 0.0
        self._last_request = 0.0

    # -- cache ----------------------------------------------------------------

    def _disk_get(self, key: str) -> Optional[str]:
        folder = self._disk_dir()
        if folder is None:
            return None
        path = folder / (hashlib.sha256(key.encode()).hexdigest()[:32] + ".json")
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if time.time() - float(record.get("at", 0)) >= self.cache_ttl_seconds:
            return None
        return str(record.get("text", ""))

    def _disk_put(self, key: str, text: str) -> None:
        folder = self._disk_dir()
        if folder is None:
            return
        try:
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / (hashlib.sha256(key.encode()).hexdigest()[:32] + ".json")
            path.write_text(json.dumps({"at": time.time(), "text": text}), encoding="utf-8")
        except OSError:
            pass

    def _cached(self, key: str) -> Optional[str]:
        hit = self._cache.get(key)
        if hit and time.monotonic() - hit[0] < self.cache_ttl_seconds:
            return hit[2]
        text = self._disk_get(key)
        if text is not None:
            self._cache[key] = (time.monotonic(), 200, text)
        return text

    def _retry_after(self, response) -> float:
        headers = getattr(response, "headers", {}) or {}
        for name in self.retry_after_headers:
            try:
                return min(float(headers.get(name)), MAX_RETRY_WAIT_SECONDS)
            except (TypeError, ValueError):
                continue
        return self.retry_wait_seconds

    # -- requests -------------------------------------------------------------

    def get_text(
        self,
        url: str,
        params: Optional[dict] = None,
        *,
        throttled: Optional[Callable[[str], bool]] = None,
        headers: Optional[dict] = None,
        cache: bool = True,
        timeout: Optional[float] = None,
    ) -> str:
        """GET ``url``; ``throttled(text)`` flags HTTP-200 throttle notices so they are not cached."""
        from urllib.parse import urlencode

        key = url + ("?" + urlencode(sorted((params or {}).items())) if params else "")
        if cache:
            hit = self._cached(key)
            if hit is not None:
                return hit

        with self._slots:
            if cache:
                hit = self._cached(key)
                if hit is not None:
                    return hit
            remaining = self.cooldown_remaining()
            if remaining > 0:
                raise PoliteHttpThrottled(f"{url} is cooling down after a throttle reply ({remaining:.0f}s left)")
            response = None
            for attempt in range(self.max_attempts):
                self._wait_turn()
                try:
                    response = self.session.get(
                        url,
                        params=params,
                        headers={"User-Agent": GENERIC_USER_AGENT, "Accept": "application/json, text/plain, */*", **(headers or {})},
                        timeout=self.timeout_seconds if timeout is None else min(self.timeout_seconds, float(timeout)),
                    )
                except Exception as exc:
                    # Connection resets / TLS EOFs / timeouts (seen through VPN proxies):
                    # retry while attempts remain, else fail as a PoliteHttpError. Only a
                    # client with a cooldown (GDELT) then pauses, so the next call fails fast.
                    if attempt < self.max_attempts - 1 and not str(exc).startswith("BACKTEST_"):
                        time.sleep(min(self.retry_wait_seconds, 2.0))
                        continue
                    self._start_cooldown()
                    raise PoliteHttpError(f"{type(exc).__name__} from {url}: {str(exc)[:160]}") from exc
                status = int(getattr(response, "status_code", 200) or 200)
                body = str(getattr(response, "text", "") or "")
                was_throttled = status == 429 or bool(throttled and throttled(body))
                if was_throttled and attempt < self.max_attempts - 1:
                    time.sleep(self._retry_after(response))
                    continue
                break
            status = int(getattr(response, "status_code", 200) or 200)
            text = str(getattr(response, "text", "") or "")
            if status == 429 or (throttled and throttled(text)):
                self._start_cooldown()
                raise PoliteHttpThrottled(f"Rate limited by {url}: {text[:160]}")
            if status >= 400:
                raise PoliteHttpError(f"HTTP {status} from {url}: {text[:200]}")
            self._clear_cooldown()
            if cache:
                self._cache[key] = (time.monotonic(), status, text)
                self._disk_put(key, text)
            return text

    def get_json(
        self,
        url: str,
        params: Optional[dict] = None,
        *,
        throttled: Optional[Callable[[str], bool]] = None,
        headers: Optional[dict] = None,
        cache: bool = True,
        timeout: Optional[float] = None,
    ) -> Any:
        text = self.get_text(url, params, throttled=throttled, headers=headers, cache=cache, timeout=timeout)
        if not text.strip():
            return {}
        try:
            return json.loads(text)
        except ValueError as exc:
            raise PoliteHttpError(f"Non-JSON response from {url}: {text[:200]}") from exc
