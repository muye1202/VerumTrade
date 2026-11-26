"""Append-only, content-hashed store of raw vendor responses.

Each record is one broad raw download (a full price history, one issuer's company facts, ...),
written once. Re-writing a key with different content is refused unless the caller explicitly
supersedes it with a reason; superseded blobs are kept.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

STORE_ENV = "VERUMTRADE_BACKTEST_DIR"
_SECRET_PARAM_NAMES = {"apikey", "api_key", "token", "key", "x-finnhub-token", "authorization"}


class StoreError(RuntimeError):
    pass


class OverwriteRefused(StoreError):
    pass


class SecretLeak(StoreError):
    pass


def default_root() -> Path:
    """Durable location outside disposable worktrees; ``eval_data/`` is git-ignored.

    A worktree lives in ``<repo>/.claude/worktrees/<name>``; removing it must not remove the data,
    so the default resolves to the main checkout.
    """
    explicit = os.getenv(STORE_ENV)
    if explicit:
        return Path(explicit)
    repo = Path(__file__).resolve().parents[2]
    parts = repo.parts
    if ".claude" in parts and "worktrees" in parts:
        repo = Path(*parts[: parts.index(".claude")])
    return repo / "eval_data" / "backtest"


def scrub_params(params: dict[str, Any] | None) -> dict[str, Any]:
    return {k: v for k, v in (params or {}).items() if str(k).lower() not in _SECRET_PARAM_NAMES}


def record_key(vendor: str, endpoint: str, params: dict[str, Any] | None) -> str:
    body = json.dumps(scrub_params(params), sort_keys=True, separators=(",", ":"), default=str)
    return f"{vendor}/{endpoint}/{hashlib.sha256(body.encode()).hexdigest()[:20]}"


class FrozenStore:
    def __init__(
        self,
        root: str | Path | None = None,
        *,
        secrets: Iterable[str] = (),
        read_only: bool = False,
    ) -> None:
        self.root = Path(root) if root else default_root() / "store"
        self.read_only = read_only
        self._secrets = [s.encode() for s in secrets if s and len(s) >= 8]
        self._records: dict[str, dict[str, Any]] = {}
        self._lock = threading.RLock()
        if not read_only:
            self.root.mkdir(parents=True, exist_ok=True)
        self._load()

    # --- manifest ---------------------------------------------------------
    @property
    def manifest_path(self) -> Path:
        return self.root / "manifest.jsonl"

    def _load(self) -> None:
        if not self.manifest_path.exists():
            return
        with open(self.manifest_path, encoding="utf-8") as handle:
            for line in handle:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue  # torn final line from an interrupted write; that blob is re-fetched
                if rec.get("tombstone"):
                    self._records.pop(rec["key"], None)
                else:
                    self._records[rec["key"]] = rec

    def records(self, vendor: str | None = None, endpoint: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            return [
                r for r in self._records.values()
                if (vendor is None or r["vendor"] == vendor) and (endpoint is None or r["endpoint"] == endpoint)
            ]

    def find(self, vendor: str, endpoint: str, params: dict[str, Any] | None) -> dict[str, Any] | None:
        return self._records.get(record_key(vendor, endpoint, params))

    def has(self, vendor: str, endpoint: str, params: dict[str, Any] | None) -> bool:
        return self.find(vendor, endpoint, params) is not None

    def content_hash(self) -> str:
        """Identity of the whole store; recorded with every run so arms share identical data."""
        with self._lock:
            rows = sorted((r["key"], r["sha256"]) for r in self._records.values())
        return hashlib.sha256(json.dumps(rows).encode()).hexdigest()

    # --- write ------------------------------------------------------------
    def put(
        self,
        vendor: str,
        endpoint: str,
        params: dict[str, Any],
        content: bytes,
        *,
        pit_rule: str,
        earliest_known: str | None = None,
        latest_known: str | None = None,
        meta: dict[str, Any] | None = None,
        supersede_reason: str | None = None,
    ) -> dict[str, Any]:
        if self.read_only:
            raise StoreError("store is open read-only")
        self._check_secrets(content, json.dumps({"p": scrub_params(params), "m": meta}, default=str).encode())
        key = record_key(vendor, endpoint, params)
        digest = hashlib.sha256(content).hexdigest()
        with self._lock:
            existing = self._records.get(key)
            if existing and existing["sha256"] == digest:
                return existing
            if existing and not supersede_reason:
                raise OverwriteRefused(
                    f"{key} already stored with different content (fetched {existing['fetched_at']}); "
                    "pass supersede_reason to add a new version"
                )
            version = int(existing["version"]) + 1 if existing else 1
            rel = f"blobs/{key}.v{version}.gz"
            path = self.root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
            # mtime=0 keeps the blob bytes reproducible.
            with open(tmp, "wb") as raw:
                with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as zipped:
                    zipped.write(content)
                raw.flush()
                os.fsync(raw.fileno())  # the manifest line must never outlive its blob
            os.replace(tmp, path)
            rec = {
                "key": key,
                "version": version,
                "vendor": vendor,
                "endpoint": endpoint,
                "params": scrub_params(params),
                "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "sha256": digest,
                "bytes": len(content),
                "path": rel,
                "pit_rule": pit_rule,
                "earliest_known": earliest_known,
                "latest_known": latest_known,
                "meta": meta or {},
            }
            if existing:
                rec["supersedes"] = existing["sha256"]
                rec["supersede_reason"] = supersede_reason
            with open(self.manifest_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            self._records[key] = rec
            return rec

    def _check_secrets(self, *chunks: bytes) -> None:
        for secret in self._secrets:
            if any(secret in chunk for chunk in chunks):
                raise SecretLeak("refusing to store content that contains a configured credential")

    # --- read -------------------------------------------------------------
    def read(self, rec: dict[str, Any]) -> bytes:
        with gzip.open(self.root / rec["path"], "rb") as handle:
            content = handle.read()
        if hashlib.sha256(content).hexdigest() != rec["sha256"]:
            raise StoreError(f"content hash mismatch for {rec['key']}")
        return content

    def get(self, vendor: str, endpoint: str, params: dict[str, Any]) -> bytes | None:
        rec = self.find(vendor, endpoint, params)
        return None if rec is None else self.read(rec)

    def get_json(self, vendor: str, endpoint: str, params: dict[str, Any]) -> Any:
        raw = self.get(vendor, endpoint, params)
        return None if raw is None else json.loads(raw)

    def drop_unreadable(self) -> list[str]:
        """Forget records whose blob is corrupt so ``fetch`` downloads them again.

        The manifest is append-only: the damage is recorded as a tombstone, not erased.
        """
        dropped = []
        for rec in self.records():
            try:
                self.read(rec)
            except Exception as exc:
                with open(self.manifest_path, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps({"key": rec["key"], "tombstone": type(exc).__name__, "lost_sha256": rec["sha256"], "version": rec["version"]}) + "\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                with self._lock:
                    self._records.pop(rec["key"], None)
                dropped.append(rec["key"])
        return dropped

    def verify(self) -> list[str]:
        """Problems found: unreadable blobs, hash mismatches, or a configured secret inside."""
        problems = []
        for rec in self.records():
            try:
                self._check_secrets(self.read(rec))
            except Exception as exc:
                problems.append(f"{rec['key']}: {type(exc).__name__}: {exc}")
        return problems


class RateLimiter:
    """Minimum spacing plus an optional hard call budget, per vendor."""

    def __init__(self, per_minute: float, *, max_calls: int | None = None, sleep=time.sleep, clock=time.monotonic) -> None:
        self.interval = 60.0 / per_minute
        self.max_calls = max_calls
        self.calls = 0
        self._sleep, self._clock = sleep, clock
        self._next = 0.0

    def wait(self) -> None:
        if self.max_calls is not None and self.calls >= self.max_calls:
            raise StoreError(f"vendor call budget of {self.max_calls} exhausted; resume later")
        now = self._clock()
        if now < self._next:
            self._sleep(self._next - now)
        self._next = max(now, self._next) + self.interval
        self.calls += 1
