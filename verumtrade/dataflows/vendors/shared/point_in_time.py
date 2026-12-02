"""Point-in-time helpers shared by the historical news/social vendors.

Every item these vendors return carries a ``known_at`` time: the earliest moment
we can prove it was public. An item is shown for a decision date only if
``known_at`` is on or before that date's cutoff (default 18:30 America/New_York,
the backtest decision time). Live runs are unaffected because nothing after "now"
exists yet.
"""

from __future__ import annotations

import functools
import inspect
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, time, timedelta, timezone
from typing import Any, Callable, Iterable, Iterator, Optional
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
DEFAULT_CUTOFF_ET = "18:30"

# The analysis date of the run whose tools are executing (set by the analyst tool node).
_RUN_ANALYSIS_DATE: ContextVar[Optional[str]] = ContextVar("run_analysis_date", default=None)


@contextmanager
def analysis_date_scope(date_str: str | None) -> Iterator[None]:
    """Make ``date_str`` the run's analysis date for tools called inside the block."""
    day = parse_date(date_str)
    token = _RUN_ANALYSIS_DATE.set(day.strftime("%Y-%m-%d") if day else None)
    try:
        yield
    finally:
        _RUN_ANALYSIS_DATE.reset(token)


def current_analysis_date() -> Optional[str]:
    return _RUN_ANALYSIS_DATE.get()


def clamp_to_analysis_date(date_str: str | None) -> tuple[str | None, str]:
    """``(date, note)``: a requested date after the run's analysis date becomes the analysis date.

    A model can ask a tool for a later day than the run analyses (e.g. "today" on a past
    analysis date); on a live host that returns data the decision could not have known.
    """
    limit = current_analysis_date()
    requested = parse_date(date_str)
    if not limit or requested is None or requested.strftime("%Y-%m-%d") <= limit:
        return date_str, ""
    note = (
        f"Note: requested date {requested.strftime('%Y-%m-%d')} is after this run's analysis date "
        f"{limit}; data shown is as of {limit} (no look-ahead)."
    )
    return limit, note


def point_in_time_tool(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap a tool coroutine so its ``curr_date`` never runs past the run's analysis date."""
    signature = inspect.signature(fn)

    @functools.wraps(fn)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        bound = signature.bind_partial(*args, **kwargs)
        clamped, note = clamp_to_analysis_date(bound.arguments.get("curr_date"))
        if note:
            bound.arguments["curr_date"] = clamped
        result = await fn(*bound.args, **bound.kwargs)
        if note and isinstance(result, str):
            return f"{note}\n\n{result}"
        return result

    return wrapper


def _cutoff_clock() -> time:
    raw = DEFAULT_CUTOFF_ET
    try:
        from verumtrade.dataflows.config import get_config

        raw = str(get_config().get("point_in_time_cutoff_et") or DEFAULT_CUTOFF_ET)
    except Exception:
        pass
    try:
        hour, minute = (int(part) for part in raw.strip().split(":", 1))
        return time(hour, minute)
    except Exception:
        return time(18, 30)


def parse_date(value: str | None) -> Optional[datetime]:
    """Parse a ``YYYY-MM-DD`` (or longer ISO) string to a naive date-time at midnight."""
    if not value:
        return None
    try:
        return datetime.strptime(str(value).strip()[:10], "%Y-%m-%d")
    except ValueError:
        return None


def decision_cutoff_utc(date_str: str | None, *, now: Optional[datetime] = None) -> datetime:
    """UTC instant of the decision cutoff on ``date_str`` (DST-aware), capped at ``now``."""
    current = now or datetime.now(timezone.utc)
    day = parse_date(date_str)
    if day is None:
        return current
    cutoff = datetime.combine(day.date(), _cutoff_clock(), tzinfo=ET).astimezone(timezone.utc)
    return min(cutoff, current)


def start_of_day_utc(date_str: str | None, *, fallback_days: int = 7, end: Optional[datetime] = None) -> datetime:
    """UTC instant of 00:00 ET on ``date_str``; falls back to ``end - fallback_days``."""
    day = parse_date(date_str)
    if day is None:
        base = end or datetime.now(timezone.utc)
        return base - timedelta(days=fallback_days)
    return datetime.combine(day.date(), time(0, 0), tzinfo=ET).astimezone(timezone.utc)


def to_utc(value) -> Optional[datetime]:
    """Coerce epoch seconds, ``YYYYMMDDTHHMMSSZ`` or ISO-8601 strings to aware UTC."""
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(float(value), tz=timezone.utc)
    text = str(value).strip()
    if text.isdigit():
        return datetime.fromtimestamp(float(text), tz=timezone.utc)
    for fmt in ("%Y%m%dT%H%M%SZ", "%Y%m%d%H%M%S"):
        try:
            return datetime.strptime(text, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def known_at(*stamps) -> Optional[datetime]:
    """Latest of the given timestamps (pessimistic: never earlier than any source says)."""
    parsed = [ts for ts in (to_utc(s) for s in stamps) if ts is not None]
    return max(parsed) if parsed else None


def visible(known: Optional[datetime], cutoff_utc: datetime) -> bool:
    return known is not None and known <= cutoff_utc


def fmt_et(ts: Optional[datetime]) -> str:
    if ts is None:
        return "unknown time"
    return ts.astimezone(ET).strftime("%Y-%m-%d %H:%M ET")


def dedupe(items: Iterable[dict], key: str) -> list[dict]:
    seen: set[str] = set()
    out: list[dict] = []
    for item in items:
        marker = str(item.get(key) or "").strip().lower()
        if not marker or marker in seen:
            continue
        seen.add(marker)
        out.append(item)
    return out
