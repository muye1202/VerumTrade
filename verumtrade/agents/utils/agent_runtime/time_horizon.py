from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TimeHorizonSpec:
    key: str
    label: str
    weeks_range: tuple[int, int]
    trading_days_range: tuple[int, int]
    company_news_lookback_days: int
    global_news_lookback_days: int
    sentiment_lookback_days: int


DEFAULT_TIME_HORIZON_KEY = "1-2 weeks"


_SPECS: dict[str, TimeHorizonSpec] = {
    "1-2 weeks": TimeHorizonSpec(
        key="1-2 weeks",
        label="1–2 weeks",
        weeks_range=(1, 2),
        trading_days_range=(5, 10),
        company_news_lookback_days=14,
        global_news_lookback_days=5,
        sentiment_lookback_days=14,
    ),
    "2-4 weeks": TimeHorizonSpec(
        key="2-4 weeks",
        label="2–4 weeks",
        weeks_range=(2, 4),
        trading_days_range=(10, 20),
        company_news_lookback_days=21,
        global_news_lookback_days=7,
        sentiment_lookback_days=21,
    ),
    "1-2 months": TimeHorizonSpec(
        key="1-2 months",
        label="1–2 months",
        weeks_range=(4, 8),
        trading_days_range=(20, 42),
        company_news_lookback_days=30,
        global_news_lookback_days=10,
        sentiment_lookback_days=30,
    ),
    "2-3 months": TimeHorizonSpec(
        key="2-3 months",
        label="2–3 months",
        weeks_range=(8, 12),
        trading_days_range=(42, 63),
        company_news_lookback_days=45,
        global_news_lookback_days=14,
        sentiment_lookback_days=45,
    ),
}


def _normalize_time_horizon(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None
    # Normalize unicode dashes to ASCII hyphen.
    s = s.replace("–", "-").replace("—", "-")
    # Normalize internal whitespace.
    s = " ".join(s.split())
    return s.lower()


def get_time_horizon_spec(value: Optional[str]) -> TimeHorizonSpec:
    """
    Resolve a user-selected time horizon into a stable spec.

    Accepts either the stored key (ASCII, e.g. "1-2 weeks") or the
    human label (e.g. "1–2 weeks"). Unknown values fall back to the
    DEFAULT_TIME_HORIZON_KEY spec.
    """
    normalized = _normalize_time_horizon(value)
    if not normalized:
        return _SPECS[DEFAULT_TIME_HORIZON_KEY]

    # Build a lookup that accepts both keys and labels.
    for spec in _SPECS.values():
        if normalized == _normalize_time_horizon(spec.key):
            return spec
        if normalized == _normalize_time_horizon(spec.label):
            return spec

    parsed = _parse_free_form(normalized)
    if parsed is not None:
        return parsed
    logger.warning("Unrecognised time_horizon %r; using %s", value, DEFAULT_TIME_HORIZON_KEY)
    return _SPECS[DEFAULT_TIME_HORIZON_KEY]


_UNIT_TRADING_DAYS = {"day": 1, "week": 5, "month": 21}
_FREE_FORM = re.compile(r"^(\d{1,3})(?:\s*-\s*(\d{1,3}))?\s*(trading days?|days?|weeks?|months?)$")


def _parse_free_form(normalized: str) -> Optional[TimeHorizonSpec]:
    """A spec for a range such as "1-3 months" or "3 weeks" that is not one of the presets.

    Without this, any other horizon silently became "1-2 weeks", so a 1-3 month request was
    analysed, traded and validated as a two-week swing.
    """
    match = _FREE_FORM.match(normalized)
    if not match:
        return None
    low = int(match.group(1))
    high = int(match.group(2) or low)
    unit_word = match.group(3)
    unit = "day" if "day" in unit_word else unit_word.rstrip("s")
    if low <= 0 or high < low:
        return None
    per = _UNIT_TRADING_DAYS[unit]
    trading_days = (low * per, high * per)
    weeks = (max(1, round(trading_days[0] / 5)), max(1, math.ceil(trading_days[1] / 5)))
    # Lookback windows follow the preset whose longest horizon is closest to this one.
    nearest = min(_SPECS.values(), key=lambda spec: abs(spec.weeks_range[1] - weeks[1]))
    key = f"{low}-{high} {unit_word}" if high != low else f"{low} {unit_word}"
    return TimeHorizonSpec(
        key=key,
        label=key.replace("-", "–", 1) if high != low else key,
        weeks_range=weeks,
        trading_days_range=trading_days,
        company_news_lookback_days=nearest.company_news_lookback_days,
        global_news_lookback_days=nearest.global_news_lookback_days,
        sentiment_lookback_days=nearest.sentiment_lookback_days,
    )
