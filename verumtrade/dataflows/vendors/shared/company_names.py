"""Ticker -> searchable company name, for keyword-based news/social sources.

GDELT, Arctic Shift and Bluesky search text, not tickers. Resolution order:
1. ``news_query_aliases`` in config (e.g. ``{"PNC": "PNC Financial"}``);
2. the issuer title from SEC's ``company_tickers.json`` with legal suffixes removed;
3. the ticker itself.
"""

from __future__ import annotations

import re
from functools import lru_cache

_SUFFIXES = re.compile(
    r"(?:[\s,]+(?:inc|incorporated|corp|corporation|co|company|ltd|limited|plc|llc|lp|"
    r"sa|nv|ag|se|holdings?|group|the|class [a-z]|/[a-z]{2,3}/?))+\.?$",
    re.IGNORECASE,
)
_KEEP_UPPER = {"PNC", "AMD", "IBM", "CVS", "UPS", "AT&T", "JPMORGAN", "HP"}


def _clean(title: str) -> str:
    name = re.sub(r"\s+", " ", str(title or "")).strip().rstrip(".")
    previous = None
    while previous != name:
        previous = name
        name = _SUFFIXES.sub("", name).strip().rstrip(",.&").strip()
    words = []
    for word in name.split(" "):
        upper = word.upper()
        words.append(upper if upper in _KEEP_UPPER else word.capitalize() if word.isupper() else word)
    return " ".join(words).strip()


@lru_cache(maxsize=256)
def _sec_title(ticker: str) -> str:
    try:
        from verumtrade.research.sec_client import get_sec_client

        identity = get_sec_client().resolve_cik(ticker) or {}
        return str(identity.get("name") or identity.get("title") or "")
    except Exception:
        return ""


def company_search_name(ticker: str) -> str:
    symbol = str(ticker or "").strip().upper()
    try:
        from verumtrade.dataflows.config import get_config

        aliases = get_config().get("news_query_aliases") or {}
        alias = aliases.get(symbol)
        if alias:
            return str(alias)
    except Exception:
        pass
    cleaned = _clean(_sec_title(symbol))
    return cleaned or symbol


_GENERIC_TAIL = {
    "technology", "technologies", "financial", "services", "systems", "communications",
    "industries", "pharmaceuticals", "therapeutics", "semiconductor", "semiconductors",
    "international", "enterprises", "brands", "entertainment", "energy", "resources",
}


def short_name(name: str) -> str:
    """Drop generic trailing words ("Micron Technology" -> "Micron") for casual social text."""
    words = str(name or "").split()
    while len(words) > 1 and words[-1].lower() in _GENERIC_TAIL:
        words.pop()
    return " ".join(words)


def company_social_name(ticker: str) -> str:
    """Name as people write it in posts: alias if configured, else the short company name."""
    symbol = str(ticker or "").strip().upper()
    try:
        from verumtrade.dataflows.config import get_config

        alias = (get_config().get("social_query_aliases") or {}).get(symbol)
        if alias:
            return str(alias)
    except Exception:
        pass
    return short_name(company_search_name(symbol))
