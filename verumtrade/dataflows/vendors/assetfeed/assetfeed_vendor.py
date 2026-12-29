"""Daily mention counts and sentiment index from AssetFeed (https://assetfeed.com/?utm_source=github&utm_medium=pr&utm_campaign=integrations&utm_content=VerumTrade).

Optional: without ASSETFEED_API_KEY this vendor returns nothing and makes no request.

Seven days are requested unless ASSETFEED_DAYS asks for another range the key includes.
The data arrives with a delay, so the latest day listed can be the day before yesterday. Point-in-time rule: a UTC day is shown
only if it had ended by the decision cutoff, so older analysis dates get nothing.

API reference: https://assetfeed.com/market-data/api?utm_source=github&utm_medium=pr&utm_campaign=integrations&utm_content=VerumTrade
"""

from __future__ import annotations

import logging
import os
from datetime import date

from verumtrade.dataflows.vendors.shared.point_in_time import decision_cutoff_utc, fmt_et
from verumtrade.dataflows.vendors.shared.polite_http import PoliteHttpClient, PoliteHttpError, PoliteHttpThrottled

logger = logging.getLogger(__name__)

CHART_URL = "https://api.assetfeed.com/api/v2/get_chart_data"
HISTORY_DAYS = 7
ALLOWED_DAYS = (3, 7, 14, 30, 90, 180, 365)
_client = PoliteHttpClient(
    min_interval_seconds=1.0,
    cache_ttl_seconds=1800.0,
    retry_wait_seconds=2.0,
    timeout_seconds=30.0,
    retry_after_headers=("Retry-After",),
)


def _history_days() -> int:
    raw = os.getenv("ASSETFEED_DAYS", "").strip()
    try:
        days = int(raw)
    except ValueError:
        return HISTORY_DAYS
    return days if days in ALLOWED_DAYS else HISTORY_DAYS


def _notice(symbol: str, error: PoliteHttpError) -> str | None:
    """A readable line for a refused or used-up key; None for any other failure."""
    text = str(error)
    if isinstance(error, PoliteHttpThrottled):
        reason = "this key has no requests left for now, try again later (HTTP 429)."
    elif text.startswith("HTTP 401"):
        reason = "the API key was not accepted, check ASSETFEED_API_KEY (HTTP 401)."
    elif text.startswith("HTTP 403") and "tier_restricted" in text:
        reason = f"this key does not include {_history_days()} days, set ASSETFEED_DAYS to 7 or fewer (HTTP 403)."
    elif text.startswith("HTTP 403"):
        reason = "access was refused for this key (HTTP 403)."
    else:
        return None
    return f"## {symbol}: no AssetFeed data\n\nAssetFeed: {reason}"


def _series(asset_class: str, ticker: str, kind: str, key: str) -> dict[str, float | None]:
    payload = _client.get_json(
        CHART_URL,
        {"class": asset_class, "identifier": ticker, "kind": kind, "days": str(_history_days())},
        headers={"Authorization": f"Bearer {key}"},
    )
    try:
        return {str(point["date"]): point["value"] for point in payload["data"]["series"]}
    except (KeyError, TypeError) as exc:
        raise PoliteHttpError(f"Unexpected AssetFeed response for {ticker} ({kind})") from exc


def _mentions(ticker: str, key: str) -> tuple[str, dict[str, float | None]]:
    """``(asset_class, series)``; a ticker unknown as a stock is retried as an ETF."""
    try:
        return "stock", _series("stock", ticker, "mentions", key)
    except PoliteHttpError as exc:
        if not str(exc).startswith(("HTTP 404", "HTTP 422")):
            raise
    return "etf", _series("etf", ticker, "mentions", key)


def get_social_posts_assetfeed(ticker: str, curr_date: str = "", look_back_days: int | None = None) -> str:
    key = os.getenv("ASSETFEED_API_KEY", "").strip()
    if not key:
        return ""
    symbol = str(ticker or "").strip().upper()
    cutoff = decision_cutoff_utc(curr_date or None)

    try:
        asset_class, mentions = _mentions(symbol, key)
    except PoliteHttpError as exc:
        notice = _notice(symbol, exc)
        if notice is None:
            raise
        logger.warning(notice.rsplit("\n", 1)[-1])
        return notice
    # Count back from the latest completed day that arrived, not from today: the data is delayed.
    completed = sorted(day for day in mentions if date.fromisoformat(day) < cutoff.date())
    days = completed[-max(1, int(look_back_days or _history_days())):]
    if not days:
        return ""
    index_note = ""
    try:
        index = _series(asset_class, symbol, "index", key)
    except PoliteHttpError as exc:
        index = {}
        notice = _notice(symbol, exc)
        if notice is not None:
            index_note = notice.rsplit("\n", 1)[-1]
            logger.warning(index_note)

    lines = [
        f"## {symbol} daily mentions and sentiment from AssetFeed ({days[0]} to {days[-1]}, "
        f"cutoff {fmt_et(cutoff)}):\n",
        "_Source: AssetFeed. Mentions are counted per UTC day. Sentiment index: 0 = very bearish, "
        "100 = very bullish. The data arrives with a delay, so the latest days may be missing._",
        "_Stock posts usually drop at weekends: compare a weekend day only with another weekend day._\n",
        "| Date (UTC) | Mentions | Sentiment index |",
        "|---|---|---|",
    ]
    for day in days:
        count = mentions[day]
        count_text = "not available" if count is None else str(count)
        if day not in index:
            mood = "not available"
        else:
            mood = "too few posts to tell" if index[day] is None else str(index[day])
        lines.append(f"| {day} {date.fromisoformat(day):%a} | {count_text} | {mood} |")
    if index_note:
        lines.append(f"\n_{index_note}_")
    return "\n".join(lines)
