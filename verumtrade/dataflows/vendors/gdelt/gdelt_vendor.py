"""GDELT DOC 2.0 news vendor: free, keyless, historical, point-in-time.

* ``get_news_gdelt``: company headlines between two dates.
* ``get_global_news_gdelt``: market-wide headlines (GDELT theme ``ECON_STOCKMARKET``).
* ``get_news_sentiment_gdelt``: GDELT's average article tone over a window.

Point-in-time rule: an article is visible only if GDELT's crawl time
(``seendate``, 15-minute resolution) is on or before the decision cutoff
(``point_in_time_cutoff_et`` on the end date, default 18:30 ET).

GDELT asks for at most one request every 5 seconds, and enforces it per client
IP: behind a shared exit IP (VPN/proxy) it can answer 429 even to a client that
has been idle for minutes. So the one process-wide client spaces calls 6 s apart,
never retries a throttle reply, and then fails fast for a cooldown (stored on
disk, so later runs skip GDELT too) instead of retrying for ~40 s. Responses are
cached on disk for a few hours. Only titles, URLs and metadata are kept: article
text stays with the publishers.
"""

from __future__ import annotations

import json
import statistics
from datetime import timedelta
from typing import Any, Optional

from verumtrade.dataflows.vendors.shared.company_names import company_search_name
from verumtrade.dataflows.vendors.shared.point_in_time import (
    ET,
    decision_cutoff_utc,
    dedupe,
    fmt_et,
    start_of_day_utc,
    to_utc,
    visible,
)
from verumtrade.dataflows.vendors.shared.polite_http import PoliteHttpClient, PoliteHttpError

DOC_API_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
GLOBAL_MARKET_QUERY = "theme:ECON_STOCKMARKET sourcelang:english sourcecountry:US"
_THROTTLE_MARKER = "please limit requests"

COOLDOWN_SECONDS = 600.0

_client = PoliteHttpClient(
    min_interval_seconds=6.0,
    cache_ttl_seconds=6 * 3600.0,
    timeout_seconds=25.0,
    max_attempts=1,
    max_in_flight=1,
    cooldown_seconds=COOLDOWN_SECONDS,
    disk_cache_name="gdelt",
)


def _gdelt_stamp(ts) -> str:
    return ts.strftime("%Y%m%d%H%M%S")


def _is_throttle_notice(text: str) -> bool:
    # GDELT sometimes sends its throttle notice with HTTP 200.
    return _THROTTLE_MARKER in text[:200].lower()


def _doc_request(params: dict[str, Any]) -> str:
    return _client.get_text(DOC_API_URL, params, throttled=_is_throttle_notice)


def _quote(term: str) -> str:
    term = term.strip()
    return f'"{term}"' if " " in term else term


def company_query(ticker: str) -> str:
    return f"{_quote(company_search_name(ticker))} sourcelang:english"


def _fetch_articles(query: str, start_date: Optional[str], end_date: Optional[str], max_records: int):
    cutoff = decision_cutoff_utc(end_date)
    start = start_of_day_utc(start_date, end=cutoff)
    if start >= cutoff:
        start = cutoff - timedelta(days=1)
    payload = json.loads(
        _doc_request(
            {
                "query": query,
                "mode": "artlist",
                "format": "json",
                "sort": "datedesc",
                "maxrecords": str(max(1, min(int(max_records), 250))),
                "startdatetime": _gdelt_stamp(start),
                "enddatetime": _gdelt_stamp(cutoff),
            }
        )
        or "{}"
    )
    articles = []
    for row in payload.get("articles") or []:
        seen = to_utc(row.get("seendate"))
        if not visible(seen, cutoff):
            continue
        articles.append(
            {
                "title": " ".join(str(row.get("title") or "").split()),
                "url": row.get("url") or "",
                "domain": row.get("domain") or "",
                "known_at": seen,
            }
        )
    return dedupe(articles, "title"), cutoff


def _format(header: str, articles: list[dict], limit: int) -> str:
    if not articles:
        return ""
    lines = [header, "_Source: GDELT DOC 2.0. Times are GDELT first-seen (crawl) times, i.e. when the item was known._\n"]
    for item in articles[: max(1, int(limit))]:
        lines.append(f"### {item['title']}")
        lines.append(f"*{item['domain']} | seen {fmt_et(item['known_at'])}*")
        if item["url"]:
            lines.append(item["url"])
        lines.append("")
    return "\n".join(lines)


def get_news_gdelt(ticker: str, start_date: str, end_date: str, limit: int = 20) -> str:
    """Company news from GDELT, limited to items seen by the end date's cutoff."""
    articles, cutoff = _fetch_articles(company_query(ticker), start_date, end_date, max(limit * 3, 75))
    return _format(
        f"## {ticker} News via GDELT ({start_date} to {end_date}, known by {fmt_et(cutoff)}):\n",
        articles,
        limit,
    )


def get_global_news_gdelt(curr_date: str = "", look_back_days: int = 7, limit: int = 10) -> str:
    """US stock-market headlines from GDELT for the look-back window ending at the cutoff."""
    cutoff = decision_cutoff_utc(curr_date)
    start_date = (cutoff - timedelta(days=int(look_back_days))).astimezone(ET).strftime("%Y-%m-%d")
    articles, cutoff = _fetch_articles(GLOBAL_MARKET_QUERY, start_date, curr_date or None, max(limit * 3, 50))
    if not articles:
        # A market-wide window is never genuinely news-free; treat empty as a failed fetch so the router falls back.
        raise RuntimeError("GDELT returned no market-wide articles for the window")
    return _format(f"## Global Market News via GDELT (known by {fmt_et(cutoff)}):\n", articles, limit)


def _tone_points(payload: dict) -> list[tuple[Any, float]]:
    points = []
    for series in payload.get("timeline") or []:
        for row in series.get("data") or []:
            ts = to_utc(row.get("date"))
            try:
                value = float(row.get("value"))
            except (TypeError, ValueError):
                continue
            if ts is not None:
                points.append((ts, value))
    return sorted(points, key=lambda point: point[0])


def get_news_sentiment_gdelt(ticker: str, curr_date: str = "", look_back_days: int = 7) -> dict[str, Any]:
    """GDELT average tone (roughly -10..+10, 0 = neutral) for the company over the window."""
    cutoff = decision_cutoff_utc(curr_date or None)
    start = cutoff - timedelta(days=int(look_back_days))
    payload = json.loads(
        _doc_request(
            {
                "query": _quote(company_search_name(ticker)),
                "mode": "timelinetone",
                "format": "json",
                "startdatetime": _gdelt_stamp(start),
                "enddatetime": _gdelt_stamp(cutoff),
            }
        )
        or "{}"
    )
    points = _tone_points(payload)
    # A bucket is only known once it has closed.
    step = (points[1][0] - points[0][0]) if len(points) > 1 else timedelta(hours=1)
    points = [(ts, value) for ts, value in points if ts + step <= cutoff]
    if not any(value != 0.0 for _, value in points):
        # No bucket had coverage (or none closed): raise so the router tries the next sentiment vendor instead of passing on an error dict.
        raise PoliteHttpError(f"No GDELT tone data for {ticker} in the window ending {fmt_et(cutoff)}")
    nonzero = [value for _, value in points if value != 0.0]
    last_day = [value for ts, value in points if ts >= cutoff - timedelta(days=1) and value != 0.0]
    avg = statistics.fmean(nonzero)
    recent = statistics.fmean(last_day) if last_day else None
    return {
        "ticker": ticker,
        "source": "gdelt",
        "query": company_search_name(ticker),
        "known_by": fmt_et(cutoff),
        "window_days": int(look_back_days),
        "bucket_minutes": int(step.total_seconds() // 60),
        "avg_tone": round(avg, 3),
        "last_24h_avg_tone": None if recent is None else round(recent, 3),
        "tone_change_24h": None if recent is None else round(recent - avg, 3),
        "buckets_with_coverage": sum(1 for _, value in points if value != 0.0),
        "buckets_total": len(points),
        "note": "GDELT tone is article-language tone, not a price forecast; 0 buckets mean no coverage.",
    }
