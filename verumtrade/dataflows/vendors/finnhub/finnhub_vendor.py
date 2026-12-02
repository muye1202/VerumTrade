"""
Finnhub news vendor — drop-in replacement for Google News scraping.

Free tier: 60 calls/min, no credit card required.
Get API key: https://finnhub.io/register
"""

import finnhub
import os
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv

from verumtrade.dataflows.vendors.shared.point_in_time import decision_cutoff_utc
from verumtrade.dataflows.vendors.shared.redaction import redact_secrets, redacted_exception

load_dotenv()


def _article_epoch(article: Dict[str, Any]) -> Optional[float]:
    try:
        value = float(article.get("datetime") or 0)
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def _visible_articles(articles: List[Dict[str, Any]], curr_date: str, look_back_days: int) -> List[Dict[str, Any]]:
    """Keep articles published inside [cutoff - look_back_days, cutoff] for ``curr_date``.

    Finnhub's general feed is "latest news", not a dated archive, so without this
    a run for an earlier date would read headlines from after its decision point.
    """
    cutoff = decision_cutoff_utc(curr_date or None).timestamp()
    start = cutoff - max(int(look_back_days or 0), 0) * 86400
    kept = []
    for article in articles or []:
        ts = _article_epoch(article)
        if ts is not None and start <= ts <= cutoff:
            kept.append(article)
    return kept

def _client() -> finnhub.Client:
    key = os.environ.get("FINNHUB_API_KEY", "")
    if not key:
        raise RuntimeError(
            "FINNHUB_API_KEY not set. Get a free key at https://finnhub.io/register"
        )
    return finnhub.Client(api_key=key)


def _call_with_retry(func, *args, **kwargs):
    """Retry once after a dropped connection or timeout (seen through VPN proxies).

    API errors (e.g. HTTP 403 on premium endpoints) are not retried.
    """
    import time

    import requests

    try:
        try:
            return func(*args, **kwargs)
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as exc:
            if str(exc).startswith("BACKTEST_"):
                raise  # a backtest replay refusal is final, not a dropped connection
            time.sleep(1.5)
            return func(*args, **kwargs)
    except requests.exceptions.RequestException as exc:
        # The finnhub client sends the key as ?token=...; requests errors quote that URL.
        raise redacted_exception(exc) from None


def get_company_news_finnhub(
    ticker: str,
    start_date: str,
    end_date: str,
    limit: int = 20,
) -> str:
    """
    Fetch company-specific news from Finnhub.
    Drop-in compatible with route_to_vendor("get_news", ...) interface.

    Returns formatted string matching existing vendor output format.
    """
    try:
        client = _client()
        articles = _call_with_retry(client.company_news, ticker, _from=start_date, to=end_date)
    except Exception as e:
        # Raise so the router falls back; an error string would pass as news.
        raise RuntimeError(f"Error fetching {ticker} news from Finnhub: {redact_secrets(e)[:200]}") from e

    # Same-day articles published after the decision cutoff were not yet known on end_date.
    cutoff = decision_cutoff_utc(end_date or None).timestamp()
    articles = [a for a in (articles or []) if (_article_epoch(a) or 0) <= cutoff]
    if not articles:
        return ""

    lines = [f"## {ticker} News ({start_date} to {end_date}):\n"]
    for article in articles[:limit]:
        headline = article.get("headline", "").strip()
        summary = article.get("summary", "").strip()
        source = article.get("source", "unknown")
        dt = datetime.fromtimestamp(article.get("datetime", 0))
        date_str = dt.strftime("%Y-%m-%d %H:%M")
        category = article.get("category", "")
        related = ", ".join(article.get("related", "").split(",")[:3])

        lines.append(f"### {headline}")
        lines.append(f"*{source} | {date_str} | {category}*")
        if related and related != ticker:
            lines.append(f"Related tickers: {related}")
        lines.append(f"{summary}\n")

    return "\n".join(lines)


def get_global_news_finnhub(
    curr_date: str = "",
    look_back_days: int = 7,
    limit: int = 15,
    category: str = "general",
) -> str:
    """
    Fetch general market news from Finnhub.
    Replaces the Google News scraping in get_google_global_news().
    """
    try:
        client = _client()
        articles = _call_with_retry(client.general_news, category)
    except Exception as e:
        raise RuntimeError(f"Error fetching global news from Finnhub: {redact_secrets(e)[:200]}") from e

    articles = _visible_articles(articles, curr_date, look_back_days)
    if not articles:
        # Empty (not an error string) so the router can try the next global-news vendor.
        return ""

    lines = ["## Global Market News:\n"]
    for article in articles[:limit]:
        headline = article.get("headline", "").strip()
        summary = article.get("summary", "").strip()
        source = article.get("source", "unknown")
        dt = datetime.fromtimestamp(article.get("datetime", 0))
        date_str = dt.strftime("%Y-%m-%d %H:%M")
        url = article.get("url", "")

        lines.append(f"### {headline}")
        lines.append(f"*{source} | {date_str}*")
        lines.append(f"{summary}")
        if url:
            lines.append(f"{url}")
        lines.append("")

    return "\n".join(lines)


def get_news_sentiment_finnhub(ticker: str, curr_date: str = "", look_back_days: int = 7) -> Dict[str, Any]:
    """
    Get pre-computed sentiment for a ticker.

    Returns structured data — NO LLM needed to score sentiment.
    The news_analyst and social_media_analyst can consume this directly.
    Finnhub only serves the current snapshot, so a past ``curr_date`` is refused
    (the router then falls back) rather than answered with today's numbers.
    """
    del look_back_days  # snapshot endpoint: no window parameter
    if curr_date:
        cutoff = decision_cutoff_utc(curr_date)
        if (datetime.now(cutoff.tzinfo) - cutoff) > timedelta(days=1):
            raise RuntimeError(
                f"Finnhub news sentiment is a current snapshot; not valid for {curr_date}"
            )
    try:
        client = _client()
        data = client.news_sentiment(ticker)
    except Exception as exc:
        # Raise (not an error dict) so the router falls back to the next sentiment vendor.
        # Finnhub's news-sentiment endpoint is premium: free keys get HTTP 403 here.
        raise RuntimeError(f"Finnhub news sentiment unavailable for {ticker}: {redact_secrets(exc)[:160]}") from exc
    if not data:
        raise RuntimeError(f"Finnhub returned no news sentiment for {ticker}")

    return {
        "ticker": ticker,
        "company_news_score": data.get("companyNewsScore", 0.0),
        "sector_avg_score": data.get("sectorAverageNewsScore", 0.0),
        "bullish_pct": data.get("sentiment", {}).get("bullishPercent", 0.0),
        "bearish_pct": data.get("sentiment", {}).get("bearishPercent", 0.0),
        "buzz": data.get("buzz", {}).get("buzz", 0.0),
        "articles_this_week": data.get("buzz", {}).get("articlesInLastWeek", 0),
        "weekly_average": data.get("buzz", {}).get("weeklyAverage", 0.0),
        # Derived: is this ticker getting unusual attention?
        "attention_spike": (
            data.get("buzz", {}).get("buzz", 0.0) > 1.5
        ),
        # Derived: strong bullish consensus
        "strong_bullish": (
            data.get("sentiment", {}).get("bullishPercent", 0.0) > 0.7
            and data.get("companyNewsScore", 0.0) > 0.6
        ),
    }


def get_earnings_calendar_finnhub(
    start_date: str,
    end_date: str,
) -> List[Dict[str, Any]]:
    """
    Structured earnings calendar — supplements yfinance.
    Returns list of {symbol, date, epsEstimate, epsActual, ...}
    """
    try:
        client = _client()
        data = client.earnings_calendar(
            _from=start_date,
            to=end_date,
            symbol="",  # all symbols
        )
        return data.get("earningsCalendar", [])
    except Exception:
        return []
