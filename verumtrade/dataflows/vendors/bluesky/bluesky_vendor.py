"""Bluesky posts via ``app.bsky.feed.searchPosts``: free, historical.

Access (measured 2026-11-30):

* Unauthenticated, ``api.bsky.app`` serves the first page of results (up to 100
  posts), but refuses cursor pagination with HTTP 403 "Request forbidden by
  administrative rules". ``public.api.bsky.app`` refuses search outright. So
  without a login the vendor reads one page per query and labels the output
  partial whenever more results exist.
* With a login, the vendor calls the user's PDS (``bsky.social`` by default) with
  a bearer token, which proxies to the AppView and allows pagination. Login is off
  unless both ``BLUESKY_HANDLE`` and ``BLUESKY_APP_PASSWORD`` are set (use an app
  password from Settings > Privacy and security > App passwords, never the account
  password). ``BLUESKY_PDS_URL`` overrides the PDS. Credentials and tokens are never
  logged or printed.

Point-in-time rule: ``createdAt`` is set by the posting client and can be
back-dated, so a post is visible only if the later of ``createdAt`` and the
server's ``indexedAt`` is on or before the decision cutoff. Like and repost
counts are current values (not point-in-time), so they are left out.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from datetime import timedelta
from typing import Any, Optional

from verumtrade.dataflows.vendors.shared.company_names import company_social_name
from verumtrade.dataflows.vendors.shared.point_in_time import (
    decision_cutoff_utc,
    dedupe,
    fmt_et,
    known_at,
    visible,
)
from verumtrade.dataflows.vendors.shared.polite_http import PoliteHttpClient, PoliteHttpError

logger = logging.getLogger(__name__)

PUBLIC_SEARCH_URL = "https://api.bsky.app/xrpc/app.bsky.feed.searchPosts"
DEFAULT_PDS_URL = "https://bsky.social"
AUTH_MAX_PAGES = 3
PAGE_LIMIT = 100
SESSION_TTL_SECONDS = 60 * 60.0  # access tokens are short-lived; re-login hourly

# Kept for callers/tests that referenced the old name.
SEARCH_URL = PUBLIC_SEARCH_URL

_client = PoliteHttpClient(min_interval_seconds=1.0, cache_ttl_seconds=1800.0, max_in_flight=2)
_session_lock = threading.Lock()
_session: dict[str, Any] = {}


def auth_configured() -> bool:
    return bool(os.getenv("BLUESKY_HANDLE", "").strip() and os.getenv("BLUESKY_APP_PASSWORD", "").strip())


def _pds_url() -> str:
    return (os.getenv("BLUESKY_PDS_URL", "").strip() or DEFAULT_PDS_URL).rstrip("/")


def _access_token() -> Optional[str]:
    """Bearer token from ``com.atproto.server.createSession``, or None when login is off or fails."""
    if not auth_configured():
        return None
    with _session_lock:
        if _session.get("token") and time.time() - _session.get("at", 0) < SESSION_TTL_SECONDS:
            return _session["token"]
        if _session.get("failed_at") and time.time() - _session["failed_at"] < 600:
            return None
        try:
            response = _client.session.post(
                f"{_pds_url()}/xrpc/com.atproto.server.createSession",
                json={
                    "identifier": os.getenv("BLUESKY_HANDLE", "").strip(),
                    "password": os.getenv("BLUESKY_APP_PASSWORD", "").strip(),
                },
                timeout=_client.timeout_seconds,
            )
            status = int(getattr(response, "status_code", 0) or 0)
            token = (response.json() or {}).get("accessJwt") if status == 200 else None
        except Exception as exc:  # network or JSON error; never include credentials
            logger.warning("Bluesky login failed (%s); using unauthenticated search.", type(exc).__name__)
            token, status = None, None
        if not token:
            if status is not None:
                logger.warning("Bluesky login refused (HTTP %s); using unauthenticated search.", status)
            _session.clear()
            _session["failed_at"] = time.time()
            return None
        _session.clear()
        _session.update(token=token, at=time.time())
        return token


def _iso(ts) -> str:
    return ts.strftime("%Y-%m-%dT%H:%M:%SZ")


def _mentions(text: str, ticker: str, name: str) -> bool:
    """Keep posts that name the company or use the cashtag (search also matches loose tokens)."""
    lowered = text.lower()
    if name and name.lower() in lowered:
        return True
    return re.search(rf"\${re.escape(ticker.lower())}\b", lowered) is not None


def collect_bluesky_posts(ticker: str, curr_date: str, look_back_days: int = 7) -> dict[str, Any]:
    cutoff = decision_cutoff_utc(curr_date or None)
    start = cutoff - timedelta(days=int(look_back_days))
    name = company_social_name(ticker)
    token = _access_token()
    url = f"{_pds_url()}/xrpc/app.bsky.feed.searchPosts" if token else PUBLIC_SEARCH_URL
    headers = {"Authorization": f"Bearer {token}"} if token else None
    max_pages = AUTH_MAX_PAGES if token else 1
    posts: list[dict[str, Any]] = []
    truncated: list[str] = []
    gaps: list[str] = []
    for query in dict.fromkeys([name, f"${ticker.upper()}"]):
        cursor = None
        for page in range(max_pages):
            params = {
                "q": query,
                "since": _iso(start),
                "until": _iso(cutoff),
                "lang": "en",
                "sort": "latest",
                "limit": str(PAGE_LIMIT),
            }
            if cursor:
                params["cursor"] = cursor
            try:
                # Authenticated replies are not cached: the cache key would not include the token.
                payload = _client.get_json(url, params, headers=headers, cache=not token) or {}
            except PoliteHttpError as exc:
                if page == 0:
                    gaps.append(f"{query}: {str(exc)[:80]}")
                else:
                    truncated.append(query)
                break
            for row in payload.get("posts") or []:
                record = row.get("record") or {}
                text = " ".join(str(record.get("text") or "").split())
                stamp = known_at(record.get("createdAt"), row.get("indexedAt"))
                if not visible(stamp, cutoff) or stamp < start or not _mentions(text, ticker, name):
                    continue
                author = (row.get("author") or {}).get("handle") or ""
                posts.append({"uri": row.get("uri"), "author": author, "text": text, "known_at": stamp})
            cursor = payload.get("cursor")
            if not cursor:
                break
        else:
            if cursor:
                truncated.append(query)
    if gaps and len(gaps) == len(dict.fromkeys([name, f"${ticker.upper()}"])):
        raise PoliteHttpError("Bluesky search unavailable: " + "; ".join(gaps))
    posts = sorted(dedupe(posts, "uri"), key=lambda post: post["known_at"], reverse=True)
    return {
        "ticker": ticker,
        "query": name,
        "cutoff": cutoff,
        "posts": posts,
        "authenticated": bool(token),
        "truncated_queries": truncated,
        "gaps": gaps,
    }


def get_social_posts_bluesky(ticker: str, curr_date: str = "", look_back_days: int = 7, limit: int = 20) -> str:
    result = collect_bluesky_posts(ticker, curr_date, look_back_days)
    posts = result["posts"]
    if result["truncated_queries"]:
        pages = AUTH_MAX_PAGES if result["authenticated"] else 1
        why = "page budget" if result["authenticated"] else "unauthenticated search serves one page"
        coverage = (
            f"Coverage: partial ({why}): newest {pages * PAGE_LIMIT} search hits only for "
            + ", ".join(f'"{q}"' for q in result["truncated_queries"])
        )
    else:
        coverage = "Coverage: full window"
    lines = [
        f"## {ticker} Bluesky posts ({look_back_days}d to {fmt_et(result['cutoff'])}; search \"{result['query']}\" / ${ticker.upper()}):\n",
        "_Source: Bluesky search. Times are the later of post time and server index time._",
        f"Post count: {len(posts)}",
        coverage,
    ]
    if result["gaps"]:
        lines.append(f"Failed queries: {'; '.join(result['gaps'])}")
    lines.append("")
    for post in posts[: max(1, int(limit))]:
        lines.append(f"- [{fmt_et(post['known_at'])}] @{post['author']}: {post['text'][:280]}")
    return "\n".join(lines)
