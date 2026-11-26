"""Bluesky posts via the public AppView search: free, keyless, historical.

Point-in-time rule: ``createdAt`` is set by the posting client and can be
back-dated, so a post is visible only if the later of ``createdAt`` and the
server's ``indexedAt`` is on or before the decision cutoff. Like and repost
counts are current values (not point-in-time), so they are left out.
"""

from __future__ import annotations

import re
from datetime import timedelta
from typing import Any

from verumtrade.dataflows.vendors.shared.company_names import company_social_name
from verumtrade.dataflows.vendors.shared.point_in_time import (
    decision_cutoff_utc,
    dedupe,
    fmt_et,
    known_at,
    visible,
)
from verumtrade.dataflows.vendors.shared.polite_http import PoliteHttpClient

SEARCH_URL = "https://api.bsky.app/xrpc/app.bsky.feed.searchPosts"
MAX_PAGES = 2

_client = PoliteHttpClient(min_interval_seconds=1.0, cache_ttl_seconds=1800.0)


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
    posts: list[dict[str, Any]] = []
    for query in dict.fromkeys([name, f"${ticker.upper()}"]):
        cursor = None
        for _ in range(MAX_PAGES):
            params = {
                "q": query,
                "since": _iso(start),
                "until": _iso(cutoff),
                "lang": "en",
                "sort": "latest",
                "limit": "100",
            }
            if cursor:
                params["cursor"] = cursor
            payload = _client.get_json(SEARCH_URL, params) or {}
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
    posts = sorted(dedupe(posts, "uri"), key=lambda post: post["known_at"], reverse=True)
    return {"ticker": ticker, "query": name, "cutoff": cutoff, "posts": posts}


def get_social_posts_bluesky(ticker: str, curr_date: str = "", look_back_days: int = 7, limit: int = 20) -> str:
    result = collect_bluesky_posts(ticker, curr_date, look_back_days)
    posts = result["posts"]
    lines = [
        f"## {ticker} Bluesky posts ({look_back_days}d to {fmt_et(result['cutoff'])}; search \"{result['query']}\" / ${ticker.upper()}):\n",
        "_Source: Bluesky public search. Times are the later of post time and server index time._",
        f"Post count: {len(posts)}",
        "",
    ]
    for post in posts[: max(1, int(limit))]:
        lines.append(f"- [{fmt_et(post['known_at'])}] @{post['author']}: {post['text'][:280]}")
    return "\n".join(lines)
