"""Reddit posts via the Arctic Shift archive: free, keyless, historical.

Arctic Shift (https://github.com/ArthurHeitmann/arctic_shift) archives Reddit
shortly after posting. Reddit's own API has no historical search, and
Pushshift is moderators-only.

Point-in-time rule: a post is visible if Reddit's ``created_utc`` is on or before
the decision cutoff. Scores and comment counts change after posting, so they are
shown only when the archive captured them (``retrieved_on``) before the cutoff.

Terms: Reddit content stays under Reddit's User Agreement. Use it for internal
analysis only; do not redistribute raw posts.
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
    to_utc,
    visible,
)
from verumtrade.dataflows.vendors.shared.polite_http import PoliteHttpClient, PoliteHttpError

POSTS_URL = "https://arctic-shift.photon-reddit.com/api/posts/search"
DEFAULT_SUBREDDITS = ("wallstreetbets", "stocks", "investing", "StockMarket")
# Arctic Shift's title search times out under load, so we page through each
# subreddit's posts newest-first and match titles locally. Busy subreddits may not
# be fully covered within the page budget; the output states the span scanned.
DEFAULT_MAX_PAGES = 6
FIELDS = "id,created_utc,retrieved_on,subreddit,title,score,num_comments"

_client = PoliteHttpClient(min_interval_seconds=1.0, cache_ttl_seconds=1800.0, retry_wait_seconds=4.0)


def _server_busy(text: str) -> bool:
    # Arctic Shift answers overload with HTTP 422 and {"error": "Timeout. Maybe slow down a bit"}.
    return '"error":"timeout' in text[:120].replace(" ", "").lower()


def _subreddits() -> tuple[str, ...]:
    try:
        from verumtrade.dataflows.config import get_config

        configured = get_config().get("social_subreddits")
        if configured:
            return tuple(str(name).strip() for name in configured if str(name).strip())
    except Exception:
        pass
    return DEFAULT_SUBREDDITS


def _max_pages() -> int:
    try:
        from verumtrade.dataflows.config import get_config

        return max(1, int(get_config().get("social_max_pages_per_subreddit") or DEFAULT_MAX_PAGES))
    except Exception:
        return DEFAULT_MAX_PAGES


def _page(subreddit: str, after, before) -> list[dict[str, Any]]:
    payload = _client.get_json(
        POSTS_URL,
        {
            "subreddit": subreddit,
            "after": str(int(after.timestamp())),
            "before": str(int(before.timestamp())),
            "sort": "desc",
            "limit": "auto",
            "fields": FIELDS,
        },
        throttled=_server_busy,
    )
    if isinstance(payload, dict) and payload.get("error"):
        raise PoliteHttpError(str(payload["error"]))
    return list((payload or {}).get("data") or [])


def title_matcher(ticker: str, name: str):
    """Match the company name (any case), the cashtag, or the bare ticker in capitals."""
    symbol = re.escape(str(ticker or "").upper())
    patterns = [rf"\${symbol}\b", rf"(?<![A-Za-z$]){symbol}(?![A-Za-z])"]
    name_rx = re.compile(re.escape(name), re.IGNORECASE) if name else None
    ticker_rx = re.compile("|".join(patterns))

    def matches(title: str) -> bool:
        return bool((name_rx and name_rx.search(title)) or ticker_rx.search(title))

    return matches


def collect_reddit_posts(ticker: str, curr_date: str, look_back_days: int = 7) -> dict[str, Any]:
    """Visible matching posts, per-subreddit scan coverage, and any failed queries."""
    cutoff = decision_cutoff_utc(curr_date or None)
    start = cutoff - timedelta(days=int(look_back_days))
    term = company_social_name(ticker)
    matches = title_matcher(ticker, term)
    posts: list[dict[str, Any]] = []
    coverage: dict[str, dict[str, Any]] = {}
    gaps: list[str] = []
    for subreddit in _subreddits():
        before = cutoff
        scanned = 0
        oldest = None
        exhausted = False
        seen_ids: set[str] = set()
        for _ in range(_max_pages()):
            try:
                rows = _page(subreddit, start, before)
            except (PoliteHttpError, ValueError) as exc:
                gaps.append(f"r/{subreddit}: {str(exc)[:80]}")
                break
            fresh = [row for row in rows if str(row.get("id")) not in seen_ids]
            if not fresh:
                exhausted = True
                break
            for row in fresh:
                seen_ids.add(str(row.get("id")))
                created = to_utc(row.get("created_utc"))
                if created is None:
                    continue
                scanned += 1
                oldest = created if oldest is None or created < oldest else oldest
                title = " ".join(str(row.get("title") or "").split())
                if not visible(created, cutoff) or not matches(title):
                    continue
                retrieved = to_utc(row.get("retrieved_on"))
                engagement_known = visible(retrieved, cutoff)
                posts.append(
                    {
                        "id": row.get("id"),
                        "subreddit": row.get("subreddit") or subreddit,
                        "title": title,
                        "known_at": created,
                        "score": row.get("score") if engagement_known else None,
                        "num_comments": row.get("num_comments") if engagement_known else None,
                        "url": f"https://www.reddit.com/comments/{row.get('id')}",
                    }
                )
            if len(rows) < 100 or oldest is None or oldest <= start:
                # "auto" pages hold at least 100 rows, so a short page means the window is exhausted.
                exhausted = True
                break
            before = oldest
        coverage[subreddit] = {"scanned": scanned, "from": oldest, "complete": exhausted}
    posts = sorted(dedupe(posts, "id"), key=lambda post: post["known_at"], reverse=True)
    return {"ticker": ticker, "query": term, "cutoff": cutoff, "start": start, "posts": posts,
            "coverage": coverage, "gaps": gaps}


def get_social_posts_reddit(ticker: str, curr_date: str = "", look_back_days: int = 7, limit: int = 30) -> str:
    result = collect_reddit_posts(ticker, curr_date, look_back_days)
    posts, gaps, coverage = result["posts"], result["gaps"], result["coverage"]
    if not any(info["scanned"] for info in coverage.values()) and gaps:
        raise PoliteHttpError("Arctic Shift unavailable: " + "; ".join(gaps[:3]))
    per_sub: dict[str, int] = {}
    for post in posts:
        per_sub[post["subreddit"]] = per_sub.get(post["subreddit"], 0) + 1
    lines = [
        f"## {ticker} Reddit posts ({look_back_days}d to {fmt_et(result['cutoff'])}; titles matching \"{result['query']}\" or {ticker.upper()}):\n",
        "_Source: Arctic Shift Reddit archive. Times are Reddit post times; engagement shown only if captured before the cutoff._",
        f"Matching posts: {len(posts)}",
    ]
    for subreddit, info in coverage.items():
        hits = per_sub.get(subreddit, 0)
        share = f"{hits}/{info['scanned']} posts ({100.0 * hits / info['scanned']:.1f}%)" if info["scanned"] else "0 posts scanned"
        span = "full window" if info["complete"] else f"partial: only back to {fmt_et(info['from'])}"
        lines.append(f"- r/{subreddit}: {share}, {span}")
    if gaps:
        lines.append(f"Failed queries: {'; '.join(gaps[:4])}")
    lines.append("")
    for post in posts[: max(1, int(limit))]:
        engagement = ""
        if post["score"] is not None:
            engagement = f" | score {post['score']}, {post['num_comments']} comments (at capture)"
        lines.append(f"- [{fmt_et(post['known_at'])}] r/{post['subreddit']}: {post['title']}{engagement}")
    return "\n".join(lines)
