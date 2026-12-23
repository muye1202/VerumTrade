"""Offline tests for the point-in-time news/social vendors (GDELT, SEC 8-K, Arctic Shift, Bluesky)."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from verumtrade.dataflows.vendors.shared import point_in_time as pit
from verumtrade.dataflows.vendors.shared.polite_http import PoliteHttpClient, PoliteHttpThrottled


class FakeResponse:
    def __init__(self, payload, status=200, headers=None):
        self.text = payload if isinstance(payload, str) else json.dumps(payload)
        self.status_code = status
        self.headers = headers or {}


class FakeSession:
    def __init__(self, responder):
        self.responder = responder
        self.calls = []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append({"url": url, "params": dict(params or {}), "headers": dict(headers or {})})
        return self.responder(url, dict(params or {}))


def _client(responder):
    return PoliteHttpClient(min_interval_seconds=0, retry_wait_seconds=0, session=FakeSession(responder))


@pytest.fixture(autouse=True)
def _name_lookup(monkeypatch):
    monkeypatch.setattr(
        "verumtrade.dataflows.vendors.gdelt.gdelt_vendor.company_search_name", lambda ticker: "Micron Technology"
    )
    for module in (
        "verumtrade.dataflows.vendors.arctic_shift.arctic_shift_vendor",
        "verumtrade.dataflows.vendors.bluesky.bluesky_vendor",
    ):
        monkeypatch.setattr(f"{module}.company_social_name", lambda ticker: "Micron")


# --- shared helpers -------------------------------------------------------------

def test_cutoff_is_1830_eastern_and_dst_aware():
    now = datetime(2027, 1, 1, tzinfo=timezone.utc)
    assert pit.decision_cutoff_utc("2026-03-25", now=now) == datetime(2026, 3, 25, 22, 30, tzinfo=timezone.utc)
    assert pit.decision_cutoff_utc("2026-01-15", now=now) == datetime(2026, 1, 15, 23, 30, tzinfo=timezone.utc)


def test_cutoff_never_in_future():
    now = datetime(2026, 3, 25, 15, 0, tzinfo=timezone.utc)
    assert pit.decision_cutoff_utc("2026-03-25", now=now) == now


def test_known_at_takes_latest_stamp():
    stamp = pit.known_at("2026-03-25T10:00:00Z", 1774440000, None)
    assert stamp == datetime.fromtimestamp(1774440000, tz=timezone.utc)
    assert pit.to_utc("20260325T173000Z") == datetime(2026, 3, 25, 17, 30, tzinfo=timezone.utc)


def test_company_name_cleaning():
    from verumtrade.dataflows.vendors.shared.company_names import _clean, short_name

    assert _clean("MICRON TECHNOLOGY INC") == "Micron Technology"
    assert _clean("ELI LILLY & Co") == "Eli Lilly"
    assert _clean("PNC FINANCIAL SERVICES GROUP, INC.") == "PNC Financial Services"
    assert _clean("Walmart Inc.") == "Walmart"
    assert short_name("Micron Technology") == "Micron"
    assert short_name("PNC Financial Services") == "PNC"
    assert short_name("Eli Lilly") == "Eli Lilly"


def test_reddit_title_matcher():
    from verumtrade.dataflows.vendors.arctic_shift.arctic_shift_vendor import title_matcher

    matches = title_matcher("MU", "Micron")
    assert matches("micron earnings thread")
    assert matches("$MU calls printing") and matches("MU at ATH?") and matches("Long MU.")
    assert not matches("Mu Sigma interview") and not matches("EMU housing") and not matches("MUSK")


def test_polite_client_retries_throttle_notice_and_does_not_cache_it():
    replies = iter([FakeResponse("Please limit requests to one every 5 seconds"), FakeResponse({"ok": 1})])
    client = _client(lambda url, params: next(replies))
    text = client.get_text("https://x", throttled=lambda t: "please limit" in t.lower())
    assert json.loads(text) == {"ok": 1}
    assert len(client.session.calls) == 2


def test_polite_client_raises_when_still_throttled():
    client = _client(lambda url, params: FakeResponse("slow down", status=429))
    with pytest.raises(PoliteHttpThrottled):
        client.get_text("https://x")


def test_polite_client_sends_generic_user_agent():
    client = _client(lambda url, params: FakeResponse({}))
    client.get_text("https://x")
    assert client.session.calls[0]["headers"]["User-Agent"] == "verumtrade-data-client/1.0"


# --- GDELT --------------------------------------------------------------------

def test_gdelt_news_drops_items_seen_after_cutoff(monkeypatch):
    from verumtrade.dataflows.vendors.gdelt import gdelt_vendor

    payload = {
        "articles": [
            {"title": "Before close", "url": "u1", "domain": "a.com", "seendate": "20260325T200000Z"},
            {"title": "After cutoff", "url": "u2", "domain": "b.com", "seendate": "20260325T230000Z"},
            {"title": "Before close", "url": "u3", "domain": "c.com", "seendate": "20260325T201500Z"},
        ]
    }
    client = _client(lambda url, params: FakeResponse(payload))
    monkeypatch.setattr(gdelt_vendor, "_client", client)
    out = gdelt_vendor.get_news_gdelt("MU", "2026-03-18", "2026-03-25")
    assert "Before close" in out and "After cutoff" not in out
    assert out.count("### Before close") == 1  # duplicate titles collapse
    params = client.session.calls[0]["params"]
    assert params["query"] == '"Micron Technology" sourcelang:english'
    assert params["enddatetime"] == "20260325223000"


def test_gdelt_tone_ignores_buckets_not_closed_by_cutoff(monkeypatch):
    from verumtrade.dataflows.vendors.gdelt import gdelt_vendor

    payload = {
        "timeline": [
            {
                "series": "Average Tone",
                "data": [
                    {"date": "20260325T200000Z", "value": 2.0},
                    {"date": "20260325T210000Z", "value": 4.0},
                    {"date": "20260325T220000Z", "value": -9.0},  # closes 23:00Z > 22:30Z cutoff
                ],
            }
        ]
    }
    monkeypatch.setattr(gdelt_vendor, "_client", _client(lambda url, params: FakeResponse(payload)))
    result = gdelt_vendor.get_news_sentiment_gdelt("MU", "2026-03-25", 7)
    assert result["avg_tone"] == 3.0
    assert result["buckets_total"] == 2


# --- SEC 8-K news ---------------------------------------------------------------

def test_sec_8k_news_uses_acceptance_time(monkeypatch):
    from verumtrade.dataflows.vendors.sec_edgar import sec_edgar_vendor

    class FakeSec:
        def list_filings(self, ticker, as_of=None, form_types=None, limit=10):
            return [
                {"form_type": "8-K", "accepted_at": "2026-03-25T23:05:00.000Z", "items": "2.02,9.01"},
                {"form_type": "8-K", "accepted_at": "2026-03-25T12:26:22.000Z", "items": "8.01,9.01",
                 "primary_document_url": "https://sec.example/doc.htm"},
            ]

    monkeypatch.setattr("verumtrade.research.sec_client.get_sec_client", lambda: FakeSec())
    out = sec_edgar_vendor.get_company_news_sec("MU", "2026-03-01", "2026-03-25")
    assert "8.01 Other material event" in out
    assert "2.02" not in out  # accepted after the 18:30 ET cutoff
    assert "accepted 2026-03-25 08:26 ET" in out


def test_sec_user_agent_prefers_env(monkeypatch):
    from verumtrade.research import sec_client

    monkeypatch.delenv("VERUMTRADE_SEC_USER_AGENT", raising=False)
    monkeypatch.setenv("SEC_USER_AGENT", "TestApp test@example.org")
    assert sec_client.sec_user_agent() == "TestApp test@example.org"
    assert sec_client.SecClient(session=object()).user_agent == "TestApp test@example.org"


# --- Arctic Shift (Reddit) ----------------------------------------------------

def test_reddit_posts_filter_and_hide_late_engagement(monkeypatch):
    from verumtrade.dataflows.vendors.arctic_shift import arctic_shift_vendor as vendor

    cutoff = datetime(2026, 3, 25, 22, 30, tzinfo=timezone.utc).timestamp()
    rows = [
        {"id": "c", "created_utc": cutoff + 60, "retrieved_on": cutoff + 90, "subreddit": "stocks",
         "title": "Micron after cutoff"},
        {"id": "a", "created_utc": cutoff - 3600, "retrieved_on": cutoff - 3500, "subreddit": "stocks",
         "title": "Micron early", "score": 12, "num_comments": 4},
        {"id": "b", "created_utc": cutoff - 7200, "retrieved_on": cutoff + 86400, "subreddit": "stocks",
         "title": "$MU late capture", "score": 999, "num_comments": 50},
        {"id": "d", "created_utc": cutoff - 9000, "retrieved_on": cutoff - 8000, "subreddit": "stocks",
         "title": "Thoughts on AMAT?"},
    ]

    def responder(url, params):
        if params["subreddit"] == "stocks":
            assert params["before"] == str(int(cutoff)) and "title" not in params
            return FakeResponse({"data": rows})
        return FakeResponse({"data": None, "error": "Timeout. Maybe slow down a bit"}, status=422)

    monkeypatch.setattr(vendor, "_client", _client(responder))
    monkeypatch.setattr(vendor, "_subreddits", lambda: ("stocks", "wallstreetbets"))
    out = vendor.get_social_posts_reddit("MU", "2026-03-25", 7)
    assert "Micron early | score 12, 4 comments" in out
    assert "$MU late capture" in out and "score 999" not in out
    assert "after cutoff" not in out and "AMAT" not in out
    assert "r/stocks: 2/4 posts (50.0%), full window" in out
    assert "Failed queries" in out and "r/wallstreetbets" in out


def test_reddit_reports_partial_coverage_when_page_budget_runs_out(monkeypatch):
    from verumtrade.dataflows.vendors.arctic_shift import arctic_shift_vendor as vendor

    def responder(url, params):
        before = int(params["before"])
        return FakeResponse({"data": [{"id": f"{before}-{i}", "created_utc": before - 60 * (i + 1),
                                       "title": "noise"} for i in range(100)]})

    monkeypatch.setattr(vendor, "_client", _client(responder))
    monkeypatch.setattr(vendor, "_subreddits", lambda: ("wallstreetbets",))
    monkeypatch.setattr(vendor, "_max_pages", lambda: 2)
    out = vendor.get_social_posts_reddit("MU", "2026-03-25", 7)
    assert "0/200 posts" in out and "partial: only back to" in out


def test_reddit_raises_when_every_query_fails(monkeypatch):
    from verumtrade.dataflows.vendors.arctic_shift import arctic_shift_vendor as vendor
    from verumtrade.dataflows.vendors.shared.polite_http import PoliteHttpError

    monkeypatch.setattr(vendor, "_client", _client(lambda url, params: FakeResponse("down", status=503)))
    monkeypatch.setattr(vendor, "_subreddits", lambda: ("stocks",))
    with pytest.raises(PoliteHttpError):
        vendor.get_social_posts_reddit("MU", "2026-03-25", 2)


# --- Bluesky --------------------------------------------------------------------

def test_bluesky_uses_index_time_and_filters_mentions(monkeypatch):
    from verumtrade.dataflows.vendors.bluesky import bluesky_vendor as vendor

    posts = [
        {"uri": "1", "author": {"handle": "a"}, "indexedAt": "2026-03-25T20:00:01Z",
         "record": {"text": "Micron Technology beats", "createdAt": "2026-03-25T20:00:00Z"}},
        {"uri": "2", "author": {"handle": "b"}, "indexedAt": "2026-03-26T01:00:00Z",
         "record": {"text": "Micron Technology backdated", "createdAt": "2026-03-24T10:00:00Z"}},
        {"uri": "3", "author": {"handle": "c"}, "indexedAt": "2026-03-25T19:00:00Z",
         "record": {"text": "MU television screen", "createdAt": "2026-03-25T19:00:00Z"}},
        {"uri": "4", "author": {"handle": "d"}, "indexedAt": "2026-03-25T18:00:00Z",
         "record": {"text": "Loading up on $MU today", "createdAt": "2026-03-25T18:00:00Z"}},
    ]
    monkeypatch.setattr(vendor, "_client", _client(lambda url, params: FakeResponse({"posts": posts})))
    out = vendor.get_social_posts_bluesky("MU", "2026-03-25", 3)
    assert "Micron Technology beats" in out and "$MU today" in out
    assert "backdated" not in out and "television" not in out
    assert "Post count: 2" in out


# --- routing -------------------------------------------------------------------

def test_router_exposes_new_vendors():
    from verumtrade.dataflows import interface

    assert interface.get_category_for_method("get_social_posts") == "social_data"
    assert {"gdelt", "sec_edgar"} <= set(interface.VENDOR_METHODS["get_news"])
    assert "gdelt" in interface.VENDOR_METHODS["get_global_news"]
    assert "gdelt" in interface.VENDOR_METHODS["get_news_sentiment"]
    assert set(interface.VENDOR_METHODS["get_social_posts"]) == {"arctic_shift", "bluesky", "assetfeed"}


def test_default_news_vendors():
    from verumtrade.default_config import DEFAULT_CONFIG

    # GDELT throttles per client IP (often unusable behind a shared proxy), so it is an extra.
    assert DEFAULT_CONFIG["tool_vendors"]["get_news"] == "finnhub,sec_edgar,gdelt"
    assert DEFAULT_CONFIG["tool_vendors"]["get_global_news"] == "finnhub"
    # Insider tools share the news_data category and must keep their vendor.
    assert DEFAULT_CONFIG["data_vendors"]["news_data"] == "alpha_vantage"


def _fake_vendors(monkeypatch, behaviour):
    from verumtrade.dataflows import interface

    calls = []

    def make(name):
        def impl(ticker, start_date, end_date):
            calls.append(name)
            outcome = behaviour[name]
            if isinstance(outcome, Exception):
                raise outcome
            return outcome
        impl.__name__ = f"fake_{name}"
        return impl

    monkeypatch.setitem(interface.VENDOR_METHODS, "get_news", {name: make(name) for name in behaviour})
    monkeypatch.setattr(interface, "get_config", lambda: {"tool_vendors": {"get_news": "gdelt,sec_edgar"},
                                                          "context_budget_mode": "off"})
    return interface, calls


def test_multi_vendor_config_collects_primaries_without_fallbacks(monkeypatch):
    interface, calls = _fake_vendors(
        monkeypatch, {"alpha_vantage": "AV", "gdelt": "G", "sec_edgar": "S", "openai": "LLM"}
    )
    out = interface.route_to_vendor("get_news", "MU", "2026-03-18", "2026-03-25")
    assert calls == ["gdelt", "sec_edgar"]
    assert out == "G\nS"


def test_fallbacks_used_only_when_all_primaries_fail(monkeypatch):
    interface, calls = _fake_vendors(
        monkeypatch,
        {"alpha_vantage": "AV", "gdelt": RuntimeError("throttled"), "sec_edgar": RuntimeError("down"), "openai": "LLM"},
    )
    out = interface.route_to_vendor("get_news", "MU", "2026-03-18", "2026-03-25")
    assert calls == ["gdelt", "sec_edgar", "alpha_vantage"]
    assert out == "AV"


def test_gdelt_global_empty_raises_for_fallback(monkeypatch):
    from verumtrade.dataflows.vendors.gdelt import gdelt_vendor

    monkeypatch.setattr(gdelt_vendor, "_client", _client(lambda url, params: FakeResponse({})))
    with pytest.raises(RuntimeError):
        gdelt_vendor.get_global_news_gdelt("2026-03-25", 3, 5)
