"""Offline tests for live-run robustness of the news/social vendors.

Covers: empty and error-shaped vendor results falling through to the next vendor,
the sentiment fallback chain, the shared GDELT limiter (fail fast, cooldown,
spacing), the optional Bluesky login, and the Alpha Vantage news/sentiment parsing.
"""

from __future__ import annotations

import json
import logging
import threading
import time

import pytest

from verumtrade.dataflows.vendors.shared.polite_http import PoliteHttpClient, PoliteHttpError, PoliteHttpThrottled


class FakeResponse:
    def __init__(self, payload, status=200, headers=None):
        self.text = payload if isinstance(payload, str) else json.dumps(payload)
        self.status_code = status
        self.headers = headers or {}

    def json(self):
        return json.loads(self.text)


class FakeSession:
    def __init__(self, responder, post_responder=None):
        self.responder = responder
        self.post_responder = post_responder
        self.calls = []
        self.posts = []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append({"url": url, "params": dict(params or {}), "headers": dict(headers or {}), "t": time.monotonic()})
        return self.responder(url, dict(params or {}))

    def post(self, url, json=None, timeout=None):
        self.posts.append({"url": url, "json": dict(json or {})})
        return self.post_responder(url, dict(json or {}))


# --- router: empty results, supplementary vendors, paid fallbacks, "none" ---------------------

def _route(monkeypatch, method, behaviour, config):
    from verumtrade.dataflows import interface

    calls = []

    def make(name):
        def impl(*args, **kwargs):
            calls.append(name)
            outcome = behaviour[name]
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        impl.__name__ = f"fake_{name}"
        return impl

    monkeypatch.setitem(interface.VENDOR_METHODS, method, {name: make(name) for name in behaviour})
    monkeypatch.setattr(interface, "get_config", lambda: {"context_budget_mode": "off", **config})
    return interface, calls


def test_empty_primary_results_fall_through_to_backstop(monkeypatch):
    interface, calls = _route(
        monkeypatch,
        "get_news",
        {"alpha_vantage": "", "finnhub": "FH", "gdelt": "  \n", "sec_edgar": ""},
        {"tool_vendors": {"get_news": "gdelt,sec_edgar"}},
    )
    out = interface.route_to_vendor("get_news", "MU", "2026-11-20", "2026-11-27")
    assert calls == ["gdelt", "sec_edgar", "alpha_vantage", "finnhub"]
    assert out == "FH"
    telemetry = interface.pop_vendor_telemetry()[-1]
    assert telemetry["successful_vendor"] == "finnhub"
    assert [a["status"] for a in telemetry["attempts"]] == ["empty", "empty", "empty", "success"]


def test_primaries_with_data_still_block_fallback_bleed(monkeypatch):
    interface, calls = _route(
        monkeypatch,
        "get_news",
        {"alpha_vantage": "AV", "finnhub": "FH", "gdelt": "", "sec_edgar": "8-K"},
        {"tool_vendors": {"get_news": "alpha_vantage,sec_edgar,gdelt"}},
    )
    out = interface.route_to_vendor("get_news", "MU", "2026-11-20", "2026-11-27")
    assert calls == ["alpha_vantage", "sec_edgar", "gdelt"]
    assert out == "AV\n8-K"


def test_sec_only_news_still_fetches_headlines_from_one_fallback(monkeypatch):
    interface, calls = _route(
        monkeypatch,
        "get_news",
        {"alpha_vantage": RuntimeError("limit"), "finnhub": "FH", "gdelt": RuntimeError("429"), "sec_edgar": "8-K", "local": "L"},
        {"tool_vendors": {"get_news": "alpha_vantage,sec_edgar,gdelt"}},
    )
    out = interface.route_to_vendor("get_news", "MU", "2026-11-20", "2026-11-27")
    assert calls == ["alpha_vantage", "sec_edgar", "gdelt", "finnhub"]
    assert out == "8-K\nFH"


def test_sec_only_config_is_not_treated_as_supplementary(monkeypatch):
    interface, calls = _route(
        monkeypatch, "get_news", {"sec_edgar": "8-K", "finnhub": "FH"}, {"tool_vendors": {"get_news": "sec_edgar"}}
    )
    assert interface.route_to_vendor("get_news", "MU", "2026-11-20", "2026-11-27") == "8-K"
    assert calls == ["sec_edgar"]


def test_model_synthesis_vendor_is_never_an_implicit_fallback(monkeypatch):
    interface, calls = _route(
        monkeypatch,
        "get_news",
        {"alpha_vantage": RuntimeError("x"), "finnhub": "", "openai": "LLM-written"},
        {"tool_vendors": {"get_news": "alpha_vantage"}},
    )
    with pytest.raises(RuntimeError, match="All vendor implementations failed"):
        interface.route_to_vendor("get_news", "MU", "2026-11-20", "2026-11-27")
    assert "openai" not in calls


def test_none_vendor_disables_tool_without_calls(monkeypatch):
    interface, calls = _route(
        monkeypatch, "get_social_posts", {"arctic_shift": "R", "bluesky": "B"}, {"data_vendors": {"social_data": "none"}}
    )
    out = interface.route_to_vendor("get_social_posts", "MU", "2026-11-27")
    assert calls == []
    assert "disabled" in out


# --- sentiment ---------------------------------------------------------------------------------

def test_sentiment_error_dict_counts_as_failure(monkeypatch):
    interface, calls = _route(
        monkeypatch,
        "get_news_sentiment",
        {"alpha_vantage": {"ticker": "MU", "error": "no feed"}, "gdelt": RuntimeError("429"), "finnhub": {"ticker": "MU", "buzz": 1.2}},
        {"data_vendors": {"news_data": "alpha_vantage"}},
    )
    out = interface.route_to_vendor("get_news_sentiment", "MU", curr_date="2026-11-27")
    assert calls == ["alpha_vantage", "gdelt", "finnhub"]
    assert out == {"ticker": "MU", "buzz": 1.2}


def test_finnhub_sentiment_raises_instead_of_error_dict(monkeypatch):
    from verumtrade.dataflows.vendors.finnhub import finnhub_vendor

    class Denied:
        def news_sentiment(self, ticker):
            raise RuntimeError("FinnhubAPIException(status_code: 403)")

    monkeypatch.setattr(finnhub_vendor, "_client", lambda: Denied())
    with pytest.raises(RuntimeError, match="403"):
        finnhub_vendor.get_news_sentiment_finnhub("MU")


def test_gdelt_tone_without_coverage_raises(monkeypatch):
    from verumtrade.dataflows.vendors.gdelt import gdelt_vendor

    monkeypatch.setattr(gdelt_vendor, "company_search_name", lambda ticker: "Micron Technology")
    zero = {"timeline": [{"data": [{"date": "20261126T120000Z", "value": 0}, {"date": "20261126T130000Z", "value": 0}]}]}
    client = PoliteHttpClient(min_interval_seconds=0, session=FakeSession(lambda url, params: FakeResponse(zero)))
    monkeypatch.setattr(gdelt_vendor, "_client", client)
    with pytest.raises(PoliteHttpError):
        gdelt_vendor.get_news_sentiment_gdelt("MU", "2026-11-27", 7)


def test_alpha_vantage_sentiment_weights_by_relevance(monkeypatch):
    from verumtrade.dataflows.vendors.alpha_vantage import alpha_vantage_news as av

    feed = {"feed": [
        {"ticker_sentiment": [{"ticker": "MU", "relevance_score": "0.9", "ticker_sentiment_score": "0.4", "ticker_sentiment_label": "Bullish"},
                              {"ticker": "NVDA", "relevance_score": "0.9", "ticker_sentiment_score": "-0.9"}]},
        {"ticker_sentiment": [{"ticker": "MU", "relevance_score": "0.1", "ticker_sentiment_score": "-0.4", "ticker_sentiment_label": "Bearish"}]},
    ]}
    monkeypatch.setattr(av, "_make_api_request", lambda fn, params: json.dumps(feed))
    out = av.get_news_sentiment("MU", "2026-11-27", 7)
    assert out["articles"] == 2
    assert out["relevance_weighted_sentiment"] == pytest.approx(0.32)
    assert out["label_counts"] == {"Bullish": 1, "Bearish": 1}

    monkeypatch.setattr(av, "_make_api_request", lambda fn, params: json.dumps({"feed": []}))
    with pytest.raises(ValueError):
        av.get_news_sentiment("MU", "2026-11-27", 7)


def test_alpha_vantage_news_empty_feed_is_empty_and_notice_raises(monkeypatch):
    from verumtrade.dataflows.vendors.alpha_vantage import alpha_vantage_news as av

    monkeypatch.setattr(av, "get_config", lambda: {"news_max_items": 5})
    monkeypatch.setattr(av, "_make_api_request", lambda fn, params: json.dumps({"items": "0", "feed": []}))
    assert av.get_news("MU", "2026-11-20", "2026-11-27") == ""
    monkeypatch.setattr(av, "_make_api_request", lambda fn, params: json.dumps({"Information": "Invalid inputs."}))
    with pytest.raises(ValueError, match="Invalid inputs"):
        av.get_news("MU", "2026-11-20", "2026-11-27")


# --- shared limiter (GDELT) ---------------------------------------------------------------------

def test_single_attempt_client_fails_fast_then_cools_down(monkeypatch, tmp_path):
    from verumtrade.dataflows.vendors.shared import polite_http

    monkeypatch.setattr(polite_http, "_cache_root", lambda: tmp_path)
    session = FakeSession(lambda url, params: FakeResponse("Please limit requests to one every 5 seconds", status=429))
    client = PoliteHttpClient(min_interval_seconds=0, max_attempts=1, cooldown_seconds=600, disk_cache_name="gdelt", session=session)
    started = time.monotonic()
    with pytest.raises(PoliteHttpThrottled):
        client.get_text("https://api.gdeltproject.org/api/v2/doc/doc", {"query": "a"})
    with pytest.raises(PoliteHttpThrottled, match="cooling down"):
        client.get_text("https://api.gdeltproject.org/api/v2/doc/doc", {"query": "b"})
    assert len(session.calls) == 1  # no retry, and the cooldown skipped the second request
    assert time.monotonic() - started < 1.0

    # The cooldown is on disk, so a fresh process (new client) skips the host too.
    fresh_session = FakeSession(lambda url, params: FakeResponse({"articles": []}))
    fresh = PoliteHttpClient(min_interval_seconds=0, cooldown_seconds=600, disk_cache_name="gdelt", session=fresh_session)
    with pytest.raises(PoliteHttpThrottled, match="cooling down"):
        fresh.get_text("https://api.gdeltproject.org/api/v2/doc/doc", {"query": "c"})
    assert fresh_session.calls == []


def test_client_disk_cache_serves_repeat_queries(monkeypatch, tmp_path):
    from verumtrade.dataflows.vendors.shared import polite_http

    monkeypatch.setattr(polite_http, "_cache_root", lambda: tmp_path)
    first = FakeSession(lambda url, params: FakeResponse({"articles": [1]}))
    PoliteHttpClient(min_interval_seconds=0, disk_cache_name="gdelt", session=first).get_text("https://x/doc", {"q": "a"})
    second = FakeSession(lambda url, params: FakeResponse({"articles": [2]}))
    text = PoliteHttpClient(min_interval_seconds=0, disk_cache_name="gdelt", session=second).get_text("https://x/doc", {"q": "a"})
    assert json.loads(text) == {"articles": [1]} and second.calls == []


def test_client_spaces_request_starts_across_threads():
    session = FakeSession(lambda url, params: FakeResponse({"ok": True}))
    client = PoliteHttpClient(min_interval_seconds=0.05, max_in_flight=4, session=session)
    threads = [threading.Thread(target=client.get_text, args=("https://x/a", {"i": str(i)})) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    starts = sorted(call["t"] for call in session.calls)
    assert len(starts) == 4
    assert all(b - a >= 0.045 for a, b in zip(starts, starts[1:]))


def test_gdelt_client_is_configured_to_fail_fast():
    from verumtrade.dataflows.vendors.gdelt import gdelt_vendor

    assert gdelt_vendor._client.max_attempts == 1
    assert gdelt_vendor._client.cooldown_seconds >= 300
    assert gdelt_vendor._client.min_interval_seconds >= 5


# --- Bluesky login toggle -----------------------------------------------------------------------

def _bluesky(monkeypatch, responder, post_responder=None):
    from verumtrade.dataflows.vendors.bluesky import bluesky_vendor as vendor

    monkeypatch.setattr(vendor, "company_social_name", lambda ticker: "Micron")
    session = FakeSession(responder, post_responder)
    monkeypatch.setattr(vendor, "_client", PoliteHttpClient(min_interval_seconds=0, session=session))
    vendor._session.clear()
    return vendor, session


def _post(uri, text="Micron news"):
    return {"uri": uri, "author": {"handle": "h"}, "indexedAt": "2026-11-26T15:00:00Z",
            "record": {"text": text, "createdAt": "2026-11-26T15:00:00Z"}}


def test_bluesky_without_login_reads_one_page_and_labels_partial(monkeypatch):
    monkeypatch.delenv("BLUESKY_HANDLE", raising=False)
    monkeypatch.delenv("BLUESKY_APP_PASSWORD", raising=False)
    vendor, session = _bluesky(monkeypatch, lambda url, params: FakeResponse({"posts": [_post(params["q"])], "cursor": "c1"}))
    out = vendor.get_social_posts_bluesky("MU", "2026-11-27", 7)
    assert {call["url"] for call in session.calls} == {vendor.PUBLIC_SEARCH_URL}
    assert all("cursor" not in call["params"] and "Authorization" not in call["headers"] for call in session.calls)
    assert len(session.calls) == 2  # one page each for "Micron" and "$MU"
    assert session.posts == []
    assert "partial (unauthenticated search serves one page)" in out


def test_bluesky_with_login_paginates_on_pds_and_hides_credentials(monkeypatch, caplog):
    monkeypatch.setenv("BLUESKY_HANDLE", "someone.bsky.social")
    monkeypatch.setenv("BLUESKY_APP_PASSWORD", "app-pass-secret")
    pages = iter(range(100))

    def responder(url, params):
        page = next(pages)
        return FakeResponse({"posts": [_post(f"u{page}")], **({"cursor": f"c{page}"} if page % 3 != 2 else {})})

    vendor, session = _bluesky(
        monkeypatch, responder, lambda url, body: FakeResponse({"accessJwt": "jwt-token-secret", "did": "d"})
    )
    with caplog.at_level(logging.DEBUG):
        out = vendor.get_social_posts_bluesky("MU", "2026-11-27", 7)
    assert session.posts[0]["url"] == "https://bsky.social/xrpc/com.atproto.server.createSession"
    assert all(call["url"] == "https://bsky.social/xrpc/app.bsky.feed.searchPosts" for call in session.calls)
    assert all(call["headers"]["Authorization"] == "Bearer jwt-token-secret" for call in session.calls)
    assert len(session.calls) == 6 and any("cursor" in call["params"] for call in session.calls)
    assert "Coverage: full window" in out
    for secret in ("app-pass-secret", "jwt-token-secret"):
        assert secret not in out and secret not in caplog.text


def test_bluesky_failed_login_falls_back_to_public_search(monkeypatch, caplog):
    monkeypatch.setenv("BLUESKY_HANDLE", "someone.bsky.social")
    monkeypatch.setenv("BLUESKY_APP_PASSWORD", "wrong-secret")
    vendor, session = _bluesky(
        monkeypatch,
        lambda url, params: FakeResponse({"posts": [_post("u")]}),
        lambda url, body: FakeResponse({"error": "AuthenticationRequired"}, status=401),
    )
    with caplog.at_level(logging.DEBUG):
        out = vendor.get_social_posts_bluesky("MU", "2026-11-27", 7)
    assert {call["url"] for call in session.calls} == {vendor.PUBLIC_SEARCH_URL}
    assert "Post count: 1" in out
    assert "wrong-secret" not in caplog.text


def test_bluesky_raises_when_search_is_refused(monkeypatch):
    monkeypatch.delenv("BLUESKY_HANDLE", raising=False)
    vendor, _ = _bluesky(monkeypatch, lambda url, params: FakeResponse("<h1>403 Forbidden</h1>", status=403))
    with pytest.raises(PoliteHttpError, match="Bluesky search unavailable"):
        vendor.get_social_posts_bluesky("MU", "2026-11-27", 7)


# --- transport errors, Reddit time budget, tool-level messages ---------------------------------

def test_transport_error_retries_once_then_becomes_polite_error():
    calls = []

    def flaky(url, params):
        calls.append(1)
        if len(calls) == 1:
            raise ConnectionError("Remote end closed connection")
        return FakeResponse({"ok": True})

    client = PoliteHttpClient(min_interval_seconds=0, retry_wait_seconds=0, session=FakeSession(flaky))
    assert json.loads(client.get_text("https://x/a")) == {"ok": True}

    def broken(url, params):
        raise ConnectionError("SSL: UNEXPECTED_EOF_WHILE_READING")

    single = PoliteHttpClient(min_interval_seconds=0, max_attempts=1, cooldown_seconds=600, session=FakeSession(broken))
    with pytest.raises(PoliteHttpError, match="ConnectionError"):
        single.get_text("https://x/b")
    with pytest.raises(PoliteHttpThrottled, match="cooling down"):
        single.get_text("https://x/c")


def test_reddit_time_budget_stops_paging_and_labels_partial(monkeypatch):
    from verumtrade.dataflows.vendors.arctic_shift import arctic_shift_vendor as vendor

    monkeypatch.setattr(vendor, "company_social_name", lambda ticker: "Micron")
    monkeypatch.setattr(vendor, "_subreddits", lambda: ("stocks", "investing"))
    monkeypatch.setattr(vendor, "_time_budget", lambda: 0.0)
    base = 1795800000  # inside the window ending 2026-11-27 18:30 ET

    def responder(url, params):
        before = int(params["before"])
        rows = [{"id": f"{params['subreddit']}{before - i}", "created_utc": min(before, base) - i * 60, "title": "Micron up"} for i in range(100)]
        return FakeResponse({"data": rows})

    session = FakeSession(responder)
    monkeypatch.setattr(vendor, "_client", PoliteHttpClient(min_interval_seconds=0, max_in_flight=4, session=session))
    out = vendor.get_social_posts_reddit("MU", "2026-11-27", 7)
    assert len(session.calls) == 2  # first page of each subreddit only: the budget is spent
    assert out.count("partial: only back to") == 2


def test_sentiment_tool_reports_unknown_when_every_source_fails(monkeypatch):
    import asyncio

    from verumtrade.agents.utils.market_data import news_data_tools

    def fail(*args, **kwargs):
        raise RuntimeError("All vendor implementations failed for method 'get_news_sentiment'")

    monkeypatch.setattr(news_data_tools, "route_to_vendor", fail)
    out = asyncio.run(news_data_tools.get_news_sentiment.ainvoke({"ticker": "MU", "curr_date": "2026-11-27"}))
    assert "No news sentiment data available for MU" in out and "unknown, not neutral" in out


def test_finnhub_news_retries_one_dropped_connection(monkeypatch):
    import requests

    from verumtrade.dataflows.vendors.finnhub import finnhub_vendor

    monkeypatch.setattr(time, "sleep", lambda s: None)

    class Flaky:
        calls = 0

        def company_news(self, ticker, _from, to):
            Flaky.calls += 1
            if Flaky.calls == 1:
                raise requests.exceptions.ConnectionError("RemoteDisconnected")
            return [{"headline": "Micron item", "summary": "", "source": "x", "datetime": 1795800000}]

    monkeypatch.setattr(finnhub_vendor, "_client", lambda: Flaky())
    out = finnhub_vendor.get_company_news_finnhub("MU", "2026-11-20", "2026-11-27")
    assert "Micron item" in out and Flaky.calls == 2


def test_arctic_shift_ignores_rate_window_reset_header():
    from verumtrade.dataflows.vendors.arctic_shift import arctic_shift_vendor as vendor

    response = FakeResponse({"error": "Timeout. Maybe slow down a bit"}, status=422, headers={"X-RateLimit-Reset": "28"})
    assert vendor._client._retry_after(response) == vendor._client.retry_wait_seconds <= 2.0
    assert vendor._client._slots._initial_value == 2


def test_backtest_replay_refusal_is_not_retried(monkeypatch):
    from verumtrade.backtest.replay import ReplayDataError
    from verumtrade.dataflows.vendors.finnhub import finnhub_vendor

    class Refused:
        calls = 0

        def company_news(self, ticker, _from, to):
            Refused.calls += 1
            raise ReplayDataError("BACKTEST_UNAVAILABLE: Finnhub news")

    monkeypatch.setattr(finnhub_vendor, "_client", lambda: Refused())
    with pytest.raises(RuntimeError, match="BACKTEST_UNAVAILABLE"):
        finnhub_vendor.get_company_news_finnhub("MU", "2026-11-20", "2026-11-27")
    assert Refused.calls == 1

    session = FakeSession(lambda url, params: (_ for _ in ()).throw(ReplayDataError("BACKTEST_UNAVAILABLE: x")))
    with pytest.raises(PoliteHttpError):
        PoliteHttpClient(min_interval_seconds=0, retry_wait_seconds=0, session=session).get_text("https://x/a")
    assert len(session.calls) == 1
