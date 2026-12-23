"""Offline tests for the AssetFeed social_data vendor (mocked API, invented numbers)."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone

import pytest

from verumtrade.dataflows.vendors.assetfeed import assetfeed_vendor as vendor
from verumtrade.dataflows.vendors.shared.polite_http import PoliteHttpClient, PoliteHttpError


class FakeResponse:
    def __init__(self, payload, status=200):
        self.text = json.dumps(payload)
        self.status_code = status
        self.headers = {}


class FakeSession:
    def __init__(self, responder):
        self.responder = responder
        self.calls = []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append({"url": url, "params": dict(params or {}), "headers": dict(headers or {})})
        return self.responder(dict(params or {}))


# The latest point is the day before yesterday, seven days in total.
LAST = datetime.now(timezone.utc).date() - timedelta(days=2)
DAYS = [(LAST - timedelta(days=offset)).isoformat() for offset in range(6, -1, -1)]
MENTIONS = [120, 130, 140, 40, 35, 110, 125]
INDEX = [55, 60, None, 41, 44, 58, None]


def _series(values):
    return {"success": True, "data": {"series": [{"date": d, "value": v} for d, v in zip(DAYS, values)]}, "meta": None}


def _ok(params):
    return FakeResponse(_series(MENTIONS if params["kind"] == "mentions" else INDEX))


def _install(monkeypatch, responder, key="test-key-not-real"):
    session = FakeSession(responder)
    monkeypatch.setattr(vendor, "_client", PoliteHttpClient(min_interval_seconds=0, retry_wait_seconds=0, session=session))
    if key is None:
        monkeypatch.delenv("ASSETFEED_API_KEY", raising=False)
    else:
        monkeypatch.setenv("ASSETFEED_API_KEY", key)
    return session


def _row(out, day):
    return next(line for line in out.splitlines() if line.startswith(f"| {day} "))


def test_without_key_returns_nothing_and_makes_no_request(monkeypatch):
    session = _install(monkeypatch, _ok, key=None)
    assert vendor.get_social_posts_assetfeed("MU") == ""
    assert session.calls == []


def test_live_run_lists_seven_days_that_end_the_day_before_yesterday(monkeypatch):
    session = _install(monkeypatch, _ok)
    out = vendor.get_social_posts_assetfeed("mu", "", 7)

    assert [call["params"] for call in session.calls] == [
        {"class": "stock", "identifier": "MU", "kind": "mentions", "days": "7"},
        {"class": "stock", "identifier": "MU", "kind": "index", "days": "7"},
    ]
    assert all(call["url"] == "https://api.assetfeed.com/api/v2/get_chart_data" for call in session.calls)
    assert all(call["headers"]["Authorization"] == "Bearer test-key-not-real" for call in session.calls)
    rows = [line for line in out.splitlines() if line.startswith("| 2")]
    assert [line.split()[1] for line in rows] == DAYS
    weekday = date.fromisoformat(DAYS[0]).strftime("%a")
    assert _row(out, DAYS[0]) == f"| {DAYS[0]} {weekday} | 120 | 55 |"
    assert "test-key-not-real" not in out


def test_null_sentiment_day_is_not_shown_as_zero(monkeypatch):
    _install(monkeypatch, _ok)
    out = vendor.get_social_posts_assetfeed("MU")
    for day, mentions in ((DAYS[2], 140), (DAYS[-1], 125)):
        assert _row(out, day).endswith(f"| {mentions} | too few posts to tell |")


def test_past_decision_date_hides_that_day_and_later(monkeypatch):
    _install(monkeypatch, _ok)
    out = vendor.get_social_posts_assetfeed("MU", DAYS[4], 7)
    rows = [line.split()[1] for line in out.splitlines() if line.startswith("| 2")]
    assert rows == DAYS[:4]


def test_date_older_than_the_history_returns_nothing(monkeypatch):
    _install(monkeypatch, _ok)
    assert vendor.get_social_posts_assetfeed("MU", DAYS[0], 7) == ""


def test_etf_ticker_is_retried_with_the_etf_class(monkeypatch):
    def responder(params):
        if params["class"] == "stock":
            return FakeResponse({"success": False}, status=404)
        return _ok(params)

    session = _install(monkeypatch, responder)
    out = vendor.get_social_posts_assetfeed("SPY")
    assert [(c["params"]["class"], c["params"]["kind"]) for c in session.calls] == [
        ("stock", "mentions"), ("etf", "mentions"), ("etf", "index"),
    ]
    assert f"| {DAYS[0]} " in out


def test_missing_index_keeps_the_mentions(monkeypatch):
    def responder(params):
        if params["kind"] == "index":
            return FakeResponse({"success": False}, status=422)
        return _ok(params)

    _install(monkeypatch, responder)
    out = vendor.get_social_posts_assetfeed("MU")
    assert _row(out, DAYS[0]).endswith("| 120 | not available |")


def test_server_error_still_raises(monkeypatch):
    _install(monkeypatch, lambda params: FakeResponse({"success": False}, status=500))
    with pytest.raises(PoliteHttpError, match="HTTP 500"):
        vendor.get_social_posts_assetfeed("MU")


def test_router_default_is_unchanged_without_a_key(monkeypatch):
    from verumtrade.dataflows import interface
    from verumtrade.default_config import DEFAULT_CONFIG

    assert DEFAULT_CONFIG["data_vendors"]["social_data"] == "arctic_shift,bluesky,assetfeed"
    session = _install(monkeypatch, _ok, key=None)
    monkeypatch.setitem(
        interface.VENDOR_METHODS,
        "get_social_posts",
        {
            "arctic_shift": lambda *a, **k: "REDDIT",
            "bluesky": lambda *a, **k: "BLUESKY",
            "assetfeed": vendor.get_social_posts_assetfeed,
        },
    )
    monkeypatch.setattr(
        interface, "get_config", lambda: {"context_budget_mode": "off", "data_vendors": DEFAULT_CONFIG["data_vendors"]}
    )
    assert interface.route_to_vendor("get_social_posts", "MU", "") == "REDDIT\nBLUESKY"
    assert session.calls == []


@pytest.mark.parametrize(
    "status, code, expected",
    [
        (401, "invalid_api_key", "was not accepted"),
        (403, "tier_restricted", "does not include 7 days"),
        (429, "credits_exhausted", "no requests left"),
        (429, "insufficient_credits", "no requests left"),
    ],
)
def test_refused_or_used_up_key_is_explained(monkeypatch, status, code, expected):
    body = {"success": False, "error": {"code": code, "message": "server text"}}
    _install(monkeypatch, lambda params: FakeResponse(body, status))
    out = vendor.get_social_posts_assetfeed("AAPL")
    assert expected in out
    assert "| Date (UTC) |" not in out


def test_refused_index_call_keeps_the_counts_and_says_why(monkeypatch):
    body = {"success": False, "error": {"code": "credits_exhausted", "message": "server text"}}
    _install(monkeypatch, lambda p: _ok(p) if p["kind"] == "mentions" else FakeResponse(body, 429))
    out = vendor.get_social_posts_assetfeed("AAPL")
    assert _row(out, DAYS[-1])
    assert "no requests left" in out


@pytest.mark.parametrize("value, sent", [(None, "7"), ("30", "30"), ("10", "7"), ("abc", "7")])
def test_days_setting(monkeypatch, value, sent):
    if value is None:
        monkeypatch.delenv("ASSETFEED_DAYS", raising=False)
    else:
        monkeypatch.setenv("ASSETFEED_DAYS", value)
    session = _install(monkeypatch, _ok)
    vendor.get_social_posts_assetfeed("AAPL")
    assert {call["params"]["days"] for call in session.calls} == {sent}
