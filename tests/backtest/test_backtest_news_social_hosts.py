"""The backtest keeps the live-only news/social vendors off the network."""

import pytest
import requests

from verumtrade.backtest import plan
from verumtrade.backtest.pit import PointInTime
from verumtrade.backtest.replay import AccessLog, ReplayDataError, replay

from .conftest import AS_OF


def test_plan_pins_social_data_off():
    assert plan.DATA_VENDORS["social_data"] == "none"


@pytest.mark.parametrize(
    "url",
    [
        "https://api.gdeltproject.org/api/v2/doc/doc?query=x",
        "https://arctic-shift.photon-reddit.com/api/posts/search?subreddit=stocks",
        "https://api.bsky.app/xrpc/app.bsky.feed.searchPosts?q=x",
        "https://bsky.social/xrpc/app.bsky.feed.searchPosts?q=x",
    ],
)
def test_live_news_social_hosts_are_unavailable_not_blocked(store, tmp_path, url):
    log = AccessLog(tmp_path / "access.jsonl")
    with replay(PointInTime(store, AS_OF), log=log, work_dir=tmp_path, allowed_hosts=[], import_all=False):
        with pytest.raises(ReplayDataError, match="BACKTEST_UNAVAILABLE"):
            requests.get(url, timeout=5)
    assert log.summary()["counts"] == {"unavailable": 1}


def test_social_tool_makes_no_request_under_backtest_vendors(store, tmp_path, monkeypatch):
    from verumtrade.dataflows import interface

    monkeypatch.setattr(interface, "get_config", lambda: {"data_vendors": dict(plan.DATA_VENDORS), "tool_vendors": {}})
    log = AccessLog(tmp_path / "access.jsonl")
    with replay(PointInTime(store, AS_OF), log=log, work_dir=tmp_path, allowed_hosts=[], import_all=False):
        out = interface.route_to_vendor("get_social_posts", "MU", AS_OF, look_back_days=7)
    assert "disabled" in out
    assert log.summary()["counts"] == {}
