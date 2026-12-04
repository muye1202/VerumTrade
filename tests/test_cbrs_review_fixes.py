"""CBRS run 2026-12-03: day-move attribution, short-history SMAs, Alpha Vantage notices."""
import asyncio
import json

import pandas as pd
import pytest

from verumtrade.agents.utils.market_data import price_action_tools
from verumtrade.agents.utils.market_data.bundle_tools import _market_context_numbers
from verumtrade.dataflows.vendors.alpha_vantage import alpha_vantage_common
from verumtrade.dataflows.vendors.yfinance.stockstats_utils import short_history_notes


def _bars_csv(n: int, end: str = "2026-12-02") -> str:
    dates = pd.bdate_range(end=end, periods=n)
    closes = [100.0 + i for i in range(n)]
    closes[-2], closes[-1] = 116.77, 122.29  # 12/01 then 12/02
    closes[-3] = 99.56
    frame = pd.DataFrame(
        {"Date": dates.strftime("%Y-%m-%d"), "Open": closes, "High": closes, "Low": closes,
         "Close": closes, "Volume": [1_000_000] * n}
    )
    return frame.to_csv(index=False)


def _summary(monkeypatch, n: int, look_back_days: int = 180) -> tuple[str, dict]:
    seen = {}

    def fake_raw(method, symbol, start, end):
        seen["start"], seen["end"] = start, end
        return _bars_csv(n)

    monkeypatch.setattr(price_action_tools, "route_to_vendor_raw", fake_raw)
    out = asyncio.run(
        price_action_tools.get_price_action_summary.ainvoke(
            {"symbol": "CBRS", "curr_date": "2026-12-02", "look_back_days": look_back_days}
        )
    )
    return out, seen


def test_sma200_is_na_for_a_recent_ipo(monkeypatch):
    out, _ = _summary(monkeypatch, 140)
    assert "SMA200 N/A (only 140 sessions of history; needs 200)" in out
    assert "History: first bar" in out


def test_sma200_is_a_full_200_session_mean(monkeypatch):
    out, seen = _summary(monkeypatch, 260)
    closes = [100.0 + i for i in range(260)]
    closes[-3], closes[-2], closes[-1] = 99.56, 116.77, 122.29
    assert f"SMA200 {sum(closes[-200:]) / 200:.2f}" in out
    # A 180-day context window still fetches enough history for the averages.
    assert seen["start"] <= "2026-01-16"


def test_short_context_window_does_not_shrink_the_averages(monkeypatch):
    out, _ = _summary(monkeypatch, 260, look_back_days=90)
    closes = [100.0 + i for i in range(260)]
    closes[-3], closes[-2], closes[-1] = 99.56, 116.77, 122.29
    assert f"SMA200 {sum(closes[-200:]) / 200:.2f}" in out
    assert "Window: 2026-09-03" in out


def test_each_session_move_is_dated(monkeypatch):
    out, _ = _summary(monkeypatch, 140)
    assert "Last close: 122.29 on 2026-12-02 (prev: 116.77 on 2026-12-01)" in out
    assert "1D 4.73%" in out
    assert "| 2026-12-01 | 116.77 | 17.29% |" in out
    assert "| 2026-12-02 | 122.29 | 4.73% |" in out


def test_catalyst_market_context_reads_the_summary(monkeypatch):
    out, _ = _summary(monkeypatch, 140)
    ctx = _market_context_numbers(out)
    assert ctx["last_close"] == 122.29
    assert ctx["one_day_return_pct"] == 4.73
    assert ctx["five_day_return_pct"] is not None
    assert ctx["volume_ratio"] is not None
    assert _market_context_numbers("") == {
        "last_close": None, "one_day_return_pct": None, "five_day_return_pct": None, "volume_ratio": None,
    }


def test_short_history_notes_mark_sma_rows_without_a_full_window():
    df = pd.DataFrame({"close": [1.0] * 5})
    notes = short_history_notes(df, "close_3_sma")
    assert notes == {
        0: "N/A: only 1 sessions of history (needs 3)",
        1: "N/A: only 2 sessions of history (needs 3)",
    }
    assert short_history_notes(df, "rsi") == {}


class _Resp:
    def __init__(self, payload):
        self.text = json.dumps(payload)

    def raise_for_status(self):
        pass


def test_premium_notice_is_an_error_not_data(monkeypatch):
    notice = {"Information": "Thank you for using Alpha Vantage! This is a premium endpoint."}
    monkeypatch.setattr(alpha_vantage_common.requests, "get", lambda *a, **k: _Resp(notice))
    monkeypatch.setattr(alpha_vantage_common, "get_api_key", lambda: "demo")
    with pytest.raises(alpha_vantage_common.AlphaVantageNoticeError, match="premium endpoint"):
        alpha_vantage_common._make_api_request("OVERVIEW", {"symbol": "CBRS"})


def test_empty_data_reply_still_passes_through(monkeypatch):
    monkeypatch.setattr(alpha_vantage_common.requests, "get", lambda *a, **k: _Resp({"data": []}))
    monkeypatch.setattr(alpha_vantage_common, "get_api_key", lambda: "demo")
    assert json.loads(alpha_vantage_common._make_api_request("INSIDER_TRANSACTIONS", {"symbol": "CBRS"})) == {"data": []}
