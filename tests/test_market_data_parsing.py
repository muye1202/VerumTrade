"""Vendor response shapes that used to be dropped silently."""

import asyncio
from datetime import datetime
from types import SimpleNamespace

import pytest

from verumtrade.agents.utils.market_data import dark_pool_tools, short_interest_tools, vwap_tools

FINRA = """Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market
20260324|MU|8868714.183740|20315|21510344.838375|B,Q,N
20260324|OLD|40|1|100|Q
20260324|NONE|||100|Q
"""


@pytest.mark.parametrize("module", [short_interest_tools, dark_pool_tools])
@pytest.mark.parametrize("symbol,expected", [("MU", (8868714, 21510345)), ("OLD", (40, 100)), ("NONE", (0, 100))])
def test_finra_volumes_may_be_fractional(monkeypatch, module, symbol, expected):
    monkeypatch.setattr("requests.get", lambda *a, **k: SimpleNamespace(status_code=200, text=FINRA))
    row = module._get_finra_short_volume(symbol, datetime(2026, 3, 24))
    assert (row["short_volume"], row["total_volume"]) == expected


def client(monkeypatch, bars):
    models = pytest.importorskip("alpaca.data.models")
    response = models.BarSet({"MU": bars} if bars else {})
    monkeypatch.setattr(vwap_tools, "_get_alpaca_client", lambda: SimpleNamespace(get_stock_bars=lambda request: response))


def bar(stamp, close, volume, vwap):
    return {"t": stamp, "o": close, "h": close, "l": close, "c": close, "v": volume, "n": 1, "vw": vwap}


def run(tool, **kw):
    return asyncio.run(tool.ainvoke({"symbol": "MU", "curr_date": "2026-03-25", **kw}))


def test_intraday_vwap_reads_a_real_barset_and_aggregates_the_session(monkeypatch):
    client(monkeypatch, [bar("2026-03-25T14:30:00Z", 100, 300, 100.0), bar("2026-03-25T14:31:00Z", 104, 100, 104.0)])
    text = run(vwap_tools.get_intraday_vwap_position)
    assert "**Session VWAP**: $101.00" in text  # not the last minute's 104
    assert "Time above VWAP: 50%" in text
    assert "IEX exchange only" in text  # default free feed


def test_vwap_volume_names_its_feed(monkeypatch):
    client(monkeypatch, [bar("2026-03-25T14:30:00Z", 100, 300, 100.0)] * 2)
    monkeypatch.setenv("ALPACA_STOCK_FEED", "sip")
    assert "all US exchanges" in run(vwap_tools.get_intraday_vwap_position)
    assert "all US exchanges" in run(vwap_tools.get_multi_day_vwap_context)


def test_multi_day_vwap_reads_a_real_barset(monkeypatch):
    client(monkeypatch, [bar("2026-03-24T04:00:00Z", 100, 10, 99.0), bar("2026-03-25T04:00:00Z", 104, 10, 105.0)])
    assert "Days closing above VWAP: 1/2" in run(vwap_tools.get_multi_day_vwap_context)


def test_empty_barset_still_reports_no_data(monkeypatch):
    client(monkeypatch, [])
    assert "No intraday data" in run(vwap_tools.get_intraday_vwap_position)
    assert "No daily data" in run(vwap_tools.get_multi_day_vwap_context)
