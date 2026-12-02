"""NVDA run 2026-12-02: yfinance's exclusive ``end`` dropped the analysis-date close (12/01)."""
from datetime import datetime, timezone

import pandas as pd

from verumtrade.dataflows.vendors.yfinance import y_finance
from verumtrade.dataflows.vendors.yfinance.y_finance import _yf_exclusive_end

# 2026-12-02 15:00 UTC = 10:00 ET; 2026-12-01 22:00 UTC = 17:00 ET; 2026-12-01 18:00 UTC = 13:00 ET.
NEXT_MORNING = datetime(2026, 12, 2, 15, 0, tzinfo=timezone.utc)
SAME_DAY_AFTER_CLOSE = datetime(2026, 12, 1, 22, 0, tzinfo=timezone.utc)
SAME_DAY_INTRADAY = datetime(2026, 12, 1, 18, 0, tzinfo=timezone.utc)


def test_past_end_date_is_made_inclusive():
    assert _yf_exclusive_end("2026-12-01", now=NEXT_MORNING) == "2026-12-02"


def test_end_date_included_once_its_session_closed():
    assert _yf_exclusive_end("2026-12-01", now=SAME_DAY_AFTER_CLOSE) == "2026-12-02"


def test_still_trading_session_is_not_included():
    assert _yf_exclusive_end("2026-12-01", now=SAME_DAY_INTRADAY) == "2026-12-01"


def test_history_request_includes_the_end_date_bar(monkeypatch):
    seen = {}

    class FakeTicker:
        def __init__(self, symbol):
            pass

        def history(self, start, end):
            seen["end"] = end
            idx = pd.to_datetime(["2026-11-27", "2026-11-30", "2026-12-01"])
            frame = pd.DataFrame(
                {"Open": [1.0] * 3, "High": [1.0] * 3, "Low": [1.0] * 3, "Close": [150.0, 152.55, 156.67],
                 "Volume": [1] * 3, "Dividends": [0.0] * 3, "Stock Splits": [0.0] * 3},
                index=idx,
            )
            return frame[frame.index < pd.Timestamp(end)]

    monkeypatch.setattr(y_finance.yf, "Ticker", FakeTicker)
    monkeypatch.setattr(y_finance, "_yf_exclusive_end", lambda end_date: _yf_exclusive_end(end_date, now=NEXT_MORNING))
    out = y_finance.get_YFin_data_online("NVDA", "2026-11-25", "2026-12-01")
    assert seen["end"] == "2026-12-02"
    assert "2026-12-01" in out and "156.67" in out
