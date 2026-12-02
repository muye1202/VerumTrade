import asyncio
import json
import socket

import pandas as pd
import pytest
import requests

from verumtrade.backtest import indicators
from verumtrade.backtest.pit import CacheMiss, DataUnavailable, PointInTime, as_of_frame, duration_values
from verumtrade.backtest.replay import AccessLog, NetworkBlocked, ReplayDataError, replay

from .conftest import AS_OF, CIK, SYMBOL, bars


@pytest.fixture()
def pit(store):
    return PointInTime(store, AS_OF)


@pytest.fixture()
def session(pit, tmp_path):
    import verumtrade.dataflows.interface  # noqa: F401  # the clock patch covers modules already imported
    import verumtrade.research.price_integrity  # noqa: F401
    import verumtrade.utils.market_session  # noqa: F401
    log = AccessLog(tmp_path / "access.jsonl")
    with replay(pit, log=log, work_dir=tmp_path, allowed_hosts=["llm.example"], import_all=False):
        yield log


# --- prices and splits ----------------------------------------------------


def test_later_split_is_undone_and_later_rows_are_hidden(pit):
    frame = pit.history(SYMBOL, auto_adjust=False)
    raw = pit.raw_history(SYMBOL)
    assert frame.index[-1] == AS_OF and frame.index.max() <= AS_OF
    assert frame["Close"].iloc[-1] == pytest.approx(raw.loc[AS_OF, "Close"] * 8)
    assert frame["Volume"].iloc[-1] == pytest.approx(raw.loc[AS_OF, "Volume"] / 8)
    assert frame["Stock Splits"].eq(0).all()


def test_split_inside_the_window_stays_adjusted():
    frame = bars(["2026-03-20", "2026-03-23", "2026-03-24"], split=("2026-03-23", 2.0)).set_index("Date")
    out = as_of_frame(frame, "2026-03-24", auto_adjust=False)
    pd.testing.assert_series_equal(out["Close"], frame["Close"])
    before = as_of_frame(frame, "2026-03-20", auto_adjust=False)
    assert before["Close"].iloc[-1] == pytest.approx(frame["Close"].iloc[0] * 2)


def test_dividend_adjustment_only_uses_past_ex_dates():
    frame = bars(["2026-03-20", "2026-03-23", "2026-03-24"], dividend=("2026-03-24", 5.0)).set_index("Date")
    assert as_of_frame(frame, "2026-03-23")["Close"].iloc[0] == pytest.approx(frame["Close"].iloc[0])
    adjusted = as_of_frame(frame, "2026-03-24")["Close"]
    expected = frame["Close"].iloc[0] * (1 - 5.0 / frame["Close"].iloc[1])
    assert adjusted.iloc[0] == pytest.approx(expected) and adjusted.iloc[-1] == pytest.approx(frame["Close"].iloc[-1])


def test_non_equity_bar_for_the_as_of_day_is_withheld(pit):
    assert pit.history("BTC-USD").index[-1] < AS_OF
    assert pit.history("SPY").index[-1] == AS_OF


def test_indicators_do_not_depend_on_later_bars(pit):
    bars_now, _ = pit.indicator_bars(SYMBOL)
    assert bars_now.index[-1] == AS_OF
    for endpoint in indicators.ENDPOINTS:
        full = indicators.compute(endpoint, bars_now, {})
        cut = indicators.compute(endpoint, bars_now.iloc[:-30], {})
        pd.testing.assert_frame_equal(full.iloc[:-30], cut)


# --- lookahead ------------------------------------------------------------


def test_news_stops_at_decision_time(pit):
    headlines = [a["headline"] for a in pit.news(SYMBOL, "2026-03-20", "2026-12-31")]
    assert "BEFORE CUTOFF" in headlines and "LEAK AFTER CUTOFF" not in headlines
    assert all(a["datetime"] <= pit.cutoff.timestamp() for a in pit.news(SYMBOL, "2025-12-01", "2026-12-31"))
    with pytest.raises(CacheMiss):
        pit.news(SYMBOL, "2025-01-01", "2026-03-25")  # before the stored range
    with pytest.raises(CacheMiss):
        pit.news("NOPE", "2026-03-01", "2026-03-25")


def test_filings_are_filtered_by_acceptance_time_not_date(pit):
    visible = pit.submissions(CIK)["filings"]["recent"]["accessionNumber"]
    assert visible == ["0000000042-26-000001", "0000000042-26-000002", "0000000042-25-000009"]
    assert b"discussion" in pit.filing_document(CIK, "000000004226000002", "e.htm")
    with pytest.raises(DataUnavailable):
        pit.filing_document(CIK, "000000004226000003", "late.htm")
    with pytest.raises(DataUnavailable):
        pit.filing_document(CIK, "000000004226000004", "future.htm")
    with pytest.raises(CacheMiss):
        pit.filing_document(CIK, "000000004226000001", "never_downloaded.htm")


def test_xbrl_ignores_later_filings_and_restatements(pit):
    facts = pit.companyfacts(CIK)
    quarterly = duration_values(facts, "Revenues", "quarterly")
    assert quarterly["2025-03-31"] == 100 and "2026-03-31" not in quarterly
    assert quarterly["2025-12-31"] == 410 - 303  # fiscal Q4 from annual less nine months
    assert duration_values(facts, "NetCashProvidedByUsedInOperatingActivities", "quarterly") == {
        "2025-03-31": 20, "2025-06-30": 25, "2025-09-30": 30,
    }
    later = PointInTime(pit.store, "2026-06-02")
    assert duration_values(later.companyfacts(CIK), "Revenues", "quarterly")["2025-03-31"] == 999


def test_overview_uses_as_of_shares_and_price(pit):
    out = pit.overview(SYMBOL)
    assert out["RevenueTTM"] == 100 + 101 + 102 + 107 and out["SharesOutstanding"] == 1000
    assert out["MarketCapitalization"] == round(1000 * pit.history(SYMBOL, auto_adjust=False)["Close"].iloc[-1])
    assert "AnalystTargetPrice" not in out
    after = PointInTime(pit.store, "2026-05-18")
    assert after.overview(SYMBOL)["MarketCapitalization"] > 0


def test_earnings_calendar_shows_dates_only_and_not_too_far_ahead(pit):
    rows = pit.earnings_calendar(AS_OF, "2026-06-30")
    assert [r["date"] for r in rows] == [AS_OF, "2026-04-02"]  # the May report is beyond the announced window
    assert all(r["epsActual"] is None and r["epsEstimate"] is None for r in rows) and rows[1]["hour"] == "amc"


def test_insider_and_finra_lags(pit):
    assert list(pit.insider_transactions(SYMBOL)["Text"]) == ["old"]
    assert pit.finra_file(AS_OF) is None and pit.finra_file("2026-03-24") is not None
    assert pit.finra_file("2026-03-22") is None  # Sunday: not published
    with pytest.raises(CacheMiss):
        pit.finra_file("2026-01-05")  # a session, but never downloaded


# --- network guard and routing --------------------------------------------


def test_unknown_hosts_are_blocked_at_every_layer(session):
    with pytest.raises(NetworkBlocked):
        requests.get("https://example.com/x", timeout=5)
    with pytest.raises(NetworkBlocked):
        socket.create_connection(("example.com", 443), timeout=2)
    with pytest.raises(NetworkBlocked):
        socket.socket().connect(("93.184.216.34", 80))
    import httpx

    with pytest.raises(NetworkBlocked):
        httpx.get("https://api.openai.com/v1/models")
    import curl_cffi.requests as curl

    with pytest.raises(NetworkBlocked):
        curl.Session().get("https://query1.finance.yahoo.com/v8")
    import urllib.request

    with pytest.raises(Exception) as caught:
        urllib.request.urlopen("https://example.org", timeout=2)
    assert "BACKTEST_NETWORK_BLOCKED" in repr(caught.value)

    async def connect():
        await asyncio.open_connection("93.184.216.34", 80)

    with pytest.raises(NetworkBlocked):
        asyncio.run(connect())
    assert {e["detail"] for e in session.events if e["status"] == "blocked"} >= {"requests", "dns", "socket", "httpx", "curl_cffi", "asyncio"}


def test_llm_host_passes_the_guard(session, monkeypatch):
    # An allowed name reaches the real resolver (and fails there, since the name does not exist).
    with pytest.raises(OSError) as caught:
        socket.create_connection(("llm.example", 443), timeout=2)
    assert not isinstance(caught.value, NetworkBlocked)


def test_everything_is_restored_after_replay(pit, tmp_path):
    import yfinance

    import verumtrade.research.sec_client as sc

    before = (requests.adapters.HTTPAdapter.send, yfinance.Ticker, socket.getaddrinfo, sc.datetime)
    with replay(pit, log=AccessLog(), work_dir=tmp_path, import_all=False):
        assert yfinance.Ticker is not before[1]
    assert before == (requests.adapters.HTTPAdapter.send, yfinance.Ticker, socket.getaddrinfo, sc.datetime)


def test_cache_miss_fails_visibly_and_is_recorded(session):
    from verumtrade.dataflows.vendors.yfinance.y_finance import get_YFin_data_online

    with pytest.raises(ReplayDataError, match="BACKTEST_CACHE_MISS"):
        get_YFin_data_online("ZZZZ", "2026-01-01", AS_OF)
    assert session.summary()["counts"]["miss"] == 1
    assert session.summary()["details"][0]["detail"] == "price history for ZZZZ"


def test_current_only_data_is_marked_unavailable(session):
    import yfinance

    for attr in ("info", "options", "fast_info", "earnings_estimate"):
        with pytest.raises(ReplayDataError, match="BACKTEST_UNAVAILABLE"):
            getattr(yfinance.Ticker(SYMBOL), attr)
    with pytest.raises(ReplayDataError):
        yfinance.Ticker(SYMBOL).history(period="5d", interval="5m")
    assert session.summary()["counts"] == {"unavailable": 5}


def test_pipeline_vendor_code_runs_on_the_store(session, monkeypatch):
    monkeypatch.setenv("FINNHUB_API_KEY", "replay")
    monkeypatch.setenv("TWELVE_DATA_API_KEY", "replay")
    from verumtrade.dataflows.vendors.finnhub.finnhub_vendor import get_company_news_finnhub, get_earnings_calendar_finnhub
    from verumtrade.dataflows.vendors.twelve_data.twelve_data_indicator import get_indicator
    from verumtrade.dataflows.vendors.yfinance.y_finance import get_income_statement, get_YFin_data_online
    from verumtrade.research.price_integrity import build_price_integrity
    from verumtrade.research.sec_client import SecClient
    from verumtrade.agents.utils.market_data.dark_pool_tools import _get_finra_short_volume

    csv = get_YFin_data_online(SYMBOL, "2026-03-01", AS_OF)
    # The decision is after the as-of close (18:30 ET), so the as-of bar is included, as with Alpaca.
    assert "2026-03-24" in csv and f"\n{AS_OF}" in csv
    news = get_company_news_finnhub(SYMBOL, "2026-03-20", AS_OF)
    assert "BEFORE CUTOFF" in news and "LEAK" not in news
    rsi = get_indicator(SYMBOL, "rsi", AS_OF, 30)
    assert "2026-03-24" in rsi and "N/A" not in rsi
    assert "Total Revenue" in get_income_statement(SYMBOL, "quarterly", AS_OF)
    assert [r["date"] for r in get_earnings_calendar_finnhub(AS_OF, "2026-05-09")] == [AS_OF, "2026-04-02"]
    info = build_price_integrity(SYMBOL, AS_OF)
    assert info["quote"]["reference_price"] > 100 and info["last_close_date"] == AS_OF and info["splits"] == []
    client = SecClient(min_interval_seconds=0)
    assert len(client.list_filings(SYMBOL, as_of="2026-12-31", limit=50)) == 3  # later filings do not exist here
    assert _get_finra_short_volume(SYMBOL, pd.Timestamp("2026-03-24").to_pydatetime())["short_volume"] == 40
    assert "miss" not in session.summary()["counts"] and "blocked" not in session.summary()["counts"]


def test_clock_is_frozen_for_pipeline_modules_only(session, pit):
    import datetime as real

    import verumtrade.research.sec_client as sc
    import verumtrade.utils.market_session as ms

    assert ms.now_et().date().isoformat() == AS_OF and ms.describe_us_market_session()["session_label"] == "AFTER-MARKET"
    assert sc.datetime.now(real.timezone.utc) == pit.cutoff
    made = sc.datetime.strptime("2026-01-02", "%Y-%m-%d")
    assert type(made) is real.datetime and isinstance(made, sc.datetime) and isinstance(sc.datetime(2026, 1, 1), real.datetime)
    assert real.datetime.now().year >= 2026 and real.datetime.now(real.timezone.utc) != pit.cutoff


def run_tool(tool, **args):
    return asyncio.run(tool.ainvoke({"curr_date": AS_OF, **args}))


def test_options_tools_show_the_prior_sessions_pricing_and_no_flow(session, pit):
    from verumtrade.agents.utils.market_data import options_flow_tools as tools

    summary = pit.option_summary(SYMBOL)
    assert summary["snapshot"] == "2026-03-24"  # the as-of day's own chain is published overnight
    assert summary["spot"] > 100  # as-of share basis, despite the later 8:1 split
    (row,) = summary["expiries"]
    assert (row["days"], row["atm_iv_pct"], row["skew_pts"]) == (30, 40.0, 7.0)
    assert row["implied_move_pct"] == pytest.approx(6 / summary["spot"] * 100, abs=0.06)
    for tool in (tools.get_unusual_options_activity, tools.get_options_sentiment_summary):
        text = run_tool(tool, symbol=SYMBOL)
        pricing = text.split("ATM IV")[1].split("### Volume")[0]
        assert "40%" in pricing and "99" not in pricing and "Put/Call Volume" not in text


def test_option_volume_is_point_in_time_and_drops_restruck_contracts(pit):
    a = pit.option_activity(SYMBOL)
    assert (a["call_volume"], a["put_volume"], a["put_call_ratio"]) == (3000, 1200, 0.4)  # no C2, A1, E1 or post-as-of bar
    assert a["expiry_cutoff"] == "2026-05-18" and a["contracts_listed"] == 4 and a["sessions_averaged"] == 20
    prior = sorted(d for d in pit.history(SYMBOL, auto_adjust=False).index if d < AS_OF)[-20:]
    expired_days = sum(1 for d in prior if d <= "2026-03-20")
    assert a["call_avg_volume"] == round((20 * 10 + 20 * 10 + expired_days * 30) / 20)  # the expired front month still counts then
    assert a["put_avg_volume"] == round((5 * 40 + 2 * 1) / 20)
    assert a["new_contracts_traded"] == 1  # N1 has two sessions of history
    # Z1 spiked 200x but expires on the as-of date, so it is not unusual.
    assert [(u["contract"], u["avg_volume"], u["notional"]) for u in a["unusual"]] == [("C1", 10.0, 200000)]
    assert a["unusual_count"] == 1


def test_options_tools_report_volume_but_not_open_interest(session):
    from verumtrade.agents.utils.market_data import options_flow_tools as tools

    text = run_tool(tools.get_options_sentiment_summary, symbol=SYMBOL)
    assert "Put/Call volume ratio: 0.4\n" in text and "| 0 |" in text and "100.0x" in text and "new contract" in text and "999999" not in text and "99,999" not in text
    assert "Open interest and trade direction" in text


def test_options_split_between_snapshot_and_decision_is_refused(store):
    with pytest.raises(DataUnavailable, match="split"):  # split on 2026-05-18; snapshot recorded the session before
        pit = PointInTime(store, "2026-05-18")
        pit._dolt = lambda table, symbol: ("2026-05-15", [{"expiration": "2026-06-19"}])
        pit.option_summary(SYMBOL)


def test_short_interest_waits_for_publication_and_follows_the_share_basis(store, pit):
    row = pit.short_interest(SYMBOL)
    # 2026-03-12 + 8 weekdays = 2026-03-24; the 03-17 settlement is not out yet.
    assert (row["settlement"], row["shares_short"], row["prior_month"]) == ("2026-03-12", 1000, 800)
    assert PointInTime(store, "2026-03-23").short_interest(SYMBOL)["settlement"] == "2026-02-27"
    after_split = PointInTime(store, "2026-05-20").short_interest(SYMBOL)
    assert after_split["shares_short"] == 7777 * 8
    with pytest.raises(DataUnavailable):
        PointInTime(store, "2026-02-13").short_interest(SYMBOL)


def test_short_interest_tool_uses_the_filed_public_float(session, pit):
    from verumtrade.agents.utils.market_data.short_interest_tools import get_short_interest_data

    price = pit.history(SYMBOL, auto_adjust=False).loc["2025-06-30", "Close"]
    value, basis = pit.public_float(SYMBOL)
    expected = min(50_000 / price, 1000) if 200 <= 50_000 / price <= 1050 else 1000
    assert value == pytest.approx(expected) and basis in {"public_float", "shares_outstanding"}
    text = run_tool(get_short_interest_data, symbol=SYMBOL)
    assert "| Shares Short | 1,000 |" in text and "| Days to Cover | 2.0 |" in text and "7,777" not in text


def test_short_interest_unavailable_is_not_reported_as_zero(store, tmp_path):
    from verumtrade.agents.utils.market_data.short_interest_tools import _get_yahoo_short_data  # noqa: F401
    from verumtrade.agents.utils.market_data import short_interest_tools

    log = AccessLog()
    with replay(PointInTime(store, "2026-02-13"), log=log, work_dir=tmp_path, import_all=False):
        assert short_interest_tools._get_yahoo_short_data(SYMBOL) is None
        with pytest.raises(ReplayDataError, match="BACKTEST_CACHE_MISS"):
            short_interest_tools._get_yahoo_short_data("ZZZZ")
    assert log.summary()["counts"] == {"unavailable": 1, "miss": 1}


def test_off_exchange_rows_follow_publication_and_live_query_rules(session):
    url = "https://api.finra.org/data/group/otcMarket/name/weeklySummary"
    base = {"compareFilters": [{"fieldName": "issueSymbolIdentifier", "fieldValue": SYMBOL, "compareType": "EQUAL"}], "limit": 10}
    rows = requests.post(url, json=base, timeout=5).json()
    assert [r["weekStartDate"] for r in rows] == ["2026-03-02"]  # the others were published or corrected later
    refused = requests.post(url, json={**base, "sortFields": [{"fieldName": "weekStartDate"}]}, timeout=5)
    assert refused.status_code == 400


def test_rating_actions_stop_at_decision_time(session):
    import yfinance

    assert list(yfinance.Ticker(SYMBOL).upgrades_downgrades["Firm"]) == ["Early"]


def test_vwap_tools_read_stored_bars_in_the_as_of_basis(session, pit):
    from verumtrade.agents.utils.market_data.vwap_tools import get_intraday_vwap_position, get_multi_day_vwap_context

    frame = pit.intraday(SYMBOL)
    assert frame.index.max()[:10] == AS_OF and frame["close"].iloc[-1] == 96.0 and frame["volume"].iloc[-1] == frame["volume"].iloc[-2]
    assert frame["volume"].iloc[-2:].sum() == pytest.approx(pit.history(SYMBOL, auto_adjust=False).loc[AS_OF, "Volume"])
    daily = pit.daily_vwap(SYMBOL)
    assert list(daily.index) == ["2026-03-23", "2026-03-24", AS_OF]
    assert daily["vwap"].iloc[-1] == pytest.approx(8 * ((12 + 9 + 11) / 3 + (12 + 9 + 12) / 3) / 2)
    assert f"${daily['vwap'].iloc[-1]:.2f}" in run_tool(get_intraday_vwap_position, symbol=SYMBOL)
    text = run_tool(get_multi_day_vwap_context, symbol=SYMBOL)
    assert AS_OF in text and "2026-03-26" not in text
    assert "all US exchanges" in text and "IEX" not in text


def test_running_total_minutes_are_repaired_and_scaled_to_official_volume():
    from verumtrade.backtest.pit import repair_volume

    volume = [5000.0] + [100.0] * 39  # a real opening auction
    volume[20] = 160_000.0  # running total
    volume[25] = 900.0  # an ordinary spike stays
    fixed = repair_volume(pd.DataFrame({"volume": volume}), None)["volume"]
    assert fixed[20] == 100 and fixed[25] == 900 and fixed[0] == 5000
    assert repair_volume(pd.DataFrame({"volume": volume}), 20_000)["volume"].sum() == pytest.approx(20_000)


def test_consensus_is_the_last_snapshot_before_the_decision(session):
    from verumtrade.research.expectations import build_expectation_snapshot

    snap = build_expectation_snapshot(SYMBOL, AS_OF)
    assert snap["consensus_available"] and {o["value"] for o in snap["observations"]} == {1.2}
    assert {(o["metric"], o["fiscal_period"], o["observed_at"][:10]) for o in snap["observations"]} == {
        ("eps", "current_quarter", "2026-03-22"), ("revenue", "current_quarter", "2026-03-22")}


def test_replay_refuses_a_non_session_date(store, tmp_path):
    with pytest.raises(ValueError, match="not a trading session"):
        with replay(PointInTime(store, "2026-03-22"), log=AccessLog(), work_dir=tmp_path, import_all=False):
            pass


def test_access_log_never_contains_credentials(session, tmp_path):
    requests.get("https://finnhub.io/api/v1/quote", params={"symbol": SYMBOL, "token": "TOPSECRET"}, timeout=5)
    assert "TOPSECRET" not in json.dumps(session.events)
