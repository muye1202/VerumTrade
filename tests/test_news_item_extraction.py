"""SNDK live run 2026-11-27: vendor news arrived but never reached the agents.

The news bundle kept datelines instead of headlines, the catalyst extractor dropped every
SanDisk article (no company name, keyword prefilter, line-by-line scoring), global news ignored
the analysis date, and Alpaca bars were unadjusted across the 8:1 split.
"""
import json
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from verumtrade.agents.utils.market_data import bundle_tools
from verumtrade.agents.utils.market_data.bundle_tools import (
    _events_from_text,
    _news_items_from_text,
    extract_mentioned_tickers,
    format_evidence_bundle,
    resolve_company_aliases,
)

ALIASES = ["SNDK", "NASDAQ:SNDK", "NYSE:SNDK", "Sandisk"]

FINNHUB_SNDK = "\n".join(
    [
        "## SNDK News (2026-11-20 to 2026-11-27):",
        "",
        "### Review & Preview: Gratitude Trade",
        "*Yahoo | 2026-11-27 16:00 | company*",
        "Stocks rallied on Friday, giving indexes their best week since 2008.",
        "",
        "### Most Active US Stocks by Volume on November 27, 2026",
        "*ChartMill | 2026-11-27 14:00 | company*",
        "Track the most-active US stocks by volume, including NIVF, NVDA, FCHL, BBD, SNDK, LOT, INTC.",
        "",
        "### SanDisk Stocks Jump 12.85% After Kioxia and Nvidia Stretch GPU Memory With SSDs",
        "*Yahoo | 2026-11-27 13:13 | company*",
        "A proof of concept used 144 Kioxia SSDs in an Nvidia GB200 rack to reach about 1.1 petabytes.",
        "",
        "### Memory stocks rally after a brutal November",
        "*Yahoo | 2026-11-26 09:00 | company*",
        "Related tickers: SNDK, MU",
        "SanDisk faces a fresh NAND pricing warning and a cautious analyst downgrade.",
        "",
    ]
)


def test_news_items_keep_headline_dateline_and_summary_together():
    items = _news_items_from_text(FINNHUB_SNDK)

    assert [item["headline"] for item in items][2].startswith("SanDisk Stocks Jump")
    sandisk = items[2]
    assert sandisk["source"] == "Yahoo" and sandisk["when"] == "2026-11-27 13:13"
    assert sandisk["summary"].startswith("A proof of concept")
    assert "Related tickers" not in items[3]["summary"]


def test_google_news_rows_drop_the_repeated_headline_summary():
    text = "\n".join(
        [
            "### Oil gains on Middle East exports - Reuters",
            "*Reuters | 2026-11-26 20:43*",
            "Oil gains on Middle East exports - Reuters  Reuters",
            "https://news.google.com/rss/articles/abc",
        ]
    )
    (item,) = _news_items_from_text(text)
    assert item["summary"] == "" and item["url"].startswith("https://")


def test_catalyst_extractor_accepts_target_articles_and_skips_market_wraps():
    accepted, quarantined, dropped = _events_from_text(
        "SNDK", "company_news_raw", FINNHUB_SNDK, "2026-11-27", aliases=ALIASES, include_diagnostics=True
    )

    titles = [event["title"] for event in accepted]
    assert any(title.startswith("SanDisk Stocks Jump") for title in titles)
    assert any(title.startswith("Memory stocks rally") for title in titles)  # named in the summary
    assert [event["title"] for event in quarantined] == ["Most Active US Stocks by Volume on November 27, 2026"]
    # A market wrap naming no company is noise, not contamination of the target's feed.
    assert dropped == []
    assert all("Gratitude" not in event["title"] for event in [*accepted, *quarantined, *dropped])
    sandisk = next(e for e in accepted if e["title"].startswith("SanDisk"))
    assert "Kioxia" in sandisk["summary"] and sandisk["event_time"] == "2026-11-27 13:13"

    quality = bundle_tools._source_quality_from_event_diagnostics(
        {"company_news_raw": FINNHUB_SNDK},
        {"company_news_raw": {"accepted_events": accepted, "quarantined_events": quarantined, "dropped_events": dropped}},
    )
    assert quality["bundle_quality"]["quality_gate"] != "contaminated"


def test_without_company_name_the_old_failure_is_visible():
    accepted, _, _ = _events_from_text(
        "SNDK", "company_news_raw", FINNHUB_SNDK, "2026-11-27", aliases=["SNDK"], include_diagnostics=True
    )
    assert not any(event["title"].startswith("SanDisk") for event in accepted)


def test_headline_acronyms_are_not_tickers():
    assert extract_mentioned_tickers("NEW YORK (AP) — GPU and SSD demand lifted US chip stocks; MU rose.") == ["MU"]


def test_news_bundle_facts_are_articles_not_datelines():
    packet = json.loads(
        format_evidence_bundle(
            "News Data Bundle",
            "SNDK",
            "2026-11-27",
            {"company_news_window": FINNHUB_SNDK, "company_news_raw": FINNHUB_SNDK},
            max_chars=9000,
            aliases=ALIASES,
        )
    )
    claims = [fact["claim"] for fact in packet["facts"]]

    assert claims[0].startswith("SanDisk Stocks Jump")  # target-naming articles first
    assert any("Kioxia" in claim and "(Yahoo, 2026-11-27 13:13)" in claim for claim in claims)
    assert not any(claim.startswith("*") for claim in claims)
    # The window and raw feeds are the same call: each article appears once.
    assert len(claims) == len(set(claims)) == 4
    assert all(fact["source"] == "company_news_window" for fact in packet["facts"])


def test_non_news_sections_keep_line_scoring():
    packet = json.loads(
        format_evidence_bundle(
            "Market Data Bundle", "MU", "2026-05-04", {"price_action_summary": "- Last close: 542.21\n- ATR(14): 28.94"}
        )
    )
    assert [fact["claim"] for fact in packet["facts"]] == ["- Last close: 542.21", "- ATR(14): 28.94"]


def test_aliases_fall_back_to_the_sec_name_when_fundamentals_have_none(monkeypatch):
    import verumtrade.dataflows.vendors.shared.company_names as names

    monkeypatch.setattr(names, "company_search_name", lambda symbol: "Sandisk" if symbol == "SNDK" else symbol)
    premium_notice = '{"Information": "Thank you for using Alpha Vantage! This is a premium endpoint."}'

    identity = resolve_company_aliases("SNDK", "2026-11-27", fundamentals_raw=premium_notice)

    assert identity["company_name"] == "Sandisk"
    assert identity["source"] == "sec_company_tickers"
    assert "Sandisk" in identity["aliases"]


def test_aliases_add_the_short_name_people_write(monkeypatch):
    import verumtrade.dataflows.vendors.shared.company_names as names

    monkeypatch.setattr(names, "company_search_name", lambda symbol: "Micron Technology")
    identity = resolve_company_aliases("MU", "2026-11-27")
    assert {"Micron Technology", "Micron"} <= set(identity["aliases"])


def test_aliases_stay_ticker_only_when_sec_is_unreachable(monkeypatch):
    import verumtrade.dataflows.vendors.shared.company_names as names

    def boom(symbol):
        raise RuntimeError("offline")

    monkeypatch.setattr(names, "company_search_name", boom)
    identity = resolve_company_aliases("SNDK", "2026-11-27")
    assert identity["source"] == "ticker_fallback" and identity["aliases"] == ["SNDK", "NASDAQ:SNDK", "NYSE:SNDK"]


# --- Finnhub point-in-time ------------------------------------------------------------------


def _epoch(text):
    return datetime.strptime(text, "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc).timestamp()


@pytest.fixture
def finnhub(monkeypatch):
    import verumtrade.dataflows.vendors.finnhub.finnhub_vendor as fv

    articles = [
        {"headline": "Sunday leak", "summary": "after the decision", "source": "Reuters", "datetime": _epoch("2026-11-29 20:00")},
        {"headline": "Friday close", "summary": "before cutoff", "source": "CNBC", "datetime": _epoch("2026-11-27 20:00")},
        {"headline": "Friday late", "summary": "after the 18:30 ET cutoff", "source": "CNBC", "datetime": _epoch("2026-11-28 02:00")},
        {"headline": "Old news", "summary": "outside the window", "source": "AP", "datetime": _epoch("2026-11-01 12:00")},
    ]
    client = SimpleNamespace(general_news=lambda category: articles, company_news=lambda *a, **k: articles)
    monkeypatch.setattr(fv, "_client", lambda: client)
    return fv


def test_global_news_is_cut_at_the_analysis_date(finnhub):
    text = finnhub.get_global_news_finnhub("2026-11-27", look_back_days=7, limit=10)
    assert "Friday close" in text
    assert "Sunday leak" not in text and "Friday late" not in text and "Old news" not in text


def test_global_news_for_a_date_older_than_the_feed_is_empty(finnhub):
    assert finnhub.get_global_news_finnhub("2026-10-01", look_back_days=7) == ""


def test_company_news_drops_articles_after_the_cutoff(finnhub):
    text = finnhub.get_company_news_finnhub("SNDK", "2026-11-20", "2026-11-27")
    assert "Friday close" in text and "Sunday leak" not in text and "Friday late" not in text


def test_finnhub_sentiment_takes_router_arguments_and_refuses_past_dates(finnhub):
    with pytest.raises(RuntimeError, match="current snapshot"):
        finnhub.get_news_sentiment_finnhub("SNDK", curr_date="2026-10-01", look_back_days=7)


# --- Alpaca split adjustment ------------------------------------------------------------------


def test_alpaca_daily_bars_are_split_adjusted(monkeypatch):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("alpaca")
    from alpaca.data.enums import Adjustment

    import verumtrade.dataflows.vendors.alpaca.alpaca as ap

    seen = []

    class Client:
        def get_stock_bars(self, req):
            seen.append(req)
            index = pd.MultiIndex.from_tuples(
                [("SNDK", pd.Timestamp("2026-11-19", tz="UTC")), ("SNDK", pd.Timestamp("2026-11-20", tz="UTC"))],
                names=["symbol", "timestamp"],
            )
            frame = pd.DataFrame(
                {"open": [94.0, 80.0], "high": [95.0, 81.0], "low": [93.0, 79.0], "close": [94.4, 79.2], "volume": [1, 2],
                 "trade_count": [1, 1], "vwap": [94.0, 80.0]},
                index=index,
            )
            return SimpleNamespace(df=frame)

    monkeypatch.setattr(ap, "_alpaca_client", lambda: Client())
    ap.get_stock_data_alpaca("SNDK", "2026-11-19", "2026-11-20")
    ap.get_stock_data_alpaca_batch(["SNDK"], "2026-11-19", "2026-11-20")

    assert [req.adjustment for req in seen] == [Adjustment.SPLIT, Adjustment.SPLIT]


# --- price integrity: hole in the primary series at the split ---------------------------------


def test_split_check_uses_alpaca_when_yfinance_has_no_bar_after_the_split():
    from verumtrade.research.price_integrity import build_price_integrity

    days, day = [], date(2026, 11, 2)
    while day <= date(2026, 11, 27):
        if day.weekday() < 5:
            days.append(day.isoformat())
        day += timedelta(days=1)
    before = [d for d in days if d < "2026-11-20"]
    # yfinance as seen on 2026-11-27: the split row has no prices and later sessions are missing.
    yf_csv = "Date,Open,Close,Stock Splits\n" + "\n".join(f"{d},1,100.0,0.0" for d in before) + "\n2026-11-20,,,8.0"
    adjusted = [(d, 100.0 if d < "2026-11-20" else 84.0) for d in days]
    calls = []

    def fallback(*_a):
        calls.append(_a)
        return adjusted

    info = build_price_integrity(
        "SNDK",
        "2026-11-27",
        history_fetch=lambda *_a: yf_csv,
        second_fetch=lambda *_a: adjusted,
        fallback_fetch=fallback,
        quote_fetch=lambda _t: {},
        now=datetime(2026, 11, 28, tzinfo=timezone.utc),
    )

    (split,) = info["splits"]
    assert split["primary_source"] == "alpaca"
    assert split["verdict"] == "verified_adjusted"
    assert len(calls) == 1


def test_a_news_section_that_only_repeats_another_is_not_reported_sparse():
    quality = bundle_tools._source_quality_from_event_diagnostics(
        {"company_news_window": FINNHUB_SNDK, "company_news_raw": FINNHUB_SNDK},
        {
            "company_news_window": {"accepted_events": [{"event_id": "a"}], "quarantined_events": [], "dropped_events": []},
            "company_news_raw": {
                "accepted_events": [],
                "quarantined_events": [],
                "dropped_events": [],
                "duplicate_event_count": 3,
            },
        },
    )
    raw = quality["source_quality"]["company_news_raw"]
    assert raw["status"] == "ok" and raw["duplicate_events"] == 3
    assert quality["bundle_quality"]["quality_gate"] == "clean"
