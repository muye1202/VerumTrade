"""A small synthetic frozen store: no network, no real vendor data."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import pytest

from verumtrade.backtest import plan
from verumtrade.backtest.store import FrozenStore

AS_OF = "2026-03-25"
CIK = "0000000042"
SYMBOL = "MU"  # a real plan ticker, synthetic data


def sessions(start="2023-01-02", end="2026-06-30"):
    return [d.date().isoformat() for d in pd.bdate_range(start, end)]


def bars(days, base=100.0, step=0.05, split=None, dividend=None):
    """Split-adjusted (as downloaded) bars. ``split=(day, ratio)`` back-adjusts earlier rows."""
    rows = []
    for i, day in enumerate(days):
        price = base + step * i + (i % 7) * 0.3
        volume = 1_000_000 + (i % 5) * 50_000
        if split:  # continuous series: already in the post-split basis throughout
            price, volume = price / split[1], volume * split[1]
        rows.append({
            "Date": day, "Open": price, "High": price * 1.01, "Low": price * 0.99, "Close": price * 1.002, "Volume": volume,
            "Dividends": dividend[1] if dividend and day == dividend[0] else 0.0,
            "Stock Splits": split[1] if split and day == split[0] else 0.0,
        })
    return pd.DataFrame(rows)


def put_history(store, symbol, frame):
    params = {"symbol": symbol, "start": "x", "end_inclusive": frame["Date"].iloc[-1]}
    store.put("yfinance", "history", params, frame.to_csv(index=False).encode(), pit_rule="t")


def put_td(store, symbol, frame):
    values = [
        {"datetime": r.Date, "open": str(r.Open), "high": str(r.High), "low": str(r.Low), "close": str(r.Close), "volume": str(r.Volume)}
        for r in frame.itertuples()
    ]
    store.put("twelve_data", "time_series", {"symbol": symbol}, json.dumps({"values": values, "status": "ok"}).encode(), pit_rule="t")


def utc(text):
    return int(datetime.fromisoformat(text).replace(tzinfo=timezone.utc).timestamp())


def filing_rows():
    # accession, form, filed, accepted (UTC), items, document
    return [
        ("0000000042-26-000001", "10-Q", "2026-01-15", "2026-01-15T21:05:00.000Z", "", "q.htm"),
        ("0000000042-26-000002", "8-K", AS_OF, f"{AS_OF}T20:05:00.000Z", "2.02", "e.htm"),  # 16:05 ET, same day
        ("0000000042-26-000003", "8-K", AS_OF, f"{AS_OF}T23:30:00.000Z", "8.01", "late.htm"),  # 19:30 ET, after decision
        ("0000000042-26-000004", "8-K", "2026-04-02", "2026-04-02T20:05:00.000Z", "2.02", "future.htm"),
        ("0000000042-26-000005", "8-K", "2026-05-20", "2026-05-20T20:05:00.000Z", "2.02", "far.htm"),
        ("0000000042-25-000009", "8-K", "2025-12-10", "2025-12-10T21:05:00.000Z", "2.02", "prior.htm"),
        ("0000000042-26-000010", "8-K", "2026-04-15", "2026-04-15T20:05:00.000Z", "2.02", "unscheduled.htm"),
    ]


def fact(start, end, val, filed, accn="a", form="10-Q"):
    out = {"end": end, "val": val, "filed": filed, "accn": accn, "form": form, "fy": 2025, "fp": "Q"}
    if start:
        out["start"] = start
    return out


def company_facts():
    def node(unit, entries):
        return {"label": "x", "units": {unit: entries}}

    quarters = [("2025-01-01", "2025-03-31", "2025-05-01"), ("2025-04-01", "2025-06-30", "2025-08-01"), ("2025-07-01", "2025-09-30", "2025-11-01")]
    revenue = [fact(s, e, 100 + i, f) for i, (s, e, f) in enumerate(quarters)]
    revenue += [fact("2025-01-01", "2025-09-30", 303, "2025-11-01"), fact("2025-01-01", "2025-12-31", 410, "2026-02-10", form="10-K")]
    revenue += [fact("2025-01-01", "2025-03-31", 999, "2026-06-01", "restated")]  # later restatement
    revenue += [fact("2026-01-01", "2026-03-31", 777, "2026-05-01")]  # later quarter
    income = [fact(s, e, 10 + i, f) for i, (s, e, f) in enumerate(quarters)]
    income += [fact("2025-01-01", "2025-09-30", 33, "2025-11-01"), fact("2025-01-01", "2025-12-31", 50, "2026-02-10", form="10-K")]
    return {
        "cik": 42, "entityName": "Test Memory Inc",
        "facts": {
            "us-gaap": {
                "Revenues": node("USD", revenue), "NetIncomeLoss": node("USD", income),
                "Assets": node("USD", [fact(None, "2025-12-31", 5000, "2026-02-10"), fact(None, "2026-03-31", 6000, "2026-05-01")]),
                "CashAndCashEquivalentsAtCarryingValue": node("USD", [fact(None, "2025-12-31", 700, "2026-02-10")]),
                "NetCashProvidedByUsedInOperatingActivities": node("USD", [
                    fact("2025-01-01", "2025-03-31", 20, "2025-05-01"), fact("2025-01-01", "2025-06-30", 45, "2025-08-01"),
                    fact("2025-01-01", "2025-09-30", 75, "2025-11-01")]),
            },
            "dei": {"EntityPublicFloat": node("USD", [fact(None, "2025-06-30", 50_000, "2026-02-10", form="10-K")]),
                    "EntityCommonStockSharesOutstanding": node("shares", [fact(None, "2026-02-01", 1000, "2026-02-10"), fact(None, "2026-04-20", 9999, "2026-05-01")])},
        },
    }


@pytest.fixture(scope="session")
def store_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("frozen") / "store"
    store = FrozenStore(root)
    days = sessions()
    # An 8:1 split takes effect after the as-of date, so as-of prices must be 8x the stored ones.
    stock = bars(days, split=("2026-05-18", 8.0), dividend=("2026-04-15", 0.1))
    put_history(store, SYMBOL, stock)
    put_td(store, SYMBOL, stock[["Date", "Open", "High", "Low", "Close", "Volume"]])
    for symbol in plan.PRICE_ONLY:
        put_history(store, symbol, bars(days, base=300.0, step=0.02))
    start = date.fromisoformat("2025-12-01")
    articles = []
    for i in range(200):
        stamp = datetime.combine(start + timedelta(days=i), datetime.min.time(), tzinfo=timezone.utc) + timedelta(hours=15)
        articles.append({"id": i, "datetime": int(stamp.timestamp()), "headline": f"{SYMBOL} news {i}", "summary": "s", "source": "x", "related": SYMBOL, "category": "company"})
    articles.append({"id": 900, "datetime": utc(f"{AS_OF}T22:00:00"), "headline": "BEFORE CUTOFF", "summary": "", "source": "x", "related": SYMBOL, "category": ""})
    articles.append({"id": 901, "datetime": utc(f"{AS_OF}T23:00:00"), "headline": "LEAK AFTER CUTOFF", "summary": "", "source": "x", "related": SYMBOL, "category": ""})
    store.put("finnhub", "company_news", {"symbol": SYMBOL, "from": "2025-12-01", "to": "2026-06-30"}, json.dumps(articles).encode(), pit_rule="t")
    rows = filing_rows()
    subs = {
        "name": "Test Memory Inc", "tickers": [SYMBOL], "sicDescription": "Semiconductors", "fiscalYearEnd": "1231",
        "filings": {"recent": {
            "accessionNumber": [r[0] for r in rows], "form": [r[1] for r in rows], "filingDate": [r[2] for r in rows],
            "acceptanceDateTime": [r[3] for r in rows], "items": [r[4] for r in rows], "primaryDocument": [r[5] for r in rows],
            "reportDate": [""] * len(rows), "primaryDocDescription": [""] * len(rows), "isXBRL": [0] * len(rows),
        }, "files": []},
    }
    store.put("sec", "company_tickers", {}, json.dumps({"0": {"cik_str": 42, "ticker": SYMBOL, "title": "Test Memory Inc"}}).encode(), pit_rule="t")
    store.put("sec", "submissions", {"cik": CIK}, json.dumps(subs).encode(), pit_rule="t", meta={"ticker": SYMBOL})
    store.put("sec", "companyfacts", {"cik": CIK}, json.dumps(company_facts()).encode(), pit_rule="t")
    for accession, *_, name in rows:
        body = f"<html><body><p>Revenue and gross margin discussion for {name}.</p></body></html>".encode()
        store.put("sec", "document", {"cik": CIK, "accession": accession, "name": name}, body, pit_rule="t")
        index = json.dumps({"directory": {"item": [{"name": name}]}}).encode()
        store.put("sec", "document", {"cik": CIK, "accession": accession, "name": "index.json"}, index, pit_rule="t")
    insider = pd.DataFrame({"Shares": [1, 2, 3], "Start Date": ["2026-03-01", "2026-03-23", "2026-04-10"], "Text": ["old", "too fresh", "future"]})
    store.put("yfinance", "insider_transactions", {"symbol": SYMBOL}, insider.to_csv(index=False).encode(), pit_rule="t")
    for day in sessions("2026-03-01", "2026-04-10"):
        body = f"Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market\n{day.replace('-', '')}|{SYMBOL}|40|1|100|Q\n".encode()
        store.put("finra", "cnms_short_volume", {"date": day}, body, pit_rule="t")
    put_dated_sources(store, days)
    return root


def put_dated_sources(store, days):
    """Short interest, off-exchange volume, ratings, intraday, consensus and options, each with later rows that must stay hidden."""
    settled = [("2026-02-13", 800), ("2026-02-27", 900), ("2026-03-12", 1000), ("2026-03-17", 7777), ("2026-05-29", 64000)]
    rows = [{"settlementDate": d, "symbolCode": SYMBOL, "currentShortPositionQuantity": q, "averageDailyVolumeQuantity": 500} for d, q in settled]
    store.put("finra", "short_interest", {"symbol": SYMBOL}, json.dumps(rows).encode(), pit_rule="t")
    weekly = [
        {"issueSymbolIdentifier": SYMBOL, "summaryTypeCode": "ATS_W_SMBL", "weekStartDate": w, "initialPublishedDate": p, "lastUpdateDate": u, "totalWeeklyShareQuantity": q}
        for w, p, u, q in [("2026-03-02", "2026-03-23", "2026-03-23", 10), ("2026-03-09", "2026-03-30", "2026-03-30", 99), ("2026-02-23", "2026-03-16", "2026-04-20", 98)]
    ]
    store.put("finra", "weekly_summary", {"symbol": SYMBOL, "type": "ATS_W_SMBL"}, json.dumps(weekly).encode(), pit_rule="t")
    ratings = pd.DataFrame({"GradeDate": [f"{AS_OF} 22:00:00", f"{AS_OF} 23:00:00"], "Firm": ["Early", "Late"], "ToGrade": ["Buy", "Sell"]})
    store.put("yfinance", "upgrades_downgrades", {"symbol": SYMBOL}, ratings.to_csv(index=False).encode(), pit_rule="t")
    values = [
        {"datetime": f"{day} 09:{m}:00", "open": "10", "high": "12", "low": "9", "close": str(close), "volume": "800"}
        for day in ("2026-03-23", "2026-03-24", AS_OF, "2026-03-26") for m, close in ((30, 11), (31, 12))
    ]
    store.put("twelve_data", "intraday", {"symbol": SYMBOL, "interval": "1min", "as_of": AS_OF}, json.dumps({"values": values}).encode(), pit_rule="t")
    for day, value in (("2026-03-15", "1.10"), ("2026-03-22", "1.20"), ("2026-03-25", "9.99"), ("2026-03-29", "8.88")):
        row = {"date": day, "act_symbol": SYMBOL, "period": "Current Quarter", "period_end_date": "2026-03-31", "consensus": value, "count": "5", "high": "2", "low": "1"}
        for table in ("eps_estimate", "sales_estimate"):
            store.put("dolthub", table, {"symbol": SYMBOL, "date": day}, json.dumps({"rows": [row]}).encode(), pit_rule="t")
    spot = float(bars(days, split=("2026-05-18", 8.0)).set_index("Date").loc["2026-03-24", "Close"]) * 8
    for day, iv in (("2026-03-24", "0.40"), (AS_OF, "0.99")):
        chain = [
            {"date": day, "act_symbol": SYMBOL, "expiration": "2026-04-24", "strike": f"{spot * k:.2f}", "call_put": side, "bid": "2", "ask": "4", "vol": v, "delta": d}
            for k, side, v, d in ((1.0, "Call", iv, "0.5"), (1.0, "Put", iv, "-0.5"), (1.1, "Call", "0.38", "0.25"), (0.9, "Put", "0.45", "-0.25"))
        ]
        store.put("dolthub", "option_chain", {"symbol": SYMBOL, "date": day}, json.dumps({"rows": chain}).encode(), pit_rule="t")
    put_option_volume(store, days)


def put_option_volume(store, days):
    """Alpaca contracts and daily bars, with rows that must stay hidden or be dropped."""
    def contract(name, kind, strike, expiry, root=SYMBOL, size="100"):
        return {"symbol": name, "root_symbol": root, "underlying_symbol": SYMBOL, "type": kind, "strike_price": str(strike),
                "expiration_date": expiry, "size": size, "open_interest": "999999"}

    contracts = [
        contract("C1", "call", 100, "2026-04-17"), contract("P1", "put", 90, "2026-04-17"),
        contract("C2", "call", 100, "2026-06-19"),  # expires after the 2026-05-18 split
        contract("A1", "call", 100, "2026-04-17", root="MU1", size="800"),  # re-struck after a corporate action
        contract("E1", "call", 100, "2026-03-20"),  # the front month of earlier sessions, expired before as-of
        contract("N1", "put", 95, "2026-04-17"),  # listed two days ago: too new for an average
        contract("Z1", "call", 101, AS_OF),  # expires on the as-of date: its volume spike is not unusual
    ]
    prior = [d for d in days if d < AS_OF][-20:]
    bar = lambda day, v, vw=2.0: {"t": f"{day}T04:00:00Z", "o": vw, "h": vw, "l": vw, "c": vw, "v": v, "n": 3, "vw": vw}
    bars = {
        "C1": [bar(d, 10) for d in prior] + [bar(AS_OF, 1000), bar("2026-03-26", 99999)],
        "P1": [bar(d, 40) for d in prior[-5:]] + [bar(AS_OF, 300, 1.5)],
        "C2": [bar(AS_OF, 5000)], "A1": [bar(AS_OF, 7000)],
        "E1": [bar(d, 30) for d in prior if d <= "2026-03-20"],
        "N1": [bar(d, 1) for d in prior[-2:]] + [bar(AS_OF, 900)],
        "Z1": [bar(d, 10) for d in prior] + [bar(AS_OF, 2000, 0.1)],
    }
    params = {"symbol": SYMBOL, "as_of": AS_OF}
    store.put("alpaca", "option_contracts", params, json.dumps({"option_contracts": contracts}).encode(), pit_rule="t")
    store.put("alpaca", "option_bars", params, json.dumps({"bars": bars}).encode(), pit_rule="t")


@pytest.fixture()
def store(store_root):
    return FrozenStore(store_root, read_only=True)
