"""Checks that the store can serve the plan, and reports what it cannot."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from verumtrade.backtest import indicators, plan
from verumtrade.backtest.pit import CacheMiss, DataUnavailable, PointInTime, as_of_frame, load_history
from verumtrade.backtest.scoring import future_bars
from verumtrade.backtest.store import FrozenStore

EXCLUDED = [
    "options volume, open interest and flow (prices, IV and Greeks are kept)", "vendor company profile fields",
    "Finnhub general news and news sentiment", "Alpha Vantage statements and insider sentiment", "EDGAR full-text search",
    "Yahoo earnings-calendar counts", "social posts",
]


def cell_coverage(store: FrozenStore, ticker: str, day: str) -> dict[str, Any]:
    pit = PointInTime(store, day)
    row: dict[str, Any] = {"ticker": ticker, "date": day, "problems": []}

    def attempt(name: str, fn):
        try:
            row[name] = fn()
        except (CacheMiss, DataUnavailable, ValueError, KeyError) as exc:
            row[name] = None
            row["problems"].append(f"{name}: {type(exc).__name__}: {exc}")

    attempt("bars", lambda: len(pit.history(ticker)))
    attempt("bars_second_vendor", lambda: len(pit.second_vendor_bars(ticker)))
    attempt("close", lambda: pit.quote(ticker)["c"])
    start = (pd.Timestamp(day) - pd.Timedelta(days=45)).date().isoformat()
    attempt("news_45d_served", lambda: len(pit.news(ticker, start, day)))
    cik = pit.cik(ticker)
    attempt("filings_visible", lambda: len(pit.submissions(cik)["filings"]["recent"]["accessionNumber"]))

    def documents() -> str:
        recent = pit.submissions(cik)["filings"]["recent"]
        wanted = [(a, d) for a, d, form, filed in zip(recent["accessionNumber"], recent["primaryDocument"], recent["form"], recent["filingDate"])
                  if form in {"10-K", "10-Q", "8-K"} and filed >= plan.FILINGS_START and d]
        have = sum(store.has("sec", "document", {"cik": cik, "accession": a, "name": d}) for a, d in wanted)
        if have < len(wanted):
            row["problems"].append(f"documents: {len(wanted) - have} of {len(wanted)} primary documents missing")
        return f"{have}/{len(wanted)}"

    attempt("documents", documents)
    for kind in ("income_statement", "balance_sheet", "cashflow"):
        attempt(f"{kind}_periods", lambda kind=kind: len(pit.statement(ticker, kind).columns))
    attempt("latest_quarter", lambda: pit.overview(ticker).get("LatestQuarter"))
    attempt("insider_rows", lambda: len(pit.insider_transactions(ticker)))
    attempt("finra_days", lambda: sum(pit.finra_file(d) is not None for d in pit.history("SPY").index[-8:]))
    attempt("short_interest", lambda: pit.short_interest(ticker))
    attempt("public_float", lambda: pit.public_float(ticker))
    attempt("off_exchange_weeks", lambda: len({r["weekStartDate"] for r in pit.weekly_off_exchange(ticker)}))
    attempt("rating_actions_90d", lambda: int((pit.rating_actions(ticker).index >= pd.Timestamp(day) - pd.Timedelta(days=90)).sum()))
    attempt("consensus", lambda: [(o["metric"], o["fiscal_period"], o["value"], o["observed_at"][:10]) for o in pit.consensus(ticker)])
    attempt("options", lambda: pit.option_summary(ticker))
    attempt("option_volume", lambda: {k: v for k, v in pit.option_activity(ticker).items() if k in ("call_volume", "put_volume", "put_call_ratio", "contracts_traded")})

    def intraday_close() -> float:
        bars, official = pit.daily_vwap(ticker), pit.history(ticker, auto_adjust=False)["Close"]
        gap = float((bars["close"] / official.reindex(bars.index) - 1).abs().max() * 100)
        volume_gap = float((bars["volume"] / pit.history(ticker, auto_adjust=False)["Volume"].reindex(bars.index) - 1).abs().max() * 100)
        if not volume_gap < 1:
            row["problems"].append(f"intraday: worst volume gap {volume_gap:.1f}%")
        if len(bars) < 5 or not gap < 2 or not bars["vwap"].between(bars["low"], bars["high"]).all():
            row["problems"].append(f"intraday: {len(bars)} sessions, worst close gap {gap:.2f}%")
        return round(gap, 3)

    attempt("intraday_worst_close_gap_pct", intraday_close)
    for h in plan.HORIZONS:
        attempt(f"future_{h}d", lambda h=h: future_bars(store, ticker, day, h)[1].index[-1])
    return row


def news_truncation(store: FrozenStore) -> dict[str, int]:
    out: dict[str, int] = {}
    for rec in store.records("finnhub", "company_news"):
        if rec["meta"].get("truncated_by_vendor"):
            out[rec["params"]["symbol"]] = out.get(rec["params"]["symbol"], 0) + 1
    return out


def price_checks(store: FrozenStore) -> dict[str, Any]:
    """Two independent checks: vendors agree on price, and local indicators match the vendor's."""
    out: dict[str, Any] = {"cross_vendor": {}, "indicators": {}, "adjustment": {}}
    for pick in plan.TICKERS:
        yf = load_history(store, pick.ticker)
        rec = [r for r in store.records("twelve_data", "time_series") if r["params"]["symbol"] == pick.ticker]
        if rec:
            td = pd.DataFrame(json.loads(store.read(rec[-1]))["values"]).set_index("datetime")["close"].astype(float)
            joined = pd.concat([yf["Close"], td], axis=1, keys=["a", "b"]).dropna().loc["2025-01-01":]
            out["cross_vendor"][pick.ticker] = {"days": len(joined), "worst_pct": round(float((joined.a / joined.b - 1).abs().max() * 100), 3)}
        last = yf.index[-1]
        if "Adj Close" in yf:
            mine = as_of_frame(yf, last)["Close"].loc["2023-01-01":]
            ref = yf["Adj Close"].loc["2023-01-01":]
            out["adjustment"][pick.ticker] = round(float((mine / ref - 1).abs().max() * 100), 3)
    for rec in store.records("twelve_data"):
        if rec["endpoint"] not in indicators.ENDPOINTS:
            continue
        symbol = rec["params"]["symbol"]
        series = [r for r in store.records("twelve_data", "time_series") if r["params"]["symbol"] == symbol]
        if not series:
            continue
        bars = pd.DataFrame(json.loads(store.read(series[-1]))["values"]).set_index("datetime")[["open", "high", "low", "close", "volume"]].astype(float)
        mine = indicators.compute(rec["endpoint"], bars, rec["params"])
        ref = pd.DataFrame(json.loads(store.read(rec))["values"]).set_index("datetime").astype(float)
        for col in mine.columns.intersection(ref.columns):
            pair = pd.concat([mine[col], ref[col]], axis=1, keys=["a", "b"]).dropna().iloc[-100:]
            scale = max(float(pair.b.abs().mean()), 1e-9)
            out["indicators"][f"{symbol}:{col}"] = round(float((pair.a - pair.b).abs().max() / scale * 100), 3)
    return out


def tool_sweep(store: FrozenStore, ticker: str, day: str, work_dir: str) -> dict[str, Any]:
    """Call every agent tool directly under replay, reading each visible recent filing; no model involved."""
    import asyncio
    import os

    from verumtrade.backtest.replay import AccessLog, replay
    from verumtrade.backtest.stub_llm import StubChatModel

    os.environ.update(FINNHUB_API_KEY="replay", TWELVE_DATA_API_KEY="replay", ALPHA_VANTAGE_API_KEY="replay")
    pit, log = PointInTime(store, day), AccessLog()
    suspicious: list[str] = []
    with replay(pit, log=log, work_dir=work_dir):
        from verumtrade.agents.utils.market_data import bundle_tools, sec_research_tools
        from verumtrade.dataflows.config import get_config, set_config
        from verumtrade.graph import verumtrade_graph as vg

        before = get_config()
        set_config({"data_vendors": dict(plan.DATA_VENDORS), "data_cache_dir": f"{work_dir}/cache", "research_source_store_path": f"{work_dir}/src.db"})
        try:
            tools = {t.name: t for m in (vg, bundle_tools, sec_research_tools) for t in vars(m).values() if hasattr(t, "ainvoke") and hasattr(t, "args")}
            stub = StubChatModel(ticker=ticker, as_of=day, tools=list(tools.values()))
            calls = [(c["name"], c["args"]) for c in stub._tool_calls([])]
            recent = pit.submissions(pit.cik(ticker))["filings"]["recent"]
            accessions = [a for a, f in zip(recent["accessionNumber"], recent["form"]) if f in {"10-K", "10-Q", "8-K"}][:10]
            calls += [("read_sec_filing", {"ticker": ticker, "curr_date": day, "accession_number": a, "question": "revenue margin guidance"}) for a in accessions]
            calls += [("get_indicators", {"symbol": ticker, "indicator": i, "curr_date": day, "look_back_days": 90}) for i in ("close_200_sma", "boll_ub", "vwma", "mfi", "adx", "macdh")]
            calls += [("get_company_news_window", {"ticker": ticker, "curr_date": day, "look_back_days": 45})]
            lengths = {}
            for name, args in calls:
                try:
                    text = str(asyncio.run(tools[name].ainvoke(args)))
                except Exception as exc:
                    text = f"ToolError {type(exc).__name__}: {exc}"
                lengths[name] = lengths.get(name, 0) + len(text)
                if "BACKTEST_CACHE_MISS" in text or text.startswith("ToolError"):
                    suspicious.append(f"{name}: {text[:200]}")
        finally:
            set_config(before)
    return {"ticker": ticker, "date": day, "calls": len(calls), "filings_read": len(accessions), **log.summary(), "problems": suspicious}


def report(store: FrozenStore) -> dict[str, Any]:
    cells = [cell_coverage(store, t.ticker, d.date) for d in plan.DATES for t in plan.TICKERS]
    priced = {r["params"]["symbol"] for r in store.records("yfinance", "history")}
    spy = [(d, float(c)) for d, c in load_history(store, "SPY")["Close"].items()]
    info = plan.MODEL_NOTES[plan.LLM["model"]]
    return {
        "store_hash": store.content_hash(), "records": len(store.records()),
        "bytes": sum(r["bytes"] for r in store.records()), "cells": cells,
        "price_symbols_missing": sorted({*plan.PRICE_ONLY, *(t.ticker for t in plan.TICKERS)} - priced),
        "news_days_truncated_by_vendor": news_truncation(store), "price_checks": price_checks(store),
        "dates_match_rule": plan.date_rule(spy, released=info["released"], build=info["latest_build"]) == [d.date for d in plan.DATES],
        "excluded_by_policy": EXCLUDED,
    }
