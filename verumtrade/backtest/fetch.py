"""One-time, resumable, rate-limited downloads into the frozen store.

This is the only module in the package that uses the network. Every item is skipped when already
stored, so an interrupted fetch resumes by running it again. Credentials travel in headers or
query strings only; errors are reported by type and status, never with the request URL.

Free-tier limits used (checked 2026-11-24): Twelve Data 8 credits/min and 800/day (response
headers), Finnhub 60 calls/min (response headers), SEC 10 requests/s. yfinance and FINRA publish
no limit, so they are paced conservatively.
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
from datetime import date, timedelta
from typing import Any, Callable

import pandas as pd

from verumtrade.backtest import plan
from verumtrade.backtest.store import FrozenStore, RateLimiter, StoreError

logger = logging.getLogger(__name__)

FILING_FORMS = {"10-K", "10-Q", "8-K", "10-K/A", "10-Q/A", "8-K/A", "DEF 14A"}
NEWS_CHUNK_DAYS = 4
NEWS_CAP = 200  # Finnhub truncates a response at roughly 240-250 items, dropping the oldest
EXHIBIT_RE = re.compile(r"ex-?99|ex99", re.I)
MAX_EXHIBITS = 3
FINRA_API_LIMIT = 5000
ATS_TYPES = ("ATS_W_SMBL", "OTC_W_SMBL", "ATS_W_SMBL_FIRM")
INTRADAY_DAYS = 13  # calendar days of one-minute bars before each date; fits one 5000-point response
TD_MAX_POINTS = 5000
DOLT_RETRIES = 4  # the public SQL API times out often
DOLT_OPTION_BATCH = 4  # symbols per query; keeps a response under the API's row limit
TD_HISTORY_POINTS = 2500  # about ten years; one credit
# A few vendor-computed indicators, kept only to check the local indicator code against.
TD_REFERENCE = {
    "sma": {"time_period": 50}, "ema": {"time_period": 10}, "macd": {}, "rsi": {"time_period": 14},
    "adx": {"time_period": 14}, "bbands": {"time_period": 20}, "atr": {"time_period": 14}, "mfi": {"time_period": 14},
}
TD_REFERENCE_TICKERS = ("MU", "SNDK")

PIT_PRICE = "rows dated <= as-of; later splits undone by rescaling; dividends applied only when ex-date <= as-of"
PIT_NEWS = "articles with publish time <= decision time"
PIT_SEC = "rows accepted <= decision time"
PIT_XBRL = "facts with filed date <= as-of"
PIT_FINRA = "file for day D is served only to as-of dates after D (T+1)"
PIT_INSIDER = "transactions dated at least 4 calendar days before as-of (Form 4 is due in 2 business days)"
PIT_SHORT_INTEREST = "settlement dates whose publication (8 sessions later) is <= as-of"
PIT_ATS = "rows whose initialPublishedDate and lastUpdateDate are before as-of"
PIT_RATINGS = "actions time-stamped (UTC) at or before the decision time"
PIT_INTRADAY = "regular-session bars up to the as-of close; later splits undone"
PIT_DOLT = "snapshots dated before as-of: the row for day D is published about 01:30 ET on D+1"
PIT_OPTION_BARS = "per-contract daily bars dated <= as-of (final by 16:15 ET); the contract list supplies type, strike and expiry only, never open interest"
OPTION_HISTORY_DAYS = 30  # calendar days of daily bars before each date, for each contract's own average
OPTION_EXPIRY_DAYS = 60  # expiries within this many calendar days of the date
OPTION_EXPIRY_FROM = "history_start"  # contract list starts at the history window (version marker)
OPTION_STRIKE_BAND = 0.30  # strikes within +/-30% of the as-of close
OPTION_BAR_BATCH = 100  # contracts per bars request
ALPACA_TRADING = "https://paper-api.alpaca.markets/v2/options/contracts"
ALPACA_OPTION_BARS = "https://data.alpaca.markets/v1beta1/options/bars"
PIT_TICKERS = "current ticker-to-CIK map; identity only"


class FetchError(RuntimeError):
    """Safe to log: never carries a URL, header or credential."""


def estimate_snapshot_days(as_of: str, weeks: int = 2) -> list[str]:
    """The last Sundays strictly before ``as_of``: the weekly consensus snapshots are dated Sunday."""
    day = date.fromisoformat(as_of)
    sunday = day - timedelta(days=day.isoweekday())
    return [(sunday - timedelta(days=7 * i)).isoformat() for i in reversed(range(weeks))]


def _default_http(
    url: str, *, params: dict[str, Any] | None = None, headers: dict[str, str] | None = None, body: dict[str, Any] | None = None,
):
    import requests

    timeout = 150 if "dolthub" in url else 60
    try:
        if body is None:
            response = requests.get(url, params=params, headers=headers, timeout=timeout)
        else:
            response = requests.post(url, json=body, headers=headers, timeout=timeout)
    except requests.RequestException as exc:
        raise FetchError(f"transport error: {type(exc).__name__}") from None
    return response.status_code, response.content


class Fetcher:
    def __init__(
        self,
        store: FrozenStore,
        env: dict[str, str],
        *,
        http: Callable[..., tuple[int, bytes]] = _default_http,
        limiters: dict[str, RateLimiter] | None = None,
        log: Callable[[str], None] = print,
    ) -> None:
        self.store, self.env, self.http, self.log = store, env, http, log
        self.limits = limiters or {
            "yfinance": RateLimiter(40),
            "twelve_data": RateLimiter(7, max_calls=700),
            "finnhub": RateLimiter(50),
            "sec": RateLimiter(300),
            "finra": RateLimiter(90),
            "dolthub": RateLimiter(20),
            "alpaca": RateLimiter(150),
        }
        self.errors: list[str] = []

    def _ua(self) -> dict[str, str]:
        from verumtrade.research.sec_client import DEFAULT_USER_AGENT

        agent = self.env.get("VERUMTRADE_SEC_USER_AGENT") or os.getenv("VERUMTRADE_SEC_USER_AGENT") or DEFAULT_USER_AGENT
        return {"User-Agent": agent, "Accept-Encoding": "gzip, deflate"}

    def _get(self, vendor: str, url: str, *, params=None, headers=None, body=None, retries: int = 3) -> bytes:
        last = ""
        for _ in range(retries):
            self.limits[vendor].wait()
            try:
                extra = {} if body is None else {"body": body}
                status, content = self.http(url, params=params, headers=headers, **extra)
            except FetchError as exc:
                last = str(exc)
                continue
            if status == 200:
                return content
            last = f"HTTP {status}"
            if status in {401, 403, 404}:
                break
        raise FetchError(f"{vendor}: {last}")

    def _attempt(self, label: str, fn: Callable[[], Any]) -> Any:
        try:
            return fn()
        except (FetchError, StoreError) as exc:
            message = f"{label}: {type(exc).__name__}: {exc}"
        except Exception as exc:  # third-party errors can embed request URLs
            message = f"{label}: {type(exc).__name__}"
        self.errors.append(message)
        self.log(f"  ! {message}")
        return None

    # --- prices -----------------------------------------------------------
    def prices(self, symbols: list[str]) -> None:
        for symbol in symbols:
            params = {"symbol": symbol, "start": plan.DATA_START, "end_inclusive": plan.DATA_END}
            if not self.store.has("yfinance", "history", params):
                self._attempt(f"prices {symbol}", lambda: self._yf_history(symbol, params))

    def _yf_history(self, symbol: str, params: dict[str, Any]) -> None:
        import yfinance as yf

        self.limits["yfinance"].wait()
        end = (date.fromisoformat(plan.DATA_END) + timedelta(days=1)).isoformat()
        frame = yf.Ticker(symbol).history(start=plan.DATA_START, end=end, auto_adjust=False, actions=True)
        if frame is None or frame.empty:
            raise FetchError("yfinance: empty history")
        frame.index = [str(ts)[:10] for ts in frame.index]
        frame.index.name = "Date"
        frame = frame[~frame.index.duplicated(keep="last")]
        self.store.put(
            "yfinance", "history", params, frame.to_csv(float_format="%.10g").encode(),
            pit_rule=PIT_PRICE, earliest_known=frame.index[0], latest_known=frame.index[-1],
            meta={"rows": len(frame), "auto_adjust": False},
        )
        self.log(f"  prices {symbol}: {len(frame)} rows {frame.index[0]}..{frame.index[-1]}")

    def insider(self, symbols: list[str]) -> None:
        for symbol in symbols:
            params = {"symbol": symbol}
            if not self.store.has("yfinance", "insider_transactions", params):
                self._attempt(f"insider {symbol}", lambda: self._yf_insider(symbol, params))

    def _yf_insider(self, symbol: str, params: dict[str, Any]) -> None:
        import yfinance as yf

        self.limits["yfinance"].wait()
        frame = yf.Ticker(symbol).insider_transactions
        if frame is None or frame.empty:
            raise FetchError("yfinance: no insider transactions")
        days = frame["Start Date"].astype(str).str[:10]
        self.store.put(
            "yfinance", "insider_transactions", params, frame.to_csv(index=False).encode(),
            pit_rule=PIT_INSIDER, earliest_known=days.min(), latest_known=days.max(), meta={"rows": len(frame)},
        )

    # --- twelve data ------------------------------------------------------
    def twelve_data(self, symbols: list[str]) -> None:
        key = self.env.get("TWELVE_DATA_API_KEY")
        if not key:
            self.errors.append("twelve_data: no API key configured")
            return
        for symbol in symbols:
            params = {"symbol": symbol, "interval": "1day", "outputsize": TD_HISTORY_POINTS, "end_inclusive": plan.DATA_END}
            if not self.store.has("twelve_data", "time_series", params):
                self._attempt(f"twelve_data {symbol}", lambda: self._td(symbol, "time_series", params, {}, key))
        for symbol in TD_REFERENCE_TICKERS:
            for endpoint, extra in TD_REFERENCE.items():
                params = {"symbol": symbol, "interval": "1day", "outputsize": 200, "end_inclusive": plan.DATA_END, **extra}
                if not self.store.has("twelve_data", endpoint, params):
                    self._attempt(f"twelve_data {symbol} {endpoint}", lambda: self._td(symbol, endpoint, params, extra, key))

    def _td(self, symbol: str, endpoint: str, params: dict[str, Any], extra: dict[str, Any], key: str) -> None:
        # Twelve Data's date-only end_date is exclusive of that day.
        end = (date.fromisoformat(plan.DATA_END) + timedelta(days=1)).isoformat()
        query = {"symbol": symbol, "interval": "1day", "outputsize": params["outputsize"], "end_date": end, "order": "ASC", **extra}
        body = self._get("twelve_data", f"https://api.twelvedata.com/{endpoint}", params={**query, "apikey": key})
        payload = json.loads(body)
        values = payload.get("values") if isinstance(payload, dict) else None
        if not values:
            raise FetchError(f"twelve_data: {(payload or {}).get('code')}")
        self.store.put(
            "twelve_data", endpoint, params, body, pit_rule=PIT_PRICE,
            earliest_known=str(values[0]["datetime"])[:10], latest_known=str(values[-1]["datetime"])[:10],
            meta={"rows": len(values)},
        )
        self.log(f"  twelve_data {symbol} {endpoint}: {len(values)} rows")

    # --- news -------------------------------------------------------------
    def news(self, symbols: list[str]) -> None:
        key = self.env.get("FINNHUB_API_KEY")
        if not key:
            self.errors.append("finnhub: no API key configured")
            return
        for symbol in symbols:
            day, end = date.fromisoformat(plan.NEWS_START), date.fromisoformat(plan.NEWS_END)
            before = len(self.errors)
            while day <= end:
                stop = min(day + timedelta(days=NEWS_CHUNK_DAYS - 1), end)
                if not self._news_covered(symbol, day, stop):
                    self._attempt(f"news {symbol} {day}", lambda: self._news_chunk(symbol, day, stop, key))
                day = stop + timedelta(days=1)
            count = sum(r["meta"].get("rows", 0) for r in self.store.records("finnhub", "company_news") if r["params"]["symbol"] == symbol)
            self.log(f"  news {symbol}: {count} articles, {len(self.errors) - before} errors")

    def _news_params(self, symbol: str, start: date, stop: date) -> dict[str, str]:
        return {"symbol": symbol, "from": start.isoformat(), "to": stop.isoformat()}

    def _news_covered(self, symbol: str, start: date, stop: date) -> bool:
        if self.store.has("finnhub", "company_news", self._news_params(symbol, start, stop)):
            return True
        if start == stop:
            return False
        return all(
            self.store.has("finnhub", "company_news", self._news_params(symbol, start + timedelta(days=i), start + timedelta(days=i)))
            for i in range((stop - start).days + 1)
        )

    def _news_chunk(self, symbol: str, start: date, stop: date, key: str) -> None:
        params = self._news_params(symbol, start, stop)
        if self.store.has("finnhub", "company_news", params):
            return
        body = self._get("finnhub", "https://finnhub.io/api/v1/company-news", params=params, headers={"X-Finnhub-Token": key})
        rows = json.loads(body)
        if not isinstance(rows, list):
            raise FetchError("finnhub: unexpected payload")
        if len(rows) >= NEWS_CAP and start != stop:
            for i in range((stop - start).days + 1):
                day = start + timedelta(days=i)
                self._news_chunk(symbol, day, day, key)
            return
        stamps = [int(r.get("datetime") or 0) for r in rows if r.get("datetime")]
        self.store.put(
            "finnhub", "company_news", params, body, pit_rule=PIT_NEWS,
            earliest_known=_utc_iso(min(stamps)) if stamps else None, latest_known=_utc_iso(max(stamps)) if stamps else None,
            meta={"rows": len(rows), "truncated_by_vendor": len(rows) >= NEWS_CAP},
        )

    # --- SEC --------------------------------------------------------------
    def sec(self, tickers: list[str], peers: list[str]) -> None:
        if not self.store.has("sec", "company_tickers", {}):
            self._attempt("sec ticker map", lambda: self._sec_put("company_tickers", {}, "https://www.sec.gov/files/company_tickers.json", PIT_TICKERS))
        mapping = self.store.get_json("sec", "company_tickers", {})
        if not mapping:
            return
        ciks = {str(v["ticker"]).upper(): str(v["cik_str"]).zfill(10) for v in mapping.values()}
        for ticker in [*tickers, *peers]:
            cik = ciks.get(ticker)
            if not cik:
                self.errors.append(f"sec: no CIK for {ticker}")
                continue
            if not self.store.has("sec", "submissions", {"cik": cik}):
                self._attempt(f"sec submissions {ticker}", lambda: self._sec_put("submissions", {"cik": cik}, f"https://data.sec.gov/submissions/CIK{cik}.json", PIT_SEC, {"ticker": ticker}))
            if ticker in tickers and not self.store.has("sec", "companyfacts", {"cik": cik}):
                self._attempt(f"sec facts {ticker}", lambda: self._sec_put("companyfacts", {"cik": cik}, f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json", PIT_XBRL, {"ticker": ticker}))
        for ticker in tickers:
            if ciks.get(ticker):
                self._filings(ticker, ciks[ticker])

    def _sec_put(self, endpoint: str, params: dict[str, Any], url: str, rule: str, meta: dict[str, Any] | None = None, **kw) -> bytes:
        body = self._get("sec", url, headers=self._ua())
        self.store.put("sec", endpoint, params, body, pit_rule=rule, meta=meta, **kw)
        return body

    def _filings(self, ticker: str, cik: str) -> None:
        subs = self.store.get_json("sec", "submissions", {"cik": cik}) or {}
        recent = (subs.get("filings") or {}).get("recent") or {}
        count = docs = 0
        for form, filed, accepted, accession, primary in zip(
            recent.get("form", []), recent.get("filingDate", []), recent.get("acceptanceDateTime", []),
            recent.get("accessionNumber", []), recent.get("primaryDocument", []),
        ):
            if form not in FILING_FORMS or filed < plan.FILINGS_START or filed > plan.DATA_END:
                continue
            count += 1
            base = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}"
            meta = {"ticker": ticker, "form": form, "accepted": accepted}
            names = [primary] if primary else []
            if form.startswith("8-K"):
                index = self._document(cik, accession, "index.json", base, meta, filed)
                if index:
                    items = (json.loads(index).get("directory") or {}).get("item") or []
                    exhibits = [
                        str(i.get("name")) for i in items
                        if EXHIBIT_RE.search(str(i.get("name"))) and str(i.get("name")).lower().endswith((".htm", ".html", ".txt"))
                    ]
                    names.extend(exhibits[:MAX_EXHIBITS])
            for name in names:
                docs += self._document(cik, accession, name, base, meta, filed) is not None
        self.log(f"  sec {ticker}: {count} filings, {docs} documents")

    def _document(self, cik: str, accession: str, name: str, base: str, meta: dict[str, Any], filed: str) -> bytes | None:
        params = {"cik": cik, "accession": accession, "name": name}
        stored = self.store.get("sec", "document", params)
        if stored is not None:
            return stored
        return self._attempt(
            f"sec document {meta['ticker']} {accession}/{name}",
            lambda: self._sec_put("document", params, f"{base}/{name}", PIT_SEC, meta, earliest_known=meta["accepted"] or filed),
        )

    # --- FINRA ------------------------------------------------------------
    def finra(self) -> None:
        day, end = date.fromisoformat(plan.FINRA_START), date.fromisoformat(plan.DATA_END)
        sessions = self._sessions()
        stored = 0
        while day <= end:
            iso = day.isoformat()
            day += timedelta(days=1)
            if iso not in sessions:
                continue
            params = {"date": iso}
            if not self.store.has("finra", "cnms_short_volume", params):
                self._attempt(f"finra {iso}", lambda: self._finra_day(iso, params))
            stored += self.store.has("finra", "cnms_short_volume", params)
        self.log(f"  finra: {stored} daily files")

    def _finra_day(self, iso: str, params: dict[str, Any]) -> None:
        url = f"https://cdn.finra.org/equity/regsho/daily/CNMSshvol{iso.replace('-', '')}.txt"
        body = self._get("finra", url)
        self.store.put("finra", "cnms_short_volume", params, body, pit_rule=PIT_FINRA, earliest_known=iso, latest_known=iso)

    def _sessions(self) -> set[str]:
        from verumtrade.backtest.pit import session_dates

        return set(session_dates(self.store))

    # --- FINRA API: short interest and off-exchange volume -----------------
    def _finra_api(self, name: str, filters: dict[str, str], date_field: str, start: str) -> bytes:
        body = {
            "limit": FINRA_API_LIMIT,
            "compareFilters": [{"compareType": "EQUAL", "fieldName": k, "fieldValue": v} for k, v in filters.items()],
            "dateRangeFilters": [{"fieldName": date_field, "startDate": start, "endDate": plan.DATA_END}],
        }
        raw = self._get("finra", f"https://api.finra.org/data/group/otcMarket/name/{name}", headers={"Accept": "application/json"}, body=body)
        rows = json.loads(raw)
        if not rows:
            raise FetchError(f"finra {name}: no rows")
        if len(rows) >= FINRA_API_LIMIT:
            raise FetchError(f"finra {name}: response hit the row limit")
        return raw

    def short_interest(self, symbols: list[str]) -> None:
        for symbol in symbols:
            params = {"symbol": symbol, "start": plan.SHORT_INTEREST_START, "end": plan.DATA_END}
            if not self.store.has("finra", "short_interest", params):
                self._attempt(f"short interest {symbol}", lambda: self._finra_put(
                    "short_interest", params, "consolidatedShortInterest", {"symbolCode": symbol}, "settlementDate", PIT_SHORT_INTEREST))
            for kind in ATS_TYPES:
                ats = {"symbol": symbol, "type": kind, "start": plan.SHORT_INTEREST_START, "end": plan.DATA_END}
                if not self.store.has("finra", "weekly_summary", ats):
                    self._attempt(f"ats {symbol} {kind}", lambda: self._finra_put(
                        "weekly_summary", ats, "weeklySummary", {"issueSymbolIdentifier": symbol, "summaryTypeCode": kind}, "weekStartDate", PIT_ATS))

    def _finra_put(self, endpoint: str, params: dict[str, Any], name: str, filters: dict[str, str], date_field: str, rule: str) -> None:
        raw = self._finra_api(name, filters, date_field, params["start"])
        days = [r[date_field] for r in json.loads(raw)]
        self.store.put("finra", endpoint, params, raw, pit_rule=rule, earliest_known=min(days), latest_known=max(days), meta={"rows": len(days)})

    # --- analyst ratings --------------------------------------------------
    def ratings(self, symbols: list[str]) -> None:
        for symbol in symbols:
            params = {"symbol": symbol}
            if not self.store.has("yfinance", "upgrades_downgrades", params):
                self._attempt(f"ratings {symbol}", lambda: self._yf_ratings(symbol, params))

    def _yf_ratings(self, symbol: str, params: dict[str, Any]) -> None:
        import yfinance as yf

        self.limits["yfinance"].wait()
        frame = yf.Ticker(symbol).upgrades_downgrades
        if frame is None or frame.empty:
            raise FetchError("yfinance: no rating actions")
        stamps = frame.index.astype(str)
        self.store.put(
            "yfinance", "upgrades_downgrades", params, frame.to_csv().encode(), pit_rule=PIT_RATINGS,
            earliest_known=min(stamps), latest_known=max(stamps), meta={"rows": len(frame)},
        )

    # --- intraday ---------------------------------------------------------
    def intraday(self, symbols: list[str]) -> None:
        key = self.env.get("TWELVE_DATA_API_KEY")
        if not key:
            self.errors.append("twelve_data: no API key configured")
            return
        for pick in plan.DATES:
            for symbol in symbols:
                params = {"symbol": symbol, "interval": "1min", "as_of": pick.date}
                if not self.store.has("twelve_data", "intraday", params):
                    self._attempt(f"intraday {symbol} {pick.date}", lambda: self._td_intraday(symbol, pick.date, params, key))

    def _td_intraday(self, symbol: str, day: str, params: dict[str, Any], key: str) -> None:
        start = (date.fromisoformat(day) - timedelta(days=INTRADAY_DAYS)).isoformat()
        query = {
            "symbol": symbol, "interval": "1min", "outputsize": TD_MAX_POINTS, "order": "ASC",
            "start_date": f"{start} 09:30:00", "end_date": f"{day} 16:00:00", "timezone": "America/New_York",
        }
        body = self._get("twelve_data", "https://api.twelvedata.com/time_series", params={**query, "apikey": key})
        payload = json.loads(body)
        values = payload.get("values")
        if not values:
            raise FetchError(f"twelve_data: {payload.get('code')}")
        if len(values) >= TD_MAX_POINTS:
            raise FetchError("twelve_data: intraday response hit the row limit")
        self.store.put(
            "twelve_data", "intraday", params, body, pit_rule=PIT_INTRADAY,
            earliest_known=values[0]["datetime"], latest_known=values[-1]["datetime"], meta={"rows": len(values)},
        )

    # --- DoltHub: dated consensus and options snapshots ---------------------
    def dolthub(self, symbols: list[str]) -> None:
        sessions = sorted(self._sessions())
        for pick in plan.DATES:
            for day in estimate_snapshot_days(pick.date):
                for table in ("eps_estimate", "sales_estimate"):
                    self._dolt("earnings", table, symbols, day)
            for day in [d for d in sessions if d < pick.date][-2:]:
                for i in range(0, len(symbols), DOLT_OPTION_BATCH):
                    self._dolt("options", "option_chain", symbols[i:i + DOLT_OPTION_BATCH], day)

    def _dolt(self, repo: str, table: str, symbols: list[str], day: str) -> None:
        missing = [s for s in symbols if not self.store.has("dolthub", table, {"symbol": s, "date": day})]
        if missing:
            self._attempt(f"dolthub {table} {day} {','.join(missing)}", lambda: self._dolt_put(repo, table, missing, day))

    def _dolt_put(self, repo: str, table: str, symbols: list[str], day: str) -> None:
        names = ",".join(f"'{s}'" for s in symbols)
        query = f"select * from {table} where date='{day}' and act_symbol in ({names})"
        raw = self._get("dolthub", f"https://www.dolthub.com/api/v1alpha1/post-no-preference/{repo}/master", params={"q": query}, retries=DOLT_RETRIES)
        payload = json.loads(raw)
        if payload.get("query_execution_status") != "Success":  # includes a row-limit stop
            raise FetchError(f"dolthub: {payload.get('query_execution_status')}")
        for symbol in symbols:
            # One vendor answer covers several symbols; each symbol's rows are stored unmodified. An empty
            # answer is stored too: no such snapshot exists, which is not a failed download.
            rows = [r for r in payload.get("rows") or [] if r["act_symbol"] == symbol]
            body = json.dumps({"sql_query": query, "rows": rows}).encode()
            self.store.put("dolthub", table, {"symbol": symbol, "date": day}, body, pit_rule=PIT_DOLT, earliest_known=day, latest_known=day, meta={"rows": len(rows)})
        self.log(f"  dolthub {table} {day}: {len(payload.get('rows') or [])} rows for {len(symbols)} symbols")

    # --- Alpaca: per-contract option volume -------------------------------
    def alpaca_options(self, symbols: list[str]) -> None:
        key, secret = self.env.get("ALPACA_API_KEY"), self.env.get("ALPACA_SECRET_KEY")
        if not key or not secret:
            self.errors.append("alpaca: ALPACA_API_KEY and ALPACA_SECRET_KEY are not configured")
            return
        headers = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}
        for pick in plan.DATES:
            for symbol in symbols:
                params = {"symbol": symbol, "as_of": pick.date}
                done = self.store.find("alpaca", "option_bars", params)
                if not done or (done.get("meta") or {}).get("expiry_from") != OPTION_EXPIRY_FROM:
                    self._attempt(f"alpaca options {symbol} {pick.date}", lambda: self._alpaca_options(symbol, pick.date, params, headers))

    def _alpaca_pages(self, url: str, query: dict[str, Any], headers: dict[str, str], field: str) -> Any:
        merged: Any = None
        token = None
        while True:
            payload = json.loads(self._get("alpaca", url, params={**query, **({"page_token": token} if token else {})}, headers=headers))
            part = payload.get(field) or ([] if field == "option_contracts" else {})
            if merged is None:
                merged = part
            elif isinstance(part, list):
                merged.extend(part)
            else:
                for name, rows in part.items():
                    merged.setdefault(name, []).extend(rows)
            token = payload.get("next_page_token")
            if not token:
                return merged

    def _as_of_close(self, symbol: str, day: str) -> float:
        """The close of ``day`` in that day's share basis, which is the basis its option strikes use."""
        from verumtrade.backtest.pit import split_factor_after

        for rec in self.store.records("yfinance", "history"):
            if rec["params"]["symbol"] == symbol:
                frame = pd.read_csv(io.BytesIO(self.store.read(rec))).set_index("Date")
                if day in frame.index:
                    return float(frame.loc[day, "Close"]) * split_factor_after(frame, day)
        raise FetchError(f"alpaca: no stored close for {symbol} on {day}")

    def _alpaca_options(self, symbol: str, day: str, params: dict[str, Any], headers: dict[str, str]) -> None:
        close = self._as_of_close(symbol, day)
        until = (date.fromisoformat(day) + timedelta(days=OPTION_EXPIRY_DAYS)).isoformat()
        start = (date.fromisoformat(day) - timedelta(days=OPTION_HISTORY_DAYS)).isoformat()
        contracts: list[dict[str, Any]] = []
        for status in ("inactive", "active"):
            # Expiries from the start of the history window, so earlier sessions keep their then-front contracts.
            contracts += self._alpaca_pages(ALPACA_TRADING, {
                "underlying_symbols": symbol, "status": status, "expiration_date_gte": start, "expiration_date_lte": until,
                "strike_price_gte": f"{close * (1 - OPTION_STRIKE_BAND):.2f}", "strike_price_lte": f"{close * (1 + OPTION_STRIKE_BAND):.2f}",
                "limit": 10000,
            }, headers, "option_contracts")
        if not contracts:
            raise FetchError(f"alpaca: no option contracts for {symbol} around {day}")
        names = sorted({c["symbol"] for c in contracts})
        bars: dict[str, list[Any]] = {}
        for i in range(0, len(names), OPTION_BAR_BATCH):
            part = self._alpaca_pages(ALPACA_OPTION_BARS, {
                "symbols": ",".join(names[i:i + OPTION_BAR_BATCH]), "timeframe": "1Day", "start": start, "end": day, "limit": 10000,
            }, headers, "bars")
            for name, rows in part.items():
                bars.setdefault(name, []).extend(rows)
        meta = {"contracts": len(contracts), "traded": len(bars), "as_of_close": round(close, 4), "expiry_from": OPTION_EXPIRY_FROM}
        again = "expiries now start at the history window, not the as-of date" if self.store.has("alpaca", "option_bars", params) else None
        for endpoint, body, first in (("option_contracts", {"option_contracts": contracts}, day), ("option_bars", {"bars": bars}, start)):
            replace = again if self.store.has("alpaca", endpoint, params) else None
            self.store.put("alpaca", endpoint, params, json.dumps(body).encode(), pit_rule=PIT_OPTION_BARS,
                           earliest_known=first, latest_known=day, meta=meta, supersede_reason=replace)
        self.log(f"  alpaca options {symbol} {day}: {len(contracts)} contracts, {len(bars)} traded")

    # --- everything -------------------------------------------------------
    def all(self, *, only: set[str] | None = None) -> None:
        core = [t.ticker for t in plan.TICKERS]
        steps: list[tuple[str, Callable[[], None]]] = [
            ("prices", lambda: self.prices([*core, *plan.PRICE_ONLY])),
            ("insider", lambda: self.insider(core)),
            ("twelve_data", lambda: self.twelve_data(core)),
            ("sec", lambda: self.sec(core, list(plan.PEER_FILERS))),
            ("finra", self.finra),
            ("news", lambda: self.news(core)),
            ("short_interest", lambda: self.short_interest(core)),
            ("ratings", lambda: self.ratings(core)),
            ("intraday", lambda: self.intraday(core)),
            ("dolthub", lambda: self.dolthub(core)),
            ("alpaca_options", lambda: self.alpaca_options(core)),
        ]
        for name, step in steps:
            if only and name not in only:
                continue
            self.log(f"[{name}]")
            step()
        self.log(f"store {self.store.content_hash()[:16]}: {len(self.store.records())} records, {len(self.errors)} errors this pass")


def _utc_iso(stamp: int) -> str:
    from datetime import datetime, timezone

    return datetime.fromtimestamp(stamp, tz=timezone.utc).isoformat()
