"""Replay mode: pipeline code runs unmodified, but every byte of data comes from the frozen store.

* ``requests`` traffic is answered in-process from the point-in-time view.
* ``yfinance`` is replaced by a store-backed stand-in.
* Every other route out (sockets, httpx, curl_cffi, urllib, asyncio) is refused unless the host is
  the run's LLM endpoint.
* The clock seen by ``verumtrade`` modules is frozen at the decision time.
* Each access is recorded as hit, empty, unavailable (excluded on purpose), miss or blocked.
"""

from __future__ import annotations

import contextlib
import datetime as _dt
import importlib
import json
import pkgutil
import re
import socket
import sys
import threading
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable
from urllib.parse import parse_qs, urlsplit

import pandas as pd
import requests

from verumtrade.backtest import indicators, plan
from verumtrade.backtest.pit import CacheMiss, DataUnavailable, PointInTime

_REAL_DATETIME, _REAL_DATE = _dt.datetime, _dt.date
LOOPBACK = {"localhost", "127.0.0.1", "::1", "0.0.0.0"}


class ReplayDataError(requests.exceptions.ConnectionError):
    """Raised to pipeline code instead of any live fetch."""


class NetworkBlocked(ReplayDataError):
    pass


# --- access log -----------------------------------------------------------


class AccessLog:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else None
        self.events: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def add(self, status: str, source: str, detail: str = "", **extra: Any) -> None:
        event = {"status": status, "source": source, "detail": detail[:300], **extra}
        with self._lock:
            self.events.append(event)
            if self.path:
                with open(self.path, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps(event, default=str) + "\n")

    def summary(self) -> dict[str, Any]:
        counts = Counter(e["status"] for e in self.events)
        bad = Counter(
            (e["status"], e["source"], e["detail"]) for e in self.events if e["status"] in {"miss", "blocked", "unavailable"}
        )
        return {
            "counts": dict(counts),
            "details": [{"status": s, "source": src, "detail": d, "count": n} for (s, src, d), n in bad.most_common()],
        }


# --- frozen clock ---------------------------------------------------------


def _frozen_classes(instant: _dt.datetime) -> tuple[type, type]:
    class _DateTimeMeta(type):
        def __instancecheck__(cls, obj):
            return isinstance(obj, _REAL_DATETIME)

        def __subclasscheck__(cls, sub):
            return issubclass(sub, _REAL_DATETIME)

        def __getattr__(cls, name):
            return getattr(_REAL_DATETIME, name)

        def __call__(cls, *args, **kwargs):
            return _REAL_DATETIME(*args, **kwargs)

    class FrozenDateTime(metaclass=_DateTimeMeta):
        """Stands in for ``datetime.datetime``; produces ordinary datetime objects."""

        @staticmethod
        def now(tz=None):
            return instant.astimezone(tz) if tz else instant.astimezone().replace(tzinfo=None)

        @staticmethod
        def today():
            return instant.astimezone().replace(tzinfo=None)

        @staticmethod
        def utcnow():
            return instant.astimezone(_dt.timezone.utc).replace(tzinfo=None)

    class _DateMeta(type):
        def __instancecheck__(cls, obj):
            return isinstance(obj, _REAL_DATE)

        def __subclasscheck__(cls, sub):
            return issubclass(sub, _REAL_DATE)

        def __getattr__(cls, name):
            return getattr(_REAL_DATE, name)

        def __call__(cls, *args, **kwargs):
            return _REAL_DATE(*args, **kwargs)

    class FrozenDate(metaclass=_DateMeta):
        @staticmethod
        def today():
            return instant.astimezone(plan_et()).date()

    return FrozenDateTime, FrozenDate


def plan_et():
    from verumtrade.backtest.pit import ET

    return ET


class _FrozenTimestamp:
    """``pandas.Timestamp`` with a frozen now/today; everything else passes through."""

    def __init__(self, instant: _dt.datetime) -> None:
        self._instant = instant

    def __call__(self, *args, **kwargs):
        return pd.Timestamp(*args, **kwargs)

    def now(self, tz=None):
        stamp = pd.Timestamp(self._instant)
        return stamp.tz_convert(tz) if tz else stamp.tz_convert(plan_et()).tz_localize(None)

    today = now

    def __getattr__(self, name):
        return getattr(pd.Timestamp, name)


class _PandasProxy:
    def __init__(self, instant: _dt.datetime) -> None:
        self.Timestamp = _FrozenTimestamp(instant)

    def __getattr__(self, name):
        return getattr(pd, name)


def import_pipeline_modules() -> list[str]:
    """Import every pipeline module so the clock patch reaches names bound at import time."""
    failed = []
    for root in ("agents", "dataflows", "research", "graph", "utils", "execution", "schemas"):
        try:
            package = importlib.import_module(f"verumtrade.{root}")
        except Exception:
            failed.append(root)
            continue
        for info in pkgutil.walk_packages(package.__path__, f"verumtrade.{root}.", onerror=lambda n: failed.append(n)):
            if ".qa_" in info.name:
                continue
            try:
                importlib.import_module(info.name)
            except Exception:
                failed.append(info.name)
    return failed


# --- yfinance stand-in ----------------------------------------------------


def _yf_module(pit: PointInTime, log: AccessLog):
    def guarded(source: str, detail: str, fn: Callable[[], Any]):
        try:
            value = fn()
        except CacheMiss as exc:
            log.add("miss", source, str(exc))
            raise ReplayDataError(f"BACKTEST_CACHE_MISS: {exc}") from None
        except DataUnavailable as exc:
            log.add("unavailable", source, str(exc))
            raise ReplayDataError(f"BACKTEST_UNAVAILABLE: {exc}") from None
        empty = value is None or (hasattr(value, "empty") and value.empty)
        log.add("empty" if empty else "hit", source, detail)
        return value

    def history(symbol: str, start=None, end=None, period=None, interval="1d", auto_adjust=True) -> pd.DataFrame:
        if interval != "1d":
            raise DataUnavailable(f"intraday bars for {symbol}")
        frame = pit.history(symbol, auto_adjust=auto_adjust)
        if start is not None:
            frame = frame[frame.index >= str(start)[:10]]
        if end is not None:
            frame = frame[frame.index < str(end)[:10]]  # yfinance end dates are exclusive
        if start is None and period and period != "max":
            match = re.fullmatch(r"(\d+)(d|wk|mo|y)", str(period))
            if not match:
                raise DataUnavailable(f"period {period}")
            count, unit = int(match[1]), match[2]
            if unit == "d":
                frame = frame.iloc[-count:]
            else:
                offset = {"wk": {"weeks": count}, "mo": {"months": count}, "y": {"years": count}}[unit]
                frame = frame[frame.index >= str(pd.Timestamp(pit.as_of) - pd.DateOffset(**offset))[:10]]
        out = frame.copy()
        out.index = pd.DatetimeIndex(pd.to_datetime(out.index), name="Date")
        return out

    class Ticker:
        def __init__(self, symbol, *_, **__):
            self.ticker = str(symbol).upper()

        def history(self, start=None, end=None, period=None, interval="1d", auto_adjust=True, **_):
            def load():
                frame = history(self.ticker, start, end, period, interval, auto_adjust)
                frame.index = frame.index.tz_localize("America/New_York")
                return frame

            return guarded("yfinance.history", f"{self.ticker} {start}..{end or period}", load)

        @property
        def insider_transactions(self):
            return guarded("yfinance.insider_transactions", self.ticker, lambda: pit.insider_transactions(self.ticker))

        @property
        def upgrades_downgrades(self):
            return guarded("yfinance.upgrades_downgrades", self.ticker, lambda: pit.rating_actions(self.ticker))

        def __getattr__(self, name):
            statement = _STATEMENTS.get(name)
            if statement:
                kind, freq = statement
                return guarded(f"yfinance.{name}", self.ticker, lambda: pit.statement(self.ticker, kind, freq))
            if name.startswith("_"):
                raise AttributeError(name)

            def refuse():
                raise DataUnavailable(f"{name}: current snapshot only")

            return guarded(f"yfinance.{name}", self.ticker, refuse)

    def download(tickers, start=None, end=None, period=None, interval="1d", auto_adjust=True, **_):
        symbol = tickers if isinstance(tickers, str) else list(tickers)[0]
        frame = guarded("yfinance.download", f"{symbol} {start}..{end or period}", lambda: history(symbol, start, end, period, interval, auto_adjust))
        return frame[["Open", "High", "Low", "Close", "Volume"]]

    return Ticker, download


_STATEMENTS = {
    "quarterly_income_stmt": ("income_statement", "quarterly"), "income_stmt": ("income_statement", "annual"),
    "quarterly_balance_sheet": ("balance_sheet", "quarterly"), "balance_sheet": ("balance_sheet", "annual"),
    "quarterly_cashflow": ("cashflow", "quarterly"), "cashflow": ("cashflow", "annual"),
}


# --- requests router ------------------------------------------------------


class Router:
    """Answers the vendor HTTP calls the pipeline makes, from the point-in-time view."""

    def __init__(self, pit: PointInTime, log: AccessLog) -> None:
        self.pit, self.log = pit, log
        self.routes: dict[str, Callable[[str, dict[str, str]], tuple[int, Any]]] = {
            "api.twelvedata.com": self._twelve_data,
            "finnhub.io": self._finnhub,
            "api.finnhub.io": self._finnhub,
            "www.alphavantage.co": self._alpha_vantage,
            "data.sec.gov": self._sec_data,
            "www.sec.gov": self._sec_www,
            "cdn.finra.org": self._finra,
            "api.finra.org": self._finra_api,
        }
        # Live sources whose answers cannot be reconstructed for a past date.
        self.unavailable = {
            "efts.sec.gov": "EDGAR full-text search",
            "finance.yahoo.com": "Yahoo earnings calendar page",
            "query1.finance.yahoo.com": "Yahoo API",
            "query2.finance.yahoo.com": "Yahoo API",
            "data.alpaca.markets": "Alpaca market data",
            "paper-api.alpaca.markets": "broker account",
            "api.alpaca.markets": "broker account",
            # Point-in-time news/social vendors whose replies are not in the frozen store.
            "api.gdeltproject.org": "GDELT DOC API (not in the frozen store)",
            "arctic-shift.photon-reddit.com": "Arctic Shift Reddit archive (not in the frozen store)",
            "api.bsky.app": "Bluesky search (not in the frozen store)",
            "public.api.bsky.app": "Bluesky search (not in the frozen store)",
            "bsky.social": "Bluesky PDS (not in the frozen store)",
        }

    def send(self, request: requests.PreparedRequest) -> requests.Response:
        parts = urlsplit(request.url or "")
        host = (parts.hostname or "").lower()
        params = {k: v[-1] for k, v in parse_qs(parts.query).items()}
        shown = {k: v for k, v in params.items() if k.lower() not in {"apikey", "token", "api_key"}}
        source = f"{host}{parts.path}" if host != "www.sec.gov" else f"{host}/..."
        label = f"{parts.path.rsplit('/', 1)[-1]} {json.dumps(shown, sort_keys=True)}"
        if host in self.unavailable:
            self.log.add("unavailable", host, self.unavailable[host])
            raise ReplayDataError(f"BACKTEST_UNAVAILABLE: {self.unavailable[host]} has no point-in-time history")
        handler = self.routes.get(host)
        if handler is None:
            self.log.add("blocked", host, "requests")
            raise NetworkBlocked(f"BACKTEST_NETWORK_BLOCKED: {host}")
        try:
            if request.method == "POST":
                params = {**params, "_body": request.body}
            status, payload = handler(parts.path, params)
        except CacheMiss as exc:
            self.log.add("miss", source, str(exc))
            raise ReplayDataError(f"BACKTEST_CACHE_MISS: {exc}") from None
        except DataUnavailable as exc:
            self.log.add("unavailable", source, str(exc))
            raise ReplayDataError(f"BACKTEST_UNAVAILABLE: {exc}") from None
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.log.add("hit" if status == 200 and payload not in ([], b"") else "empty", source, label)
        response = requests.Response()
        response.status_code, response._content, response.url, response.request = status, body, request.url, request
        response.encoding = "utf-8"
        response.headers["Content-Type"] = "text/plain" if isinstance(payload, bytes) else "application/json"
        return response

    def _twelve_data(self, path: str, p: dict[str, str]) -> tuple[int, Any]:
        endpoint = path.strip("/")
        if p.get("interval", "1day") != "1day":
            raise DataUnavailable("intraday Twelve Data bars")
        symbol = p["symbol"].upper()
        if endpoint == "time_series":
            frame = self.pit.second_vendor_bars(symbol)
            fields = ["open", "high", "low", "close", "volume"]
        elif endpoint in indicators.ENDPOINTS:
            bars, _ = self.pit.indicator_bars(symbol)
            frame = indicators.compute(endpoint, bars, p).dropna()
            fields = list(frame.columns)
        else:
            raise CacheMiss(f"twelve_data endpoint {endpoint}")
        if p.get("start_date"):
            frame = frame[frame.index >= p["start_date"][:10]]
        if p.get("end_date"):
            frame = frame[frame.index < p["end_date"][:10]]  # the live API excludes a date-only end_date
        frame = frame.iloc[-int(p.get("outputsize", 30)):]
        if p.get("order", "DESC").upper() != "ASC":
            frame = frame.iloc[::-1]
        values = [{"datetime": day, **{f: f"{float(row[f]):.5f}" for f in fields}} for day, row in frame.iterrows()]
        return 200, {"meta": {"symbol": symbol, "interval": "1day"}, "values": values, "status": "ok"}

    def _finnhub(self, path: str, p: dict[str, str]) -> tuple[int, Any]:
        endpoint = path.split("/api/v1/")[-1].strip("/")
        if endpoint == "company-news":
            return 200, self.pit.news(p["symbol"], p["from"], p["to"])
        if endpoint == "quote":
            return 200, self.pit.quote(p["symbol"])
        if endpoint == "calendar/earnings":
            return 200, {"earningsCalendar": self.pit.earnings_calendar(p["from"], p["to"], p.get("symbol", ""))}
        if endpoint == "news":
            raise DataUnavailable("Finnhub general news: current headlines only")
        if endpoint == "news-sentiment":
            raise DataUnavailable("Finnhub news sentiment: current snapshot only")
        raise CacheMiss(f"finnhub endpoint {endpoint}")

    def _alpha_vantage(self, path: str, p: dict[str, str]) -> tuple[int, Any]:
        if p.get("function") == "OVERVIEW":
            return 200, self.pit.overview(p["symbol"])
        raise DataUnavailable(f"Alpha Vantage {p.get('function')}: not stored (25 calls a day)")

    def _sec_data(self, path: str, p: dict[str, str]) -> tuple[int, Any]:
        if match := re.fullmatch(r"/submissions/CIK(\d{10})\.json", path):
            return 200, self.pit.submissions(match[1])
        if match := re.fullmatch(r"/api/xbrl/companyfacts/CIK(\d{10})\.json", path):
            return 200, self.pit.companyfacts(match[1])
        raise CacheMiss(f"SEC data path {path}")

    def _sec_www(self, path: str, p: dict[str, str]) -> tuple[int, Any]:
        if path == "/files/company_tickers.json":
            return 200, self.pit.tickers
        if match := re.fullmatch(r"/Archives/edgar/data/(\d+)/(\d{18})/([^/]+)", path):
            return 200, self.pit.filing_document(match[1].zfill(10), match[2], match[3])
        raise CacheMiss(f"SEC path {path}")

    def _finra_api(self, path: str, p: dict[str, Any]) -> tuple[int, Any]:
        if not path.endswith("/otcMarket/name/weeklySummary"):
            raise CacheMiss(f"FINRA API path {path}")
        body = json.loads(p.get("_body") or b"{}")
        equal = {f["fieldName"]: f["fieldValue"] for f in body.get("compareFilters", []) if f.get("compareType") == "EQUAL"}
        if body.get("sortFields") and not {"weekStartDate", "tierIdentifier"} <= set(equal):
            return 400, {"statusCode": 400, "message": "Sorting is allowed only if all partitions keys are specified"}  # as the live API does
        rows = self.pit.weekly_off_exchange(equal.get("issueSymbolIdentifier", ""))
        rows = [r for r in rows if all(str(r.get(k)) == str(v) for k, v in equal.items())]
        return 200, rows[: int(body.get("limit", 1000))]

    def _finra(self, path: str, p: dict[str, str]) -> tuple[int, Any]:
        match = re.search(r"CNMSshvol(\d{4})(\d{2})(\d{2})\.txt$", path)
        if not match:
            return 404, b""  # the alternative file names do not exist live either
        body = self.pit.finra_file("-".join(match.groups()))
        return (200, body) if body is not None else (404, b"")


# --- context --------------------------------------------------------------


class _Patches:
    def __init__(self) -> None:
        self._undo: list[tuple[Any, str, Any]] = []

    def set(self, obj: Any, name: str, value: Any) -> None:
        self._undo.append((obj, name, getattr(obj, name)))
        setattr(obj, name, value)

    def undo(self) -> None:
        while self._undo:
            obj, name, value = self._undo.pop()
            setattr(obj, name, value)


def _host_text(host: Any) -> str:
    return host.decode("ascii", "replace") if isinstance(host, bytes) else str(host or "")


def install_network_guard(patches: _Patches, log: AccessLog, allowed_hosts: Iterable[str]) -> None:
    allowed = {h.lower() for h in allowed_hosts}
    resolved: set[str] = set()

    def check(host: Any, layer: str) -> None:
        name = _host_text(host).lower()
        if name in allowed or name in LOOPBACK or name in resolved or not name:
            return
        log.add("blocked", name, layer)
        raise NetworkBlocked(f"BACKTEST_NETWORK_BLOCKED: {name}")

    real_getaddrinfo = socket.getaddrinfo

    def getaddrinfo(host, *args, **kwargs):
        check(host, "dns")
        result = real_getaddrinfo(host, *args, **kwargs)
        resolved.update(str(item[4][0]).lower() for item in result)
        return result

    patches.set(socket, "getaddrinfo", getaddrinfo)
    for name in ("gethostbyname", "gethostbyname_ex"):
        real = getattr(socket, name)
        patches.set(socket, name, lambda host, _real=real: (check(host, "dns"), _real(host))[1])

    for name in ("connect", "connect_ex"):
        real_connect = getattr(socket.socket, name)

        def connect(self, address, _real=real_connect):
            if isinstance(address, tuple):
                check(address[0], "socket")
            return _real(self, address)

        patches.set(socket.socket, name, connect)

    import asyncio.base_events

    real_create = asyncio.base_events.BaseEventLoop.create_connection

    async def create_connection(self, protocol_factory, host=None, port=None, **kwargs):
        if host is not None:
            check(host, "asyncio")
        return await real_create(self, protocol_factory, host, port, **kwargs)

    patches.set(asyncio.base_events.BaseEventLoop, "create_connection", create_connection)

    with contextlib.suppress(ImportError):
        import httpx

        real_sync, real_async = httpx.HTTPTransport.handle_request, httpx.AsyncHTTPTransport.handle_async_request

        def handle_request(self, request):
            check(request.url.host, "httpx")
            return real_sync(self, request)

        async def handle_async_request(self, request):
            check(request.url.host, "httpx")
            return await real_async(self, request)

        patches.set(httpx.HTTPTransport, "handle_request", handle_request)
        patches.set(httpx.AsyncHTTPTransport, "handle_async_request", handle_async_request)

    with contextlib.suppress(ImportError):
        # libcurl opens its own sockets, invisible to the Python-level guard.
        import curl_cffi.requests as curl

        def refuse(self, method, url, *args, **kwargs):
            check(urlsplit(str(url)).hostname or "curl", "curl_cffi")
            raise NetworkBlocked("BACKTEST_NETWORK_BLOCKED: curl_cffi")

        async def refuse_async(self, method, url, *args, **kwargs):
            refuse(self, method, url)

        patches.set(curl.Session, "request", refuse)
        patches.set(curl.AsyncSession, "request", refuse_async)


@contextlib.contextmanager
def replay(
    pit: PointInTime,
    *,
    log: AccessLog,
    work_dir: str | Path,
    allowed_hosts: Iterable[str] = (),
    import_all: bool = True,
):
    """Run pipeline code against ``pit`` with the network blocked and the clock frozen."""
    if not pit.is_session():
        raise ValueError(f"{pit.as_of} is not a trading session")
    import yfinance

    if import_all:
        failed = import_pipeline_modules()
        if failed:
            log.add("note", "imports", f"modules not imported: {failed}")
    patches = _Patches()
    try:
        router = Router(pit, log)
        patches.set(requests.adapters.HTTPAdapter, "send", lambda self, request, **kw: router.send(request))
        ticker, download = _yf_module(pit, log)
        patches.set(yfinance, "Ticker", ticker)
        patches.set(yfinance, "download", download)
        install_network_guard(patches, log, allowed_hosts)
        _patch_pipeline(patches, pit, Path(work_dir), log)
        _patch_dated_sources(patches, pit, log)
        _freeze_clock(patches, pit.cutoff)
        yield log
    finally:
        # A module first imported mid-run binds the real clock; report it rather than trust it.
        late = sorted(n for n, m in _clock_modules() if _holds_real_clock(m))
        if import_all and late:
            log.add("clock_gap", "imports", f"modules imported after the clock was frozen: {late}")
        patches.undo()


def _clock_modules() -> list[tuple[str, Any]]:
    return [
        (n, m) for n, m in list(sys.modules.items())
        if m is not None and n.startswith("verumtrade.") and not n.startswith("verumtrade.backtest")
    ]


def _holds_real_clock(module: Any) -> bool:
    return any(v is _REAL_DATETIME or v is _REAL_DATE for v in list(vars(module).values()))


def _freeze_clock(patches: _Patches, instant: _dt.datetime) -> None:
    frozen_dt, frozen_date = _frozen_classes(instant)
    pandas_proxy = _PandasProxy(instant)
    for name, module in _clock_modules():
        for attr, value in list(vars(module).items()):
            if value is _REAL_DATETIME:
                patches.set(module, attr, frozen_dt)
            elif value is _REAL_DATE:
                patches.set(module, attr, frozen_date)
            elif value is pd and name.startswith("verumtrade.dataflows"):
                patches.set(module, attr, pandas_proxy)


def _patch_pipeline(patches: _Patches, pit: PointInTime, work_dir: Path, log: AccessLog) -> None:
    from verumtrade.agents.discovery.intelligence import market_context_snapshot as snapshot
    from verumtrade.agents.discovery.intelligence import pipeline_cache
    from verumtrade.dataflows import estimate_revisions_db, interface
    from verumtrade.research import revision, sec_client

    # No live, local-file or model-written fallbacks: a miss must stay a miss.
    vendors = {
        method: {v: impl for v, impl in impls.items() if v not in {"local", "openai", "alpaca"}}
        for method, impls in interface.VENDOR_METHODS.items()
    }
    patches.set(interface, "VENDOR_METHODS", vendors)
    # Process-wide caches would leak data between runs sharing a process.
    patches.set(pipeline_cache, "_MEMO", {})
    patches.set(sec_client, "_default_client", None)
    patches.set(revision, "_store", None)
    with contextlib.suppress(ImportError, AttributeError):
        from verumtrade.agents.utils.market_data import sec_research_tools

        patches.set(sec_research_tools, "_store", None)

    real_init = estimate_revisions_db.EstimateRevisionsDB.__init__

    def isolated_init(self, db_path=None):
        real_init(self, db_path or str(work_dir / "estimate_revisions.db"))

    real_observations = estimate_revisions_db.EstimateRevisionsDB.observations_as_of

    def observations_as_of(self, ticker, as_of):
        """Add the snapshots a live collector would have recorded by then to the run's private store."""
        try:
            rows = pit.consensus(ticker)
        except CacheMiss as exc:
            log.add("miss", "dolthub.consensus", str(exc))
            raise ReplayDataError(f"BACKTEST_CACHE_MISS: {exc}") from None
        except DataUnavailable as exc:
            log.add("unavailable", "dolthub.consensus", str(exc))
            rows = []
        else:
            log.add("hit" if rows else "empty", "dolthub.consensus", str(ticker))
        for row in rows:
            self.store_observation(row)
        return real_observations(self, ticker, as_of)

    patches.set(estimate_revisions_db.EstimateRevisionsDB, "__init__", isolated_init)
    patches.set(estimate_revisions_db.EstimateRevisionsDB, "observations_as_of", observations_as_of)
    # The live code turns a failed fetch into zero counts and a "low" label, which would be a false fact.
    patches.set(
        snapshot.PreStage0IntelligenceBuilder, "_earnings_intensity",
        lambda self, trade_date: {"daily_counts_next_5d": {}, "avg_daily_count": None, "intensity_label": None},
    )


def _patch_dated_sources(patches: _Patches, pit: PointInTime, log: AccessLog) -> None:
    """Sources the live tools read as current snapshots, served here from dated history instead."""
    from verumtrade.agents.utils.market_data import options_flow_tools, short_interest_tools, vwap_tools

    def serve(source: str, symbol: str, fn: Callable[[], Any]) -> Any:
        """None when the source has nothing for this date; a miss is recorded and stays a failure."""
        try:
            value = fn()
        except CacheMiss as exc:
            log.add("miss", source, str(exc))
            raise ReplayDataError(f"BACKTEST_CACHE_MISS: {exc}") from None
        except DataUnavailable as exc:
            log.add("unavailable", source, str(exc))
            return None
        log.add("hit", source, symbol)
        return value

    def short_data(symbol: str) -> dict[str, Any] | None:
        def load():
            row = pit.short_interest(symbol)
            base, _ = pit.public_float(symbol)
            prior, volume = row["prior_month"] or 0, row["avg_volume"]
            return {
                "shares_short": row["shares_short"], "shares_short_prior": prior,
                "short_change_pct": (row["shares_short"] / prior - 1) * 100 if prior else 0,
                "short_ratio": row["shares_short"] / volume if volume else 0,
                "short_pct_float": row["shares_short"] / base * 100, "shares_outstanding": round(pit.shares_outstanding(symbol) or 0),
                "float_shares": round(base), "avg_volume": volume,
            }

        return serve("finra.short_interest", symbol, load)

    class BarsClient:
        """Alpaca client over stored bars; answers with alpaca-py's own BarSet, as live."""

        def get_stock_bars(self, request):
            from alpaca.data.models import BarSet

            symbol = request.symbol_or_symbols
            symbol = (symbol if isinstance(symbol, str) else symbol[0]).upper()
            start, end = str(request.start)[:10], str(request.end)[:10]
            daily = str(request.timeframe).lower().endswith("day")

            def load():
                if daily:
                    frame = pit.daily_vwap(symbol)
                else:
                    frame = pit.intraday(symbol).assign(vwap=None)  # this vendor has no per-bar VWAP
                return frame[(frame.index.str[:10] >= start) & (frame.index.str[:10] <= end)]

            frame = serve("intraday_bars", f"{symbol} {'day' if daily else 'minute'}", load)
            bars = [] if frame is None else [
                {
                    "t": pd.Timestamp(stamp).tz_localize(plan_et()).isoformat(), "o": row.open, "h": row.high, "l": row.low,
                    "c": row.close, "v": row.volume, "n": None, "vw": row.vwap,
                }
                for stamp, row in zip(frame.index, frame.itertuples())
            ]
            return BarSet({symbol: bars} if bars else {})

    def options_text(symbol: str, curr_date: str, today=None) -> str:
        summary = serve("dolthub.option_chain", symbol, lambda: pit.option_summary(symbol))
        activity = serve("alpaca.option_bars", symbol, lambda: pit.option_activity(symbol))
        if summary is None and activity is None:
            return (
                f"Options data unavailable for {symbol} as of {curr_date}: only a current options chain exists, so "
                "options positioning is unknown for this date."
            )
        out = [f"## Options Snapshot: {symbol} ({curr_date})", ""]
        if summary is not None:
            lines = [
                f"| {e['expiration']} | {e['days']} | {e['strike']:g} | {_show(e['atm_iv_pct'], '%')} | {_show(e['implied_move_pct'], '%')} | {_show(e['skew_pts'], '')} |"
                for e in summary["expiries"]
            ]
            out += [
                "### Pricing",
                f"End-of-day chain of {summary['snapshot']} (the latest published by {curr_date}); stock close that day ${summary['spot']:.2f}.", "",
                "| Expiry | Days | ATM strike | ATM IV | Implied move (straddle) | 25-delta put minus call IV (pts) |", "|---|---|---|---|---|---|", *lines, "",
            ]
        else:
            out += ["Option pricing (IV, implied move, skew) is NOT available for this date.", ""]
        if activity is not None:
            out += _activity_lines(activity)
        else:
            out += ["Option volume, put/call ratios and unusual activity are NOT available for this date; treat options flow as unknown.", ""]
        out.append("Open interest and trade direction (buyer- vs seller-initiated) are NOT available for this date; "
                   "do not infer whether positions were opened or closed, or whether flow was bought or sold.")
        return "\n".join(out)

    patches.set(short_interest_tools, "_get_yahoo_short_data", short_data)
    patches.set(vwap_tools, "_get_alpaca_client", BarsClient)
    # Stored bars are scaled to official consolidated volume, so they are reported as SIP.
    patches.set(vwap_tools, "_resolve_stock_feed", lambda: "sip")
    # A frozen clock would make the tool think the live chain is current; this hook answers instead of the chain.
    patches.set(options_flow_tools, "_historical_chain_unavailable", options_text)


def _activity_lines(a: dict[str, Any]) -> list[str]:
    scope = f"standard contracts expiring before {a['expiry_cutoff']}" if a["expiry_cutoff"] else "standard contracts"

    def row(r: dict[str, Any]) -> str:
        if r["avg_volume"] is None:
            avg, ratio = "n/a", "new contract"
        else:
            avg, ratio = f"{r['avg_volume']:,.0f}", f"{r['volume'] / max(r['avg_volume'], 1):.1f}x"
        return f"| {r['type']} | {r['strike']:g} | {r['expiry']} | {r['days']} | {r['volume']:,} | {avg} | {ratio} | ${r['notional']:,} |"

    head = ["| Type | Strike | Expiry | Days left | Volume | Avg (prior sessions) | vs avg | Premium traded |", "|---|---|---|---|---|---|---|---|"]
    expiries = ", ".join(f"{e} ({v:,})" for e, v in a["top_expiries"]) or "none"
    out = [
        f"### Volume on {a['day']} (Alpaca daily bars; {scope} within 60 days and +/-30% of spot)",
        f"- Call volume: {a['call_volume']:,} contracts (prior {a['sessions_averaged']}-session average {a['call_avg_volume']:,}); premium ${a['call_notional']:,}",
        f"- Put volume: {a['put_volume']:,} contracts (prior average {a['put_avg_volume']:,}); premium ${a['put_notional']:,}",
        f"- Put/Call volume ratio: {_show(a['put_call_ratio'], '')}",
        f"- Contracts traded: {a['contracts_traded']} of {a['contracts_listed']} listed in range ({a['new_contracts_traded']} too new for an average)",
        "- Averages count, for each earlier session, the contracts that were within 60 days of expiry that session.",
        f"- Busiest expiries: {expiries}", "",
        "Largest by premium traded:", *head, *[row(r) for r in a["top"]], "",
    ]
    if a["unusual"]:
        shown = f"top {len(a['unusual'])} of {a['unusual_count']} by premium" if a["unusual_count"] > len(a["unusual"]) else f"{a['unusual_count']}"
        out += [f"Unusual volume (at least 500 contracts, 3x the contract's own average, more than 2 days to expiry; {shown}):", *head, *[row(r) for r in a["unusual"]], ""]
    else:
        out += ["No contract with more than 2 days to expiry traded at least 500 contracts and 3x its own average.", ""]
    return out


def _show(value: float | None, unit: str) -> str:
    return "n/a" if value is None else f"{value:g}{unit}"
