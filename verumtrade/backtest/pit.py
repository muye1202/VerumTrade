"""Point-in-time views over the frozen store: nothing dated after the decision time leaves here."""

from __future__ import annotations

import io
import json
from datetime import date, datetime, time, timedelta, timezone
from functools import cached_property
from typing import Any, Iterable
from zoneinfo import ZoneInfo

import pandas as pd

from verumtrade.backtest import plan
from verumtrade.backtest.store import FrozenStore

ET = ZoneInfo("America/New_York")
INSIDER_LAG_DAYS = 4
EARNINGS_CADENCE_DAYS = (70, 120)  # a scheduled report follows an earlier one by about a quarter
EARNINGS_KNOWN_AHEAD_DAYS = 21  # issuers normally announce a report date two to four weeks ahead
SHORT_INTEREST_LAG_SESSIONS = 8  # FINRA publishes on about the seventh business day after settlement
DOLT_MAX_AGE_DAYS = 14
ESTIMATE_PERIODS = {
    "Current Quarter": "current_quarter", "Next Quarter": "next_quarter",
    "Current Year": "current_fiscal_year", "Next Year": "next_fiscal_year",
}
NEWS_RESPONSE_CAP = 250  # the live vendor returns at most about this many, newest first


class CacheMiss(LookupError):
    """The data exists for live runs but was never downloaded into the store."""


class DataUnavailable(LookupError):
    """Excluded on purpose: only a current snapshot exists, or it postdates the decision time."""


def load_history(store: FrozenStore, symbol: str) -> pd.DataFrame:
    """Raw stored daily bars (split-adjusted as of the download), indexed by ISO date string."""
    rec = _history_record(store, symbol)
    frame = pd.read_csv(io.BytesIO(store.read(rec)), dtype={"Date": str}).set_index("Date")
    return frame[frame["Close"].notna()]


def _history_record(store: FrozenStore, symbol: str) -> dict[str, Any]:
    matches = [r for r in store.records("yfinance", "history") if r["params"]["symbol"] == symbol.upper()]
    if not matches:
        raise CacheMiss(f"price history for {symbol.upper()}")
    return max(matches, key=lambda r: r["params"]["end_inclusive"])


def _num(value: Any) -> float | None:
    return None if value in (None, "") else float(value)


def session_dates(store: FrozenStore) -> list[str]:
    return list(load_history(store, "SPY").index)


def split_factor_after(frame: pd.DataFrame, as_of: str) -> float:
    """Product of split ratios taking effect after ``as_of``; undoes their back-adjustment."""
    if "Stock Splits" not in frame:
        return 1.0
    later = frame.loc[frame.index > as_of, "Stock Splits"]
    factor = 1.0
    for value in later[later > 0]:
        factor *= float(value)
    return factor


def as_of_basis(frame: pd.DataFrame, as_of: str) -> pd.DataFrame:
    """All rows (including later ones) restated in the share basis in force on ``as_of``.

    Used by scoring, where future bars must be comparable with levels the agents wrote. Agent-facing
    code must use :func:`as_of_frame`, which also removes later rows.
    """
    factor = split_factor_after(frame, as_of)
    out = frame.copy()
    for col in ("Open", "High", "Low", "Close", "Dividends"):
        if col in out:
            out[col] = out[col].astype(float) * factor
    if "Volume" in out:
        out["Volume"] = out["Volume"].astype(float) / factor
    return out


def as_of_frame(frame: pd.DataFrame, as_of: str, *, inclusive: bool = True, auto_adjust: bool = True) -> pd.DataFrame:
    """What the vendor would have returned on ``as_of``: later rows, splits and dividends absent."""
    out = as_of_basis(frame, as_of)
    out = out[out.index <= as_of] if inclusive else out[out.index < as_of]
    cols = [c for c in ("Open", "High", "Low", "Close", "Volume", "Dividends", "Stock Splits") if c in out]
    out = out[cols].copy()
    if auto_adjust and "Dividends" in out and not out.empty:
        close, dividends = out["Close"].to_numpy(dtype=float), out["Dividends"].to_numpy(dtype=float)
        factors = [1.0] * len(out)
        running = 1.0
        for i in range(len(out) - 1, 0, -1):
            factors[i] = running
            if dividends[i] > 0 and close[i - 1] > 0:
                running *= 1.0 - dividends[i] / close[i - 1]
        factors[0] = running
        for col in ("Open", "High", "Low", "Close"):
            out[col] = out[col] * factors
    return out


def repair_volume(session: pd.DataFrame, official: float | None) -> pd.DataFrame:
    """Undo vendor minutes that carry a running total, then match the session's official volume.

    Only bars of the same, already closed session are used, so nothing later leaks in.
    """
    out = session.copy()
    local = out["volume"].rolling(31, center=True, min_periods=10).median()
    wrong = out["volume"] > VOLUME_SPIKE * local
    wrong.iloc[:5] = wrong.iloc[-5:] = False  # auctions
    out["volume"] = out["volume"].where(~wrong, local)
    if official and official > 0 and out["volume"].sum() > 0:
        out["volume"] *= official / out["volume"].sum()
    return out


VOLUME_SPIKE = 15  # times the local median minute
OPTION_AVERAGE_SESSIONS = 20  # prior sessions in each contract's own average
OPTION_UNUSUAL_MIN = 500  # contracts traded on the day
OPTION_EXPIRY_HORIZON_DAYS = 60  # expiries counted for each session, as fetched
OPTION_MIN_HISTORY = 5  # sessions of a contract's own history needed for an average
OPTION_EXPIRY_RAMP_DAYS = 2  # volume always rises into expiry, so these are never called unusual
OPTION_UNUSUAL_RATIO = 3.0  # times the contract's own average


class PointInTime:
    """One as-of date's view. Every accessor raises CacheMiss/DataUnavailable rather than guess."""

    def __init__(self, store: FrozenStore, as_of: str, decision_time_et: str = plan.DECISION_TIME_ET) -> None:
        self.store = store
        self.as_of = date.fromisoformat(as_of).isoformat()
        hour, minute = (int(x) for x in decision_time_et.split(":"))
        self.cutoff = datetime.combine(date.fromisoformat(self.as_of), time(hour, minute), tzinfo=ET).astimezone(timezone.utc)
        self._frames: dict[str, pd.DataFrame] = {}
        self._json: dict[str, Any] = {}

    # --- prices -----------------------------------------------------------
    def raw_history(self, symbol: str) -> pd.DataFrame:
        key = symbol.upper()
        if key not in self._frames:
            self._frames[key] = load_history(self.store, key)
        return self._frames[key]

    def history(self, symbol: str, *, auto_adjust: bool = True) -> pd.DataFrame:
        return as_of_frame(
            self.raw_history(symbol), self.as_of,
            inclusive=symbol.upper() not in plan.NON_EQUITY, auto_adjust=auto_adjust,
        )

    def is_session(self) -> bool:
        return self.as_of in self.raw_history("SPY").index

    def quote(self, symbol: str) -> dict[str, float]:
        """End-of-day quote as of the decision time: the as-of session's official close."""
        frame = self.history(symbol, auto_adjust=False)
        if frame.empty or frame.index[-1] != self.as_of:
            raise DataUnavailable(f"no {symbol} session on {self.as_of}")
        row = frame.iloc[-1]
        closed = datetime.combine(date.fromisoformat(self.as_of), time(16, 0), tzinfo=ET)
        return {
            "c": round(float(row["Close"]), 4), "h": round(float(row["High"]), 4), "l": round(float(row["Low"]), 4),
            "o": round(float(row["Open"]), 4), "pc": round(float(frame["Close"].iloc[-2]), 4) if len(frame) > 1 else 0.0,
            "t": int(closed.timestamp()),
        }

    def second_vendor_bars(self, symbol: str) -> pd.DataFrame:
        """Twelve Data daily bars (independent of yfinance), rescaled to the as-of share basis."""
        matches = [r for r in self.store.records("twelve_data", "time_series") if r["params"]["symbol"] == symbol.upper()]
        if not matches:
            raise CacheMiss(f"twelve_data series for {symbol.upper()}")
        payload = json.loads(self.store.read(matches[-1]))
        frame = pd.DataFrame(payload["values"])
        frame.index = frame["datetime"].astype(str).str[:10]
        frame = frame[["open", "high", "low", "close", "volume"]].astype(float)
        factor = split_factor_after(self.raw_history(symbol), self.as_of)
        frame[["open", "high", "low", "close"]] *= factor
        frame["volume"] /= factor
        return frame[frame.index <= self.as_of]

    def indicator_bars(self, symbol: str) -> tuple[pd.DataFrame, str]:
        """Split-adjusted, not dividend-adjusted bars for indicators (Twelve Data's convention)."""
        try:
            return self.second_vendor_bars(symbol), "twelve_data"
        except CacheMiss:
            frame = self.history(symbol, auto_adjust=False).rename(columns=str.lower)
            return frame[["open", "high", "low", "close", "volume"]], "yfinance_derived"

    # --- news -------------------------------------------------------------
    def news(self, symbol: str, start: str, end: str) -> list[dict[str, Any]]:
        records = [r for r in self.store.records("finnhub", "company_news") if r["params"]["symbol"] == symbol.upper()]
        if not records:
            raise CacheMiss(f"company news for {symbol.upper()}")
        if min(r["params"]["from"] for r in records) > start:
            raise CacheMiss(f"company news for {symbol.upper()} before {min(r['params']['from'] for r in records)}")
        lo = datetime.fromisoformat(start).replace(tzinfo=timezone.utc).timestamp()
        hi = min(
            (datetime.fromisoformat(end) + timedelta(days=1)).replace(tzinfo=timezone.utc).timestamp(),
            self.cutoff.timestamp() + 1,
        )
        seen: dict[Any, dict[str, Any]] = {}
        for rec in records:
            if rec["params"]["to"] < start or rec["params"]["from"] > end:
                continue
            for item in json.loads(self.store.read(rec)):
                stamp = int(item.get("datetime") or 0)
                if lo <= stamp < hi:
                    seen[item.get("id") or (item.get("headline"), stamp)] = item
        return sorted(seen.values(), key=lambda i: -int(i["datetime"]))[:NEWS_RESPONSE_CAP]

    # --- SEC --------------------------------------------------------------
    @cached_property
    def tickers(self) -> dict[str, Any]:
        raw = self.store.get_json("sec", "company_tickers", {})
        if raw is None:
            raise CacheMiss("SEC ticker map")
        return raw

    def cik(self, ticker: str) -> str:
        for row in self.tickers.values():
            if str(row["ticker"]).upper() == ticker.upper():
                return str(row["cik_str"]).zfill(10)
        raise CacheMiss(f"SEC CIK for {ticker}")

    def _accepted(self, stamp: str | None, filed: str | None) -> datetime | None:
        if stamp:
            return datetime.fromisoformat(stamp.replace("Z", "+00:00")).astimezone(timezone.utc)
        if filed:
            # No acceptance time: assume the latest possible moment of the filing date.
            return datetime.combine(date.fromisoformat(filed), time(23, 59), tzinfo=ET).astimezone(timezone.utc)
        return None

    def submissions(self, cik: str) -> dict[str, Any]:
        key = f"sub:{cik}"
        if key in self._json:
            return self._json[key]
        raw = self.store.get_json("sec", "submissions", {"cik": cik})
        if raw is None:
            raise CacheMiss(f"SEC submissions for CIK {cik}")
        recent = raw["filings"]["recent"]
        keep = [
            i for i in range(len(recent["accessionNumber"]))
            if (when := self._accepted(recent["acceptanceDateTime"][i], recent["filingDate"][i])) and when <= self.cutoff
        ]
        filtered = {col: [vals[i] for i in keep] for col, vals in recent.items() if isinstance(vals, list) and len(vals) == len(recent["accessionNumber"])}
        out = {**raw, "filings": {"recent": filtered, "files": []}}
        self._json[key] = out
        return out

    def filing_document(self, cik: str, accession_nodash: str, name: str) -> bytes:
        subs = self.store.get_json("sec", "submissions", {"cik": cik})
        if subs is None:
            raise CacheMiss(f"SEC submissions for CIK {cik}")
        recent = subs["filings"]["recent"]
        for i, accession in enumerate(recent["accessionNumber"]):
            if accession.replace("-", "") != accession_nodash:
                continue
            when = self._accepted(recent["acceptanceDateTime"][i], recent["filingDate"][i])
            if when is None or when > self.cutoff:
                raise DataUnavailable(f"filing {accession} was accepted after the decision time")
            body = self.store.get("sec", "document", {"cik": cik, "accession": accession, "name": name})
            if body is None:
                raise CacheMiss(f"SEC document {accession}/{name}")
            return body
        raise CacheMiss(f"SEC filing {accession_nodash} for CIK {cik}")

    def companyfacts(self, cik: str) -> dict[str, Any]:
        key = f"facts:{cik}"
        if key in self._json:
            return self._json[key]
        raw = self.store.get_json("sec", "companyfacts", {"cik": cik})
        if raw is None:
            raise CacheMiss(f"SEC company facts for CIK {cik}")
        facts: dict[str, Any] = {}
        for taxonomy, concepts in (raw.get("facts") or {}).items():
            for concept, node in concepts.items():
                units = {}
                for unit, entries in (node.get("units") or {}).items():
                    kept = [e for e in entries if str(e.get("filed") or "9999") <= self.as_of]
                    if kept:
                        units[unit] = kept
                if units:
                    facts.setdefault(taxonomy, {})[concept] = {**node, "units": units}
        out = {**raw, "facts": facts}
        self._json[key] = out
        return out

    # --- other vendors ----------------------------------------------------
    def finra_file(self, day: str) -> bytes | None:
        """None means 'not published' (holiday or not yet out), which the live site answers with 404/403."""
        if day >= self.as_of:
            return None
        body = self.store.get("finra", "cnms_short_volume", {"date": day})
        if body is None:
            days = [r["params"]["date"] for r in self.store.records("finra", "cnms_short_volume")]
            if not days or day < min(days) or day in self.raw_history("SPY").index:
                raise CacheMiss(f"FINRA short volume for {day}")
        return body

    def insider_transactions(self, symbol: str) -> pd.DataFrame:
        raw = self.store.get("yfinance", "insider_transactions", {"symbol": symbol.upper()})
        if raw is None:
            raise CacheMiss(f"insider transactions for {symbol.upper()}")
        frame = pd.read_csv(io.BytesIO(raw))
        limit = (date.fromisoformat(self.as_of) - timedelta(days=INSIDER_LAG_DAYS)).isoformat()
        return frame[frame["Start Date"].astype(str).str[:10] <= limit].reset_index(drop=True)

    def earnings_calendar(self, start: str, end: str, symbol: str = "") -> list[dict[str, Any]]:
        """Report dates only, from 8-K item 2.02 acceptances; estimates and actuals are withheld.

        Finnhub's free calendar has no history. The realized date stands in for the announced one,
        so it is shown only inside the window in which issuers have normally announced it, and only
        when it follows an earlier report by about a quarter: an unscheduled results 8-K was not
        knowable in advance.
        """
        horizon = (date.fromisoformat(self.as_of) + timedelta(days=EARNINGS_KNOWN_AHEAD_DAYS)).isoformat()
        rows = []
        for rec in self.store.records("sec", "submissions"):
            ticker = str(rec["meta"].get("ticker") or "")
            if not ticker or (symbol and ticker != symbol.upper()):
                continue
            recent = self.store.get_json("sec", "submissions", rec["params"])["filings"]["recent"]
            reports = [
                (filed, accepted)
                for form, items, accepted, filed in zip(recent["form"], recent["items"], recent["acceptanceDateTime"], recent["filingDate"])
                if form == "8-K" and "2.02" in str(items)
            ]
            for filed, accepted in reports:
                if not (start <= filed <= min(end, horizon)):
                    continue
                gaps = [(date.fromisoformat(filed) - date.fromisoformat(other)).days for other, _ in reports]
                if not any(EARNINGS_CADENCE_DAYS[0] <= gap <= EARNINGS_CADENCE_DAYS[1] for gap in gaps):
                    continue
                local = self._accepted(accepted, filed).astimezone(ET)
                hour = "bmo" if local.time() < time(9, 30) else "amc" if local.time() >= time(16, 0) else "dmh"
                rows.append({
                    "symbol": ticker, "date": local.date().isoformat(), "hour": hour, "quarter": None, "year": None,
                    "epsEstimate": None, "epsActual": None, "revenueEstimate": None, "revenueActual": None,
                })
        return sorted(rows, key=lambda r: (r["date"], r["symbol"]))

    # --- positioning, ratings, intraday, consensus -------------------------
    def _split_between(self, symbol: str, after: str, until: str) -> float:
        frame = self.raw_history(symbol)
        if "Stock Splits" not in frame:
            return 1.0
        factor = 1.0
        for value in frame.loc[(frame.index > after) & (frame.index <= until), "Stock Splits"]:
            if value > 0:
                factor *= float(value)
        return factor

    def _symbol_rows(self, vendor: str, endpoint: str, symbol: str, **match: str) -> list[dict[str, Any]]:
        records = [
            r for r in self.store.records(vendor, endpoint)
            if r["params"]["symbol"] == symbol.upper() and all(r["params"].get(k) == v for k, v in match.items())
        ]
        if not records:
            raise CacheMiss(f"{vendor} {endpoint} for {symbol.upper()}")
        return [row for rec in records for row in json.loads(self.store.read(rec))]

    def short_interest(self, symbol: str) -> dict[str, Any]:
        """Latest published settlement, in the share basis of the as-of date."""
        sessions = session_dates(self.store)
        visible = []
        for row in self._symbol_rows("finra", "short_interest", symbol):
            later = [d for d in sessions if d > row["settlementDate"]]
            if len(later) >= SHORT_INTEREST_LAG_SESSIONS and later[SHORT_INTEREST_LAG_SESSIONS - 1] <= self.as_of:
                factor = self._split_between(symbol, row["settlementDate"], self.as_of)
                visible.append({
                    "settlement": row["settlementDate"], "shares_short": round(row["currentShortPositionQuantity"] * factor),
                    "avg_volume": round((row.get("averageDailyVolumeQuantity") or 0) * factor),
                })
        visible.sort(key=lambda r: r["settlement"])
        if not visible:
            raise DataUnavailable(f"no short interest published for {symbol} by {self.as_of}")
        latest = visible[-1]
        month_ago = (date.fromisoformat(latest["settlement"]) - timedelta(days=24)).isoformat()
        prior = [r for r in visible if r["settlement"] <= month_ago]
        return {**latest, "prior_month": prior[-1]["shares_short"] if prior else None}

    def public_float(self, ticker: str) -> tuple[float, str]:
        """Shares held by non-affiliates: the 10-K cover's dollar float over that day's price."""
        shares = self.shares_outstanding(ticker)
        node = ((self.companyfacts(self.cik(ticker)).get("facts") or {}).get("dei") or {}).get("EntityPublicFloat") or {}
        entries = [e for es in (node.get("units") or {}).values() for e in es if e.get("val")]
        frame = self.history(ticker, auto_adjust=False)
        for entry in sorted(entries, key=lambda e: (e["filed"], e["end"]), reverse=True):
            prices = frame.loc[frame.index <= entry["end"], "Close"]
            if prices.empty:
                continue
            value = float(entry["val"]) / float(prices.iloc[-1])
            if shares and 0.2 * shares <= value <= 1.05 * shares:  # filers sometimes mis-scale this fact
                return min(value, shares), "public_float"
        if shares:
            return shares, "shares_outstanding"
        raise DataUnavailable(f"no float or share count filed for {ticker} by {self.as_of}")

    def weekly_off_exchange(self, symbol: str) -> list[dict[str, Any]]:
        def known(row: dict[str, Any]) -> str:  # a later correction hides the row: its first version was not kept
            return max(str(row.get("initialPublishedDate") or "9999"), str(row.get("lastUpdateDate") or ""))

        rows = [r for r in self._symbol_rows("finra", "weekly_summary", symbol) if known(r) < self.as_of]
        return sorted(rows, key=lambda r: r["weekStartDate"], reverse=True)

    def rating_actions(self, symbol: str) -> pd.DataFrame:
        raw = self.store.get("yfinance", "upgrades_downgrades", {"symbol": symbol.upper()})
        if raw is None:
            raise CacheMiss(f"rating actions for {symbol.upper()}")
        frame = pd.read_csv(io.BytesIO(raw))
        stamps = pd.to_datetime(frame["GradeDate"], utc=True)
        frame["GradeDate"] = stamps.dt.tz_localize(None)
        return frame[stamps <= pd.Timestamp(self.cutoff)].set_index("GradeDate").sort_index(ascending=False)

    def intraday(self, symbol: str) -> pd.DataFrame:
        """One-minute regular-session bars up to the as-of close, in the as-of share basis."""
        records = [
            r for r in self.store.records("twelve_data", "intraday")
            if r["params"]["symbol"] == symbol.upper() and r["params"]["as_of"] == self.as_of
        ]
        if not records:
            raise CacheMiss(f"intraday bars for {symbol.upper()} around {self.as_of}")
        frame = pd.DataFrame(json.loads(self.store.read(records[-1]))["values"]).set_index("datetime").astype(float)
        frame = frame[frame.index.str[:10] <= self.as_of].sort_index()
        factor = split_factor_after(self.raw_history(symbol), self.as_of)
        frame[["open", "high", "low", "close"]] *= factor
        frame["volume"] /= factor
        official = self.history(symbol, auto_adjust=False)["Volume"]
        return pd.concat([repair_volume(g, official.get(day)) for day, g in frame.groupby(frame.index.str[:10])])

    def daily_vwap(self, symbol: str) -> pd.DataFrame:
        """Session bars with VWAP approximated from one-minute typical prices."""
        frame = self.intraday(symbol)
        frame["pv"] = (frame["high"] + frame["low"] + frame["close"]) / 3 * frame["volume"]
        days = frame.groupby(frame.index.str[:10])
        out = days.agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum", "pv": "sum"})
        out["vwap"] = out["pv"] / out["volume"]
        return out.drop(columns="pv")

    def _dolt(self, table: str, symbol: str) -> tuple[str, list[dict[str, Any]]]:
        """Latest snapshot dated strictly before the as-of date (it is published overnight)."""
        records = [r for r in self.store.records("dolthub", table) if r["params"]["symbol"] == symbol.upper() and r["params"]["date"] < self.as_of]
        oldest = (date.fromisoformat(self.as_of) - timedelta(days=DOLT_MAX_AGE_DAYS)).isoformat()
        records = [r for r in records if r["params"]["date"] >= oldest]
        if not records:
            raise CacheMiss(f"{table} snapshot for {symbol.upper()} before {self.as_of}")
        for rec in sorted(records, key=lambda r: r["params"]["date"], reverse=True):
            rows = json.loads(self.store.read(rec))["rows"]
            if rows:
                return rec["params"]["date"], rows
        raise DataUnavailable(f"the vendor has no {table} snapshot for {symbol.upper()} before {self.as_of}")

    def consensus(self, symbol: str) -> list[dict[str, Any]]:
        """Estimate observations as recorded at the time, in ``EstimateRevisionsDB`` form."""
        out = []
        for metric, table in (("eps", "eps_estimate"), ("revenue", "sales_estimate")):
            day, rows = self._dolt(table, symbol)
            if self._split_between(symbol, day, self.as_of) != 1.0:
                raise DataUnavailable(f"{symbol} split between the {day} snapshot and {self.as_of}")
            for row in rows:
                if row.get("consensus") is None or row["period"] not in ESTIMATE_PERIODS:
                    continue
                out.append({
                    "ticker": symbol.upper(), "observed_at": f"{day}T23:59:00", "provider": "dolthub_post_no_preference", "metric": metric,
                    "metric_definition": "EPS (provider basis)" if metric == "eps" else "total revenue",
                    "fiscal_period": ESTIMATE_PERIODS[row["period"]], "period_end": row.get("period_end_date"), "currency": "USD",
                    "value": _num(row["consensus"]), "low": _num(row.get("low")), "high": _num(row.get("high")),
                    "contributor_count": int(row["count"]) if row.get("count") else None, "source_version": "dolthub_weekly_snapshot",
                })
        return out

    def option_summary(self, symbol: str) -> dict[str, Any]:
        """At-the-money IV, implied move and skew per expiry; the source has no volume or open interest."""
        day, rows = self._dolt("option_chain", symbol)
        if self._split_between(symbol, day, self.as_of) != 1.0:
            raise DataUnavailable(f"{symbol} split between the {day} options snapshot and {self.as_of}")
        spot = float(self.history(symbol, auto_adjust=False).loc[day, "Close"])
        expiries = []
        for expiry in sorted({r["expiration"] for r in rows}):
            legs = {"Call": {}, "Put": {}}
            for row in rows:
                if row["expiration"] == expiry and row["call_put"] in legs:
                    legs[row["call_put"]][float(row["strike"])] = row
            both = sorted(set(legs["Call"]) & set(legs["Put"]), key=lambda k: abs(k - spot))
            if not both or abs(both[0] / spot - 1) > 0.05:
                continue
            call, put = legs["Call"][both[0]], legs["Put"][both[0]]
            ivs = [v for v in (_num(call.get("vol")), _num(put.get("vol"))) if v]
            mids = [(_num(r.get("bid")), _num(r.get("ask"))) for r in (call, put)]
            straddle = sum((b + a) / 2 for b, a in mids) if all(b is not None and a is not None for b, a in mids) else None

            def wing(side: str, target: float) -> float | None:
                options = [r for r in legs[side].values() if _num(r.get("delta")) is not None and _num(r.get("vol"))]
                best = min(options, key=lambda r: abs(_num(r["delta"]) - target), default=None)
                return _num(best["vol"]) if best and abs(_num(best["delta"]) - target) <= 0.07 else None

            low, high = wing("Put", -0.25), wing("Call", 0.25)
            expiries.append({
                "expiration": expiry, "days": (date.fromisoformat(expiry) - date.fromisoformat(self.as_of)).days, "strike": both[0],
                "atm_iv_pct": round(sum(ivs) / len(ivs) * 100, 1) if ivs else None,
                "implied_move_pct": round(straddle / spot * 100, 1) if straddle else None,
                "skew_pts": round((low - high) * 100, 1) if low and high else None,
            })
        if not expiries:
            raise DataUnavailable(f"no at-the-money contracts for {symbol} in the {day} options snapshot")
        return {"snapshot": day, "spot": spot, "contracts": len(rows), "expiries": expiries}

    def option_activity(self, symbol: str) -> dict[str, Any]:
        """Option volume on the as-of session against each contract's own recent average (no open interest, no trade side)."""
        sym = symbol.upper()
        recs = {r["endpoint"]: r for r in self.store.records("alpaca") if r["params"] == {"symbol": sym, "as_of": self.as_of}}
        if {"option_contracts", "option_bars"} - set(recs):
            raise CacheMiss(f"option volume for {sym} on {self.as_of}")
        contracts = json.loads(self.store.read(recs["option_contracts"]))["option_contracts"]
        bars = json.loads(self.store.read(recs["option_bars"]))["bars"]
        raw = self.raw_history(sym)
        later = [d for d, v in raw.get("Stock Splits", pd.Series(dtype=float)).items() if d > self.as_of and v > 0]
        cutoff = min(later) if later else None  # contracts after a split are re-struck under another root
        standard = {
            c["symbol"]: c for c in contracts
            if c.get("root_symbol", sym) == sym and str(c.get("size", "100")) == "100" and (cutoff is None or c["expiration_date"] < cutoff)
        }
        days = [d for d in self.history(sym, auto_adjust=False).index if d <= self.as_of][-(OPTION_AVERAGE_SESSIONS + 1):]
        if not days or days[-1] != self.as_of:
            raise DataUnavailable(f"{self.as_of} is not a session for {sym}")
        prior, today = days[:-1], days[-1]
        horizon = timedelta(days=OPTION_EXPIRY_HORIZON_DAYS)

        def in_scope(contract: dict[str, Any], day: str) -> bool:  # the same window each session had then
            return day <= contract["expiration_date"] <= (date.fromisoformat(day) + horizon).isoformat()

        keep = {n: c for n, c in standard.items() if in_scope(c, today)}
        if not keep:
            raise DataUnavailable(f"no standard {sym} option contracts listed for {self.as_of}")
        series = {n: {b["t"][:10]: b for b in bars.get(n, []) if b["t"][:10] <= self.as_of} for n in standard}
        rows = []
        for name, contract in keep.items():
            by_day = series[name]
            now = by_day.get(today)
            if now and now["v"] > 0:
                seen = [d for d in prior if d >= min(by_day)]  # from its first trade in the window: a proxy for listing
                avg = sum(by_day[d]["v"] for d in seen if d in by_day) / len(seen) if len(seen) >= OPTION_MIN_HISTORY else None
                rows.append({
                    "contract": name, "type": contract["type"], "strike": float(contract["strike_price"]), "expiry": contract["expiration_date"],
                    "days": (date.fromisoformat(contract["expiration_date"]) - date.fromisoformat(today)).days,
                    "volume": int(now["v"]), "avg_volume": None if avg is None else round(avg, 1), "trades": now.get("n"),
                    "notional": round(now["v"] * (now.get("vw") or now["c"]) * 100),
                })

        def total(kind: str, field: str) -> int:
            return int(sum(r[field] for r in rows if r["type"] == kind))

        def average(kind: str) -> float:
            volume = sum(
                series[n][d]["v"] for n, c in standard.items() if c["type"] == kind for d in prior if d in series[n] and in_scope(c, d)
            )
            return volume / max(len(prior), 1)

        calls, puts = total("call", "volume"), total("put", "volume")
        unusual = [
            r for r in rows
            if r["avg_volume"] is not None and r["days"] > OPTION_EXPIRY_RAMP_DAYS and r["volume"] >= OPTION_UNUSUAL_MIN and r["volume"] >= OPTION_UNUSUAL_RATIO * max(r["avg_volume"], 1)
        ]
        by_expiry: dict[str, int] = {}
        for r in rows:
            by_expiry[r["expiry"]] = by_expiry.get(r["expiry"], 0) + r["volume"]
        return {
            "day": today, "sessions_averaged": len(prior), "expiry_cutoff": cutoff,
            "new_contracts_traded": sum(1 for r in rows if r["avg_volume"] is None),
            "contracts_listed": len(keep), "contracts_traded": len(rows),
            "call_volume": calls, "put_volume": puts, "put_call_ratio": round(puts / calls, 2) if calls else None,
            "call_avg_volume": round(average("call")), "put_avg_volume": round(average("put")),
            "call_notional": total("call", "notional"), "put_notional": total("put", "notional"),
            "top_expiries": sorted(by_expiry.items(), key=lambda x: -x[1])[:3],
            "unusual_count": len(unusual),
            "unusual": sorted(unusual, key=lambda r: -r["notional"])[:8],
            "top": sorted(rows, key=lambda r: -r["notional"])[:5],
        }

    # --- fundamentals from XBRL -------------------------------------------
    def statement(self, ticker: str, kind: str, freq: str = "quarterly", periods: int = 6) -> pd.DataFrame:
        """yfinance-shaped statement rebuilt from facts filed on or before the as-of date."""
        facts = self.companyfacts(self.cik(ticker))
        rows: dict[str, dict[str, float]] = {}
        for label, concepts in STATEMENT_ROWS[kind].items():
            values: dict[str, float] = {}
            for concept in concepts:
                series = (
                    instant_values(facts, concept) if kind == "balance_sheet"
                    else duration_values(facts, concept, freq)
                )
                for end, value in series.items():
                    values.setdefault(end, value)
            if values:
                rows[label] = values
        if not rows:
            raise DataUnavailable(f"no {kind} facts filed for {ticker} by {self.as_of}")
        _derive_rows(kind, rows)
        anchor = next((rows[k] for k in ANCHOR_ROWS[kind] if k in rows), {})
        ends = sorted({e for e in (anchor or {e: 0 for r in rows.values() for e in r})}, reverse=True)[:periods]
        if kind == "balance_sheet" and freq != "quarterly":
            fiscal = set(duration_values(facts, "NetIncomeLoss", "annual"))
            ends = [e for e in sorted(fiscal, reverse=True) if e in anchor][:4]
        return pd.DataFrame({pd.Timestamp(e): {label: vals.get(e) for label, vals in rows.items()} for e in ends})

    def overview(self, ticker: str) -> dict[str, Any]:
        """Company overview derived only from filed facts and as-of prices; other fields omitted."""
        cik = self.cik(ticker)
        subs = self.submissions(cik)
        income = self.statement(ticker, "income_statement")
        out: dict[str, Any] = {
            "Symbol": ticker.upper(), "AssetType": "Common Stock", "Name": subs.get("name"), "CIK": str(int(cik)),
            "Industry": subs.get("sicDescription"), "FiscalYearEnd": subs.get("fiscalYearEnd"),
            "LatestQuarter": str(income.columns[0].date()) if len(income.columns) else None,
        }

        def ttm(label: str) -> float | None:
            if label not in income.index or len(income.columns) < 4:
                return None
            vals, ends = income.loc[label].iloc[:4], list(income.columns[:4])
            if vals.isna().any() or (ends[0] - ends[3]).days > 300:
                return None
            return float(vals.sum())

        revenue, net, operating, gross = (ttm(k) for k in ("Total Revenue", "Net Income", "Operating Income", "Gross Profit"))
        out["RevenueTTM"], out["GrossProfitTTM"] = revenue, gross
        if revenue:
            out["ProfitMargin"] = round(net / revenue, 4) if net is not None else None
            out["OperatingMarginTTM"] = round(operating / revenue, 4) if operating is not None else None
        shares = self.shares_outstanding(ticker)
        frame = self.history(ticker, auto_adjust=False)
        if shares and not frame.empty:
            cap = shares * float(frame["Close"].iloc[-1])
            out["SharesOutstanding"], out["MarketCapitalization"] = round(shares), round(cap)
            if net and net > 0:
                out["PERatio"], out["DilutedEPSTTM"] = round(cap / net, 2), round(net / shares, 2)
            if revenue:
                out["PriceToSalesRatioTTM"], out["RevenuePerShareTTM"] = round(cap / revenue, 2), round(revenue / shares, 2)
        if len(frame) >= 252:
            year = frame.iloc[-252:]
            out["52WeekHigh"], out["52WeekLow"] = round(float(year["High"].max()), 2), round(float(year["Low"].min()), 2)
        out["BacktestNote"] = (
            f"Derived from SEC facts filed by {self.as_of} and prices through {self.as_of}. Analyst targets, ratings, "
            "forward estimates, beta and short interest are not part of this overview."
        )
        return {k: v for k, v in out.items() if v is not None}

    def shares_outstanding(self, ticker: str) -> float | None:
        facts = self.companyfacts(self.cik(ticker))
        node = ((facts.get("facts") or {}).get("dei") or {}).get("EntityCommonStockSharesOutstanding") or {}
        entries = [e for es in (node.get("units") or {}).values() for e in es]
        if not entries:
            return None
        latest = max(entries, key=lambda e: (e["filed"], e["end"]))
        shares = float(sum(e["val"] for e in entries if e["filed"] == latest["filed"] and e["end"] == latest["end"]))
        splits = self.raw_history(ticker)["Stock Splits"]
        for _, value in splits[(splits.index > latest["end"]) & (splits.index <= self.as_of) & (splits > 0)].items():
            shares *= float(value)
        return shares


STATEMENT_ROWS: dict[str, dict[str, list[str]]] = {
    "income_statement": {
        "Total Revenue": ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "RevenuesNetOfInterestExpense", "SalesRevenueNet"],
        "Cost Of Revenue": ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsAndServiceExcludingDepreciationDepletionAndAmortization"],
        "Gross Profit": ["GrossProfit"],
        "Research And Development": ["ResearchAndDevelopmentExpense"],
        "Selling General And Administration": ["SellingGeneralAndAdministrativeExpense"],
        "Operating Income": ["OperatingIncomeLoss"],
        "Interest Expense": ["InterestExpense", "InterestExpenseNonoperating"],
        "Pretax Income": [
            "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
            "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
        ],
        "Tax Provision": ["IncomeTaxExpenseBenefit"],
        "Net Income": ["NetIncomeLoss", "ProfitLoss"],
        "Diluted EPS": ["EarningsPerShareDiluted"],
        "Net Interest Income": ["InterestIncomeExpenseNet"],
        "Provision For Credit Losses": ["ProvisionForLoanLeaseAndOtherLosses", "ProvisionForCreditLossExpenseReversal"],
    },
    "balance_sheet": {
        "Total Assets": ["Assets"],
        "Cash And Cash Equivalents": ["CashAndCashEquivalentsAtCarryingValue", "CashAndDueFromBanks"],
        "Other Short Term Investments": ["MarketableSecuritiesCurrent", "ShortTermInvestments", "AvailableForSaleSecuritiesDebtSecuritiesCurrent"],
        "Accounts Receivable": ["AccountsReceivableNetCurrent", "ReceivablesNetCurrent"],
        "Inventory": ["InventoryNet"],
        "Current Assets": ["AssetsCurrent"],
        "Current Liabilities": ["LiabilitiesCurrent"],
        "Current Debt": ["DebtCurrent", "LongTermDebtCurrent"],
        "Long Term Debt": ["LongTermDebtNoncurrent", "LongTermDebt"],
        "Total Liabilities Net Minority Interest": ["Liabilities"],
        "Stockholders Equity": ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
        "Total Deposits": ["Deposits"],
    },
    "cashflow": {
        "Operating Cash Flow": ["NetCashProvidedByUsedInOperatingActivities"],
        "Capital Expenditure": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"],
        "Investing Cash Flow": ["NetCashProvidedByUsedInInvestingActivities"],
        "Financing Cash Flow": ["NetCashProvidedByUsedInFinancingActivities"],
        "Repurchase Of Capital Stock": ["PaymentsForRepurchaseOfCommonStock"],
        "Cash Dividends Paid": ["PaymentsOfDividends", "PaymentsOfDividendsCommonStock"],
    },
}
ANCHOR_ROWS = {
    "income_statement": ["Net Income", "Total Revenue"],
    "balance_sheet": ["Total Assets", "Stockholders Equity"],
    "cashflow": ["Operating Cash Flow"],
}


def _entries(facts: dict[str, Any], concept: str) -> list[dict[str, Any]]:
    node = ((facts.get("facts") or {}).get("us-gaap") or {}).get(concept) or {}
    return [e for entries in (node.get("units") or {}).values() for e in entries if e.get("val") is not None]


def _latest_by_period(entries: Iterable[dict[str, Any]]) -> dict[tuple[str | None, str], float]:
    """Latest filed value per (start, end); a restatement replaces the original only once filed."""
    best: dict[tuple[str | None, str], dict[str, Any]] = {}
    for e in entries:
        key = (e.get("start"), e["end"])
        if key not in best or (e["filed"], e.get("accn", "")) >= (best[key]["filed"], best[key].get("accn", "")):
            best[key] = e
    return {k: float(e["val"]) for k, e in best.items()}


def instant_values(facts: dict[str, Any], concept: str) -> dict[str, float]:
    return {end: v for (start, end), v in _latest_by_period(_entries(facts, concept)).items() if start is None}


def duration_values(facts: dict[str, Any], concept: str, freq: str) -> dict[str, float]:
    """Quarterly (or annual) values; quarters missing as reported are differenced from year-to-date figures."""
    periods = {k: v for k, v in _latest_by_period(_entries(facts, concept)).items() if k[0]}

    def days(key: tuple[str | None, str]) -> int:
        return (date.fromisoformat(key[1]) - date.fromisoformat(str(key[0]))).days

    if freq != "quarterly":
        return {end: v for (start, end), v in periods.items() if 350 <= days((start, end)) <= 380}
    out = {end: v for (start, end), v in periods.items() if 80 <= days((start, end)) <= 100}
    if concept.startswith("EarningsPerShare"):
        return out  # per-share figures are not additive across quarters
    by_start: dict[str, list[tuple[str, float]]] = {}
    for (start, end), value in periods.items():
        by_start.setdefault(str(start), []).append((end, value))
    for series in by_start.values():
        series.sort()
        for (prev_end, prev), (end, value) in zip(series, series[1:]):
            gap = (date.fromisoformat(end) - date.fromisoformat(prev_end)).days
            if end not in out and 80 <= gap <= 100:
                out[end] = value - prev
    return out


def _derive_rows(kind: str, rows: dict[str, dict[str, float]]) -> None:
    def combine(target: str, a: str, b: str, sign: float, *, require_b: bool = True) -> None:
        if a not in rows:
            return
        target_row = rows.setdefault(target, {})
        for end, value in rows[a].items():
            other = rows.get(b, {}).get(end)
            if end in target_row or (other is None and require_b):
                continue
            target_row[end] = value + sign * (other or 0.0)
        if not target_row:
            rows.pop(target)

    if kind == "income_statement":
        combine("Gross Profit", "Total Revenue", "Cost Of Revenue", -1.0)
    elif kind == "balance_sheet":
        combine("Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents", "Other Short Term Investments", 1.0, require_b=False)
        combine("Total Debt", "Long Term Debt", "Current Debt", 1.0, require_b=False)
    elif kind == "cashflow":
        if "Capital Expenditure" in rows:
            rows["Capital Expenditure"] = {e: -abs(v) for e, v in rows["Capital Expenditure"].items()}
        combine("Free Cash Flow", "Operating Cash Flow", "Capital Expenditure", 1.0)
