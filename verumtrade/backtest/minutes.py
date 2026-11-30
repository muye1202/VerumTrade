"""One-minute bars for scoring: resolve sessions that one daily bar cannot settle.

Daily bars stay the base. A simulation marks the (symbol, session) pairs it could not settle (stop and target in
one bar, a limit fill before or after the high, an intraday stop entry, a tick trigger); only those months are
fetched. Bars come from Alpaca's historical stock API (``feed="sip"``: every exchange; ``adjustment="raw"``),
regular session 09:30–16:00 ET, one stored record per symbol and month.

They live in their **own** frozen store (``eval_data/backtest/minutes_store``), never in the main store: a run set
pins the main store's content hash, so adding records there would block resuming or re-scoring a run. The pit rule
says what they are: future bars for scoring only. No agent-facing tool reads this store.

Use: raw minute prices are put into the simulation's share basis with the daily split table, and a session is used
only if its minute high, low and last close agree with the daily bar within ``tolerance`` (0.5%); otherwise the daily
rule applies and the session counts as a mismatch. Market data only: no orders, no account calls.
Research tooling, not investment advice.
"""

from __future__ import annotations

import io
import math
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Iterable, Optional
from zoneinfo import ZoneInfo

import pandas as pd

from verumtrade.backtest.store import FrozenStore, RateLimiter, default_root

ET = ZoneInfo("America/New_York")
VENDOR, ENDPOINT = "alpaca", "minute_bars"
PIT_RULE = "scoring only: regular-session one-minute bars after the as-of date; never served to agents"
FIRST_MONTH = "2016-01"  # Alpaca's historical stock bars start in 2016
TOLERANCE = 0.005
TICK_MINUTES = 15  # the journal monitor's market-hours interval


def default_minute_root():
    return default_root() / "minutes_store"


def month_of(day: str) -> str:
    return str(day)[:7]


def params_for(symbol: str, month: str) -> dict[str, Any]:
    return {"symbol": symbol.upper(), "month": month, "feed": "sip", "adjustment": "raw"}


def months_needed(pairs: Iterable[tuple[str, str]]) -> dict[str, list[str]]:
    """{symbol: [YYYY-MM, ...]} for (symbol, day) pairs, months before Alpaca's history dropped."""
    out: dict[str, set[str]] = defaultdict(set)
    for symbol, day in pairs:
        if month_of(day) >= FIRST_MONTH:
            out[symbol.upper()].add(month_of(day))
    return {s: sorted(m) for s, m in sorted(out.items())}


# --- fetch ----------------------------------------------------------------


class AlpacaMinuteFetcher:
    """Fetch and store one month of regular-session minute bars per call. Never prints credentials."""

    def __init__(self, store: FrozenStore, key: str, secret: str, *, per_minute: float = 150, client: Any = None, log=None) -> None:
        self.store, self.limiter = store, RateLimiter(per_minute)
        self.log = log or (lambda msg: print(msg, flush=True))
        self.errors: list[str] = []
        if client is None:
            from alpaca.data.historical import StockHistoricalDataClient

            client = StockHistoricalDataClient(key, secret)
        self.client = client

    def fetch_month(self, symbol: str, month: str) -> Optional[dict[str, Any]]:
        params = params_for(symbol, month)
        if self.store.has(VENDOR, ENDPOINT, params):
            return self.store.find(VENDOR, ENDPOINT, params)
        from alpaca.data.enums import Adjustment, DataFeed
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame

        first = date.fromisoformat(f"{month}-01")
        nxt = (first.replace(day=28) + timedelta(days=4)).replace(day=1)
        request = StockBarsRequest(
            symbol_or_symbols=symbol.upper(), timeframe=TimeFrame.Minute, feed=DataFeed.SIP, adjustment=Adjustment.RAW,
            start=datetime.combine(first, datetime.min.time(), tzinfo=ET),
            # The free plan refuses SIP data from the last 15 minutes, so a current month stops 20 minutes ago.
            end=min(datetime.combine(nxt, datetime.min.time(), tzinfo=ET), datetime.now(timezone.utc) - timedelta(minutes=20)),
        )
        self.limiter.wait()
        frame = self.client.get_stock_bars(request).df
        csv = to_session_csv(frame)
        rows = csv.count("\n") - 1
        return self.store.put(
            VENDOR, ENDPOINT, params, csv.encode(), pit_rule=PIT_RULE,
            earliest_known=None if rows <= 0 else csv.splitlines()[1][:16], latest_known=None if rows <= 0 else csv.splitlines()[-1][:16],
            meta={"rows": rows},
        )

    def fetch(self, months: dict[str, list[str]], *, workers: int = 1) -> dict[str, int]:
        """Fetch every missing month; ``workers`` threads share one rate limit (the store's writes are locked)."""
        import threading
        from concurrent.futures import ThreadPoolExecutor

        todo = [(s, m) for s, wanted in months.items() for m in wanted if not self.store.has(VENDOR, ENDPOINT, params_for(s, m))]
        counts = {"fetched": 0, "stored": sum(len(v) for v in months.values()) - len(todo), "failed": 0}
        lock = threading.Lock()
        wait = self.limiter.wait
        self.limiter.wait = lambda: _locked(lock, wait)

        def one(job: tuple[str, str]) -> None:
            symbol, month = job
            try:
                self.fetch_month(symbol, month)
                key = "fetched"
            except Exception as exc:  # keep going; the report counts unresolved sessions
                key = "failed"
                with lock:
                    self.errors.append(f"{symbol} {month}: {type(exc).__name__}: {str(exc)[:200]}")
            with lock:
                counts[key] += 1
                if (counts["fetched"] + counts["failed"]) % 100 == 0:
                    self.log(f"minutes: {counts['fetched'] + counts['failed']}/{len(todo)} to fetch "
                             f"({counts['fetched']} fetched, {counts['failed']} failed)")

        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            list(pool.map(one, todo))
        self.log(f"minutes: done {counts['fetched']}, already stored {counts['stored']}, failed {counts['failed']}")
        return counts


def _locked(lock, fn):
    with lock:
        return fn()


def to_session_csv(frame: pd.DataFrame) -> str:
    """Alpaca bars (MultiIndex symbol/timestamp or a timestamp index) as regular-session ET minutes."""
    header = "ts_et,open,high,low,close,volume\n"
    if frame is None or len(frame) == 0:
        return header
    data = frame.reset_index()
    ts = pd.to_datetime(data["timestamp"], utc=True).dt.tz_convert(ET)
    keep = (ts.dt.hour * 60 + ts.dt.minute >= 9 * 60 + 30) & (ts.dt.hour * 60 + ts.dt.minute < 16 * 60)
    out = pd.DataFrame({
        "ts_et": ts[keep].dt.strftime("%Y-%m-%d %H:%M"),
        "open": data.loc[keep, "open"].astype(float), "high": data.loc[keep, "high"].astype(float),
        "low": data.loc[keep, "low"].astype(float), "close": data.loc[keep, "close"].astype(float),
        "volume": data.loc[keep, "volume"].astype(float),
    })
    return header + out.to_csv(index=False, header=False, lineterminator="\n")


# --- use ------------------------------------------------------------------


class MinuteBook:
    """Minute sessions for one symbol, in the share basis of a daily frame, reconciled with its bars.

    ``basis_factor(day)`` multiplies a raw price on ``day`` into the frame's basis (for a split-adjusted
    frame: 1 / product of splits after ``day``).
    """

    def __init__(self, store: Optional[FrozenStore], symbol: str, basis_factor: Callable[[str], float], *, tolerance: float = TOLERANCE) -> None:
        self.store, self.symbol, self.basis_factor, self.tolerance = store, symbol.upper(), basis_factor, tolerance
        self._months: dict[str, Optional[pd.DataFrame]] = {}
        self.stats = {"resolved": 0, "mismatch": 0, "missing": 0}
        self.problems: list[str] = []

    def _month(self, month: str) -> Optional[pd.DataFrame]:
        if month not in self._months:
            raw = None if self.store is None else self.store.get(VENDOR, ENDPOINT, params_for(self.symbol, month))
            frame = None
            if raw is not None:
                frame = pd.read_csv(io.BytesIO(raw), dtype={"ts_et": str})
                frame["day"] = frame["ts_et"].str[:10]
            self._months[month] = frame
        return self._months[month]

    def session(self, day: str, bar: Optional[pd.Series] = None) -> Optional[pd.DataFrame]:
        """That day's minutes (columns ts_et, open, high, low, close), or None if missing or not matching ``bar``."""
        month = self._month(month_of(day))
        rows = None if month is None else month[month["day"] == day]
        if rows is None or rows.empty:
            self.stats["missing"] += 1
            return None
        factor = float(self.basis_factor(day))
        rows = rows.copy()
        for col in ("open", "high", "low", "close"):
            rows[col] = rows[col].astype(float) * factor
        if bar is not None:
            checks = {"high": (float(rows["high"].max()), float(bar["High"])), "low": (float(rows["low"].min()), float(bar["Low"])),
                      "close": (float(rows["close"].iloc[-1]), float(bar["Close"]))}
            bad = {k: v for k, v in checks.items() if not v[1] or abs(v[0] / v[1] - 1.0) > self.tolerance}
            if bad:
                self.stats["mismatch"] += 1
                if len(self.problems) < 50:
                    self.problems.append(f"{self.symbol} {day}: " + ", ".join(f"{k} {a:.4f} vs daily {b:.4f}" for k, (a, b) in bad.items()))
                return None
        self.stats["resolved"] += 1
        return rows.reset_index(drop=True)

    def subs(self, day: str, bar: pd.Series) -> Optional[list[tuple[float, float, float]]]:
        """``exits.MinuteLookup``: the session as (open, high, low) sub-bars."""
        rows = self.session(day, bar)
        if rows is None:
            return None
        return list(zip(rows["open"].tolist(), rows["high"].tolist(), rows["low"].tolist()))


def tick_samples(rows: pd.DataFrame, every: int = TICK_MINUTES) -> list[tuple[int, float]]:
    """(row position, close) at each ``every``-minute mark: the minute labelled 09:44 closes at 09:45."""
    out = []
    for pos, ts in enumerate(rows["ts_et"].tolist()):
        minute = int(ts[11:13]) * 60 + int(ts[14:16])
        if (minute + 1 - (9 * 60 + 30)) % every == 0:
            out.append((pos, float(rows["close"].iloc[pos])))
    return out


def adjusted_basis_factor(raw_daily: pd.DataFrame, basis_day: str) -> Callable[[str], float]:
    """Factor for raw prices on a day into ``as_of_basis(raw_daily, basis_day)``."""
    from verumtrade.backtest.pit import split_factor_after

    splits = raw_daily["Stock Splits"] if "Stock Splits" in raw_daily else pd.Series(dtype=float)
    events = [(d, float(v)) for d, v in splits.items() if v and float(v) > 0]
    base = split_factor_after(raw_daily, basis_day)

    def factor(day: str) -> float:
        after = 1.0
        for d, v in events:
            if d > day:
                after *= v
        return base / after if after and not math.isnan(after) else 1.0

    return factor


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
