"""Deterministic price checks run once per analysis, before any model sees a price.

* Split scale: is the price history split-adjusted across a split? Decided from the series itself
  and from a second vendor, so agents do not have to guess whether a real move is an artifact.
* Reference quote: a current quote, used only when the analysis date is today (point-in-time safe).
"""

from __future__ import annotations

import csv
import io
import logging
import math
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable

logger = logging.getLogger(__name__)

LOOKBACK_DAYS = 400
MIN_OVERLAP_DAYS = 5
MAX_QUOTE_AGE_DAYS = 4


def _to_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def parse_history(text: Any, as_of: str) -> tuple[list[tuple[str, float]], list[dict[str, Any]]]:
    """Closes and split events on or before ``as_of`` from a vendor OHLCV CSV."""
    rows = [ln for ln in str(text or "").splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    closes: list[tuple[str, float]] = []
    splits: list[dict[str, Any]] = []
    for row in csv.DictReader(io.StringIO("\n".join(rows))):
        lowered = {str(k or "date").strip().lower(): v for k, v in row.items()}
        day = str(lowered.get("date") or lowered.get("datetime") or "")[:10]
        try:
            date.fromisoformat(day)
        except ValueError:
            continue
        if day > as_of:
            continue
        factor = _to_float(lowered.get("stock splits"))
        if factor and factor > 0 and factor != 1.0:
            splits.append({"date": day, "factor": factor})
        close = _to_float(lowered.get("close"))
        if close and close > 0:
            closes.append((day, close))
    return sorted(closes), splits


def classify_split_continuity(closes: list[tuple[str, float]], split_date: str, factor: float) -> dict[str, Any]:
    """Compare the move across the split with the two explanations: a real return (adjusted
    series) or a 1/factor jump (unadjusted series). Too close to call is ``ambiguous``."""
    before = [c for d, c in closes if d < split_date]
    after = [c for d, c in closes if d >= split_date]
    if not before or not after:
        return {"status": "insufficient", "move": None}
    ratio = after[0] / before[-1]
    span = abs(math.log(factor))
    if abs(math.log(ratio)) < 0.35 * span:
        status = "adjusted"
    elif abs(math.log(ratio * factor)) < 0.35 * span:
        status = "unadjusted"
    else:
        status = "ambiguous"
    return {"status": status, "move": round(ratio - 1.0, 4)}


def compare_scales(primary: list[tuple[str, float]], second: list[tuple[str, float]], factor: float) -> dict[str, Any]:
    """Do both vendors quote the same share basis on every common day?"""
    other = dict(second)
    pairs = [(d, c, other[d]) for d, c in primary if other.get(d)]
    if len(pairs) < MIN_OVERLAP_DAYS:
        return {"status": "unavailable", "days": len(pairs)}
    limit = 0.5 * abs(math.log(factor))
    off_scale = [d for d, a, b in pairs if abs(math.log(a / b)) > limit]
    return {
        "status": "disagree" if off_scale else "agree",
        "days": len(pairs),
        "days_within_2pct": sum(1 for _, a, b in pairs if abs(a / b - 1) <= 0.02),
        "first_off_scale": off_scale[0] if off_scale else None,
    }


def check_splits(
    closes: list[tuple[str, float]],
    splits: list[dict[str, Any]],
    second_closes: list[tuple[str, float]],
    second_source: str,
    fallback_closes: Callable[[], list[tuple[str, float]]] | None = None,
) -> list[dict[str, Any]]:
    """``fallback_closes`` (called at most once) stands in for the primary series when it has no
    bar on one side of the split, e.g. yfinance leaving the split day and the sessions after it
    empty, which otherwise reads as an unresolved split."""
    results = []
    fallback: list[tuple[str, float]] | None = None
    for split in splits:
        day, factor = split["date"], split["factor"]
        continuity = classify_split_continuity(closes, day, factor)
        primary_source = "primary"
        if continuity["status"] == "insufficient" and fallback_closes is not None:
            if fallback is None:
                try:
                    fallback = list(fallback_closes() or [])
                except Exception as exc:
                    logger.warning("Fallback price history unavailable: %s", type(exc).__name__)
                    fallback = []
            alt = classify_split_continuity(fallback, day, factor)
            if alt["status"] != "insufficient":
                continuity, primary_source = alt, "alpaca"
        second = classify_split_continuity(second_closes, day, factor)
        cross = (
            compare_scales(fallback if primary_source == "alpaca" and fallback else closes, second_closes, factor)
            if second["status"] != "insufficient"
            else {"status": "unavailable", "days": 0}
        )
        if continuity["status"] == "adjusted" and cross["status"] == "agree" and second["status"] == "adjusted":
            verdict = "verified_adjusted"
        elif continuity["status"] == "unadjusted":
            verdict = "unadjusted"
        elif cross["status"] == "disagree":
            verdict = "vendor_conflict"
        elif continuity["status"] == "adjusted" and cross["status"] == "unavailable":
            verdict = "adjusted_single_source"
        else:
            verdict = "unresolved"
        results.append(
            {
                **split,
                "verdict": verdict,
                "continuity": continuity,
                "cross_vendor": cross,
                "second_source": second_source,
                "primary_source": primary_source,
            }
        )
    return results


def _default_history(ticker: str, start: str, end: str) -> str:
    from verumtrade.dataflows.vendors.yfinance.y_finance import get_YFin_data_online

    return get_YFin_data_online(ticker, start, end)


def _default_fallback_history(ticker: str, start: str, end: str) -> list[tuple[str, float]]:
    """Alpaca daily closes (split-adjusted), for when the primary series has a hole at a split."""
    from verumtrade.dataflows.vendors.alpaca.alpaca import fetch_stock_bars_df_alpaca

    frame = fetch_stock_bars_df_alpaca(ticker, start, end)
    if frame is None or len(frame) == 0:
        return []
    rows = [(str(idx)[:10], _to_float(val)) for idx, val in frame["Close"].items()]
    return sorted((d, c) for d, c in rows if c and c > 0 and d <= end)


def _default_second_history(ticker: str, start: str, end: str) -> list[tuple[str, float]]:
    from verumtrade.dataflows.vendors.twelve_data.twelve_data_common import _make_api_request

    payload = _make_api_request(
        "time_series",
        {"symbol": ticker, "interval": "1day", "start_date": start, "end_date": end, "outputsize": 400},
    )
    rows = [(str(v.get("datetime"))[:10], _to_float(v.get("close"))) for v in payload.get("values") or []]
    return sorted((d, c) for d, c in rows if c and c > 0)


def fetch_reference_quote(
    ticker: str,
    as_of: str,
    *,
    fetch: Callable[[str], dict[str, Any]] | None = None,
    now: datetime | None = None,
) -> dict[str, Any] | None:
    """Current Finnhub quote, only when ``as_of`` is today in US/Eastern."""
    from verumtrade.utils.market_session import _now_et

    now_et = _now_et(now)
    if str(as_of)[:10] != now_et.date().isoformat():
        return None
    try:
        if fetch is None:
            from verumtrade.dataflows.vendors.finnhub.finnhub_vendor import _client

            raw = _client().quote(ticker)
        else:
            raw = fetch(ticker)
    except Exception as exc:
        # Type only: transport errors can carry the request URL, which includes the API key.
        logger.warning("Reference quote unavailable: %s", type(exc).__name__)
        return None
    raw = raw if isinstance(raw, dict) else {}
    price, stamp = _to_float(raw.get("c")), _to_float(raw.get("t"))
    if not price or price <= 0 or not stamp:
        return None
    quoted_at = datetime.fromtimestamp(stamp, tz=timezone.utc)
    age = now_et.astimezone(timezone.utc) - quoted_at
    if age > timedelta(days=MAX_QUOTE_AGE_DAYS) or age < timedelta(minutes=-5):
        return None
    return {
        "reference_price": price,
        "source": "finnhub_quote",
        "quoted_at": quoted_at.isoformat(),
        "prev_close": _to_float(raw.get("pc")),
    }


def build_price_integrity(
    ticker: str,
    as_of: str,
    *,
    history_fetch: Callable[[str, str, str], str] | None = None,
    second_fetch: Callable[[str, str, str], list[tuple[str, float]]] | None = None,
    fallback_fetch: Callable[[str, str, str], list[tuple[str, float]]] | None = None,
    quote_fetch: Callable[[str], dict[str, Any]] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Never raises: an unavailable input is reported as unavailable."""
    out: dict[str, Any] = {"splits": [], "quote": None, "last_close": None, "last_close_date": None}
    try:
        from verumtrade.dataflows.config import get_config

        if not get_config().get("enable_price_integrity", True):
            return out
        end = date.fromisoformat(str(as_of)[:10])
    except Exception:
        return out
    start = (end - timedelta(days=LOOKBACK_DAYS)).isoformat()
    try:
        raw = (history_fetch or _default_history)(ticker, start, end.isoformat())
        closes, splits = parse_history(raw, end.isoformat())
        if closes:
            out["last_close_date"], out["last_close"] = closes[-1]
        if splits:
            second: list[tuple[str, float]] = []
            try:
                second = (second_fetch or _default_second_history)(ticker, start, end.isoformat())
            except Exception as exc:
                logger.warning("Second price vendor unavailable: %s", type(exc).__name__)
            out["splits"] = check_splits(
                closes,
                splits,
                second,
                "twelve_data",
                fallback_closes=lambda: (fallback_fetch or _default_fallback_history)(ticker, start, end.isoformat()),
            )
    except Exception as exc:
        logger.warning("Price integrity check unavailable: %s", type(exc).__name__)
    out["quote"] = fetch_reference_quote(ticker, end.isoformat(), fetch=quote_fetch, now=now)
    return out


_VERDICT_TEXT = {
    "verified_adjusted": (
        "VERIFIED split-adjusted: the series is continuous across the split and two vendors agree on the share "
        "basis. The move across the split date is a real return. Do not call returns, highs/lows or moving averages "
        "from this series split-contaminated, and do not make split confirmation a trade condition."
    ),
    "adjusted_single_source": (
        "Split-adjusted according to the series itself (continuous across the split); no second vendor was "
        "available to confirm. Treat the history as usable."
    ),
    "unadjusted": (
        "NOT split-adjusted: prices jump by the split factor. Returns, averages and levels spanning this date "
        "are invalid until rescaled."
    ),
    "vendor_conflict": "Vendors disagree on the share basis. Do not use price levels spanning this date.",
    "unresolved": "Adjustment could not be determined. Treat levels spanning this date as unverified.",
}


def format_price_integrity(info: dict[str, Any] | None) -> str:
    info = info or {}
    lines: list[str] = []
    for split in info.get("splits") or []:
        cross, move = split.get("cross_vendor") or {}, (split.get("continuity") or {}).get("move")
        factor = float(split["factor"])
        line = f"- {factor:g}-for-1 share split effective {split['date']}. {_VERDICT_TEXT[split['verdict']]}"
        if move is not None:
            line += f" Close-to-close move across the split date: {move:+.1%}."
        if cross.get("days_within_2pct") is not None:
            line += (
                f" Cross-check: {cross['days_within_2pct']}/{cross['days']} closes within 2% of "
                f"{split['second_source']}."
            )
        line += (
            f" Per-share figures published before the split (EPS, price targets, share prices) may need dividing by "
            f"{factor:g} and share counts multiplying by {factor:g}; check each source's basis."
        )
        lines.append(line)
    quote = info.get("quote")
    if quote:
        line = f"- Current quote: {quote['reference_price']:.2f} at {quote['quoted_at']} ({quote['source']})."
        if info.get("last_close"):
            change = quote["reference_price"] / float(info["last_close"]) - 1
            line += (
                f" Last daily close in history: {info['last_close']:.2f} on {info['last_close_date']}; the quote is "
                f"{change:+.1%} from it. History-based levels and indicators do not include the move since that "
                "close; use the quote as the current price."
            )
        lines.append(line)
    elif _to_float(info.get("last_close")) and info.get("last_close_date"):
        # Past-date run (no point-in-time quote): the verified close is the reference price for
        # every stage, so the debate argues from the same anchor the thesis and plan will use.
        lines.append(
            f"- Reference price: last verified daily close {float(info['last_close']):.2f} on "
            f"{info['last_close_date']} (price history, not a live quote). Use it as the current price; "
            "prices quoted in analyst reports or intraday tool output do not override it."
        )
    if not lines:
        return ""
    return "PRICE INTEGRITY (checked in code, not by a model):\n" + "\n".join(lines)
