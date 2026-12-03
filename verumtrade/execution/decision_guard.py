from __future__ import annotations

import re
from typing import Any, Dict, Optional

from verumtrade.utils.market_session import now_et, session_close_et


_NUMBER_PATTERN = r"([-+]?\d[\d,]*(?:\.\d+)?)"


def _to_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip()
    if not s:
        return None
    if s.upper() in {"N/A", "NA", "NONE", "-"}:
        return None
    m = re.search(_NUMBER_PATTERN, s.replace("%", ""))
    if not m:
        return None
    try:
        return float(m.group(1).replace(",", ""))
    except Exception:
        return None


# A price the report explicitly states as the stock's last/current price. The gap
# between the label and the number may not contain "%" (so "current price is 7% below
# the $410 high" is not read as 410), and a bare number must not be a percentage or
# the start of a date.
_PRICE_LABEL = r"(?:last close|current price|closing price)"
_NOT_PERCENT = r"(?!\d|[.,]\d|\s*%|[-/]\d)"
# A bare "close" is the stock's close unless it names another session or a condition.
_BARE_CLOSE_GUARD = (
    r"(?<![\w-])(?<!prior )(?<!previous )(?<!prev )(?<!prior day )(?<!yesterday's )(?<!weekly )"
    r"(?<!monthly )(?<!stop )(?<!target )(?<!a )(?<!any )(?<!daily )(?<!3 )"
)


def extract_last_close_from_market_report(market_report: str) -> Optional[float]:
    text = str(market_report or "")
    patterns = [
        # "Last close: 412", "| Last close | **122.05** |", "last close of 122.05", "last close $43"
        rf"\b{_PRICE_LABEL}\b\s*\**\s*(?:[:|=]|\bof\b|\bwas\b|\bat\b|\bis\b)?\s*\**\s*~?\$?\s*{_NUMBER_PATTERN}{_NOT_PERCENT}",
        # "Current price for SNDK is $1,694.98"
        rf"\b{_PRICE_LABEL}\b[^$\n%]{{0,48}}\$\s*{_NUMBER_PATTERN}{_NOT_PERCENT}",
        rf"\b(?:sitting|trading|closed) at\s*\**\s*~?\$\s*{_NUMBER_PATTERN}{_NOT_PERCENT}",
        # Bare "Close 731.58 vs SMA50", "| Close | 731.58 |", "close: $731.58", "the close was 731.58".
        # Not "prior/previous close" (another session) and not "close above/below/> 876" (a trigger).
        rf"{_BARE_CLOSE_GUARD}\bclose\b\s*\**\s*(?:[:=]|\bwas\b)?\s*\**\s*\|?\s*\**\s*~?\$?\s*{_NUMBER_PATTERN}{_NOT_PERCENT}",
    ]
    for pat in patterns:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            try:
                return float(m.group(1).replace(",", ""))
            except Exception:
                continue
    return None


def extract_analysis_price_hint(market_report: str) -> Optional[float]:
    """Price the report itself states as the current/last price, used for anchor-conflict checks.

    Only an explicitly labelled price counts. Other dollar figures in a report (price
    targets, stop distances, straddle moves, dividends, VWAPs, insider sale prices) are
    not the stock's price, and comparing them with the quote raised false conflicts.
    """
    return extract_last_close_from_market_report(market_report)


def build_market_snapshot(
    *,
    symbol: str,
    market_report: str = "",
    quote: Optional[Dict[str, Any]] = None,
    structured_decision: Optional[Dict[str, Any]] = None,
    snapshot_source: str = "executor_quote_first",
) -> Dict[str, Any]:
    bid = _to_float((quote or {}).get("bid_price"))
    ask = _to_float((quote or {}).get("ask_price"))
    last_trade = _to_float((quote or {}).get("last_trade_price"))
    quote_ref = _to_float((quote or {}).get("reference_price"))
    quote_source = str((quote or {}).get("source") or "").strip() or None

    quote_mid = None
    if bid is not None and ask is not None and bid > 0 and ask > 0:
        quote_mid = (bid + ask) / 2.0
    quote_price = last_trade or quote_mid or ask or bid or quote_ref

    last_close = extract_last_close_from_market_report(market_report)
    analysis_hint = extract_analysis_price_hint(market_report)

    source_mode = str(snapshot_source or "executor_quote_first").strip().lower()
    reference_price = None
    source = None
    if source_mode == "executor_quote_first":
        if quote_price:
            reference_price = float(quote_price)
            source = quote_source or "alpaca_latest_quote"
        elif last_close:
            reference_price = float(last_close)
            source = "analysis_fallback"
    else:
        if last_close:
            reference_price = float(last_close)
            source = "analysis_fallback"
        elif quote_price:
            reference_price = float(quote_price)
            source = quote_source or "alpaca_latest_quote"

    anchor_conflict = False
    anchor_conflict_reason = ""
    if isinstance(reference_price, (int, float)) and isinstance(analysis_hint, (int, float)):
        ref = float(reference_price)
        hint = float(analysis_hint)
        if ref > 0 and hint > 0:
            rel_gap = abs(ref - hint) / ref
            if rel_gap > MAX_ANCHOR_GAP:
                anchor_conflict = True
                anchor_conflict_reason = (
                    f"reference_price ({ref:.4f}) and analysis_price_hint ({hint:.4f}) "
                    f"diverge by {rel_gap:.1%}"
                )

    return {
        "symbol": str(symbol or "").upper(),
        "asof": now_et().isoformat(),
        "source": source or ANALYSIS_FALLBACK_SOURCE,
        "reference_price": reference_price,
        "bid": bid,
        "ask": ask,
        "last_close": last_close,
        "analysis_price_hint": analysis_hint,
        "price_anchor_missing": reference_price is None,
        "price_anchor_conflict": anchor_conflict,
        "price_anchor_conflict_reason": anchor_conflict_reason,
        "reference_price_time": (quote or {}).get("quoted_at"),
    }


VERIFIED_CLOSE_SOURCE = "verified_close"
ANALYSIS_FALLBACK_SOURCE = "analysis_fallback"
# Prices that describe the market but are not executable quotes: LIMIT orders only.
NON_EXECUTABLE_SOURCES = frozenset({VERIFIED_CLOSE_SOURCE, "finnhub_quote"})
# Anchors a verified close outranks: a price quoted in an analyst report is prose, not market data
# (it may be an intraday VWAP-tool price or a stale figure), so the price-history close replaces it.
CLOSE_REPLACEABLE_SOURCES = frozenset({ANALYSIS_FALLBACK_SOURCE})
MAX_ANCHOR_GAP = 0.35
MIN_ANCHOR_GAP = 0.05


def stale_anchor_gap_limit(daily_volatility: Any) -> float:
    """How far a prior close may sit from the observed price: two daily sigmas, within [5%, 35%]."""
    vol = _to_float(daily_volatility)
    if vol is None or vol <= 0:
        return MAX_ANCHOR_GAP
    return min(MAX_ANCHOR_GAP, max(MIN_ANCHOR_GAP, 2.0 * vol))


def reference_quote_from_state(state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The run's point-in-time quote, if the analysis date was today."""
    quote = (state.get("price_integrity") or {}).get("quote")
    return dict(quote) if isinstance(quote, dict) and _to_float(quote.get("reference_price")) else None


def verified_close_from_state(state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Last close on or before the analysis date, from verified daily price history.

    The thesis compiler's ``price_context`` wins once it has run. Before that (analysts,
    bull/bear debate, research manager) the close comes from ``price_integrity``, built from
    a daily series before any model runs, so every stage of a past-date run shares one anchor
    instead of a price parsed out of report prose.
    """
    context = state.get("price_context") or {}
    close = _to_float(context.get("last_close"))
    if close is not None and close > 0:
        return {"value": close, "date": str(context.get("last_close_date") or ""),
                "source": str(context.get("source") or ""),
                "daily_volatility": _to_float(context.get("daily_volatility"))}
    integrity = state.get("price_integrity") or {}
    close = _to_float(integrity.get("last_close"))
    if close is None or close <= 0:
        return None
    return {"value": close, "date": str(integrity.get("last_close_date") or ""), "source": "price_integrity",
            "daily_volatility": None}


def canonical_market_snapshot(
    state: Dict[str, Any],
    *,
    symbol: str = "",
    market_report: Optional[str] = None,
    snapshot_source: str = "executor_quote_first",
) -> Dict[str, Any]:
    """The run's market snapshot for a prompt: the state's snapshot, or one built from the
    point-in-time quote and the market report, anchored on the verified close when no quote
    backs it (see ``apply_verified_close_fallback``)."""
    snapshot = state.get("market_snapshot") or build_market_snapshot(
        symbol=symbol or str(state.get("company_of_interest") or ""),
        market_report=str(state.get("market_report") or "") if market_report is None else market_report,
        quote=reference_quote_from_state(state),
        structured_decision=None,
        snapshot_source=snapshot_source,
    )
    return apply_verified_close_fallback(snapshot, verified_close_from_state(state))


def apply_verified_close_fallback(
    snapshot: Optional[Dict[str, Any]],
    verified_close: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Anchor the snapshot on a verified historical close when no quote backs it.

    Fills a missing reference price, and replaces a price that only came from an analyst
    report (``analysis_fallback``); that price is kept as ``analysis_price_hint`` for the
    conflict check. Never overrides a quote. The anchored snapshot is labelled so reports
    and execution can tell a close-based anchor from a live quote.
    """
    snap = dict(snapshot or {})
    if not verified_close:
        return snap
    existing = _to_float(snap.get("reference_price"))
    existing_source = str(snap.get("source") or "")
    if existing and existing_source not in CLOSE_REPLACEABLE_SOURCES:
        return snap
    close = _to_float(verified_close.get("value"))
    if close is None or close <= 0:
        return snap
    if existing:
        snap["replaced_reference_price"] = {"value": existing, "source": existing_source}
        if snap.get("analysis_price_hint") is None:
            snap["analysis_price_hint"] = existing
        # last_close came from the same report text; the verified close supersedes it.
        snap["last_close"] = close
    snap.update(
        {
            "reference_price": close,
            "source": VERIFIED_CLOSE_SOURCE,
            "reference_price_date": verified_close.get("date") or None,
            "reference_price_origin": f"{verified_close.get('source') or 'price_history'} close",
            "price_anchor_missing": False,
        }
    )
    close_et = session_close_et(verified_close.get("date"))
    if close_et is not None:
        # The snapshot describes that close, not the moment the run happened to execute.
        snap["asof"] = close_et.isoformat()
    if snap.get("last_close") is None:
        snap["last_close"] = close
    hint = _to_float(snap.get("analysis_price_hint"))
    if hint and hint > 0:
        gap = abs(close - hint) / close
        if gap > stale_anchor_gap_limit(verified_close.get("daily_volatility")):
            snap["price_anchor_conflict"] = True
            snap["price_anchor_conflict_reason"] = (
                f"reference_price ({close:.4f}) and analysis_price_hint ({hint:.4f}) diverge by {gap:.1%}"
            )
    return snap


def _decision_has_actionable_order(structured_decision: Any) -> bool:
    if not isinstance(structured_decision, dict):
        return False
    action = str(structured_decision.get("action") or "").strip().upper()
    if action in {"BUY", "SELL"}:
        return True
    for branch in structured_decision.get("execution_plan") or []:
        if not isinstance(branch, dict):
            continue
        template = branch.get("action_template") or {}
        if isinstance(template, dict) and str(template.get("action") or "").strip().upper() in {"BUY", "SELL"}:
            return True
    default_action = structured_decision.get("default_action")
    if isinstance(default_action, dict):
        return str(default_action.get("action") or "").strip().upper() in {"BUY", "SELL"}
    return False


def evaluate_data_quality_fault(final_state: Dict[str, Any]) -> str:
    """Return a hard-fault message when actionable decisions rely on unsafe data."""
    structured = final_state.get("final_trade_decision_structured")
    if not _decision_has_actionable_order(structured):
        return ""

    reasons: list[str] = []
    snapshot = final_state.get("market_snapshot") or {}
    if snapshot.get("price_anchor_missing") or snapshot.get("reference_price") is None:
        reasons.append("price anchor unavailable")
    if snapshot.get("price_anchor_conflict"):
        reasons.append(str(snapshot.get("price_anchor_conflict_reason") or "price anchor conflict"))

    bundle = final_state.get("catalyst_event_bundle") or {}
    if isinstance(bundle, dict):
        quality = bundle.get("bundle_quality") or {}
        gate = str(quality.get("quality_gate") or "").strip().lower()
        contamination = quality.get("max_source_contamination")
        if gate in {"failed", "contaminated"}:
            suffix = f" (max_source_contamination={contamination})" if contamination is not None else ""
            reasons.append(f"catalyst bundle quality_gate={gate}{suffix}")

    for key in ("market_ledger", "sentiment_ledger", "news_ledger", "fundamentals_ledger"):
        ledger = final_state.get(key) or {}
        flags = ledger.get("critic_flags") if isinstance(ledger, dict) else []
        if "missing_or_invalid_analyst_ledger_json" in set(flags or []):
            reasons.append(f"{key} recovered from invalid analyst ledger JSON")

    if not reasons:
        return ""
    return "data quality hard fault: " + "; ".join(dict.fromkeys(reasons))
