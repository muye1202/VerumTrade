from typing import Annotated
import json
import logging
import inspect
import time
from contextvars import ContextVar
from threading import Lock
from uuid import uuid4

# Import from vendor-specific modules
from .vendors.local.local import get_YFin_data, get_finnhub_news, get_finnhub_company_insider_sentiment, get_finnhub_company_insider_transactions, get_simfin_balance_sheet, get_simfin_cashflow, get_simfin_income_statements, get_reddit_global_news, get_reddit_company_news
from .vendors.yfinance.y_finance import get_YFin_data_online, get_stock_stats_indicators_window, get_balance_sheet as get_yfinance_balance_sheet, get_cashflow as get_yfinance_cashflow, get_income_statement as get_yfinance_income_statement, get_insider_transactions as get_yfinance_insider_transactions
from .vendors.alpaca.alpaca import get_stock_data_alpaca, AlpacaConnectionError
from .vendors.finnhub.finnhub_vendor import get_company_news_finnhub, get_global_news_finnhub, get_news_sentiment_finnhub, get_earnings_calendar_finnhub
from .vendors.sec_edgar.sec_edgar_vendor import fetch_recent_filings, fetch_company_filings, get_company_news_sec
from .vendors.gdelt.gdelt_vendor import get_news_gdelt, get_global_news_gdelt, get_news_sentiment_gdelt
from .vendors.arctic_shift.arctic_shift_vendor import get_social_posts_reddit
from .vendors.bluesky.bluesky_vendor import get_social_posts_bluesky
from .vendors.assetfeed.assetfeed_vendor import get_social_posts_assetfeed
from verumtrade.research.envelope import MODEL_SYNTHESIS_VENDORS, label_model_synthesis
from .vendors.openai.openai import get_stock_news_openai, get_global_news_openai
from .vendors.alpha_vantage.alpha_vantage import (
    get_stock as get_alpha_vantage_stock,
    get_indicator as get_alpha_vantage_indicator,
    get_fundamentals as get_alpha_vantage_fundamentals,
    get_balance_sheet as get_alpha_vantage_balance_sheet,
    get_cashflow as get_alpha_vantage_cashflow,
    get_income_statement as get_alpha_vantage_income_statement,
    get_insider_transactions as get_alpha_vantage_insider_transactions,
    get_insider_sentiment as get_alpha_vantage_insider_sentiment,
    get_news as get_alpha_vantage_news,
    get_news_sentiment as get_alpha_vantage_news_sentiment,
)
from .vendors.alpha_vantage.alpha_vantage_common import AlphaVantageRateLimitError
from .vendors.twelve_data.twelve_data import get_indicator as get_twelve_data_indicator
from .vendors.twelve_data.twelve_data_common import TwelveDataRateLimitError
from .vendors.shared.redaction import redact_secrets
import re

logger = logging.getLogger(__name__)
_VENDOR_TELEMETRY_SCOPE: ContextVar[str] = ContextVar("vendor_telemetry_scope", default="default")
_VENDOR_TELEMETRY_EVENTS: dict[str, list[dict]] = {}
_VENDOR_TELEMETRY_LOCK = Lock()

# Configuration and routing logic
from .config import get_config

# Tools organized by category
TOOLS_CATEGORIES = {
    "core_stock_apis": {
        "description": "OHLCV stock price data",
        "tools": [
            "get_stock_data"
        ]
    },
    "technical_indicators": {
        "description": "Technical analysis indicators",
        "tools": [
            "get_indicators"
        ]
    },
    "fundamental_data": {
        "description": "Company fundamentals",
        "tools": [
            "get_fundamentals",
            "get_balance_sheet",
            "get_cashflow",
            "get_income_statement"
        ]
    },
    "news_data": {
        "description": "News (public/insiders, original/processed)",
        "tools": [
            "get_news",
            "get_global_news",
            "get_insider_sentiment",
            "get_insider_transactions",
            "get_news_sentiment",
            "get_recent_sec_filings",
        ]
    },
    "social_data": {
        "description": "Social posts (Reddit via Arctic Shift, Bluesky) and AssetFeed daily counts, point-in-time",
        "tools": [
            "get_social_posts",
        ]
    },
}

VENDOR_LIST = [
    "local",
    "alpaca",
    "yfinance",
    "twelve_data",
    "openai",
    "finnhub",
    "sec_edgar",
    "gdelt",
    "arctic_shift",
    "bluesky",
    "assetfeed",
]


_WARN_MISSING_METHODS = {"get_stock_data", "get_indicators"}


def _clip_middle_text(text: str, max_chars: int) -> str:
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    marker = f"\n...[TRUNCATED {len(text) - max_chars} chars]...\n"
    keep = max_chars - len(marker)
    if keep <= 20:
        return text[:max_chars]
    head = keep // 2
    tail = keep - head
    return text[:head] + marker + text[-tail:]


# Set while a caller needs complete vendor output for computation rather than for a prompt.
_COMPACTION_DISABLED: ContextVar[bool] = ContextVar(
    "vendor_compaction_disabled", default=False
)


def route_to_vendor_raw(method: str, *args, **kwargs):
    """``route_to_vendor`` without prompt-size compaction.

    Compaction clips the middle of long outputs to protect LLM context; numeric
    consumers (e.g. return distributions over a price series) need every row.
    """
    token = _COMPACTION_DISABLED.set(True)
    try:
        return route_to_vendor(method, *args, **kwargs)
    finally:
        _COMPACTION_DISABLED.reset(token)


def _compact_tool_output(method: str, value):
    if _COMPACTION_DISABLED.get():
        return value
    cfg = get_config()
    mode = str(cfg.get("context_budget_mode", "adaptive")).strip().lower()
    if mode == "off":
        return value

    global_cap = int(cfg.get("tool_response_max_chars", 12000))
    method_cap_map = {
        "get_news": global_cap,
        "get_global_news": global_cap,
        "get_fundamentals": int(global_cap * 1.2),
        "get_balance_sheet": int(global_cap * 1.2),
        "get_cashflow": int(global_cap * 1.2),
        "get_income_statement": int(global_cap * 1.2),
    }
    max_chars = int(method_cap_map.get(method, global_cap))

    if isinstance(value, (dict, list)):
        text = json.dumps(value, ensure_ascii=False)
    else:
        text = str(value)

    if len(text) <= max_chars:
        return value
    return _clip_middle_text(text, max_chars)


def _missing_value_summary(value) -> str | None:
    """Return a short summary if a tool result likely contains missing values."""
    if value is None:
        return "returned None"

    s = str(value)
    if not s.strip():
        return "returned empty output"

    # Common sentinel strings in this repo (and in pandas-ish outputs).
    matches = re.findall(r"\bN/A\b|\bnan\b|\bNaN\b", s)
    if matches:
        return f"contains {len(matches)} missing markers (e.g. {matches[0]})"

    return None


def _call_vendor_impl(impl_func, *args, **kwargs):
    """Call a vendor function while trimming unsupported args/kwargs.

    Some vendor implementations share a logical method name but expose different
    signatures (e.g. one accepts `ticker`, another accepts `ticker, curr_date`).
    """
    sig = inspect.signature(impl_func)
    params = list(sig.parameters.values())

    accepts_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
    accepts_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)

    if accepts_varargs:
        call_args = args
    else:
        positional_slots = sum(
            1
            for p in params
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        )
        call_args = args[:positional_slots]

    if accepts_varkw:
        call_kwargs = kwargs
    else:
        valid_kw = {
            p.name
            for p in params
            if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        }
        call_kwargs = {k: v for k, v in kwargs.items() if k in valid_kw}

    return impl_func(*call_args, **call_kwargs)


def clear_vendor_telemetry() -> None:
    scope = f"scope-{uuid4().hex}"
    _VENDOR_TELEMETRY_SCOPE.set(scope)
    with _VENDOR_TELEMETRY_LOCK:
        _VENDOR_TELEMETRY_EVENTS[scope] = []


def pop_vendor_telemetry() -> list[dict]:
    scope = _VENDOR_TELEMETRY_SCOPE.get() or "default"
    with _VENDOR_TELEMETRY_LOCK:
        events = list(_VENDOR_TELEMETRY_EVENTS.get(scope) or [])
        _VENDOR_TELEMETRY_EVENTS[scope] = []
    return events


def _append_vendor_telemetry(event: dict) -> None:
    scope = _VENDOR_TELEMETRY_SCOPE.get() or "default"
    with _VENDOR_TELEMETRY_LOCK:
        events = _VENDOR_TELEMETRY_EVENTS.setdefault(scope, [])
        events.append(event)


def _safe_result_chars(value) -> int:
    try:
        if isinstance(value, (dict, list)):
            return len(json.dumps(value, ensure_ascii=False))
        return len(str(value or ""))
    except Exception:
        return 0

# Mapping of methods to their vendor-specific implementations
VENDOR_METHODS = {
    # core_stock_apis
    "get_stock_data": {
        "alpaca": get_stock_data_alpaca,
        "yfinance": get_YFin_data_online,
        "alpha_vantage": get_alpha_vantage_stock,
        "local": get_YFin_data,
    },
    # technical_indicators
    "get_indicators": {
        "alpaca": get_stock_stats_indicators_window,
        "yfinance": get_stock_stats_indicators_window,
        "twelve_data": get_twelve_data_indicator,
        "alpha_vantage": get_alpha_vantage_indicator,
        "local": get_stock_stats_indicators_window
    },
    # fundamental_data
    "get_fundamentals": {
        "alpha_vantage": get_alpha_vantage_fundamentals,
    },
    "get_balance_sheet": {
        "alpha_vantage": get_alpha_vantage_balance_sheet,
        "yfinance": get_yfinance_balance_sheet,
        "local": get_simfin_balance_sheet,
    },
    "get_cashflow": {
        "alpha_vantage": get_alpha_vantage_cashflow,
        "yfinance": get_yfinance_cashflow,
        "local": get_simfin_cashflow,
    },
    "get_income_statement": {
        "alpha_vantage": get_alpha_vantage_income_statement,
        "yfinance": get_yfinance_income_statement,
        "local": get_simfin_income_statements,
    },
    # news_data
    "get_news": {
        "alpha_vantage": get_alpha_vantage_news,
        "finnhub": get_company_news_finnhub,
        "gdelt": get_news_gdelt,
        "sec_edgar": get_company_news_sec,
        "openai": get_stock_news_openai,
        "local": [get_finnhub_news, get_reddit_company_news],
    },
    "get_global_news": {
        "finnhub": get_global_news_finnhub,
        "gdelt": get_global_news_gdelt,
        "openai": get_global_news_openai,
        "local": get_reddit_global_news,
    },
    "get_insider_sentiment": {
        "alpha_vantage": get_alpha_vantage_insider_sentiment,
        "local": get_finnhub_company_insider_sentiment
    },
    "get_insider_transactions": {
        "alpha_vantage": get_alpha_vantage_insider_transactions,
        "yfinance": get_yfinance_insider_transactions,
        "local": get_finnhub_company_insider_transactions,
    },
    "get_news_sentiment": {
        # Fallback order matters: Finnhub's endpoint is premium-only (free keys get 403).
        "alpha_vantage": get_alpha_vantage_news_sentiment,
        "gdelt": get_news_sentiment_gdelt,
        "finnhub": get_news_sentiment_finnhub,
    },
    "get_recent_sec_filings": {
        "sec_edgar": fetch_recent_filings,
    },
    "get_social_posts": {
        "arctic_shift": get_social_posts_reddit,
        "bluesky": get_social_posts_bluesky,
        "assetfeed": get_social_posts_assetfeed,
    },
}

# Config values that switch a tool off: the router returns a short notice and calls nothing.
DISABLED_VENDOR_VALUES = {"none", "off", "disabled"}

# Vendors whose results add to, but cannot stand in for, the tool's main data.
# get_news: an issuer's 8-K list is not a news feed, so when only SEC answered,
# the fallbacks still run to supply headlines. (Ignored when every configured
# vendor is supplementary, e.g. get_news="sec_edgar".)
SUPPLEMENTARY_VENDORS = {"get_news": {"sec_edgar"}}


def _empty_result_reason(value) -> str | None:
    """Why a vendor result carries no data (so the router tries the next vendor), else None."""
    if value is None:
        return "returned None"
    if isinstance(value, str):
        return "returned empty output" if not value.strip() else None
    if isinstance(value, dict):
        if not value:
            return "returned an empty dict"
        if value.get("error"):
            return f"returned an error: {str(value.get('error'))[:200]}"
        return None
    if isinstance(value, (list, tuple)) and not value:
        return "returned an empty list"
    return None


def get_category_for_method(method: str) -> str:
    """Get the category that contains the specified method."""
    for category, info in TOOLS_CATEGORIES.items():
        if method in info["tools"]:
            return category
    raise ValueError(f"Method '{method}' not found in any category")

def get_vendor(category: str, method: str = None) -> str:
    """Get the configured vendor for a data category or specific tool method.
    Tool-level configuration takes precedence over category-level.
    """
    config = get_config()

    # Check tool-level configuration first (if method provided)
    if method:
        tool_vendors = config.get("tool_vendors", {})
        if method in tool_vendors:
            return tool_vendors[method]

    # Fall back to category-level configuration
    return config.get("data_vendors", {}).get(category, "default")

def route_to_vendor(method: str, *args, **kwargs):
    """Route method calls to appropriate vendor implementation with fallback support."""
    started = time.perf_counter()
    category = get_category_for_method(method)
    vendor_config = get_vendor(category, method)

    # Handle comma-separated vendors
    primary_vendors = [v.strip() for v in str(vendor_config).split(',') if v.strip()]

    if method not in VENDOR_METHODS:
        raise ValueError(f"Method '{method}' not supported")

    if primary_vendors and all(v.lower() in DISABLED_VENDOR_VALUES for v in primary_vendors):
        _append_vendor_telemetry(
            {
                "method": method,
                "category": category,
                "configured_vendors": primary_vendors,
                "successful_vendor": None,
                "vendor_attempt_count": 0,
                "attempts": [],
                "status": "disabled",
                "latency_ms": round((time.perf_counter() - started) * 1000.0, 3),
                "result_count": 0,
                "result_chars": 0,
            }
        )
        return f"[{method} is disabled for this run (data vendor set to '{vendor_config}'); no data was fetched.]"
    primary_vendors = [v for v in primary_vendors if v.lower() not in DISABLED_VENDOR_VALUES]

    # Get all available vendors for this method for fallback
    all_available_vendors = list(VENDOR_METHODS[method].keys())

    # Create fallback vendor list: primary vendors first, then remaining vendors as fallbacks.
    # Model-written vendors (paid LLM calls) are never implicit fallbacks; configure them explicitly.
    fallback_vendors = primary_vendors.copy()
    for vendor in all_available_vendors:
        if vendor not in fallback_vendors and vendor not in MODEL_SYNTHESIS_VENDORS:
            fallback_vendors.append(vendor)

    supplementary = set(SUPPLEMENTARY_VENDORS.get(method, ()))
    if all(v in supplementary for v in primary_vendors):
        supplementary = set()

    # Debug: Print fallback ordering
    primary_str = " → ".join(primary_vendors)
    fallback_str = " → ".join(fallback_vendors)
    logger.debug(
        "%s primary=[%s] fallback_order=[%s]",
        method,
        primary_str,
        fallback_str,
    )

    # Track results and execution state
    results = []
    has_main_result = False
    vendor_attempt_count = 0
    any_primary_vendor_attempted = False
    successful_vendor = None
    attempts: list[dict] = []

    for vendor in fallback_vendors:
        # Fallbacks only fill in when every configured (primary) vendor came back empty
        # (or only supplementary vendors answered); a multi-vendor config collects from
        # its primaries, not from the fallbacks too. One fallback is enough.
        if has_main_result and vendor not in primary_vendors:
            break
        if vendor not in VENDOR_METHODS[method]:
            if vendor in primary_vendors:
                logger.info(
                    "Vendor '%s' not supported for method '%s'; falling back.",
                    vendor,
                    method,
                )
            continue

        vendor_impl = VENDOR_METHODS[method][vendor]
        is_primary_vendor = vendor in primary_vendors
        vendor_attempt_count += 1
        attempt_started = time.perf_counter()
        attempt = {
            "vendor": vendor,
            "role": "primary" if is_primary_vendor else "fallback",
            "status": "pending",
            "implementation_count": len(vendor_impl) if isinstance(vendor_impl, list) else 1,
            "errors": [],
        }
        attempts.append(attempt)

        # Track if we attempted any primary vendor
        if is_primary_vendor:
            any_primary_vendor_attempted = True

        # Debug: Print current attempt
        vendor_type = "PRIMARY" if is_primary_vendor else "FALLBACK"
        logger.debug(
            "Attempting %s vendor '%s' for %s (attempt #%s)",
            vendor_type,
            vendor,
            method,
            vendor_attempt_count,
        )

        # Handle list of methods for a vendor
        if isinstance(vendor_impl, list):
            vendor_methods = [(impl, vendor) for impl in vendor_impl]
            logger.debug(
                "Vendor '%s' has %s implementations for %s",
                vendor,
                len(vendor_methods),
                method,
            )
        else:
            vendor_methods = [(vendor_impl, vendor)]

        # Run methods for this vendor
        vendor_results = []
        for impl_func, vendor_name in vendor_methods:
            try:
                logger.debug("Calling %s from vendor '%s'", impl_func.__name__, vendor_name)
                result = _call_vendor_impl(impl_func, *args, **kwargs)
                empty_reason = _empty_result_reason(result)
                if empty_reason:
                    # Empty or error-shaped output is not a result: let the next vendor run.
                    attempt.setdefault("empty", []).append(
                        {"implementation": impl_func.__name__, "reason": empty_reason[:300]}
                    )
                    logger.debug("%s from vendor '%s' %s", impl_func.__name__, vendor_name, empty_reason)
                    continue
                vendor_results.append(result)
                logger.debug("%s from vendor '%s' completed successfully", impl_func.__name__, vendor_name)
                    
            except AlpacaConnectionError as e:
                if vendor == "alpaca":
                    logger.debug(
                        "Alpaca market data unavailable (%s); falling back to next vendor.",
                        redact_secrets(e),
                    )
                attempt["errors"].append(
                    {"implementation": impl_func.__name__, "type": type(e).__name__, "message": redact_secrets(e)[:300]}
                )
                continue
            except AlphaVantageRateLimitError as e:
                if vendor == "alpha_vantage":
                    logger.warning(
                        "Alpha Vantage rate limit exceeded; falling back. details=%s",
                        redact_secrets(e),
                )
                # Continue to next vendor for fallback
                attempt["errors"].append(
                    {"implementation": impl_func.__name__, "type": type(e).__name__, "message": redact_secrets(e)[:300]}
                )
                continue
            except TwelveDataRateLimitError as e:
                if vendor == "twelve_data":
                    logger.warning(
                        "Twelve Data rate limit exceeded; falling back. details=%s",
                        redact_secrets(e),
                    )
                attempt["errors"].append(
                    {"implementation": impl_func.__name__, "type": type(e).__name__, "message": redact_secrets(e)[:300]}
                )
                continue
            except Exception as e:
                # Log error but continue with other implementations
                logger.warning(
                    "%s from vendor '%s' failed: %s",
                    impl_func.__name__,
                    vendor_name,
                    redact_secrets(e),
                )
                attempt["errors"].append(
                    {"implementation": impl_func.__name__, "type": type(e).__name__, "message": redact_secrets(e)[:300]}
                )
                continue

        # Model-written fallbacks keep their class so they never pass as primary data.
        if vendor_results and vendor in MODEL_SYNTHESIS_VENDORS:
            vendor_results = [label_model_synthesis(str(vr), vendor) for vr in vendor_results]

        # Add this vendor's results
        if vendor_results:
            attempt["status"] = "success"
            attempt["result_count"] = len(vendor_results)
            attempt["result_chars"] = sum(_safe_result_chars(vr) for vr in vendor_results)
            attempt["latency_ms"] = round((time.perf_counter() - attempt_started) * 1000.0, 3)
            results.extend(vendor_results)
            if vendor not in supplementary:
                has_main_result = True
            successful_vendor = vendor
            attempt["supplementary"] = vendor in supplementary
            result_summary = f"Got {len(vendor_results)} result(s)"
            logger.debug("Vendor '%s' succeeded - %s", vendor, result_summary)

            # Always warn when market-data/indicator tools return N/A/NaN, so users
            # can diagnose bad dates, rate limits, missing data, etc.
            if method in _WARN_MISSING_METHODS:
                for idx, vr in enumerate(vendor_results, start=1):
                    summary = _missing_value_summary(vr)
                    if summary:
                        logger.warning(
                            "%s vendor '%s' result #%s %s. "
                            "This can indicate a non-trading day, missing vendor data, or a failed upstream call.",
                            method,
                            vendor,
                            idx,
                            summary,
                        )
            
            # Stopping logic: Stop after first successful vendor for single-vendor configs
            # Multiple vendor configs (comma-separated) may want to collect from multiple sources
            if len(primary_vendors) == 1 and has_main_result:
                logger.debug(
                    "Stopping after successful vendor '%s' (single-vendor config)",
                    vendor,
                )
                break
        else:
            attempt["status"] = "error" if attempt.get("errors") else "empty"
            logger.debug("Vendor '%s' produced no results for %s", vendor, method)
            attempt["latency_ms"] = round((time.perf_counter() - attempt_started) * 1000.0, 3)

    # Final result summary
    if not results:
        logger.error(
            "All %s vendor attempts failed for method '%s'",
            vendor_attempt_count,
            method,
        )
        _append_vendor_telemetry(
            {
                "method": method,
                "category": category,
                "configured_vendors": primary_vendors,
                "successful_vendor": None,
                "vendor_attempt_count": vendor_attempt_count,
                "attempts": attempts,
                "status": "error",
                "latency_ms": round((time.perf_counter() - started) * 1000.0, 3),
                "result_count": 0,
                "result_chars": 0,
            }
        )
        raise RuntimeError(f"All vendor implementations failed for method '{method}'")
    else:
        logger.debug(
            "Method '%s' completed with %s result(s) from %s vendor attempt(s)",
            method,
            len(results),
            vendor_attempt_count,
        )

    # Return single result if only one, otherwise concatenate as string, then compact.
    if len(results) == 1:
        final_result = _compact_tool_output(method, results[0])
    else:
        # Convert all results to strings and concatenate
        merged = '\n'.join(str(result) for result in results)
        final_result = _compact_tool_output(method, merged)
    if isinstance(final_result, str):
        # Vendor text can quote a request URL; never pass an API key on to a prompt or a log.
        final_result = redact_secrets(final_result, full_patterns=False)

    _append_vendor_telemetry(
        {
            "method": method,
            "category": category,
            "configured_vendors": primary_vendors,
            "successful_vendor": successful_vendor,
            "vendor_attempt_count": vendor_attempt_count,
            "attempts": attempts,
            "status": "success",
            "latency_ms": round((time.perf_counter() - started) * 1000.0, 3),
            "result_count": len(results),
            "result_chars": _safe_result_chars(final_result),
        }
    )
    return final_result
