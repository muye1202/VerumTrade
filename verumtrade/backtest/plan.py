"""Which tickers and dates are tested, and why. Selection never uses post-date outcomes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# The decision is made after the close of the as-of date. Everything public by this time is
# visible; the first tradable price is the next session's open. 18:30 ET is after EDGAR's 17:30
# same-day filing cutoff, so "filed on or before the as-of date" and "known at decision time" agree.
DECISION_TIME_ET = "18:30"

DATA_START = "2015-01-01"
DATA_END = "2026-11-23"  # last completed session when the store was built
NEWS_START = "2025-12-01"  # Finnhub's free tier serves one rolling year
NEWS_END = "2026-11-23"
FILINGS_START = "2025-01-01"
FINRA_START = "2025-12-15"
SHORT_INTEREST_START = "2025-11-01"

PRIMARY_HORIZON = 10  # trading days; the pipeline's default holding period is 1-2 weeks
HORIZONS = (5, 10)

MODEL_NOTES = {
    "deepseek-flash": {
        "label": "DeepSeek V4.1 Flash (alias currently served by the 1017 build)",
        "training_cutoff": None,
        "released": "2026-09-10",
        "latest_build": "2026-10-17",
        "note": (
            "No published training cutoff was found. The 2026-10-17 build date is an upper bound on what the "
            "weights can contain, so only outcome windows after it are free of possible memorized outcomes."
        ),
    }
}


@dataclass(frozen=True)
class TickerPick:
    ticker: str
    sector_etf: str
    reason: str


@dataclass(frozen=True)
class DatePick:
    date: str
    reason: str


TICKERS: tuple[TickerPick, ...] = (
    TickerPick("SNDK", "SMH", "Short price history (listed Feb 2025) and an 8:1 split on 2026-11-20, after every as-of date: tests as-of price rescaling and thin-history handling."),
    TickerPick("MU", "SMH", "Memory cyclical already used in live runs, so behaviour can be compared; curated peer basket."),
    TickerPick("NVDA", "SMH", "Mega-cap with the heaviest news flow: tests evidence triage and crowding/pullback logic."),
    TickerPick("NFLX", "XLC", "10:1 split on 2025-11-17, inside every run's 400-day look-back: the only pick that exercises the split-verification code."),
    TickerPick("PNC", "XLF", "Bank: fundamentals without gross margin or inventory. Replaces JPM, whose ~26k structured-note filings a year break read_sec_filing (it scans only the 400 newest filings)."),
    TickerPick("CVX", "XLE", "Energy, commodity-driven. Replaces XOM, whose SEC CIK changed in July 2026, splitting its filing and XBRL history."),
    TickerPick("LLY", "XLV", "Health care with regulatory and product catalysts, outside the semiconductor cluster."),
    TickerPick("WMT", "XLP", "Low-volatility staple where abstaining is often reasonable: tests HOLD quality."),
)

# Dates come from a mechanical rule over the weekly grid of Wednesdays (``date_rule``), using only
# information known on each date (trailing SPY return), never what happened next:
#   1. first and last Wednesday after the model build date whose 10-session window has elapsed;
#   2. before the model release, the Wednesdays with the lowest and highest trailing 20-day SPY return.
DATES: tuple[DatePick, ...] = (
    DatePick("2026-03-25", "Lowest trailing 20-day SPY return on the pre-release grid (-5.2%, VIX 25, below the 200-day average): stressed tape."),
    DatePick("2026-04-29", "Highest trailing 20-day SPY return on the pre-release grid (+9.4%, VIX 19): strong rebound tape."),
    DatePick("2026-10-21", "First Wednesday after the model build date: flat tape near highs, VIX 17."),
    DatePick("2026-11-04", "Last Wednesday with an elapsed 10-session window: mild pullback, VIX 17."),
)
DATE_GRID_START = "2026-01-28"  # leaves at least 45 days of stored news before the first candidate

PILOT_TICKERS = ("MU", "WMT")
PILOT_DATES = ("2026-03-25", "2026-10-21")

SECTOR_ETFS = ("XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "XLRE", "XLC")
PRICE_ONLY = tuple(dict.fromkeys((
    "SPY", "QQQ", "IWM", "DIA", *SECTOR_ETFS, "SMH", "HYG", "LQD",
    "IWF", "IWD", "MTUM", "SPLV", "EWY", "EWT", "EWJ", "FXI",
    "^VIX", "^IRX", "^TNX", "^TYX", "DX-Y.NYB", "JPY=X", "CL=F", "BZ=F", "GC=F", "HG=F", "BTC-USD", "ETH-USD",
    # peers the pipeline resolves for the picks, plus the two replaced proposals
    "WDC", "STX", "AMD", "AVGO", "MRVL", "INTC", "TSM", "QCOM", "ARM", "AAPL", "MSFT", "GOOGL", "GOOG",
    "AMZN", "META", "TSLA", "NVO", "AVTR", "BDX", "STE", "JPM", "XOM",
)))
# Not US exchange sessions: their daily bar for the as-of date is still open at decision time.
NON_EQUITY = {"^IRX", "^TNX", "^TYX", "DX-Y.NYB", "JPY=X", "CL=F", "BZ=F", "GC=F", "HG=F", "BTC-USD", "ETH-USD"}
PEER_FILERS = ("WDC", "STX", "AMD", "AVGO", "MRVL", "INTC", "QCOM", "ARM", "AAPL", "MSFT", "GOOGL", "AVTR", "BDX", "STE")

ARMS: dict[str, dict[str, Any]] = {
    "current": {
        "description": "Thesis-compiler scenarios with the research controller (pipeline defaults).",
        "env": {"VERUMTRADE_SCENARIO_MODE": "thesis", "VERUMTRADE_RESEARCH_CONTROLLER_ENABLED": "true"},
    },
    "legacy": {
        "description": "Pre-Stage-2/3 baseline: setup-template scenarios, no thesis compiler, no research controller.",
        # scenario_mode alone is not enough: a valid compiled thesis wins over the legacy heuristic.
        "env": {
            "VERUMTRADE_SCENARIO_MODE": "legacy_heuristic",
            "VERUMTRADE_THESIS_COMPILER_ENABLED": "false",
            "VERUMTRADE_RESEARCH_CONTROLLER_ENABLED": "false",
        },
    },
    "legacy_fallback": {
        "description": "Legacy heuristic only when no valid thesis compiles; no research controller.",
        "env": {"VERUMTRADE_SCENARIO_MODE": "legacy_heuristic", "VERUMTRADE_RESEARCH_CONTROLLER_ENABLED": "false"},
    },
    "no_controller": {
        "description": "Thesis-compiler scenarios, research controller off (isolates the controller).",
        "env": {"VERUMTRADE_SCENARIO_MODE": "thesis", "VERUMTRADE_RESEARCH_CONTROLLER_ENABLED": "false"},
    },
}

LLM = {"llm_provider": "deepseek", "backend_url": "https://api.deepseek.com/v1", "model": "deepseek-flash"}
DATA_VENDORS = {
    "core_stock_apis": "yfinance",
    "technical_indicators": "twelve_data",
    "fundamental_data": "yfinance",
    "news_data": "finnhub",
    # The frozen store has no social archive; "none" keeps get_social_posts off the live hosts.
    "social_data": "none",
}

# Measured on an earlier live run; used only for estimates until real runs exist.
PER_RUN = {"minutes": 23.0, "llm_calls": 44, "input_tokens": 413_000, "output_tokens": 238_000}
# USD per million tokens as (off_peak, peak), from secondary sources; confirm before a paid run.
PRICES = {"deepseek-flash": {"input": (0.15, 0.30), "output": (0.60, 1.20)}}


def sector_etf(ticker: str) -> str:
    return next((t.sector_etf for t in TICKERS if t.ticker == ticker), "SPY")


def leakage_label(as_of: str, model: str = LLM["model"]) -> str:
    """Could the model's weights already contain what happened after ``as_of``?"""
    info = MODEL_NOTES.get(model) or {}
    if info.get("training_cutoff"):
        return "clean" if as_of > info["training_cutoff"] else "may_leak"
    if not info.get("latest_build"):
        return "unknown_model_cutoff"
    return "clean_after_model_build" if as_of > info["latest_build"] else "may_leak"


def date_rule(spy_closes: list[tuple[str, float]], *, released: str, build: str, horizon: int = PRIMARY_HORIZON) -> list[str]:
    """The mechanical date rule, reproducible from SPY closes alone."""
    from datetime import date as _date

    index = {d: i for i, (d, _) in enumerate(spy_closes)}
    grid = [
        d for d, _ in spy_closes
        if d >= DATE_GRID_START and _date.fromisoformat(d).weekday() == 2 and index[d] + horizon < len(spy_closes)
    ]
    after = [d for d in grid if d > build]
    before = [d for d in grid if index[d] >= 20 and spy_closes[min(index[d] + horizon, len(spy_closes) - 1)][0] < released]

    def trailing(day: str) -> float:
        i = index[day]
        return spy_closes[i][1] / spy_closes[i - 20][1] - 1.0

    picks = [min(before, key=trailing), max(before, key=trailing), after[0], after[-1]]
    return sorted(dict.fromkeys(picks))


@dataclass(frozen=True)
class RunSpec:
    arm: str
    ticker: str
    date: str
    repeat: int

    @property
    def run_id(self) -> str:
        return f"{self.arm}/{self.ticker}/{self.date}/r{self.repeat}"


def expand(arms: list[str], tickers: list[str], dates: list[str], repeats: int) -> list[RunSpec]:
    """Repeats outermost and arms innermost, so an interrupted or budget-capped set stays paired."""
    return [
        RunSpec(arm, ticker, day, rep)
        for rep in range(1, repeats + 1)
        for day in dates
        for ticker in tickers
        for arm in arms
    ]
