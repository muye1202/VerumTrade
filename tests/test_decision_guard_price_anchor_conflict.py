"""Regression tests: only a price the report states as the stock's price may raise
``price_anchor_conflict``. Snippets are modelled on the 2026-11 backtest pilot, where
unrelated dollar figures produced false conflicts against the real quote."""

import pytest

from verumtrade.execution.decision_guard import (
    apply_verified_close_fallback,
    build_market_snapshot,
    evaluate_data_quality_fault,
    extract_analysis_price_hint,
)


MU_QUOTE = 382.09
WMT_QUOTE = 123.06

# (label, report snippet, quote, figure the old scored-$ fallback picked)
FALSE_HINT_REPORTS = [
    (
        "stop_distance",
        "| **Trigger** | Bear: daily close < 379.69 then < 357.67. Bull: daily close > 388.29 with "
        "follow-through > 403.16 |\n| **Stop** | Outside the noise band: ≥ 1.0 ATR (≈ 7% / ~$27) "
        "from entry, or 420.14 for shorts and ~345–348 for a 357.67 break |",
        MU_QUOTE,
        27.0,
    ),
    (
        "analyst_price_target",
        "- **Crowded consensus:** ~90% bullish, $139 PT against three concurrent valuation-bear notes "
        "— low marginal buyer.",
        WMT_QUOTE,
        139.0,
    ),
    (
        "straddle_move",
        "**Options sentiment:** 2026-04-10 expiry, ATM IV 63.4% (below 67.91% realized), implied "
        "straddle move ±10.9% (≈±$43 around 395), 25-delta put-minus-call IV +5.4 pts.",
        MU_QUOTE,
        43.0,
    ),
    (
        "atr_stop_width",
        "**Volatility / liquidity:** ATR 2.92 → a stop tighter than ~1.5 ATR (~$4.40) will be "
        "noise-harvested. A normal 5–10 session span is roughly 2–3 ATR.",
        WMT_QUOTE,
        4.4,
    ),
    (
        "dividend_per_share",
        "The recovery is supply-free drift after a mechanical 03-20 flush (57.55M shares on quarterly "
        "opex + $0.248 ex-div, closing only 1 pt off the 118.02 low).",
        WMT_QUOTE,
        0.248,
    ),
    (
        "insider_sale_price",
        "- **Insider selling as signal** — Bhattia 1/22 sale at ~$388–396 is the only tranche near spot.",
        MU_QUOTE,
        388.0,
    ),
    (
        "vwap_level",
        "2. **0/5 closes above the 5-day VWAP ($118.75), price -0.86% vs it** despite +4.96% 5D.",
        117.8,
        118.75,
    ),
    (
        "revenue_and_eps",
        "Revenue grew to $11.3B and EPS reached $1.91; free cash flow per share was $2.40.",
        MU_QUOTE,
        11.3,
    ),
    (
        "percent_after_label",
        "Current price is 7% below the $410 60D high and 12% above the $340 low.",
        MU_QUOTE,
        410.0,
    ),
]


@pytest.mark.parametrize("label,report,quote,_old_hint", FALSE_HINT_REPORTS, ids=[r[0] for r in FALSE_HINT_REPORTS])
def test_unrelated_dollar_figures_never_raise_anchor_conflict(label, report, quote, _old_hint):
    assert extract_analysis_price_hint(report) is None

    snap = build_market_snapshot(symbol="TEST", market_report=report, quote={"reference_price": quote, "source": "q"})
    assert snap["analysis_price_hint"] is None
    assert snap["price_anchor_conflict"] is False
    assert snap["price_anchor_conflict_reason"] == ""


@pytest.mark.parametrize("label,report,quote,_old_hint", FALSE_HINT_REPORTS, ids=[r[0] for r in FALSE_HINT_REPORTS])
def test_unrelated_dollar_figures_do_not_conflict_with_verified_close(label, report, quote, _old_hint):
    snap = build_market_snapshot(symbol="TEST", market_report=report, quote=None)
    filled = apply_verified_close_fallback(snap, {"value": quote, "date": "2026-03-25", "source": "frozen"})
    assert filled["reference_price"] == quote
    assert not filled.get("price_anchor_conflict")


def test_actionable_decision_is_not_faulted_by_unrelated_dollar_figures():
    report = "\n".join(r[1] for r in FALSE_HINT_REPORTS)
    snap = build_market_snapshot(symbol="MU", market_report=report, quote={"reference_price": MU_QUOTE, "source": "q"})
    state = {"market_snapshot": snap, "final_trade_decision_structured": {"action": "BUY"}}
    assert evaluate_data_quality_fault(state) == ""


@pytest.mark.parametrize(
    "report",
    [
        "| Level | Value | Role |\n|---|---:|---|\n| VWAP | **122.84** | Intraday pivot |\n"
        "| Last close | **122.05** | — |\n| SMA200 | **121.78** | Headline support |",
        "The 118.02 20D low is low-participation: last close 122.05 (+1.10% vs prior 120.72).",
        "The regular session closed at $122.05, only +0.22% above the 200-day SMA.",
    ],
    ids=["markdown_table_bold", "bare_number", "closed_at"],
)
def test_stated_close_is_read_and_agrees_with_quote(report):
    assert extract_analysis_price_hint(report) == 122.05
    snap = build_market_snapshot(symbol="WMT", market_report=report, quote={"reference_price": WMT_QUOTE, "source": "q"})
    assert snap["price_anchor_conflict"] is False


def test_label_followed_by_date_or_percent_is_not_a_price():
    assert extract_analysis_price_hint("Last close 2026-03-25 printed on light volume.") is None
    assert extract_analysis_price_hint("Last close +1.10% vs prior session.") is None
    assert extract_analysis_price_hint("Last close (2026-03-25): $382.09") == 382.09
    assert extract_analysis_price_hint("Last close was 382.09.") == 382.09
    assert extract_analysis_price_hint("Last close: 1,694.98, near highs") == 1694.98


@pytest.mark.parametrize(
    "report,hint",
    [
        ("MU momentum is fading. Last close: $43.00 after the earnings gap.", 43.0),
        ("| Current price | $43.00 | Last close |", 43.0),
        # Stale pre-split share basis: the report's stated price is 10x the live quote.
        ("Shares are trading at ~$3,820.90 on the pre-split basis.", 3820.90),
    ],
    ids=["last_close_colon", "table_row", "pre_split_basis"],
)
def test_genuine_price_mismatch_still_raises_conflict(report, hint):
    snap = build_market_snapshot(symbol="MU", market_report=report, quote={"reference_price": MU_QUOTE, "source": "q"})
    assert snap["analysis_price_hint"] == hint
    assert snap["price_anchor_conflict"] is True
    assert "analysis_price_hint" in snap["price_anchor_conflict_reason"]

    state = {"market_snapshot": snap, "final_trade_decision_structured": {"action": "BUY"}}
    assert evaluate_data_quality_fault(state).startswith("data quality hard fault:")


def test_genuine_mismatch_against_verified_close_still_raises_conflict():
    snap = build_market_snapshot(symbol="MU", market_report="Last close: $43.00", quote=None)
    # No quote: the report's price is only a fallback anchor, so the verified close replaces it
    # and the report's figure is still checked against it.
    assert snap["reference_price"] == 43.0 and snap["source"] == "analysis_fallback"
    replaced = apply_verified_close_fallback(snap, {"value": MU_QUOTE, "date": "2026-03-25", "source": "frozen"})
    assert replaced["reference_price"] == MU_QUOTE and replaced["source"] == "verified_close"
    assert replaced["price_anchor_conflict"] is True

    snap = {"reference_price": None, "analysis_price_hint": 43.0, "price_anchor_missing": True}
    filled = apply_verified_close_fallback(snap, {"value": MU_QUOTE, "date": "2026-03-25", "source": "frozen"})
    assert filled["price_anchor_conflict"] is True
