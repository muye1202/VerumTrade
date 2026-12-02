"""Regression tests for the two problems found in the SNDK paid validation rerun (run_v4)."""

from __future__ import annotations

from verumtrade.execution.decision_guard import (
    apply_verified_close_fallback,
    build_market_snapshot,
)
from verumtrade.graph.debate_schema import citable_evidence_ids, evidence_aliases_from_state
from verumtrade.graph.plan_patch_schema import (
    patch_target_prompt_rule,
    short_setup_problem,
    validate_plan_patches,
)
from verumtrade.research.thesis import thesis_price_anchor

# --- 1. Reference price: a report-quoted price must not beat the verified close -------------

# run_v4: the market analyst quoted the intraday VWAP tool's "current price"; the 11/27 close was 85.36.
V4_MARKET_REPORT = "SNDK intraday: Current price for SNDK is $84.90, below session VWAP $86.12."
V4_PRICE_CONTEXT = {"last_close": 85.36, "last_close_date": "2026-11-27", "source": "get_stock_data", "daily_volatility": 0.067}
V4_VERIFIED_CLOSE = {"value": 85.36, "date": "2026-11-27", "source": "get_stock_data", "daily_volatility": 0.067}


def _v4_snapshot():
    return build_market_snapshot(symbol="SNDK", market_report=V4_MARKET_REPORT, quote=None)


def test_report_quoted_price_is_only_an_analysis_fallback():
    snap = _v4_snapshot()
    assert snap["source"] == "analysis_fallback" and snap["reference_price"] == 84.9


def test_verified_close_replaces_report_quoted_price_on_past_date_run():
    anchored = apply_verified_close_fallback(_v4_snapshot(), V4_VERIFIED_CLOSE)
    assert anchored["source"] == "verified_close"
    assert anchored["reference_price"] == 85.36 and anchored["last_close"] == 85.36
    assert anchored["reference_price_date"] == "2026-11-27"
    # Stamped at the analysis date's close, not the wall clock.
    assert anchored["asof"].startswith("2026-11-27T16:00:00")
    # The analyst's figure is kept for the conflict check and the audit trail.
    assert anchored["analysis_price_hint"] == 84.9
    assert anchored["replaced_reference_price"] == {"value": 84.9, "source": "analysis_fallback"}
    assert anchored["price_anchor_conflict"] is False  # 0.5% apart is not a conflict


def test_thesis_reference_price_uses_verified_close_over_report_price():
    price, ref, update = thesis_price_anchor(_v4_snapshot(), V4_PRICE_CONTEXT)
    assert price == 85.36
    assert ref == "price_context.last_close@2026-11-27"
    assert update["market_snapshot"]["source"] == "verified_close"


def test_quote_still_wins_over_verified_close():
    snap = build_market_snapshot(
        symbol="SNDK", market_report=V4_MARKET_REPORT, quote={"reference_price": 86.0, "source": "finnhub_quote"}
    )
    assert apply_verified_close_fallback(snap, V4_VERIFIED_CLOSE)["reference_price"] == 86.0
    price, ref, update = thesis_price_anchor(snap, V4_PRICE_CONTEXT)
    assert price == 86.0 and ref == "market_snapshot.reference_price" and update == {}


def test_verified_close_anchor_is_idempotent():
    once = apply_verified_close_fallback(_v4_snapshot(), V4_VERIFIED_CLOSE)
    assert apply_verified_close_fallback(once, V4_VERIFIED_CLOSE) == once


# --- 2. Risk patches citing evidence-graph inference IDs --------------------------------------

PLAN = {
    "plan_id": "trader_plan_v1",
    "action": "HOLD",
    "execution_mode": "wait_for_trigger",
    "order_type": "MARKET",
    "position_size_pct": None,
    "entry_condition": "await_reference_price",
    "stop_loss": None,
    "take_profit": None,
}
LEDGER = [
    {"evidence_id": "E-MKT-003", "source_ref": "price_action_summary_003", "source_node_id": "fact_market_price_action_summary_003"},
    {"evidence_id": "E-MKT-004", "source_ref": "price_action_summary_004", "source_node_id": "fact_market_price_action_summary_004"},
    {"evidence_id": "E-FUN-001", "source_ref": "fundamentals_001", "source_node_id": "fact_fundamentals_001"},
    {"evidence_id": "E-SEN-009", "source_ref": "stale_social_009", "source_node_id": "fact_sentiment_009"},
]
ADMISSIBILITY = {"rejected_evidence": [{"evidence_id": "E-SEN-009", "reason": "stale"}]}
STATE = {
    "trader_plan_v1": PLAN,
    "evidence_ledger": LEDGER,
    "admissibility_report": ADMISSIBILITY,
    "evidence_graph": {
        "facts": [],
        "inferences": [
            {
                "id": "inf_market_001",
                "claim": "The 11/27 +16% was a low-participation relief rally",
                "depends_on": ["fact_market_price_action_summary_003", "fact_market_price_action_summary_004"],
            },
            # Rests only on rejected (stale) evidence.
            {"id": "inf_sentiment_001", "claim": "Retail chatter is euphoric", "depends_on": ["fact_sentiment_009"]},
        ],
    },
}
NO_TRADE_GATE = (
    "NO_NEW_EXPOSURE_0PCT: HOLD_UNTIL_FREEZE_LIFTED_AND_TERMS_DISCLOSED; "
    "NO_LONG_OR_SHORT_AUTHORIZED_BEFORE_THESE_CONDITIONS; OTHERWISE_REMAIN_FLAT"
)


def _patch(evidence_ids, new_value=NO_TRADE_GATE, patch_id="safe_sndk_no_trade_gate_003"):
    return {
        "patch_id": patch_id,
        "author": "safe_analyst",
        "expected_effect": "No new exposure through the event window.",
        "target_plan_version": "trader_plan_v1",
        "patch_type": "modify",
        "field": "entry_condition",
        "old_value": "await_reference_price",
        "new_value": new_value,
        "evidence_ids": evidence_ids,
        "reason": "Event freeze: no new exposure until terms are disclosed.",
        "materiality": "high",
    }


def _validate(patches):
    return validate_plan_patches(
        patches,
        trader_plan=PLAN,
        evidence_ids=citable_evidence_ids(LEDGER, ADMISSIBILITY),
        evidence_aliases=evidence_aliases_from_state(STATE, LEDGER),
    )


def test_patch_citing_traced_inference_id_is_accepted():
    [result] = _validate([_patch(["inf_market_001", "E-FUN-001"])])
    assert result["valid"], result["reason"]
    assert result["normalized"]["evidence_trace"] == {"inf_market_001": ["E-MKT-003", "E-MKT-004"]}


def test_inference_backed_only_by_rejected_evidence_is_refused():
    [result] = _validate([_patch(["inf_sentiment_001"])])
    assert not result["valid"]
    assert "do not trace to admitted ledger evidence: inf_sentiment_001" in result["reason"]


def test_truly_unknown_ids_are_still_rejected():
    [result] = _validate([_patch(["inf_market_999", "E-FUN-001"])])
    assert not result["valid"] and result["reason"] == "unknown evidence_ids: inf_market_999"


def test_without_aliases_inference_ids_stay_unknown():
    [result] = validate_plan_patches(
        [_patch(["inf_market_001"])], trader_plan=PLAN, evidence_ids=citable_evidence_ids(LEDGER, ADMISSIBILITY)
    )
    assert result["reason"] == "unknown evidence_ids: inf_market_001"


# --- Long-only: short setups in patches (side note from the rerun) -----------------------------

V4_SHORT_VALUES = [
    "short_on_failed_retest_at_90.86_or_close_below_86.43_with_stop_above_100_and_first_target_67.02",
    "remain_flat_until_after_MU_2026-12-17; then_short_only_on_failed_retest_at_90.86; stop_above_100; target_67.02",
    "AFTER_MU_PRINT: HOLD_0PCT_UNTIL_FAILED_RETEST_AT_90.86; THEN_EXECUTE_SHORT_WITH_HARD_MAX_LOSS_2PCT_TARGET_67.02",
    "AFTER_FREEZE_LIFTED_ALLOW_ONLY_SMALL_TACTICAL_SHORT_IF_PRICE_FAILS_AT_90.86",
    "LONG_REVIEW_ONLY_ON_CLOSE_ABOVE_100.00; SHORT_REVIEW_ONLY_ON_FAILED_RETEST_AT_90.86_TARGET_67.02",
]


def test_short_setups_are_detected():
    for value in V4_SHORT_VALUES:
        assert short_setup_problem(value), value


def test_non_setup_mentions_of_short_pass():
    for value in [
        NO_TRADE_GATE,
        "Short interest is 3.8% with 0.5 days to cover; no squeeze fuel.",
        "Wait for a short-term pullback to 82.12, then buy on a close above VWAP.",
        "Never short this name; stay flat until the 8-K terms are disclosed.",
    ]:
        assert not short_setup_problem(value), value


def test_patch_proposing_short_setup_is_rejected_even_with_valid_evidence():
    [result] = _validate([_patch(["inf_market_001"], new_value=V4_SHORT_VALUES[0], patch_id="risky_sndk_short_trigger_001")])
    assert not result["valid"] and result["reason"].startswith("long-only system")


def test_risk_analyst_prompt_states_evidence_kinds_and_long_only():
    rule = patch_target_prompt_rule(STATE)
    assert "inference IDs (inf_...)" in rule and "inf_market_001" in rule
    assert "long-only" in rule and "never propose a short entry" in rule
