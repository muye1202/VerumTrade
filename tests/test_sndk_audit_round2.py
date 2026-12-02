"""Regression tests for the second SNDK 2026-11-27 audit round (stop > entry, clock, sizing, patches,
8-K items, horizon, key masking). Research tooling, not investment advice."""

from __future__ import annotations

import json
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest
import requests

from verumtrade.agents.trader.decision_brief import (
    apply_trader_self_audit,
    build_execution_plan_compiler,
    build_trader_plan_v1,
)
from verumtrade.agents.utils.agent_runtime.time_horizon import get_time_horizon_spec
from verumtrade.agents.utils.market_data.bundle_tools import _filing_event_from_record, _filings_from_raw
from verumtrade.dataflows.vendors.sec_edgar.sec_edgar_vendor import parse_8k_items
from verumtrade.dataflows.vendors.shared.redaction import redact_secrets
from verumtrade.execution.decision_guard import apply_verified_close_fallback
from verumtrade.graph.plan_patch_schema import patch_target_prompt_rule, validate_plan_patches
from verumtrade.graph.propagation import Propagator
from verumtrade.graph.risk_overlay import apply_risk_overlay, prompt_rule as risk_overlay_prompt_rule
from verumtrade.research.scenarios import level_side
from verumtrade.research.thesis import THESIS_PROMPT, compile_thesis_outputs
from verumtrade.schemas.catalyst_events import FilingRecord
from verumtrade.utils.market_session import describe_us_market_session, format_market_session_context

ET = ZoneInfo("America/New_York")
REF = 85.36
ATR = 12.462142857142855


# --- Part A: a bearish thesis's levels never become a long stop/target ------------------------


def _thesis(action: str, target_bound: str, invalidation: float) -> dict:
    return {
        "scenarios": [
            {"scenario_id": "S1", "kind": "adverse", "event_outcome": "bounce fails",
             "price_reaction": {"basis": "historical_distribution", "low": "p05", "high": "p25"}},
            {"scenario_id": "S3", "kind": "favorable", "event_outcome": "reclaims EMA10",
             "price_reaction": {"basis": "historical_distribution", "low": "p50", "high": "p90"}},
        ],
        "planning_levels": {
            "target": {"basis": "scenario_range", "scenario_id": target_bound[0], "bound": target_bound[1]},
            "invalidation": {"basis": "evidence_level", "evidence_id": "E-MKT-001", "value": invalidation},
        },
        "conditional_decision": {"action": action, "execution_mode": "wait_for_trigger", "conditions": []},
    }


PRICE_CONTEXT = {"calc_id": "price_dist_8d", "quantiles": {"p05": -0.2355, "p25": -0.0542, "p50": 0.047, "p90": 0.3241}}
EVIDENCE = {
    "E-MKT-001": {"evidence_id": "E-MKT-001", "claim": "EMA10 90.86, VWAP 82.12", "numeric_values": {"ema10": 90.86, "vwap": 82.12}},
}


def _outputs(thesis: dict) -> dict:
    return compile_thesis_outputs(
        thesis, {"valid": True}, evidence_index=EVIDENCE, price_context=PRICE_CONTEXT, reference_price=REF,
    )


def test_level_side_classifies_long_bearish_and_inconsistent():
    assert level_side(REF, 100.0, 82.12) == "long"
    assert level_side(REF, 80.73, 90.86) == "bearish"
    assert level_side(REF, 100.0, 90.86) == "inconsistent"
    assert level_side(None, 100.0, 82.12) is None


def test_bearish_thesis_levels_are_not_projected_as_long_stop_and_target():
    # The SNDK validation run: SELL thesis, target = S1 high (p25 -> 80.73), invalidation = EMA10 90.86.
    out = _outputs(_thesis("SELL", ("S1", "high"), 90.86))
    levels, scenarios = out["thesis_levels"], out["thesis_scenario_analysis"]
    assert (levels["target_price"], levels["invalidation_price"], levels["level_side"]) == (80.73, 90.86, "bearish")
    assert scenarios["bull_case"]["target_price"] is None
    assert scenarios["bear_case"]["invalidation_price"] is None
    assert scenarios["status"] == "incomplete"
    assert scenarios["bearish_levels"]["bear_thesis_invalidation"] == 90.86
    assert scenarios["bearish_levels"]["downside_target"] == 80.73
    assert any("bearish" in m for m in scenarios["missing_inputs"])


def test_compiler_and_self_audit_no_longer_carry_inverted_stop_from_bear_thesis():
    scenarios = _outputs(_thesis("SELL", ("S1", "high"), 90.86))["thesis_scenario_analysis"]
    brief = {"ticker": "SNDK", "reference_price": REF, "time_horizon": "1-3 months",
             "current_position": {"has_position": False, "shares": 0}, "hard_constraints": []}
    setup = {"setup_quality": "C", "entry_status": "unclear", "primary_setup": "MEAN_REVERSION_BOUNCE"}
    snapshot = {"reference_price": REF, "source": "verified_close"}
    compiler = build_execution_plan_compiler(
        decision_brief=brief, setup_diagnosis=setup, scenario_analysis=scenarios, market_snapshot=snapshot,
        thesis_decision={"action": "SELL", "execution_mode": "act_now"},
    )
    assert compiler["stop_loss"] is None and compiler["take_profit"] is None
    assert not any("not below entry" in c for c in compiler["compiler_checks"])
    audit, repaired = apply_trader_self_audit(
        decision_brief=brief, setup_diagnosis=setup, scenario_analysis=scenarios,
        execution_plan_compiler=compiler, market_snapshot=snapshot,
    )
    assert not any("not below entry" in v for v in audit["violations"])
    plan = build_trader_plan_v1({"execution_plan_compiler": repaired})
    assert plan["stop_loss"] is None and plan["take_profit"] is None  # nothing for the risk team to copy


def test_long_thesis_levels_still_flow_to_the_compiler():
    out = _outputs(_thesis("BUY", ("S3", "high"), 82.12))
    scenarios = out["thesis_scenario_analysis"]
    assert out["thesis_levels"]["level_side"] == "long"
    assert scenarios["status"] == "complete"
    assert scenarios["bear_case"]["invalidation_price"] == 82.12
    assert scenarios["bull_case"]["target_price"] == pytest.approx(REF * 1.3241, abs=0.01)


def test_existing_guard_still_blocks_a_buy_thesis_with_inverted_levels():
    out = _outputs(_thesis("BUY", ("S1", "high"), 90.86))
    assert out["thesis_levels"]["target_price"] is None and out["thesis_levels"]["invalidation_price"] is None
    assert out["thesis_levels"]["rejected_levels"]["invalidation_price"] == 90.86
    assert out["thesis_scenario_analysis"]["status"] == "incomplete"


def test_thesis_prompt_states_level_direction():
    assert "planning_levels are directional" in THESIS_PROMPT
    assert "never used" in THESIS_PROMPT and "long stop/target" in THESIS_PROMPT


def test_trader_prompt_no_longer_equates_stop_with_thesis_invalidation():
    import inspect

    from verumtrade.agents.trader import trader

    source = inspect.getsource(trader)
    assert "Stop loss represents thesis invalidation" not in source
    assert "bear_thesis_invalidation" in source and "never a STOP_LOSS" in source


# --- B1: a past-date run never sees the wall clock ---------------------------------------------


def test_market_session_is_pinned_to_the_analysis_date_close():
    wall = datetime(2026, 12, 1, 9, 28, tzinfo=ET)  # the moment the audited run started (pre-market)
    desc = describe_us_market_session(wall, analysis_date="2026-11-27")
    assert desc["pinned_to_analysis_date"] is True
    assert desc["now_et_iso"] == "2026-11-27T16:00:00-05:00"
    assert desc["session_label"] == "AFTER-MARKET"
    text = format_market_session_context(desc)
    assert "2026-12-01" not in text and "09:28" not in text and "PRE-MARKET" not in text
    assert "historical run" in text and "CLOSED" in text  # closed-session order rules still apply

    live = describe_us_market_session(wall, analysis_date="2026-12-01")
    assert live["pinned_to_analysis_date"] is False and live["session_label"] == "PRE-MARKET"


def test_initial_state_for_past_date_has_no_wall_clock_session():
    state = Propagator().create_initial_state(
        "SNDK", "2026-11-27", time_horizon="1-3 months",
        macro_regime={}, pullback_vulnerability={}, sector_read_through={}, price_integrity={},
    )
    assert state["market_session"]["pinned_to_analysis_date"] is True
    assert "2026-11-27T16:00:00" in state["market_session_context"]
    assert state["time_horizon"] == "1-3 months"


def test_verified_close_snapshot_is_stamped_at_that_close():
    snap = apply_verified_close_fallback(
        {"symbol": "SNDK", "asof": "2026-12-01T10:06:45-05:00", "reference_price": None},
        {"value": REF, "date": "2026-11-27", "source": "get_stock_data"},
    )
    assert snap["asof"] == "2026-11-27T16:00:00-05:00"


def test_options_refusal_does_not_quote_todays_date():
    from verumtrade.agents.utils.market_data.options_flow_tools import _historical_chain_unavailable

    text = _historical_chain_unavailable("SNDK", "2026-11-27", today=datetime(2026, 12, 1))
    assert text and "2026-12-01" not in text


# --- B2: HIGH event risk caps size; sub-ATR stops are flagged ---------------------------------


def _final_state(rating="HIGH", trader_size=None, horizon="1-3 months"):
    return {
        "trade_date": "2026-11-27",
        "time_horizon": horizon,
        "catalyst_event_report_structured": {"event_risk_rating": rating},
        "price_context": {"atr_14": ATR},
        "market_snapshot": {"reference_price": REF},
        "trader_plan_v1": {"plan_id": "trader_plan_v1", "position_size_pct": trader_size},
    }


def _v2(size=0.05, stop=82.12, valid_to="2026-12-15", horizon="1–2 weeks"):
    return {
        "decision_version": "v2", "action": "HOLD", "execution_intent": "wait_for_trigger", "time_horizon": horizon,
        "execution_plan": [{
            "branch_id": "breakout",
            "conditions": {"price": {"close_above": 90.86},
                           "schedule": {"valid_from": "2026-12-01", "valid_to": valid_to}},
            "action_template": {"action": "BUY", "order_type": "LIMIT", "limit_price": 90.86, "stop_loss": stop,
                                "take_profit": 100.0, "position_size_pct": size, "time_horizon": horizon},
        }],
    }


def test_high_event_risk_caps_the_size_the_judge_raised():
    out = apply_risk_overlay(_v2(size=0.05), _final_state("HIGH"), {})
    template = out["execution_plan"][0]["action_template"]
    assert template["position_size_pct"] == 0.02
    assert template["risk_overlay"]["original_position_size_pct"] == 0.05
    assert any("capped to 0.02" in a for a in out["risk_overlay"]["adjustments"])


def test_high_event_risk_never_exceeds_the_traders_size():
    out = apply_risk_overlay(_v2(size=0.05), _final_state("HIGH", trader_size=0.015), {})
    assert out["execution_plan"][0]["action_template"]["position_size_pct"] == 0.015


def test_size_is_untouched_when_event_risk_is_not_high():
    out = apply_risk_overlay(_v2(size=0.05), _final_state("MEDIUM"), {})
    assert out["execution_plan"][0]["action_template"]["position_size_pct"] == 0.05
    assert out["risk_overlay"]["size_cap"] is None


def test_stop_inside_one_atr_is_flagged_not_moved():
    out = apply_risk_overlay(_v2(stop=82.12), _final_state("LOW"), {})
    template = out["execution_plan"][0]["action_template"]
    assert template["stop_loss"] == 82.12
    assert template["risk_overlay"]["stop_inside_atr"] is True
    assert any("0.70 ATR" in w for w in out["risk_overlay"]["warnings"])
    wide = apply_risk_overlay(_v2(stop=75.0), _final_state("LOW"), {})
    assert not any("ATR" in w for w in wide["risk_overlay"]["warnings"])


def test_risk_overlay_is_idempotent_and_leaves_hold_v1_alone():
    once = apply_risk_overlay(_v2(), _final_state("HIGH"), {})
    assert apply_risk_overlay(once, _final_state("HIGH"), {}) == once
    hold = {"decision_version": "v1", "action": "HOLD", "position_size_pct": None, "stop_loss": 80.0}
    assert apply_risk_overlay(hold, _final_state("HIGH"), {})["position_size_pct"] is None


def test_risk_judge_prompt_states_the_cap_atr_and_horizon():
    text = risk_overlay_prompt_rule(_final_state("HIGH", trader_size=0.015), {})
    assert "<= 0.015" in text and "ATR(14) is 12.46" in text and "1–3 months" in text


# --- B3: "current" resolves to the live plan version --------------------------------------------


def _patch(version, patch_type="modify"):
    return {
        "patch_id": "SNDK-NEUTRAL-005", "author": "Neutral", "target_plan_version": version, "patch_type": patch_type,
        "field": "position_size_pct", "old_value": None, "new_value": 0.02, "evidence_ids": ["E-MKT-001"],
        "reason": "size for gap risk", "expected_effect": "smaller loss", "materiality": "medium",
    }


PLAN = {"plan_id": "trader_plan_v1", "action": "HOLD", "position_size_pct": None}


@pytest.mark.parametrize("version", ["current", "Current", "latest", "trader_plan_v1"])
def test_current_plan_aliases_are_not_stale(version):
    result = validate_plan_patches([_patch(version)], trader_plan=PLAN, evidence_ids=["E-MKT-001"])[0]
    assert result["valid"], result["reason"]
    assert result["patch"]["target_plan_version"] == "trader_plan_v1"


def test_plan_patch_type_synonym_is_accepted_and_recorded():
    result = validate_plan_patches([_patch("current", "PLAN_PATCH")], trader_plan=PLAN, evidence_ids=["E-MKT-001"])[0]
    assert result["valid"]
    assert result["normalized"] == {"target_plan_version": "current", "patch_type": "PLAN_PATCH"}


def test_unknown_plan_version_still_rejected_with_live_version_named():
    result = validate_plan_patches(
        [_patch("trader_decision_SNDK_hold_wait")], trader_plan=PLAN, evidence_ids=["E-MKT-001"]
    )[0]
    assert not result["valid"] and "live version is 'trader_plan_v1'" in result["reason"]


def test_risk_analyst_prompt_rule_gives_the_live_version():
    rule = patch_target_prompt_rule({"trader_plan_v1": PLAN})
    assert '"trader_plan_v1"' in rule and '"modify", "add", "remove"' in rule


# --- B4: 8-K Item numbers reach the catalyst bundle ---------------------------------------------


def test_parse_8k_items_from_index_field_and_text():
    assert parse_8k_items("5.07,9.01") == ["5.07", "9.01"]
    assert parse_8k_items(["1.01", " 2.02 "]) == ["1.01", "2.02"]
    assert parse_8k_items("", "Current report: Items 5.03 and 9.01") == ["5.03", "9.01"]
    assert parse_8k_items(None, "no items here, revenue grew 1.25%") == []


def test_catalyst_bundle_filings_carry_item_numbers():
    raw = json.dumps([
        {"accession_number": "0001628280-26-075127", "form_type": "8-K", "filing_date": "2026-11-19",
         "items": "5.07", "description": "8-K"},
        {"accession_number": "0001628280-26-074848", "form_type": "8-K", "filing_date": "2026-11-18",
         "items": "5.03,9.01", "description": "8-K"},
    ])
    filings = _filings_from_raw(raw, "2026-11-27")
    assert filings[0]["items"] == ["5.07"]
    assert filings[0]["filing_summary"] == "Items 5.07 Shareholder vote results"
    assert filings[1]["extracted_signals"] == [
        "8-K Item 5.03: Charter/bylaw amendment", "8-K Item 9.01: Financial statements and exhibits",
    ]
    event = _filing_event_from_record(filings[1], ticker="SNDK", as_of="2026-11-27", idx=2)
    assert event["title"] == "8-K filed (Items 5.03, 9.01)"
    assert "5.03 Charter/bylaw amendment" in event["summary"]
    assert FilingRecord.from_dict(filings[1]).items == ["5.03", "9.01"]


# --- B5: the requested horizon is the one used ---------------------------------------------------


def test_free_form_horizon_is_parsed_instead_of_falling_back_to_two_weeks():
    spec = get_time_horizon_spec("1-3 months")
    assert spec.key == "1-3 months" and spec.label == "1–3 months"
    assert spec.trading_days_range == (21, 63)
    assert get_time_horizon_spec("1–3 months") == spec
    assert get_time_horizon_spec("2-3 months").trading_days_range == (42, 63)  # presets unchanged
    assert get_time_horizon_spec("swing trade").key == "1-2 weeks"


def test_plan_horizon_and_window_follow_the_request():
    out = apply_risk_overlay(_v2(valid_to="2026-12-15"), _final_state("LOW"), {})
    branch = out["execution_plan"][0]
    assert out["time_horizon"] == "1–3 months"
    assert branch["action_template"]["time_horizon"] == "1–3 months"
    assert any("before the shortest 1–3 months holding period" in w for w in out["risk_overlay"]["warnings"])
    late = apply_risk_overlay(_v2(valid_to="2027-06-30"), _final_state("LOW"), {})
    assert late["execution_plan"][0]["conditions"]["schedule"]["valid_to"] == "2027-02-24"  # 63 trading days ~ 89 calendar days


# --- B6: keys never appear in vendor errors or tool output --------------------------------------


def test_redact_secrets_masks_query_json_header_and_env_values(monkeypatch):
    monkeypatch.setenv("ALPHA_VANTAGE_API_KEY", "AVSECRET12345")
    url = "https://www.alphavantage.co/query?symbol=SNDK&function=INCOME_STATEMENT&apikey=AVSECRET12345&source=x"
    assert "AVSECRET12345" not in redact_secrets(f"Max retries exceeded with url: {url}")
    assert redact_secrets("/api/v1/news?symbol=SNDK&token=fh0123456789") == "/api/v1/news?symbol=SNDK&token=***"
    assert redact_secrets('{"apikey": "abcdefgh12"}') == '{"apikey": "***"}'
    assert redact_secrets("the AVSECRET12345 value", full_patterns=False) == "the *** value"


def test_alpha_vantage_request_errors_are_masked(monkeypatch):
    from verumtrade.dataflows.vendors.alpha_vantage import alpha_vantage_common as av

    monkeypatch.setenv("ALPHA_VANTAGE_API_KEY", "AVSECRET12345")

    def boom(url, params=None, **_):
        raise requests.exceptions.SSLError(
            f"HTTPSConnectionPool(host='www.alphavantage.co', port=443): Max retries exceeded with url: "
            f"/query?symbol=SNDK&function=INCOME_STATEMENT&apikey={params['apikey']}"
        )

    monkeypatch.setattr(av.requests, "get", boom)
    with pytest.raises(requests.exceptions.SSLError) as info:
        av._make_api_request("INCOME_STATEMENT", {"symbol": "SNDK"})
    assert "AVSECRET12345" not in str(info.value) and "apikey=***" in str(info.value)
    assert info.value.__suppress_context__  # the unmasked original is not chained into tracebacks


def test_twelve_data_request_errors_are_masked(monkeypatch):
    from verumtrade.dataflows.vendors.twelve_data import twelve_data_common as td

    monkeypatch.setenv("TWELVE_DATA_API_KEY", "TDSECRET12345")

    def boom(url, params=None, **_):
        raise requests.exceptions.ConnectionError(f"Max retries exceeded with url: /rsi?apikey={params['apikey']}")

    monkeypatch.setattr(td.requests, "get", boom)
    with pytest.raises(requests.exceptions.ConnectionError) as info:
        td._make_api_request("rsi", {"symbol": "SNDK"})
    assert "TDSECRET12345" not in str(info.value)


def test_finnhub_connection_errors_are_masked(monkeypatch):
    from verumtrade.dataflows.vendors.finnhub import finnhub_vendor as fv

    def boom(*_args, **_kwargs):
        raise requests.exceptions.ConnectionError("Max retries exceeded with url: /api/v1/company-news?token=fh0123456789")

    monkeypatch.setattr("time.sleep", lambda *_: None)
    with pytest.raises(requests.exceptions.ConnectionError) as info:
        fv._call_with_retry(boom)
    assert "fh0123456789" not in str(info.value)


def test_router_masks_keys_in_telemetry_logs_and_output(monkeypatch, caplog):
    from verumtrade.dataflows import interface

    monkeypatch.setenv("ALPHA_VANTAGE_API_KEY", "AVSECRET12345")

    def leaky_fail(*_args, **_kwargs):
        raise RuntimeError("HTTPSConnectionPool: url: /query?function=X&apikey=AVSECRET12345")

    def leaky_text(*_args, **_kwargs):
        return "Error body for https://www.alphavantage.co/query?function=X&apikey=AVSECRET12345"

    leaky_fail.__name__ = "leaky_fail"
    leaky_text.__name__ = "leaky_text"
    monkeypatch.setitem(interface.VENDOR_METHODS, "get_income_statement", {"alpha_vantage": leaky_fail, "yfinance": leaky_text})
    monkeypatch.setattr(
        interface, "get_config",
        lambda: {"data_vendors": {"fundamental_data": "alpha_vantage,yfinance"}, "tool_vendors": {}},
    )
    telemetry = []
    monkeypatch.setattr(interface, "_append_vendor_telemetry", telemetry.append)
    with caplog.at_level("WARNING"):
        out = interface.route_to_vendor("get_income_statement", "SNDK", "quarterly", "2026-11-27")
    assert "AVSECRET12345" not in out and "apikey=***" in out
    assert "AVSECRET12345" not in json.dumps(telemetry)
    assert "AVSECRET12345" not in caplog.text
