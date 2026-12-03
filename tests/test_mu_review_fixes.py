"""Regressions from the paid MU run review (analysis date 2026-12-01, horizon 3-6 months)."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from verumtrade.agents.managers.research_manager import create_research_manager
from verumtrade.agents.researchers.bear_researcher import create_bear_researcher
from verumtrade.agents.researchers.bull_researcher import create_bull_researcher
from verumtrade.agents.trader.decision_brief import _canonical_contract
from verumtrade.agents.utils.agent_runtime.evidence_graph import (
    _facts_from_catalyst_bundle,
    format_evidence_projection,
)
from verumtrade.execution.decision_guard import (
    VERIFIED_CLOSE_SOURCE,
    canonical_market_snapshot,
    extract_last_close_from_market_report,
    verified_close_from_state,
)
from verumtrade.graph.decision_schema import validate_v2_decision
from verumtrade.graph.evidence_ledger_schema import build_evidence_ledger
from verumtrade.graph.plan_patch_schema import extract_plan_patches_from_text, validate_plan_patches

MU_INTEGRITY = {"splits": [], "quote": None, "last_close": 731.58, "last_close_date": "2026-12-01"}
# Phrasing from the MU market report: no "Last close" label anywhere.
MU_REPORT = (
    "Evidence stack: close 731.58 vs SMA50 876.11 (-16.5%) and SMA200 897.34 (-18.5%).\n"
    "| Close 731.58 sits 19.1% below the 20D high of 871.49 |\n"
    "- Invalidation: any close below **548.13** voids the range entirely.\n"
)


# --- 1. the debate and research manager get the verified close ----------------------------------


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Evidence stack: close 731.58 vs SMA50 876.11", 731.58),
        ("| Close 731.58 sits 19.1% below the 20D high", 731.58),
        ("| **Close** | 731.58 |", 731.58),
        ("the close was 731.58", 731.58),
        ("Last close: 412", 412.0),
        # Conditions and other sessions are not the stock's close.
        ("a close below 548.13 voids it", None),
        ("daily close > 876.11 on volume", None),
        ("Stop: **597 close basis**", None),
        ("prior close 720.10", None),
        ("close 5% above the low", None),
        ("Close 2026-12-01", None),
    ],
)
def test_market_report_close_parser_reads_bare_close(text, expected):
    assert extract_last_close_from_market_report(text) == expected


def test_verified_close_comes_from_price_integrity_before_thesis_compiler():
    close = verified_close_from_state({"price_context": {}, "price_integrity": MU_INTEGRITY})
    assert close == {"value": 731.58, "date": "2026-12-01", "source": "price_integrity", "daily_volatility": None}
    # Once the thesis compiler has run its price history wins.
    ctx = {"last_close": 731.0, "last_close_date": "2026-12-01", "source": "get_stock_data", "daily_volatility": 0.04}
    assert verified_close_from_state({"price_context": ctx, "price_integrity": MU_INTEGRITY})["value"] == 731.0


def test_canonical_snapshot_is_the_verified_close_on_a_past_date_run():
    snap = canonical_market_snapshot({"company_of_interest": "MU", "market_report": "", "price_integrity": MU_INTEGRITY})
    assert snap["source"] == VERIFIED_CLOSE_SOURCE and snap["reference_price"] == 731.58
    assert snap["price_anchor_missing"] is False and snap["reference_price_date"] == "2026-12-01"


def test_canonical_snapshot_keeps_a_live_quote():
    quote = {"reference_price": 740.0, "source": "finnhub_quote", "quoted_at": "2026-12-01T15:00:00+00:00"}
    snap = canonical_market_snapshot({"company_of_interest": "MU", "price_integrity": {**MU_INTEGRITY, "quote": quote}})
    assert snap["source"] == "finnhub_quote" and snap["reference_price"] == 740.0


class CapturingLLM:
    def __init__(self, content: str = "no contract") -> None:
        self.prompts: list[str] = []
        self.content = content

    def invoke(self, prompt, *_a, **_k):
        self.prompts.append(str(prompt))
        return SimpleNamespace(content=self.content)


class EmptyMemory:
    def get_memories(self, *_a, **_k):
        return []


def _debate_state() -> dict:
    return {
        "company_of_interest": "MU",
        "trade_date": "2026-12-01",
        "time_horizon": "3-6 months",
        "investment_debate_state": {"history": "", "current_response": "", "count": 0},
        "market_report": MU_REPORT,
        "sentiment_report": "",
        "news_report": "",
        "fundamentals_report": "",
        "evidence_graph": {"facts": [], "inferences": [], "audit_issues": []},
        "evidence_ledger": [],
        "research_debate_turns": [],
        "price_integrity": MU_INTEGRITY,
        "market_snapshot": {},  # as in the MU run: empty until the thesis compiler
    }


@pytest.mark.parametrize("factory", [create_bull_researcher, create_bear_researcher])
def test_debate_prompts_carry_the_verified_close(factory):
    llm = CapturingLLM()
    try:
        factory(llm, EmptyMemory())(_debate_state())
    except Exception:
        pass  # the fake reply breaks the turn contract; only the prompt matters here
    assert llm.prompts and "last verified daily close 731.58 on 2026-12-01" in llm.prompts[0]


def test_research_manager_prompt_and_snapshot_use_the_verified_close():
    llm = CapturingLLM()
    try:
        out = create_research_manager(llm, EmptyMemory())(_debate_state())
    except Exception:
        out = None
    prompt = llm.prompts[0]
    assert "'source': 'verified_close'" in prompt and "'reference_price': 731.58" in prompt
    assert "'price_anchor_missing': False" in prompt
    if out is not None:
        assert out["market_snapshot"]["source"] == VERIFIED_CLOSE_SOURCE


def test_projection_reference_line_for_every_debate_audience():
    for audience in ("bull", "bear", "research_manager"):
        text = format_evidence_projection({"price_integrity": MU_INTEGRITY}, audience)
        assert "Reference price: last verified daily close 731.58 on 2026-12-01" in text


# --- 2. intraday VWAP window is US/Eastern and the close is the regular-session close ----------


def _utc(stamp: datetime) -> datetime:
    """alpaca-py normalizes request times to naive UTC."""
    return stamp.replace(tzinfo=timezone.utc) if stamp.tzinfo is None else stamp.astimezone(timezone.utc)


def _bars_payload():
    # 2026-12-01 is EST (UTC-5). Pre-market 08:00 ET, regular 09:30..15:59 ET, after-hours 19:30 ET.
    def bar(stamp, close, volume):
        return {"t": stamp, "o": close, "h": close, "l": close, "c": close, "v": volume, "n": 1, "vw": close}

    return [
        bar("2026-12-01T13:00:00Z", 700.0, 50),     # 08:00 ET pre-market
        bar("2026-12-01T14:30:00Z", 705.0, 300),    # 09:30 ET open
        bar("2026-12-01T20:00:00Z", 734.16, 200),   # 15:00 ET: the bar the UTC window ended on
        bar("2026-12-01T20:59:00Z", 731.58, 400),   # 15:59 ET: the real close
        bar("2026-12-02T00:30:00Z", 735.00, 10),    # 19:30 ET after-hours
    ]


def test_intraday_vwap_requests_an_eastern_window_and_reports_the_close(monkeypatch):
    models = pytest.importorskip("alpaca.data.models")
    from verumtrade.agents.utils.market_data import vwap_tools

    seen = {}
    response = models.BarSet({"MU": _bars_payload()})

    def get_stock_bars(request):
        seen["start"], seen["end"] = request.start, request.end
        return response

    monkeypatch.setattr(vwap_tools, "_get_alpaca_client", lambda: SimpleNamespace(get_stock_bars=get_stock_bars))
    monkeypatch.delenv("ALPACA_STOCK_FEED", raising=False)
    text = asyncio.run(vwap_tools.get_intraday_vwap_position.ainvoke({"symbol": "MU", "curr_date": "2026-12-01"}))

    assert _utc(seen["start"]) == datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc)  # 04:00 ET
    assert _utc(seen["end"]) == datetime(2026, 12, 2, 1, 0, tzinfo=timezone.utc)  # 20:00 ET
    assert "**Regular-session close (last bar 15:59 ET)**: $731.58" in text
    assert "Extended-hours last trade: $735.00 at 19:30 ET" in text
    assert "$734.16 - " not in text and "- $734.16" in text  # 734.16 is the session high, not the price
    assert "Price in range: 100%" not in text  # did not close at the session high
    assert "IEX-only session volume: 900 shares" in text and "NOT total market volume" in text


def test_multi_day_vwap_window_is_whole_eastern_days(monkeypatch):
    models = pytest.importorskip("alpaca.data.models")
    from verumtrade.agents.utils.market_data import vwap_tools

    seen = {}
    bars = [
        {"t": "2026-11-26T05:00:00Z", "o": 1, "h": 1, "l": 1, "c": 700.0, "v": 10, "n": 1, "vw": 699.0},
        {"t": "2026-12-01T05:00:00Z", "o": 1, "h": 1, "l": 1, "c": 731.58, "v": 10, "n": 1, "vw": 720.0},
    ]

    def get_stock_bars(request):
        seen["end"] = request.end
        return models.BarSet({"MU": bars})

    monkeypatch.setattr(vwap_tools, "_get_alpaca_client", lambda: SimpleNamespace(get_stock_bars=get_stock_bars))
    text = asyncio.run(vwap_tools.get_multi_day_vwap_context.ainvoke({"symbol": "MU", "curr_date": "2026-12-01"}))
    # 23:59 ET on the analysis date: the next session's bar (00:00 ET on 12-02) is outside.
    assert _utc(seen["end"]) == datetime(2026, 12, 2, 4, 59, tzinfo=timezone.utc)
    assert "IEX only" in text


# --- 3. compiled plan says why it withheld the long branch ---------------------------------------


def _compiler():
    return {"recommended_decision_version": "v2", "confidence": "LOW", "stop_loss": None, "take_profit": None}


def test_compiled_hold_with_reference_names_the_real_cause():
    scenario = {
        "bull_case": {"target_price": None},
        "missing_inputs": ["planning levels are bearish (target below, invalidation above the reference price)"],
        "bearish_levels": {"downside_target": 690.61, "bear_thesis_invalidation": 871.49},
    }
    contract = _canonical_contract(
        _compiler(), ticker="MU", time_horizon="3-6 months", shares=None, scenario_analysis=scenario,
        reference_price=731.58,
    )
    branch = contract["execution_plan"][0]
    assert branch["branch_id"] == "await_long_levels"
    assert branch["event_conditions"][0]["event_key"] == "long_levels_defined"
    rationale = branch["action_template"]["rationale"]
    assert "No reference price" not in rationale and "731.58" in rationale
    assert "planning levels are bearish" in rationale and "871.49" in rationale


def test_compiled_hold_without_reference_still_waits_for_a_price():
    contract = _canonical_contract(
        _compiler(), ticker="MU", time_horizon="3-6 months", shares=None,
        scenario_analysis={"bull_case": {}}, reference_price=None,
    )
    assert contract["execution_plan"][0]["branch_id"] == "await_reference_price"


def test_hold_with_withheld_levels_passes_self_audit():
    from verumtrade.agents.trader.decision_brief import apply_trader_self_audit

    audit, repaired = apply_trader_self_audit(
        decision_brief={"ticker": "MU", "time_horizon": "3-6 months", "current_position": {}},
        setup_diagnosis={"setup_quality": "C", "entry_status": "unclear"},
        scenario_analysis={"status": "incomplete", "bull_case": {"target_price": None},
                           "missing_inputs": ["levels are bearish"]},
        execution_plan_compiler={**_compiler(), "recommended_action": "HOLD",
                                 "recommended_execution_intent": "WAIT_FOR_TRIGGER", "order_type": "MARKET"},
        market_snapshot={"reference_price": 731.58, "source": "verified_close"},
    )
    assert audit["passed"] is True
    assert "STOP_LOSS/TAKE_PROFIT withheld because the scenario levels are incomplete." in repaired["compiler_checks"]


# --- 4a. v2 headline levels come from one branch -------------------------------------------------


def _branch(branch_id, priority, stop, target, limit, close_above):
    return {
        "branch_id": branch_id,
        "priority": priority,
        "conditions": {"price": {"close_above": close_above}},
        "action_template": {
            "action": "BUY", "order_type": "LIMIT", "time_in_force": "DAY", "limit_price": limit,
            "stop_loss": stop, "take_profit": target, "position_size_pct": 0.02,
        },
    }


def test_v2_summary_levels_come_from_one_branch():
    decision = {
        "decision_version": "v2", "ticker": "MU", "plan_mode": "conditional", "execution_intent": "wait_for_trigger",
        "execution_plan": [
            _branch("post_event_higher_low_reclaim", 2, 690.0, 900.0, 762.0, 760.0),
            _branch("post_event_breakout", 1, 800.0, 1050.0, 875.0, 871.49),
        ],
        "default_action": None, "action": "HOLD",
        # The MU run's mix: stop from one branch, target from the other.
        "stop_loss": 690.0, "take_profit": 1050.0,
    }
    norm, err = validate_v2_decision(decision, expected_ticker="MU")
    assert err is None
    assert norm["summary_levels"]["branch_id"] == "post_event_breakout"
    assert (norm["summary_levels"]["stop_loss"], norm["summary_levels"]["take_profit"]) == (800.0, 1050.0)
    assert norm["ignored_top_level_levels"]["stop_loss"] == 690.0
    assert "take_profit" not in norm["ignored_top_level_levels"]
    assert "stop_loss" not in norm and "take_profit" not in norm  # never reaches an order


# --- 4b. patch IDs are unique across risk-debate rounds ------------------------------------------


def _patch(pid, new_value):
    return {
        "patch_id": pid, "author": "Safe", "target_plan_version": "trader_plan_v1", "patch_type": "replace",
        "field": "entry_condition", "old_value": "x", "new_value": new_value, "evidence_ids": ["E-MKT-001"],
        "reason": "r", "expected_effect": "e", "materiality": "high",
    }


def test_patch_ids_are_unique_across_rounds():
    history = "\n".join(
        [
            "Round 1 " + json.dumps(_patch("safe_patch_002", "wait for Dec 17")) + "\nPLAN_PATCH",
            "Round 2 " + json.dumps(_patch("safe_patch_002", "close above 871.49")) + "\nPLAN_PATCH",
            "Quoted again " + json.dumps(_patch("safe_patch_002", "wait for Dec 17")),
            "Round 3 " + json.dumps(_patch("safe_patch_002", "third idea")) + "\nPLAN_PATCH",
        ]
    )
    patches = extract_plan_patches_from_text(history)
    assert [p["patch_id"] for p in patches] == ["safe_patch_002", "safe_patch_002_r2", "safe_patch_002_r3"]
    results = validate_plan_patches(
        patches, trader_plan={"plan_id": "trader_plan_v1", "entry_condition": "x"}, evidence_ids=["E-MKT-001"]
    )
    ids = [r["patch_id"] for r in results]
    assert len(ids) == len(set(ids))
    assert results[1]["normalized"]["patch_id"] == "safe_patch_002"
    assert "original_patch_id" not in results[1]["patch"]
    assert all(r["valid"] for r in results), [r["reason"] for r in results]


# --- 4c. scheduled events are observed when known, not when they happen --------------------------


def _bundle():
    return {
        "bundle": "CatalystEventBundle",
        "ticker": "MU",
        "as_of": "2026-12-01",
        "recent_events": [
            {"event_id": "news_001", "title": "CEO sees tighter supply", "event_time": "2026-11-30",
             "detected_at": "2026-12-01"},
        ],
        "upcoming_events": [
            {"event_id": "earnings_calendar_001", "title": "Expected earnings date", "event_time": "2026-12-17",
             "detected_at": "2026-12-01", "source": "earnings_calendar", "event_type": "earnings_date"},
            {"event_id": "peer_earnings_001", "title": "Peer earnings: AVGO", "event_time": "2026-12-09",
             "detected_at": "2026-12-01", "source": "peer_earnings_calendar", "event_type": "peer_catalyst"},
        ],
    }


def test_calendar_facts_are_observed_at_detection_with_their_own_event_date():
    facts = {f["id"]: f for f in _facts_from_catalyst_bundle(_bundle())}
    assert facts["earnings_calendar_001"]["as_of"] == "2026-12-01"
    assert facts["earnings_calendar_001"]["event_date"] == "2026-12-17"
    assert facts["peer_earnings_001"]["as_of"] == "2026-12-01"
    assert facts["peer_earnings_001"]["event_date"] == "2026-12-09"
    assert facts["news_001"]["as_of"] == "2026-11-30"  # a past event is observed when it happened


def test_ledger_has_no_future_observed_at_and_keeps_the_event_date():
    facts = _facts_from_catalyst_bundle(_bundle())
    state = {"company_of_interest": "MU", "trade_date": "2026-12-01", "time_horizon": "3-6 months",
             "evidence_graph": {"facts": facts, "inferences": []}}
    ledger = build_evidence_ledger(state)
    assert all(item["observed_at"][:10] <= "2026-12-01" for item in ledger)
    by_ref = {item["source_ref"]: item for item in ledger}
    assert by_ref["earnings_calendar_001"]["event_date"] == "2026-12-17"
    projection = format_evidence_projection({**state, "evidence_ledger": ledger}, "bull")
    assert "(event date: 2026-12-17)" in projection or "earnings_calendar_001" not in projection
