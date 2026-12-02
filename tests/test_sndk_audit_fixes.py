"""Regression tests for the SNDK 2026-11-27 end-to-end audit (run live on 2026-11-30)."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime
from types import SimpleNamespace
from zoneinfo import ZoneInfo

from langchain_core.messages import AIMessage

from verumtrade.agents.trader.decision_brief import (
    apply_trader_self_audit,
    build_execution_plan_compiler,
    level_order_problems,
)
from verumtrade.agents.discovery.intelligence.pipeline_utils import parse_ohlcv_rows
from verumtrade.agents.utils.agent_runtime.tool_cache import create_cache_aware_tool_node
from verumtrade.agents.utils.market_data import pullback_vulnerability
from verumtrade.agents.utils.market_data.fundamentals_parser import build_fundamentals_packet
from verumtrade.agents.utils.market_data.vwap_tools import get_intraday_vwap_position
from verumtrade.dataflows.interface import _clip_middle_text
from verumtrade.dataflows.vendors.shared.point_in_time import (
    analysis_date_scope,
    clamp_to_analysis_date,
    point_in_time_tool,
)
from verumtrade.execution import portfolio_context as pc
from verumtrade.graph.evidence_ledger_schema import build_evidence_ledger
from verumtrade.agents.utils.agent_runtime.evidence_graph import extract_evidence_facts_from_messages
from verumtrade.schemas.catalyst_events import CatalystEventReport, _humanize_event_item

ET = ZoneInfo("America/New_York")


# --- 1a. tools never read past the run's analysis date ------------------------------------------


def test_clamp_to_analysis_date_only_inside_a_run_scope():
    assert clamp_to_analysis_date("2026-11-30") == ("2026-11-30", "")
    with analysis_date_scope("2026-11-27"):
        date, note = clamp_to_analysis_date("2026-11-30")
        assert date == "2026-11-27"
        assert "after this run's analysis date 2026-11-27" in note
        assert clamp_to_analysis_date("2026-11-26") == ("2026-11-26", "")


def test_point_in_time_tool_rewrites_future_curr_date():
    seen = {}

    @point_in_time_tool
    async def fake_tool(symbol: str, curr_date: str) -> str:
        seen["curr_date"] = curr_date
        return f"data for {curr_date}"

    async def run():
        with analysis_date_scope("2026-11-27"):
            return await fake_tool("SNDK", curr_date="2026-11-30")

    out = asyncio.run(run())
    assert seen["curr_date"] == "2026-11-27"
    assert out.endswith("data for 2026-11-27") and out.startswith("Note:")


def test_tool_node_clamps_intraday_vwap_to_trade_date(monkeypatch):
    from verumtrade.agents.utils.market_data import vwap_tools

    requested = {}

    def fake_bars(client, request_cls, **kwargs):
        requested["start"] = kwargs["start"]
        return {"SNDK": []}, "IEX"

    monkeypatch.setattr(vwap_tools, "_get_alpaca_client", lambda: object())
    monkeypatch.setattr(vwap_tools, "_get_stock_bars_with_feed_fallback", fake_bars)
    node = create_cache_aware_tool_node([get_intraday_vwap_position])
    call = {"name": "get_intraday_vwap_position", "args": {"symbol": "SNDK", "curr_date": "2026-11-30"}, "id": "c1"}
    state = {"trade_date": "2026-11-27", "messages": [AIMessage(content="", tool_calls=[call])]}

    result = asyncio.run(node(state))

    assert requested["start"].date().isoformat() == "2026-11-27"
    assert "2026-11-30" not in result["messages"][0].content.split("\n\n", 1)[1]


# --- 1b. portfolio context on a past analysis date carries no live prices -----------------------


def _position(symbol="SNDK"):
    return SimpleNamespace(symbol=symbol, qty="10", market_value="924.6", unrealized_pl="100",
                           unrealized_plpc="0.12", avg_entry_price="82.46")


def _capital():
    return {"equity": 10000.0, "cash": 5000.0, "buying_power": 5000.0,
            "effective_buying_power": 5000.0, "positions_count": 1}


def test_is_past_analysis_date_uses_new_york_today():
    now = datetime(2026, 11, 30, 10, 0, tzinfo=ET)
    assert pc.is_past_analysis_date("2026-11-27", now=now)
    assert not pc.is_past_analysis_date("2026-11-30", now=now)
    assert not pc.is_past_analysis_date(None, now=now)


def test_past_date_portfolio_context_drops_live_prices_but_keeps_holdings():
    text = pc._format_portfolio_string(
        "SNDK", [_position()], _capital(), quote_price=92.46, live_prices=False, as_of_date="2026-11-27"
    )
    assert "92.46" not in text and "92.4" not in text  # live quote and current price per share
    assert "Market Value" not in text and "Unrealized P&L" not in text
    assert "Currently Holding: 10 shares" in text and "$82.46" in text
    assert "analysis date 2026-11-27 is in the past" in text


def test_fetch_portfolio_context_skips_live_quote_for_past_date(monkeypatch):
    monkeypatch.setattr(pc, "_live_quote_price", lambda ticker: (_ for _ in ()).throw(AssertionError("live quote")))
    monkeypatch.setattr(pc, "_fetch_from_alpaca", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no broker")))
    text = pc.fetch_portfolio_context("SNDK", as_of_date="2020-01-02")
    assert "Current Market Reference Price" not in text


# --- 2. plan compiler never emits a long with inverted levels ----------------------------------


def _sndk_inputs():
    brief = {"ticker": "SNDK", "time_horizon": "1-2 weeks", "current_position": {"has_position": False},
             "hard_constraints": []}
    diagnosis = {"primary_setup": "MEAN_REVERSION_BOUNCE", "setup_quality": "C", "entry_status": "unclear",
                 "setup_requires_trigger": True}
    scenario = {
        "bull_case": {"target_price": 71.26, "probability": 0.1},
        "base_case": {"probability": 0.55},
        "bear_case": {"invalidation_price": 100.0, "probability": 0.35},
        "status": "complete",
        "missing_inputs": [],
    }
    snapshot = {"symbol": "SNDK", "reference_price": 85.36, "source": "verified_close"}
    return brief, diagnosis, scenario, snapshot


def test_level_order_problems_mirror_for_sell():
    assert level_order_problems("BUY", 85.36, 80, 95) == []
    assert len(level_order_problems("BUY", 85.36, 100, 71.26)) == 2
    assert level_order_problems("SELL", 85.36, 100, 71.26) == []
    assert len(level_order_problems("SELL", 85.36, 80, 95)) == 2


def test_compiler_withholds_long_branch_built_from_bearish_levels():
    brief, diagnosis, scenario, snapshot = _sndk_inputs()
    compiler = build_execution_plan_compiler(
        decision_brief=brief, setup_diagnosis=diagnosis, scenario_analysis=scenario, market_snapshot=snapshot
    )
    branches = compiler["canonical_json_contract"]["execution_plan"]
    assert all(b["action_template"]["action"] != "BUY" for b in branches)
    assert branches[0]["branch_id"] == "levels_inconsistent"
    assert any("do not fit a long entry" in c for c in compiler["compiler_checks"])


def test_compiler_long_branch_has_stop_below_and_target_above_entry():
    brief, diagnosis, scenario, snapshot = _sndk_inputs()
    scenario = {**scenario, "bull_case": {"target_price": 100.0}, "bear_case": {"invalidation_price": 77.12}}
    compiler = build_execution_plan_compiler(
        decision_brief=brief, setup_diagnosis=diagnosis, scenario_analysis=scenario, market_snapshot=snapshot
    )
    template = compiler["canonical_json_contract"]["execution_plan"][0]["action_template"]
    assert template["action"] == "BUY"
    assert template["stop_loss"] < template["limit_price"] < template["take_profit"]


def test_self_audit_flags_the_audited_inverted_buy_branch():
    brief, diagnosis, scenario, snapshot = _sndk_inputs()
    audited = {
        "recommended_decision_version": "v2", "recommended_execution_intent": "WAIT_FOR_TRIGGER",
        "recommended_action": "HOLD", "order_type": "MARKET", "time_in_force": "DAY", "limit_price": None,
        "stop_price": None, "trail_percent": None, "trail_price": None, "stop_loss": 100.0,
        "take_profit": 71.26, "position_size_pct": None, "confidence": "LOW", "compiler_checks": [],
        "canonical_json_contract": {"execution_plan": [{
            "branch_id": "setup_confirmation",
            "conditions": {"price": {"close_above": 71.26}},
            "action_template": {"action": "BUY", "limit_price": 71.26, "stop_loss": 100.0,
                                "take_profit": 71.26, "position_size_pct": 0.06},
        }]},
    }
    audit, repaired = apply_trader_self_audit(
        decision_brief=brief, setup_diagnosis=diagnosis, scenario_analysis=scenario,
        execution_plan_compiler=audited, market_snapshot=snapshot,
    )
    assert audit["passed"] is False
    assert any("setup_confirmation" in v and "stop_loss 100" in v for v in audit["violations"])
    assert all(b["action_template"]["action"] != "BUY" for b in repaired["canonical_json_contract"]["execution_plan"])


# --- 3. price series are never stitched across a truncation marker -----------------------------


def _csv(dates_closes):
    lines = ["Date,Open,High,Low,Close,Volume"]
    lines += [f"{d},{c},{c},{c},{c},1000000" for d, c in dates_closes]
    return "\n".join(lines)


def _series(n, start_price=100.0):
    from datetime import date, timedelta

    day = date(2025, 9, 23)
    out = []
    for i in range(n):
        out.append(((day + timedelta(days=i)).isoformat(), round(start_price + i * 0.5, 2)))
    return out


def test_parse_ohlcv_rows_keeps_only_rows_after_truncation_marker():
    full = _csv(_series(400))
    clipped = _clip_middle_text(full, 12000)
    assert "[TRUNCATED" in clipped
    rows = parse_ohlcv_rows(clipped)
    dates = [r["Date"] for r in rows]
    assert dates == sorted(dates)
    assert dates[-1] == _series(400)[-1][0]
    # contiguous: every row is the day after the previous one
    expected = [d for d, _ in _series(400)][-len(dates):]
    assert dates == expected
    assert all(r["Close"] is not None for r in rows)


def test_pullback_series_fetch_uses_untruncated_route(monkeypatch):
    from verumtrade.dataflows import interface

    calls = []

    def fake_raw(method, *args, **kwargs):
        calls.append(method)
        return _csv(_series(5))

    monkeypatch.setattr(interface, "route_to_vendor_raw", fake_raw)
    rows = pullback_vulnerability._fetch_ticker_series("SNDK", "2026-11-27")
    assert calls == ["get_stock_data"] and len(rows) == 5


def test_route_to_vendor_raw_skips_compaction(monkeypatch):
    from verumtrade.dataflows import interface

    big = _csv(_series(400))
    monkeypatch.setattr(interface, "_compact_tool_output", interface._compact_tool_output)
    assert "[TRUNCATED" in str(interface._compact_tool_output("get_stock_data", big))
    token = interface._COMPACTION_DISABLED.set(True)
    try:
        assert interface._compact_tool_output("get_stock_data", big) == big
    finally:
        interface._COMPACTION_DISABLED.reset(token)


# --- 4. catalyst events with event/type keys render their name ---------------------------------


def test_humanize_event_accepts_event_and_type_keys():
    item = {"event_id": "peer_earnings_001", "date": "2026-12-17", "event": "Peer MU earnings, after market close",
            "type": "peer_catalyst", "materiality": 0.7}
    text = _humanize_event_item(item)
    assert text.startswith("Peer Catalyst (2026-12-17): Peer MU earnings")
    assert _humanize_event_item({"date": "2026-11-27", "headline": "SanDisk jumps 12.85%"}) == "2026-11-27: SanDisk jumps 12.85%"


def test_near_term_catalysts_unscheduled_keep_event_name():
    report = CatalystEventReport.from_dict({
        "ticker": "SNDK",
        "near_term_catalysts": [{"date": "unscheduled", "event": "Multi-year customer contract clause test",
                                 "type": "customer_contract"}],
    }).to_dict()
    assert report["near_term_catalysts"] == ["Customer Contract (unscheduled): Multi-year customer contract clause test"]


# --- 5. cash-flow facts reach the evidence ledger ----------------------------------------------


def _sndk_fundamentals():
    income = "\n".join([
        ",2026-09-30,2026-06-30,2026-03-31,2025-12-31,2025-09-30",
        "Total Revenue,11031000000,8965000000,5950000000,3025000000,2308000000",
        "Gross Profit,9378000000,7582000000,4662000000,1541000000,687000000",
        "Operating Income,8780000000,7037000000,4164000000,1075000000,192000000",
        "Net Income,8101000000,6903000000,3615000000,803000000,112000000",
    ])
    balance = "\n".join([
        ",2026-06-30",
        "Cash Cash Equivalents And Short Term Investments,4762000000",
        "Total Debt,393000000",
    ])
    cashflow = "\n".join([
        ",2026-06-30,2026-03-31",
        "Operating Cash Flow,11671000000,3100000000",
    ])
    return {"income_statement": income, "balance_sheet": balance, "cashflow": cashflow}


def test_fundamentals_packet_emits_latest_ocf_facts_first():
    packet = build_fundamentals_packet("SNDK", "2026-11-27", _sndk_fundamentals())
    ids = [f["id"] for f in packet["facts"]]
    assert ids[0] == "fact_fundamentals_cashflow_2026_06_30_operating_cashflow"
    assert ids[1] == "fact_fundamentals_cashflow_2026_06_30_operating_cashflow_margin"
    assert len(ids) == len(set(ids))
    margin = packet["facts"][1]
    assert "1.3018" in margin["claim"] and "strong cash conversion" in margin["claim"]
    assert packet["derived_metrics"]["latest_operating_cashflow"] == 11671000000


def test_ocf_facts_reach_ledger_as_admissible_shape():
    packet = build_fundamentals_packet("SNDK", "2026-11-27", _sndk_fundamentals())
    facts = extract_evidence_facts_from_messages([SimpleNamespace(content=json.dumps(packet))])
    ledger = build_evidence_ledger({
        "company_of_interest": "SNDK", "time_horizon": "1-2 weeks", "trade_date": "2026-11-27",
        "evidence_graph": {"facts": facts, "inferences": []},
    })
    ocf = [item for item in ledger if item["source_ref"].endswith("_operating_cashflow")]
    assert ocf and ocf[0]["evidence_id"].startswith("E-FUN-")
    assert ocf[0]["polarity"] == "bullish" and ocf[0]["supports"]
