"""Compact, scoreable view of a finished run's state."""

from __future__ import annotations

from typing import Any

# State fields that carry a validation report; used for contract-error counts.
_VALIDATIONS = (
    "thesis_ledger_validation", "trader_plan_validation", "swing_thesis_validation",
    "research_debate_validation", "risk_patch_validation",
)


def contract_errors(state: dict[str, Any]) -> dict[str, int]:
    out: dict[str, int] = {}

    def degradations(node: Any) -> int:
        if isinstance(node, dict):
            return int("gate_degradation" in node) + sum(degradations(v) for v in node.values())
        if isinstance(node, list):
            return sum(degradations(v) for v in node)
        return 0

    for key in _VALIDATIONS:
        node = state.get(key)
        count = degradations(node)
        if isinstance(node, dict):
            count += len(node.get("violations") or []) + len(node.get("rejected_turns") or [])
        elif isinstance(node, list):
            count += sum(1 for item in node if isinstance(item, dict) and item.get("valid") is False)
        out[key] = count
    out["final_decision"] = int(bool(state.get("final_trade_decision_validation_error")))
    return out


def evidence_coverage(state: dict[str, Any]) -> dict[str, Any]:
    ledger = [e for e in state.get("evidence_ledger") or [] if isinstance(e, dict)]
    report = state.get("admissibility_report") or {}
    structured = state.get("final_trade_decision_structured") or {}
    cited = [str(x) for x in structured.get("rationale_evidence_ids") or []]
    known = {str(e.get("evidence_id")) for e in ledger} | {
        str(f.get("id")) for f in state.get("evidence_source_facts") or [] if isinstance(f, dict)
    }
    return {
        "ledger_items": len(ledger),
        "accepted": len(report.get("accepted_evidence_ids") or []),
        "rejected": len(report.get("rejected_evidence") or []),
        "primary_source_items": sum(
            1 for e in ledger if e.get("source_type") in {"primary_document", "structured_filing_data"}
        ),
        "decision_citations": len(cited),
        "decision_citations_resolved": sum(1 for c in cited if c in known),
    }


def research_summary(state: dict[str, Any]) -> dict[str, Any]:
    tasks = [t for t in state.get("research_tasks") or [] if isinstance(t, dict)]
    status: dict[str, int] = {}
    for task in tasks:
        status[str(task.get("status") or "open")] = status.get(str(task.get("status") or "open"), 0) + 1
    log = state.get("research_controller_log") or []
    return {
        "tasks_total": len(tasks), "tasks_by_status": status, "tasks_resolved": status.get("resolved", 0),
        "tool_calls": sum(int(e.get("tool_calls") or 0) for e in log if isinstance(e, dict)),
    }


def extract_outputs(state: dict[str, Any]) -> dict[str, Any]:
    thesis = state.get("swing_thesis") or {}
    context = state.get("price_context") or {}
    return {
        "decision": state.get("final_trade_decision_structured"),
        "decision_error": state.get("final_trade_decision_validation_error") or None,
        "reference_price": (state.get("market_snapshot") or {}).get("reference_price"),
        "reference_source": (state.get("market_snapshot") or {}).get("source"),
        "time_horizon": state.get("time_horizon"),
        "thesis": {
            "valid": bool((state.get("swing_thesis_validation") or {}).get("valid")),
            "action": (thesis.get("conditional_decision") or {}).get("action"),
            "execution_mode": (thesis.get("conditional_decision") or {}).get("execution_mode"),
            "scenarios": thesis.get("scenarios") or [],
            "levels": {k: (state.get("thesis_levels") or {}).get(k) for k in ("reference_price", "target_price", "invalidation_price", "reward_risk")},
        },
        "return_quantiles": context.get("quantiles") or {},
        "horizon_trading_days": context.get("horizon_trading_days"),
        "price_integrity": state.get("price_integrity"),
        "thesis_persistence": state.get("thesis_persistence"),
        "research": research_summary(state),
        "evidence": evidence_coverage(state),
        "contract_errors": contract_errors(state),
    }
