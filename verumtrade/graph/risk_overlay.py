"""Deterministic risk overlay on the risk judge's final decision.

Checks the prompts ask for but a model can skip:

* **Event-risk sizing.** When the catalyst analyst rates event risk HIGH or CRITICAL, a new long's
  ``position_size_pct`` is capped at ``high_event_risk_max_position_size_pct`` and may not exceed the size the
  trader proposed. The cap only lowers sizes; it never raises one or turns a HOLD into a BUY.
* **Holding period.** ``time_horizon`` fields are set to the requested horizon, and a branch's
  ``schedule.valid_to`` past the end of that horizon is clamped; a window shorter than it is flagged.
* **Stop distance vs ATR.** A long whose stop sits less than ``min_stop_atr`` ATRs below its entry (the
  limit, else the ``close_above`` trigger, else the reference price) is inside one day's normal range. It is
  flagged, not moved: the stop is the model's thesis-invalidation level, and moving it would change the thesis.

Every change and flag is recorded under ``risk_overlay`` on the decision (and on the branch it touched),
so a reader can see the size the judge wrote and why it was cut. Idempotent. Research tooling, not advice.
"""

from __future__ import annotations

import copy
import math
from datetime import date, timedelta
from typing import Any, Optional

from verumtrade.agents.utils.agent_runtime.time_horizon import get_time_horizon_spec

DEFAULTS: dict[str, Any] = {
    "enabled": True,
    "high_event_risk_max_position_size_pct": 0.02,
    "min_stop_atr": 1.0,
}
HIGH_RISK_RATINGS = frozenset({"HIGH", "CRITICAL"})


def overlay_config(config: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    return {**DEFAULTS, **((config or {}).get("risk_overlay") or {})}


def _num(value: Any) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _size_fraction(value: Any) -> Optional[float]:
    """Sizes are fractions in (0, 1]; a value in (1, 100] is a percent (matches decision_schema)."""
    size = _num(value)
    if size is None or size <= 0:
        return None
    return size / 100.0 if size > 1.0 else size


def event_risk_rating(final_state: dict[str, Any]) -> str:
    catalyst = final_state.get("catalyst_event_report_structured") or {}
    return str(catalyst.get("event_risk_rating") or "").strip().upper() if isinstance(catalyst, dict) else ""


def trader_proposed_size(final_state: dict[str, Any]) -> Optional[float]:
    """The size the trader proposed for a new long, if any (plan v1 field, else a compiler branch)."""
    plan = final_state.get("trader_plan_v1") or {}
    size = _size_fraction(plan.get("position_size_pct")) if isinstance(plan, dict) else None
    if size is not None:
        return size
    compiler = final_state.get("execution_plan_compiler") or {}
    contract = compiler.get("canonical_json_contract") if isinstance(compiler, dict) else None
    for branch in (contract or {}).get("execution_plan") or []:
        template = (branch or {}).get("action_template") or {}
        if str(template.get("action") or "").upper() == "BUY":
            size = _size_fraction(template.get("position_size_pct"))
            if size is not None:
                return size
    return None


def stop_atr_problem(
    *, entry: Optional[float], stop: Any, atr: Optional[float], min_atr: float, label: str
) -> Optional[str]:
    stop_value = _num(stop)
    if entry is None or entry <= 0 or stop_value is None or not atr or atr <= 0 or stop_value >= entry:
        return None
    multiple = (entry - stop_value) / atr
    if multiple >= min_atr:
        return None
    return (
        f"{label}: stop {stop_value:g} is {entry - stop_value:.2f} ({(entry - stop_value) / entry:.1%}) below entry "
        f"{entry:g}, {multiple:.2f} ATR; ATR(14) {atr:.2f} = {atr / entry:.1%} of price, so this stop is inside "
        f"one day's normal range (< {min_atr:g} ATR)"
    )


def horizon_window(final_state: dict[str, Any]) -> Optional[tuple[date, date, Any]]:
    """(earliest, latest) calendar end dates of the requested holding period, and its spec."""
    try:
        start = date.fromisoformat(str(final_state.get("trade_date") or "")[:10])
    except ValueError:
        return None
    spec = get_time_horizon_spec(final_state.get("time_horizon"))
    low, high = spec.trading_days_range
    return start + timedelta(days=math.ceil(low * 7 / 5)), start + timedelta(days=math.ceil(high * 7 / 5)), spec


def _align_horizon(
    target: dict[str, Any], label: str, spec: Any, window: Optional[tuple[date, date, Any]],
    adjustments: list[str], warnings: list[str],
) -> None:
    """Make the plan's stated horizon and trigger window follow the requested holding period."""
    stated = target.get("time_horizon")
    if stated and get_time_horizon_spec(str(stated)).key != spec.key:
        target["time_horizon"] = spec.label
        adjustments.append(f"{label}: time_horizon {stated!r} set to the requested {spec.label!r}")
    schedule = ((target.get("conditions") or {}).get("schedule")) if isinstance(target.get("conditions"), dict) else None
    if not window or not isinstance(schedule, dict) or not schedule.get("valid_to"):
        return
    earliest, latest, _ = window
    try:
        valid_to = date.fromisoformat(str(schedule["valid_to"])[:10])
    except ValueError:
        return
    if valid_to > latest:
        schedule["valid_to"] = latest.isoformat()
        adjustments.append(f"{label}: valid_to {valid_to} clamped to {latest} (end of the {spec.label} holding period)")
    elif valid_to < earliest:
        warnings.append(
            f"{label}: trigger window ends {valid_to}, before the shortest {spec.label} holding period ({earliest}); "
            "the plan is framed shorter than the requested horizon"
        )


def _cap_size(target: dict[str, Any], cap: float, label: str, rating: str) -> Optional[str]:
    size = _size_fraction(target.get("position_size_pct"))
    if size is None or size <= cap + 1e-9:
        return None
    target["position_size_pct"] = round(cap, 6)
    target.setdefault("risk_overlay", {})["original_position_size_pct"] = size
    return f"{label}: position_size_pct {size:g} capped to {cap:g} (event risk {rating})"


def apply_risk_overlay(structured: Any, final_state: dict[str, Any], config: Optional[dict[str, Any]] = None) -> Any:
    """The final decision with HIGH-event-risk sizing capped and sub-ATR stops flagged."""
    cfg = overlay_config(config)
    if not cfg.get("enabled") or not isinstance(structured, dict):
        return structured
    out = copy.deepcopy(structured)
    rating = event_risk_rating(final_state)
    atr = _num((final_state.get("price_context") or {}).get("atr_14"))
    reference = _num((final_state.get("market_snapshot") or {}).get("reference_price"))
    min_atr = float(cfg.get("min_stop_atr") or 0.0)
    cap: Optional[float] = None
    if rating in HIGH_RISK_RATINGS:
        cap = float(cfg["high_event_risk_max_position_size_pct"])
        proposed = trader_proposed_size(final_state)
        if proposed is not None:
            cap = min(cap, proposed)  # HIGH risk may keep or cut the trader's size, never raise it

    adjustments: list[str] = []
    warnings: list[str] = []
    window = horizon_window(final_state)
    spec = window[2] if window else get_time_horizon_spec(final_state.get("time_horizon"))
    if final_state.get("time_horizon"):
        _align_horizon(out, "decision", spec, None, adjustments, warnings)
    if str(out.get("action") or "").upper() == "BUY" and str(out.get("decision_version") or "v1").lower() == "v1":
        if cap is not None and (note := _cap_size(out, cap, "BUY", rating)):
            adjustments.append(note)
        entry = _num(out.get("limit_price")) or reference
        if note := stop_atr_problem(entry=entry, stop=out.get("stop_loss"), atr=atr, min_atr=min_atr, label="BUY"):
            warnings.append(note)
    for branch in out.get("execution_plan") or []:
        template = (branch or {}).get("action_template") if isinstance(branch, dict) else None
        if not isinstance(template, dict) or str(template.get("action") or "").upper() != "BUY":
            continue
        label = f"branch {branch.get('branch_id') or '?'}"
        if final_state.get("time_horizon"):
            _align_horizon(template, label, spec, None, adjustments, warnings)
            _align_horizon(branch, label, spec, window, adjustments, warnings)
        if cap is not None and (note := _cap_size(template, cap, label, rating)):
            adjustments.append(note)
        trigger = _num(((branch.get("conditions") or {}).get("price") or {}).get("close_above"))
        entry = _num(template.get("limit_price")) or trigger or reference
        if note := stop_atr_problem(entry=entry, stop=template.get("stop_loss"), atr=atr, min_atr=min_atr, label=label):
            warnings.append(note)
            template.setdefault("risk_overlay", {})["stop_inside_atr"] = True

    previous = out.get("risk_overlay") if isinstance(out.get("risk_overlay"), dict) else {}
    out["risk_overlay"] = {
        "event_risk_rating": rating or None,
        "size_cap": cap,
        "atr_14": atr,
        "min_stop_atr": min_atr,
        "adjustments": list(dict.fromkeys([*(previous.get("adjustments") or []), *adjustments])),
        "warnings": list(dict.fromkeys([*(previous.get("warnings") or []), *warnings])),
    }
    return out


def prompt_rule(final_state: dict[str, Any], config: Optional[dict[str, Any]] = None) -> str:
    """Risk-judge prompt lines stating the same limits the overlay enforces."""
    cfg = overlay_config(config)
    if not cfg.get("enabled"):
        return ""
    lines = []
    window = horizon_window(final_state)
    if window and final_state.get("time_horizon"):
        earliest, latest, spec = window
        lines.append(
            f"- Requested holding period: {spec.label} ({spec.trading_days_range[0]}-{spec.trading_days_range[1]} "
            f"trading days). Use it as every `time_horizon`; a v2 `schedule.valid_to` must not be later than "
            f"{latest} and should not end before {earliest} unless you say why the entry window is shorter."
        )
    rating = event_risk_rating(final_state)
    if rating in HIGH_RISK_RATINGS:
        cap = float(cfg["high_event_risk_max_position_size_pct"])
        proposed = trader_proposed_size(final_state)
        bound = f"{min(cap, proposed):g}" if proposed is not None else f"{cap:g}"
        lines.append(
            f"- Event risk is {rating}: any BUY position_size_pct must be <= {bound} and must not exceed the "
            "trader's proposed size. Larger sizes are cut deterministically after your decision."
        )
    atr = _num((final_state.get("price_context") or {}).get("atr_14"))
    if atr and cfg.get("min_stop_atr"):
        lines.append(
            f"- ATR(14) is {atr:.2f}. A BUY stop_loss less than {float(cfg['min_stop_atr']):g} ATR below its entry "
            "(limit, else trigger) sits inside one day's normal range and will be flagged; place the stop at a "
            "real invalidation level at least that far away, or reduce size and say why the tighter stop holds."
        )
    return ("\n".join(lines) + "\n") if lines else ""
