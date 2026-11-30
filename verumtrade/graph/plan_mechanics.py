"""Deterministic entry and exit mechanics for v2 trading plans.

The model writes *what* a branch waits for: the trigger level, the invalidation stop, the scenario target,
the size and the window. This module decides *how* the plan gets in and out, so the order is derived
instead of written:

* ``compile_plan_mechanics`` runs once, when the final decision has validated. Each BUY branch with a
  ``close_above`` trigger gets an ``entry`` object (style, ATR, buffer, max-chase price, attempts) and an
  ``exit`` object (time exit, take-profit fraction, optional close-based trail). Every number is stamped as an
  absolute price, so evaluating the plan later needs no fresh data. A breakout branch also gets
  ``conditions.price.close_below = max_chase_price``, so a close already far beyond the level does not trigger.
* ``compile_entry_order`` runs when a branch triggers: it turns the template into the concrete order for the
  price that fired it (a marketable limit for a breakout, the written limit for a pullback).

Styles: ``breakout`` (limit at or above the trigger level less 0.25%: the usual "close above X, buy at X"
shape, which only fills on a pullback after a confirmed breakout), ``pullback`` (a limit clearly below the
level: a retest the model asked for, kept, but good for the whole window), ``immediate`` (no price trigger;
unchanged). A plan without these objects behaves exactly as before; ``execution.plan_mechanics: legacy``
(the default) turns compilation off. Research tooling, not investment advice.
"""

from __future__ import annotations

import copy
import math
import os
from typing import Any, Iterable, Optional

MECHANICS_VERSION = "compiled-1"
STYLES = {"breakout", "pullback", "immediate"}
PULLBACK_GAP = 0.0025  # a limit more than 0.25% below the trigger level is a deliberate pullback
MIN_BUFFER_PCT = 0.0025  # buffer floor when no ATR is known: 0.25% of price

DEFAULTS: dict[str, Any] = {
    "plan_mechanics": "legacy",  # legacy | compiled
    "entry": {"buffer_atr": 0.25, "max_chase_atr": 1.0, "max_attempts": 1},
    "exit": {"take_profit_fraction": 0.0, "trail_atr_mult": None, "max_hold_sessions": None},
}


# --- config ---------------------------------------------------------------


def mechanics_config(config: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """``config["execution"]`` merged over the defaults; env ``VERUMTRADE_PLAN_MECHANICS`` sets the mode."""
    raw = (config or {}).get("execution") or {}
    out = {
        "plan_mechanics": str(raw.get("plan_mechanics") or DEFAULTS["plan_mechanics"]).strip().lower(),
        "entry": {**DEFAULTS["entry"], **(raw.get("entry") or {})},
        "exit": {**DEFAULTS["exit"], **(raw.get("exit") or {})},
    }
    env = os.getenv("VERUMTRADE_PLAN_MECHANICS")
    if env:
        out["plan_mechanics"] = env.strip().lower()
    if out["plan_mechanics"] not in {"legacy", "compiled"}:
        raise ValueError("execution.plan_mechanics must be legacy or compiled")
    return out


# Prompt text added only in compiled mode, so legacy prompts stay byte-identical.
PROMPT_RULE = (
    "- Conditional (v2) BUY branches: write the trigger level in `conditions.price.close_above`, the thesis-invalidation "
    "`stop_loss` and the scenario `take_profit`. For a breakout, set `limit_price` at the trigger level: a deterministic "
    "compiler turns it into the executable order when the trigger fires (a limit a little above the price that fired it, "
    "and no entry once price is more than about 1 ATR past the level). Set `limit_price` clearly below the trigger only "
    "if you deliberately want to buy a retest; that limit then rests for the whole window. `take_profit` is the scenario "
    "target the plan reports against, not necessarily a full-size sell order; exits use the stop and a time exit at the "
    "end of the holding period.\n"
)


def prompt_rule(config: Optional[dict[str, Any]] = None) -> str:
    return PROMPT_RULE if mechanics_config(config)["plan_mechanics"] == "compiled" else ""


# --- ATR ------------------------------------------------------------------


def atr_from_ohlc(highs: Iterable[float], lows: Iterable[float], closes: Iterable[float], window: int = 14) -> Optional[float]:
    """Mean true range of the last ``window`` sessions (simple average, as the backtest uses)."""
    h, lo, c = list(highs), list(lows), list(closes)
    if len(c) <= window or not (len(h) == len(lo) == len(c)):
        return None
    ranges = [max(h[i] - lo[i], abs(h[i] - c[i - 1]), abs(lo[i] - c[i - 1])) for i in range(1, len(c))]
    value = sum(ranges[-window:]) / window
    return value if value > 0 and math.isfinite(value) else None


def atr_from_csv(text: str, window: int = 14, *, end: Optional[str] = None) -> Optional[float]:
    """ATR from a vendor OHLCV CSV (``Date,Open,High,Low,Close,...``), rows dated after ``end`` ignored."""
    rows = [line for line in str(text or "").splitlines() if line.strip() and not line.lstrip().startswith("#")]
    if len(rows) < 2:
        return None
    header = [h.strip().lower() for h in rows[0].split(",")]
    try:
        hi, lo, cl = header.index("high"), header.index("low"), header.index("close")
    except ValueError:
        return None
    date_col = next((i for i, h in enumerate(header) if h in {"date", "datetime", "timestamp", ""}), 0)
    highs, lows, closes = [], [], []
    for line in rows[1:]:
        cells = line.split(",")
        if end and cells[date_col].strip()[:10] > end:
            continue
        try:
            values = float(cells[hi]), float(cells[lo]), float(cells[cl])
        except (IndexError, ValueError):
            continue
        if all(math.isfinite(v) and v > 0 for v in values):
            highs.append(values[0])
            lows.append(values[1])
            closes.append(values[2])
    return atr_from_ohlc(highs, lows, closes, window)


# --- schema ---------------------------------------------------------------


def _number(value: Any, field: str) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a number or null.")
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{field} must be a number or null.") from None
    if not math.isfinite(out):
        raise ValueError(f"{field} must be finite.")
    return out


def _whole(value: Any, field: str, lo: int, hi: int) -> Optional[int]:
    number = _number(value, field)
    if number is None:
        return None
    if number != int(number) or not lo <= int(number) <= hi:
        raise ValueError(f"{field} must be a whole number from {lo} to {hi}.")
    return int(number)


def normalize_entry(entry: Any) -> Optional[dict[str, Any]]:
    if entry is None:
        return None
    if not isinstance(entry, dict):
        raise ValueError("entry must be an object or null.")
    style = str(entry.get("style") or "").strip().lower() or None
    if style is not None and style not in STYLES:
        raise ValueError("entry.style must be breakout, pullback or immediate.")
    out = {
        "style": style,
        "atr_ref": _number(entry.get("atr_ref"), "entry.atr_ref"),
        "buffer": _number(entry.get("buffer"), "entry.buffer"),
        "max_chase_price": _number(entry.get("max_chase_price"), "entry.max_chase_price"),
        "max_attempts": _whole(entry.get("max_attempts"), "entry.max_attempts", 1, 5),
        "trigger_level": _number(entry.get("trigger_level"), "entry.trigger_level"),
    }
    if out["atr_ref"] is not None and out["atr_ref"] <= 0:
        raise ValueError("entry.atr_ref must be > 0.")
    if out["buffer"] is not None and out["buffer"] < 0:
        raise ValueError("entry.buffer must be >= 0.")
    if out["max_chase_price"] is not None and out["max_chase_price"] <= 0:
        raise ValueError("entry.max_chase_price must be > 0.")
    if (out["max_chase_price"] is not None and out["trigger_level"] is not None
            and out["max_chase_price"] <= out["trigger_level"]):
        raise ValueError("entry.max_chase_price must be above the trigger level.")
    return out


def normalize_exit(exit_: Any) -> Optional[dict[str, Any]]:
    if exit_ is None:
        return None
    if not isinstance(exit_, dict):
        raise ValueError("exit must be an object or null.")
    fraction = _number(exit_.get("take_profit_fraction"), "exit.take_profit_fraction")
    if fraction is not None and not 0.0 <= fraction <= 1.0:
        raise ValueError("exit.take_profit_fraction must be within [0, 1].")
    trail = exit_.get("trail")
    if trail is not None:
        if not isinstance(trail, dict):
            raise ValueError("exit.trail must be an object or null.")
        basis = str(trail.get("basis") or "close").strip().lower()
        if basis != "close":
            raise ValueError("exit.trail.basis must be close (a daily-close ATR trail).")
        mult = _number(trail.get("atr_mult"), "exit.trail.atr_mult")
        atr = _number(trail.get("atr_ref"), "exit.trail.atr_ref")
        if mult is None or not 1.0 <= mult <= 6.0:
            raise ValueError("exit.trail.atr_mult must be within [1, 6].")
        if atr is None or atr <= 0:
            raise ValueError("exit.trail.atr_ref must be > 0.")
        trail = {"basis": basis, "atr_mult": mult, "atr_ref": atr}
    return {
        "max_hold_sessions": _whole(exit_.get("max_hold_sessions"), "exit.max_hold_sessions", 1, 126),
        "take_profit_fraction": fraction,
        "trail": trail,
    }


def normalize_mechanics(template: dict[str, Any]) -> dict[str, Any]:
    """Validated ``entry`` / ``exit`` / ``mechanics`` fields of an action template (absent ones are omitted)."""
    out: dict[str, Any] = {}
    if template.get("entry") is not None:
        out["entry"] = normalize_entry(template.get("entry"))
    if template.get("exit") is not None:
        out["exit"] = normalize_exit(template.get("exit"))
    if isinstance(template.get("mechanics"), dict):
        out["mechanics"] = dict(template["mechanics"])
    return out


# --- decision-time compiler -----------------------------------------------


def _num(value: Any) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def classify_style(branch: dict[str, Any]) -> str:
    """breakout | pullback | immediate, from the numbers alone unless ``entry.style`` says otherwise."""
    template = branch.get("action_template") or {}
    explicit = str((template.get("entry") or {}).get("style") or "").strip().lower()
    if explicit in STYLES:
        return explicit
    level = _num(((branch.get("conditions") or {}).get("price") or {}).get("close_above"))
    if level is None:
        return "immediate"
    kind = str(template.get("order_type") or "").upper()
    limit = _num(template.get("limit_price"))
    if kind in {"LIMIT", "STOP_LIMIT"} and limit is not None and limit < level * (1.0 - PULLBACK_GAP):
        return "pullback"
    return "breakout"


def compile_branch(
    branch: dict[str, Any],
    *,
    atr: Optional[float],
    horizon_sessions: Optional[int],
    cfg: Optional[dict[str, Any]] = None,
) -> tuple[dict[str, Any], list[str]]:
    """One branch with ``entry`` / ``exit`` stamped (idempotent); returns (branch, notes)."""
    cfg = cfg or mechanics_config({"execution": {"plan_mechanics": "compiled"}})
    out = copy.deepcopy(branch)
    template = out.get("action_template")
    notes: list[str] = []
    if not isinstance(template, dict) or str(template.get("action") or "").upper() != "BUY":
        return out, notes
    if (template.get("mechanics") or {}).get("version") == MECHANICS_VERSION:
        return out, notes
    style = classify_style(out)
    conditions = out.setdefault("conditions", {}) or {}
    out["conditions"] = conditions
    price = conditions.get("price") or {}
    level = _num(price.get("close_above"))
    ref_atr = atr if atr and atr > 0 else None
    entry_cfg, exit_cfg = cfg["entry"], cfg["exit"]
    entry: dict[str, Any] = {"style": style, "atr_ref": None if ref_atr is None else round(ref_atr, 6), "buffer": None,
                             "max_chase_price": None, "max_attempts": int(entry_cfg["max_attempts"]),
                             "trigger_level": level}
    if style == "breakout" and level is not None:
        buffer = float(entry_cfg["buffer_atr"]) * ref_atr if ref_atr else level * MIN_BUFFER_PCT
        entry["buffer"] = round(buffer, 4)
        chase = float(entry_cfg["max_chase_atr"]) * ref_atr if ref_atr else level * 0.02
        entry["max_chase_price"] = round(level + chase, 4)
        written_below = _num(price.get("close_below"))
        if written_below is None or written_below > entry["max_chase_price"]:
            conditions["price"] = {**price, "close_below": entry["max_chase_price"]}
        notes.append(
            f"{out.get('branch_id')}: breakout above {level}; entry compiled to a marketable limit "
            f"(trigger price + {entry['buffer']}), no trigger above {entry['max_chase_price']}"
            + ("" if ref_atr else " (no ATR: 0.25% buffer, 2% chase cap)")
        )
    elif style == "pullback":
        template["time_in_force"] = "GTC"  # rests until valid_to, which the trigger window bounds
        notes.append(f"{out.get('branch_id')}: pullback limit {template.get('limit_price')} below {level}; good through the window")
    stop = _num(template.get("stop_loss"))
    if stop is not None and entry["max_chase_price"] is not None and stop >= level:
        notes.append(f"{out.get('branch_id')}: stop {stop} is not below the trigger level {level}")
    trail_mult = exit_cfg.get("trail_atr_mult")
    max_hold = exit_cfg.get("max_hold_sessions") or horizon_sessions
    template["entry"] = entry
    template["exit"] = {
        "max_hold_sessions": None if max_hold is None else int(max_hold),
        "take_profit_fraction": float(exit_cfg["take_profit_fraction"]),
        "trail": ({"basis": "close", "atr_mult": float(trail_mult), "atr_ref": round(ref_atr, 6)}
                  if trail_mult and ref_atr else None),
    }
    template["mechanics"] = {"version": MECHANICS_VERSION, "notes": notes}
    return out, notes


def compile_plan_mechanics(
    decision: dict[str, Any],
    *,
    atr: Optional[float],
    horizon_sessions: Optional[int],
    config: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """The decision with every BUY branch compiled; unchanged when the mode is ``legacy`` or the plan is v1."""
    cfg = mechanics_config(config)
    if cfg["plan_mechanics"] != "compiled" or not isinstance(decision, dict):
        return decision
    if str(decision.get("decision_version") or "").lower() != "v2":
        return decision
    out = copy.deepcopy(decision)
    notes: list[str] = []
    branches = []
    for branch in out.get("execution_plan") or []:
        if isinstance(branch, dict):
            branch, branch_notes = compile_branch(branch, atr=atr, horizon_sessions=horizon_sessions, cfg=cfg)
            notes += branch_notes
        branches.append(branch)
    out["execution_plan"] = branches
    out["plan_mechanics"] = {"version": MECHANICS_VERSION, "atr": atr, "horizon_sessions": horizon_sessions, "notes": notes}
    return out


def apply_to_final_state(structured: Any, final_state: dict[str, Any], config: Optional[dict[str, Any]]) -> Any:
    """Graph hook: compile the validated decision with the run's ATR and holding period."""
    if not isinstance(structured, dict) or mechanics_config(config)["plan_mechanics"] != "compiled":
        return structured
    from verumtrade.agents.utils.agent_runtime.time_horizon import get_time_horizon_spec

    atr = _num((final_state.get("price_context") or {}).get("atr_14"))
    spec = get_time_horizon_spec(final_state.get("time_horizon"))
    return compile_plan_mechanics(structured, atr=atr, horizon_sessions=spec.trading_days_range[1], config=config)


# --- trigger-time order ---------------------------------------------------


def compile_entry_order(template: dict[str, Any], ref_price: float) -> tuple[Optional[dict[str, Any]], str]:
    """(order, reason) for a triggered branch at ``ref_price`` (the close or tick that fired it).

    Templates without a compiled ``entry`` come back unchanged. A breakout becomes a DAY limit at
    ``ref + buffer``; a price beyond ``max_chase_price`` returns (None, "chase_exceeded").
    """
    entry = template.get("entry") if isinstance(template, dict) else None
    if not isinstance(entry, dict) or not entry.get("style"):
        return template, "legacy"
    order = dict(template)
    style = entry["style"]
    if style == "breakout":
        cap, buffer = _num(entry.get("max_chase_price")), _num(entry.get("buffer"))
        ref = float(ref_price)
        if cap is not None and ref > cap:
            return None, "chase_exceeded"
        if buffer is None:
            buffer = ref * MIN_BUFFER_PCT
        order.update(order_type="LIMIT", limit_price=round(ref + buffer, 4), stop_price=None, time_in_force="DAY")
        return order, "marketable_limit"
    return order, style
