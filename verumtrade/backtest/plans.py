"""Trading-plan backtest: are the plans profitable, why not, and which execution rules would fix them.

``scoring.py`` scores a run's stance with its first triggered buy branch. This module looks at the plans
themselves, branch by branch, and asks counterfactual questions without new model calls:

* **Plan replay.** Every BUY branch of every finished run is replayed alone against frozen later daily
  bars: trigger (the pipeline's own evaluator on each close), fill (next session onward, ``scoring``'s
  order rules), then stop, target or a time exit after ``max_hold`` sessions. Each branch ends in one
  funnel stage: ``no_trigger``, ``not_filled``, ``filled`` (or ``not_long`` / ``triggered_too_late``).
* **Execution-rule variants.** The same plans replayed with one rule changed (no volume gate, a
  marketable entry, a next-open entry, a longer window, an ATR bracket). A variant that turns losing or
  unfilled plans into profitable ones is a candidate for a deterministic post-processing step in the
  pipeline's plan compiler; it costs nothing to test here.
* **Template scan.** The plan shape the agents keep writing (close above a resistance level, then a
  buy limit at that level, stop below, target at a fixed reward/risk) generated mechanically on every
  ``step``-th session of each stored price history, then put through the same code path. Thousands of
  events say whether the shape, and each variant, has an edge at all, independent of the agents' levels.

* **Plan-mechanics design grid.** ``DESIGN_VARIANTS`` run on the managed engine (``engine="managed"``,
  ``exits.simulate_managed``). The grid covers compiled entry (``graph.plan_mechanics``: marketable limit, chase cap,
  re-arm), entry C (a resting stop-limit), the live monitor's 15-minute tick trigger (needs minute bars), and exit
  policies (time exit, close-based ATR trail, partial target). With a ``minutes.MinuteBook``, sessions a daily bar
  cannot settle are resolved on minutes. ``mechanics_report`` holds the predefined comparison.

Conventions are ``scoring``'s: long only, decision after the as-of close, first fill at the next open,
5 bps per side, pessimistic same-bar ordering unless ``optimistic``. Event gates cannot be checked from
prices: ``as_written`` treats them as unconfirmed (so the branch never trades), every other variant as
confirmed, and reports say which. Scan events overlap (a 10-session hold sampled every 5 sessions) and
share market regimes, so their standard errors are too small; read them as rough.
Research tooling, not investment advice.
"""

from __future__ import annotations

import json
import math
import statistics
from collections import Counter
from dataclasses import asdict, dataclass, replace
from types import SimpleNamespace
from typing import Any, Iterable

import pandas as pd

from verumtrade.backtest import exits, scoring
from verumtrade.backtest.pit import as_of_basis, load_history
from verumtrade.backtest.store import FrozenStore
from verumtrade.graph import plan_mechanics as pm

ATR_WINDOW = 14
VOLUME_WINDOW = 20
MIN_PAST = 60


@dataclass(frozen=True)
class Rules:
    name: str
    note: str = ""
    events_assumed: bool = True
    volume_gate: bool = True
    entry: str = "as_planned"  # as_planned | marketable | next_open
    marketable_atr: float = 0.25  # marketable limit = max(limit, trigger close + this many ATR)
    extra_window: int = 0  # sessions added to the branch's valid_to
    exits: str = "as_planned"  # as_planned | atr | no_target
    atr_stop: float = 1.5
    atr_target: float = 3.0
    max_hold: int = 10
    optimistic: bool = False
    cost_bps: float = scoring.COST_BPS
    # Managed engine (exits.py): entry "compiled" | "stop_limit" | "tick_trigger" and/or exits "managed".
    engine: str = "legacy"  # legacy | managed
    buffer_atr: float = 0.25
    max_chase_atr: float = 1.0
    max_attempts: int = 2
    take_profit_fraction: float = 1.0
    trail_atr_mult: float | None = None


BASE = Rules("events_assumed", "plans as written, but event gates treated as confirmed")
VARIANTS: dict[str, Rules] = {
    "as_written": replace(BASE, name="as_written", events_assumed=False, note="plans as written; unverifiable event gates block the branch"),
    "events_assumed": BASE,
    "no_volume_gate": replace(BASE, name="no_volume_gate", volume_gate=False, note="volume-ratio condition dropped"),
    "marketable_entry": replace(BASE, name="marketable_entry", entry="marketable", note="limit raised to trigger close + 0.25 ATR when below it"),
    "next_open_entry": replace(BASE, name="next_open_entry", entry="next_open", note="market order at the open after the trigger close"),
    "window_plus_10": replace(BASE, name="window_plus_10", extra_window=10, note="validity window extended by 10 sessions"),
    "atr_bracket": replace(BASE, name="atr_bracket", exits="atr", note="stop/target replaced by trigger close -1.5/+3 ATR"),
    "next_open_no_target": replace(BASE, name="next_open_no_target", entry="next_open", exits="no_target",
                                   note="market order at the next open; stop kept, target dropped (time exit)"),
    "combined": replace(
        BASE, name="combined", volume_gate=False, entry="marketable", extra_window=5,
        note="no volume gate + marketable entry + window +5 sessions",
    ),
}


# --- market helpers -------------------------------------------------------


def atr(past: pd.DataFrame, window: int = ATR_WINDOW) -> float | None:
    if len(past) <= window:
        return None
    high, low, close = past["High"].astype(float), past["Low"].astype(float), past["Close"].astype(float)
    prev = close.shift(1)
    true_range = pd.concat([high - low, (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    return float(true_range.iloc[-window:].mean())


def volume_ratios(past: pd.DataFrame, future: pd.DataFrame, window: int = VOLUME_WINDOW) -> list[float | None]:
    """Each future session's volume over the mean of the ``window`` sessions before it (as ``scoring``)."""
    volumes = pd.concat([past["Volume"], future["Volume"]]).astype(float).to_numpy()
    out: list[float | None] = []
    for i in range(len(future)):
        pos = len(past) + i
        prior = volumes[max(0, pos - window) : pos]
        mean = float(prior.mean()) if len(prior) >= window else math.nan
        out.append(float(volumes[pos]) / mean if mean and not math.isnan(mean) else None)
    return out


def _num(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(out) else out


def _size(value: Any) -> float | None:
    size = _num(value)
    if size is None:
        return None
    return size / 100.0 if size > 1.0 else size  # agents write 0.03 or 3 for three percent


# --- one branch -----------------------------------------------------------


def _events(branch: dict[str, Any]) -> list[Any]:
    cond = branch.get("conditions") or {}
    return list(cond.get("event_conditions") or branch.get("event_conditions") or [])


def _window_end(branch: dict[str, Any], index: pd.Index, extra: int) -> str | None:
    valid_to = str(((branch.get("conditions") or {}).get("schedule") or {}).get("valid_to") or "").strip()
    if not valid_to or not extra:
        return valid_to or None
    inside = [i for i, day in enumerate(index) if day <= valid_to]
    pos = inside[-1] if inside else -1
    return index[min(pos + extra, len(index) - 1)] if len(index) else valid_to


def adjusted_branch(branch: dict[str, Any], rules: Rules, index: pd.Index) -> dict[str, Any]:
    out = json.loads(json.dumps(branch, default=str))
    cond = out.get("conditions") or {}
    out["conditions"] = cond
    if rules.events_assumed:
        cond["event_conditions"] = []
        out["event_conditions"] = []
    if not rules.volume_gate:
        cond.pop("volume", None)
    if rules.extra_window and (cond.get("schedule") or {}).get("valid_to"):
        cond["schedule"] = {**cond["schedule"], "valid_to": _window_end(branch, index, rules.extra_window)}
    return out


def find_trigger(branch: dict[str, Any], future: pd.DataFrame, ratios: list[float | None]) -> int | None:
    """Index of the first future close on which the branch alone matches, with the pipeline's evaluator."""
    from verumtrade.agents.journal.evaluation.decision_plan_evaluator import evaluate_decision_plan

    thesis = SimpleNamespace(decision_plan_json=json.dumps({"decision_version": "v2", "execution_plan": [branch]}, default=str))
    valid_to = str(((branch.get("conditions") or {}).get("schedule") or {}).get("valid_to") or "").strip()
    for i, (day, bar) in enumerate(future.iterrows()):
        if valid_to and day > valid_to:
            break
        match = evaluate_decision_plan(
            thesis=thesis, snapshot=SimpleNamespace(current_price=float(bar["Close"]), timestamp=f"{day}T16:00:00"),
            market_session="market_hours", volume_ratio=ratios[i],
        )
        if match:
            return i
    return None


def adjusted_order(template: dict[str, Any], rules: Rules, trigger_close: float, atr_value: float | None) -> dict[str, Any]:
    order = dict(template)
    kind = str(order.get("order_type") or "MARKET").upper()
    if rules.entry == "next_open":
        order["order_type"] = "MARKET"
    elif rules.entry == "marketable" and kind == "LIMIT":
        floor = trigger_close + (rules.marketable_atr * atr_value if atr_value else trigger_close * 0.0025)
        limit = _num(order.get("limit_price"))
        if limit is None or limit < floor:
            order["limit_price"] = round(floor, 4)
    if rules.exits == "atr" and atr_value:
        order["stop_loss"] = round(trigger_close - rules.atr_stop * atr_value, 4)
        order["take_profit"] = round(trigger_close + rules.atr_target * atr_value, 4)
    elif rules.exits == "no_target":
        order["take_profit"] = None
    return order


def describe_branch(branch: dict[str, Any], ref: float, atr_value: float | None, index: pd.Index) -> dict[str, Any]:
    cond = branch.get("conditions") or {}
    price, sched = cond.get("price") or {}, cond.get("schedule") or {}
    template = branch.get("action_template") or {}
    above, below, last = _num(price.get("close_above")), _num(price.get("close_below")), _num(price.get("last_price"))
    level = above if above is not None else below if below is not None else last
    limit, stop, target = _num(template.get("limit_price")), _num(template.get("stop_loss")), _num(template.get("take_profit"))
    lo, hi = str(sched.get("valid_from") or ""), str(sched.get("valid_to") or "")
    entry = limit if limit is not None else level if level is not None else ref
    return {
        "branch_id": branch.get("branch_id"), "action": str(template.get("action") or "").upper(),
        "order_type": template.get("order_type"), "trigger": "close_above" if above is not None else "close_below" if below is not None else "last_price" if last is not None else "none",
        "level": level, "level_vs_ref_pct": None if level is None else level / ref - 1.0,
        "level_vs_ref_atr": None if level is None or not atr_value else (level - ref) / atr_value,
        "volume_ratio_min": _num((cond.get("volume") or {}).get("volume_ratio_min")),
        "valid_from": lo or None, "valid_to": hi or None,
        "window_sessions": sum(1 for d in index if (not lo or d >= lo) and (not hi or d <= hi)) if hi else None,
        "events": [str(e.get("event_key")) if isinstance(e, dict) else str(e) for e in _events(branch)],
        "limit": limit, "limit_vs_level_pct": None if limit is None or level is None else limit / level - 1.0,
        "stop": stop, "target": target, "size": _size(template.get("position_size_pct")),
        "planned_risk_pct": None if stop is None or not entry else 1.0 - stop / entry,
        "planned_reward_risk": None if stop is None or target is None or entry - stop <= 0 else (target - entry) / (entry - stop),
    }


def branch_outcome(
    branch: dict[str, Any], past: pd.DataFrame, future: pd.DataFrame, rules: Rules, *, immediate: bool = False, **managed_kw: Any,
) -> dict[str, Any]:
    if rules.engine == "managed":
        return managed_outcome(branch, past, future, rules, immediate=immediate, **managed_kw)
    ref = float(past["Close"].iloc[-1])
    a = atr(past)
    row = describe_branch(branch, ref, a, future.index)
    row["atr"] = a
    template = branch.get("action_template") or {}
    if row["action"] != "BUY":
        return {**row, "stage": "not_long"}
    if immediate:
        trigger, trigger_close = -1, ref
    else:
        ratios = volume_ratios(past, future)
        adjusted = adjusted_branch(branch, rules, future.index)
        trigger = find_trigger(adjusted, future, ratios)
        if trigger is None:
            valid_to = (adjusted.get("conditions") or {}).get("schedule", {}).get("valid_to")
            window = future[future.index <= valid_to] if valid_to else future.iloc[: rules.max_hold]
            blocked_by = "events" if not rules.events_assumed and _events(branch) else None
            return {
                **row, "stage": "no_trigger", "blocked_by": blocked_by,
                "window_max_close": float(window["Close"].max()) if len(window) else None,
                "window_min_close": float(window["Close"].min()) if len(window) else None,
            }
        trigger_close = float(future["Close"].iloc[trigger])
        row.update(trigger_date=future.index[trigger], trigger_close=trigger_close, trigger_volume_ratio=ratios[trigger])
    start = trigger + 1
    if start >= len(future):
        return {**row, "stage": "triggered_too_late"}
    bars = future.iloc[: start + rules.max_hold]
    order = adjusted_order(template, rules, trigger_close, a)
    sim = scoring.simulate_long(order, bars, first_index=start, optimistic=rules.optimistic, cost_bps=rules.cost_bps)
    first = bars.iloc[start]
    row.update(
        order_limit=_num(order.get("limit_price")), order_stop=_num(order.get("stop_loss")), order_target=_num(order.get("take_profit")),
        next_open=float(first["Open"]), next_low=float(first["Low"]),
    )
    if not sim["entered"]:
        return {**row, "stage": "not_filled", "reason": sim.get("reason") or sim.get("unevaluable")}
    entry_i = list(bars.index).index(sim["entry_date"])
    exit_i = list(bars.index).index(sim["exit_date"])
    bench = float(bars["Close"].iloc[exit_i]) / float(bars["Open"].iloc[entry_i]) - 1.0 - 2 * rules.cost_bps / 1e4
    risk = None if row["order_stop"] is None else 1.0 - row["order_stop"] / sim["entry_price"]
    return {
        **row, "stage": "filled", "entry_date": sim["entry_date"], "entry_price": sim["entry_price"],
        "exit_date": sim["exit_date"], "exit_price": sim["exit_price"], "exit_kind": sim["exit_kind"],
        "sessions_held": sim.get("sessions_held"), "return": sim["return"], "ambiguous": sim["ambiguous"],
        "mae": sim.get("mae"), "mfe": sim.get("mfe"), "hold_benchmark": bench, "edge_vs_hold": sim["return"] - bench,
        "r_multiple": None if not risk or risk <= 0 else sim["return"] / risk,
    }


# --- managed engine: compiled entry, entry C, tick trigger, exit policies ----


def exit_policy(rules: Rules) -> "exits.ExitPolicy":
    if rules.exits == "managed":
        return exits.ExitPolicy(rules.name, rules.max_hold, rules.take_profit_fraction, rules.trail_atr_mult)
    return exits.ExitPolicy(rules.name, rules.max_hold, 0.0 if rules.exits == "no_target" else 1.0)


def mechanics_cfg(rules: Rules) -> dict[str, Any]:
    return pm.mechanics_config({"execution": {
        "plan_mechanics": "compiled",
        "entry": {"buffer_atr": rules.buffer_atr, "max_chase_atr": rules.max_chase_atr, "max_attempts": rules.max_attempts},
        "exit": {"take_profit_fraction": rules.take_profit_fraction if rules.exits == "managed" else 1.0,
                 "trail_atr_mult": rules.trail_atr_mult, "max_hold_sessions": rules.max_hold},
    }})


def _last_index_on_or_before(index: pd.Index, day: str | None, default: int) -> int:
    if not day:
        return default
    inside = [i for i, d in enumerate(index) if d <= day]
    return inside[-1] if inside else -1


def _window(branch: dict[str, Any], index: pd.Index, max_hold: int) -> tuple[int, int]:
    sched = (branch.get("conditions") or {}).get("schedule") or {}
    lo, hi = str(sched.get("valid_from") or ""), str(sched.get("valid_to") or "")
    first = next((i for i, d in enumerate(index) if not lo or d >= lo), len(index))
    return first, _last_index_on_or_before(index, hi or None, min(len(index) - 1, max_hold - 1))


def _finish(row: dict[str, Any], sim: dict[str, Any], future: pd.DataFrame, rules: Rules) -> dict[str, Any]:
    marks = {k: sim.get(k) or [] for k in ("minute_days", "minute_resolved", "minute_missing")}
    if not sim.get("entered"):
        return {**row, **marks, "stage": "not_filled", "reason": sim.get("reason") or sim.get("unevaluable")}
    days = list(future.index)
    entry_i = days.index(sim["entry_date"])
    matched = exits.entry_matched_hold(future, entry_i, sim["entry_price"], rules.max_hold, rules.cost_bps)
    risk = None if row.get("order_stop") is None else 1.0 - row["order_stop"] / sim["entry_price"]
    return {
        **row, **marks, "stage": "filled", "entry_date": sim["entry_date"], "entry_price": sim["entry_price"],
        "exit_date": sim["exit_date"], "exit_price": sim["exit_price"], "exit_kind": sim["exit_kind"],
        "sessions_held": sim.get("sessions_held"), "return": sim["return"], "ambiguous": sim["ambiguous"],
        "matched_hold": matched, "hold_benchmark": matched, "edge_vs_hold": None if matched is None else sim["return"] - matched,
        "r_multiple": None if not risk or risk <= 0 else sim["return"] / risk,
    }


def managed_outcome(
    branch: dict[str, Any], past: pd.DataFrame, future: pd.DataFrame, rules: Rules, *, immediate: bool = False,
    minutes: Any = None, force_minutes: bool = False, cache: dict | None = None,
) -> dict[str, Any]:
    """One branch through the plan-mechanics design: compiled entry (re-arm, chase cap), entry C or a tick trigger,
    then ``exits.simulate_managed`` under the variant's exit policy. ``minutes`` is a ``minutes.MinuteBook``."""
    ref = float(past["Close"].iloc[-1])
    a = atr(past)
    row = describe_branch(branch, ref, a, future.index)
    row.update(atr=a, attempts=0, triggered=False)
    if row["action"] != "BUY":
        return {**row, "stage": "not_long"}
    policy = exit_policy(rules)
    lookup = minutes.subs if minutes is not None else None
    sim_kw = dict(policy=policy, atr=a, optimistic=rules.optimistic, cost_bps=rules.cost_bps, minutes=lookup, force_minutes=force_minutes)
    template = branch.get("action_template") or {}
    if immediate:
        row.update(triggered=True, attempts=1, order_stop=_num(template.get("stop_loss")))
        return _finish(row, exits.simulate_managed(template, future, first_index=0, **sim_kw), future, rules)
    adjusted = adjusted_branch(branch, rules, future.index)
    level = _num(((adjusted.get("conditions") or {}).get("price") or {}).get("close_above"))
    if rules.entry == "stop_limit":
        return _stop_limit(row, adjusted, level, a, future, rules, sim_kw)
    if rules.entry in ("compiled", "tick_trigger"):
        adjusted, _ = pm.compile_branch(adjusted, atr=a, horizon_sessions=rules.max_hold, cfg=mechanics_cfg(rules))
    tmpl = adjusted.get("action_template") or {}
    row["order_stop"] = _num(tmpl.get("stop_loss"))
    if rules.entry == "tick_trigger":
        return _tick_trigger(row, adjusted, level, future, rules, sim_kw, minutes)
    style = (tmpl.get("entry") or {}).get("style")
    attempts = int((tmpl.get("entry") or {}).get("max_attempts") or 1) if style == "breakout" else 1
    ratios = volume_ratios(past, future)
    _, window_last = _window(adjusted, future.index, rules.max_hold)
    key = json.dumps(adjusted.get("conditions") or {}, sort_keys=True, default=str)
    sim: dict[str, Any] = {"entered": False, "reason": "no trigger"}
    s = 0
    for _ in range(attempts):
        t = None if cache is None else cache.get((key, s))
        if t is None:
            found = find_trigger(adjusted, future.iloc[s:], ratios[s:])
            t = -1 if found is None else found
            if cache is not None:
                cache[(key, s)] = t
        if t == -1:
            break
        t += s
        close = float(future["Close"].iloc[t])
        if not row["triggered"]:
            row.update(triggered=True, trigger_date=future.index[t], trigger_close=close)
        order, why = pm.compile_entry_order(tmpl, close)
        if order is None:
            sim = {"entered": False, "reason": why}
            break
        if rules.entry == "next_open":
            order = {**order, "order_type": "MARKET"}
        row["attempts"] += 1
        start = t + 1
        if start >= len(future):
            return {**row, "stage": "triggered_too_late"}
        last = max(start, window_last) if str(order.get("time_in_force") or "").upper() == "GTC" else start
        row.update(order_limit=_num(order.get("limit_price")), order_type_used=order.get("order_type"))
        sim = exits.simulate_managed(order, future, first_index=start, last_order_index=last, **sim_kw)
        if sim.get("entered"):
            break
        s = start
    if not row["triggered"]:
        return {**row, "stage": "no_trigger"}
    return _finish(row, sim, future, rules)


def _stop_limit(row, branch, level, a, future, rules, sim_kw):
    """Entry C: a resting buy STOP at the level (limit = level + buffer) every session of the window; no close
    confirmation and no volume gate (an intraday order cannot wait for the session's volume)."""
    if level is None:
        return {**row, "stage": "no_trigger"}
    tmpl = branch.get("action_template") or {}
    first, last = _window(branch, future.index, rules.max_hold)
    buffer = rules.buffer_atr * a if a else level * pm.MIN_BUFFER_PCT
    order = {**tmpl, "order_type": "STOP_LIMIT", "stop_price": level, "limit_price": round(level + buffer, 4), "time_in_force": "GTC"}
    window = future.iloc[first : last + 1]
    crossed = [d for d, h in zip(window.index, window["High"]) if float(h) >= level]
    row.update(order_stop=_num(tmpl.get("stop_loss")), order_limit=order["limit_price"], attempts=1 if crossed else 0)
    if not crossed:
        return {**row, "stage": "no_trigger"}
    row.update(triggered=True, trigger_date=crossed[0])
    return _finish(row, exits.simulate_managed(order, future, first_index=first, last_order_index=last, **sim_kw), future, rules)


def _tick_trigger(row, branch, level, future, rules, sim_kw, book):
    """What the live monitor does: compare the tick price with the level every 15 minutes in market hours, then
    send the compiled order at once. Needs minute bars; the volume gate is dropped (the monitor passes no
    volume ratio, so a gated branch would never fire). Without minutes, sessions whose high reaches the level
    are only marked."""
    from verumtrade.backtest import minutes as mn

    tmpl = branch.get("action_template") or {}
    cap = _num((tmpl.get("entry") or {}).get("max_chase_price"))
    first, last = _window(branch, future.index, rules.max_hold)
    if level is None:
        return {**row, "stage": "no_trigger"}
    marks: list[str] = []
    missing: list[str] = []
    for j in range(first, min(last, len(future) - 1) + 1):
        bar = future.iloc[j]
        day = future.index[j]
        if float(bar["High"]) < level:
            continue
        marks.append(day)
        rows = book.session(day, bar) if book is not None else None
        if rows is None:
            missing.append(day)
            continue
        hit = next(((pos, p) for pos, p in mn.tick_samples(rows) if p >= level and (cap is None or p <= cap)), None)
        if hit is None:
            continue
        pos, price = hit
        if not row["triggered"]:
            row.update(triggered=True, trigger_date=day, trigger_close=price)
        order, _ = pm.compile_entry_order(tmpl, price)
        if order is None:
            continue
        row["attempts"] += 1
        subs = list(zip(rows["open"].tolist()[pos + 1 :], rows["high"].tolist()[pos + 1 :], rows["low"].tolist()[pos + 1 :]))
        sim = exits.simulate_managed(order, future, first_index=j, last_order_index=j, first_session_subs=subs, **sim_kw)
        if sim.get("entered") or row["attempts"] >= rules.max_attempts:
            sim["minute_days"] = marks + (sim.get("minute_days") or [])
            sim["minute_missing"] = missing + (sim.get("minute_missing") or [])
            return _finish(row, sim, future, rules)
    stage = "no_trigger" if not row["triggered"] else "not_filled"
    return {**row, "stage": stage if book is not None else "needs_minutes", "minute_days": marks, "minute_resolved": [], "minute_missing": missing}


# The predefined grid (design section 5). Entry variants keep legacy E0 exits; exit variants use compiled entry.
_M = replace(BASE, engine="managed")
DESIGN_VARIANTS: dict[str, Rules] = {
    "legacy": replace(_M, name="legacy", note="limit at the trigger level as written, DAY, one attempt; E0 exits"),
    "mkt25": replace(_M, name="mkt25", entry="compiled", note="compiled marketable limit: trigger close + 0.25 ATR, cap 1 ATR, 2 attempts; E0"),
    "mkt50": replace(_M, name="mkt50", entry="compiled", buffer_atr=0.5, note="as mkt25 with a 0.5 ATR buffer"),
    "mkt25_once": replace(_M, name="mkt25_once", entry="compiled", max_attempts=1, note="as mkt25, no re-arm"),
    "mkt25_nocap": replace(_M, name="mkt25_nocap", entry="compiled", max_chase_atr=1000.0,
                           note="as mkt25 without the chase cap (report only: isolates the cap; added before the dev run)"),
    "next_open": replace(_M, name="next_open", entry="next_open", note="market order at the next open (entry A); E0"),
    "stop_limit": replace(_M, name="stop_limit", entry="stop_limit", note="entry C: resting STOP_LIMIT at the level, no close confirmation; E0"),
    "tick_trigger": replace(_M, name="tick_trigger", entry="tick_trigger", volume_gate=False,
                            note="live monitor: 15-minute tick trigger, compiled order sent at once, no volume gate; E0 (report only)"),
    "E0": replace(_M, name="E0", entry="compiled", note="compiled entry; stop + full target + time exit"),
    "E1": replace(_M, name="E1", entry="compiled", exits="managed", take_profit_fraction=0.0, note="compiled entry; stop + time exit"),
    "E2k3": replace(_M, name="E2k3", entry="compiled", exits="managed", take_profit_fraction=0.0, trail_atr_mult=3.0,
                    note="E1 + close-based trail, 3 ATR"),
    "E2k2": replace(_M, name="E2k2", entry="compiled", exits="managed", take_profit_fraction=0.0, trail_atr_mult=2.0,
                    note="E1 + close-based trail, 2 ATR"),
    "E3E1": replace(_M, name="E3E1", entry="compiled", exits="managed", take_profit_fraction=0.5, note="50% at target, rest E1"),
    "E3E2": replace(_M, name="E3E2", entry="compiled", exits="managed", take_profit_fraction=0.5, trail_atr_mult=3.0,
                    note="50% at target, rest E2 (3 ATR)"),
}
def combo(entry: str, exit_: str) -> Rules:
    """One variant from an entry variant's entry rules and an exit variant's exit rules."""
    e, x = DESIGN_VARIANTS[entry], DESIGN_VARIANTS[exit_]
    return replace(e, name=f"{entry}+{exit_}", exits=x.exits, take_profit_fraction=x.take_profit_fraction,
                   trail_atr_mult=x.trail_atr_mult, note=f"entry of {entry}, exits of {exit_}")


ENTRY_GRID = ("legacy", "mkt25", "mkt50", "mkt25_once", "mkt25_nocap", "next_open", "stop_limit", "tick_trigger")
EXIT_GRID = ("E0", "E1", "E2k3", "E2k2", "E3E1", "E3E2")


# --- one run --------------------------------------------------------------


def plan_branches(decision: dict[str, Any]) -> list[tuple[dict[str, Any], bool]]:
    """(branch, immediate) pairs: the plan's branches, and a default BUY as an immediate pseudo-branch."""
    out = []
    immediate_id = decision.get("immediate_branch_id")
    for branch in decision.get("execution_plan") or []:
        if isinstance(branch, dict):
            out.append((branch, bool(immediate_id) and branch.get("branch_id") == immediate_id))
    default = decision.get("default_action")
    if isinstance(default, dict) and str(default.get("action") or "").upper() == "BUY":
        out.append(({"branch_id": "default_action", "conditions": {}, "action_template": default}, True))
    if str(decision.get("decision_version") or "v1").lower() == "v1" and str(decision.get("action") or "").upper() == "BUY":
        out.append(({"branch_id": "v1_buy", "conditions": {}, "action_template": decision}, True))
    return out


def run_frames(store: FrozenStore, ticker: str, as_of: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = as_of_basis(load_history(store, ticker), as_of)
    return frame[frame.index <= as_of], frame[frame.index > as_of]


def evaluate_result(store: FrozenStore, result: dict[str, Any], rules: Rules, *, run_set: str = "") -> dict[str, Any]:
    outputs = result.get("outputs") or {}
    decision = outputs.get("decision") if isinstance(outputs.get("decision"), dict) else {}
    past, future = run_frames(store, result["ticker"], result["date"])
    first_open = float(future["Open"].iloc[0]) if len(future) else math.nan
    window = future.iloc[: rules.max_hold]
    opportunity = float(window["Close"].iloc[-1]) / first_open - 1.0 - 2 * rules.cost_bps / 1e4 if len(window) else None
    rows = []
    for branch, immediate in plan_branches(decision):
        row = branch_outcome(branch, past, future, rules, immediate=immediate)
        rows.append({"run_set": run_set, "run_id": result.get("run_id"), "arm": result.get("arm"), "ticker": result["ticker"],
                     "date": result["date"], "variant": rules.name, "immediate": immediate, **row})
    sized = [r["return"] * r["size"] for r in rows if r.get("stage") == "filled" and r.get("size") is not None]
    return {
        "run_set": run_set, "run_id": result.get("run_id"), "arm": result.get("arm"), "ticker": result["ticker"], "date": result["date"],
        "variant": rules.name, "decision": decision.get("action"), "intent": decision.get("execution_intent"),
        "plan_mode": decision.get("plan_mode"), "branches": rows, "buy_branches": sum(1 for r in rows if r.get("action") == "BUY"),
        "filled": sum(1 for r in rows if r.get("stage") == "filled"),
        "portfolio_return": sum(sized) if sized else 0.0, "hold_opportunity": opportunity,
    }


# --- template scan --------------------------------------------------------


@dataclass(frozen=True)
class Template:
    """A mechanical stand-in for the agents' usual confirmation-breakout plan."""

    name: str
    level: str = "high_20"  # high_20: highest high of the last 20 sessions; ref_atr: close + level_atr * ATR
    level_atr: float = 0.5
    volume_ratio_min: float | None = 1.2
    window: int = 10
    limit_offset_atr: float = 0.0  # limit = level + offset * ATR (the agents mostly write ~0)
    stop_atr: float = 1.5  # stop = level - stop_atr * ATR
    reward_risk: float = 2.0


TEMPLATES: dict[str, Template] = {
    "breakout_20d_high": Template("breakout_20d_high"),
    "reclaim_half_atr": Template("reclaim_half_atr", level="ref_atr", level_atr=0.5),
}


def template_branch(past: pd.DataFrame, index: pd.Index, t: Template) -> dict[str, Any] | None:
    a = atr(past)
    if not a or len(index) < t.window:
        return None
    ref = float(past["Close"].iloc[-1])
    level = float(past["High"].iloc[-20:].max()) if t.level == "high_20" else ref + t.level_atr * a
    limit = level + t.limit_offset_atr * a
    stop = level - t.stop_atr * a
    if stop <= 0:
        return None
    conditions: dict[str, Any] = {
        "price": {"close_above": round(level, 4)},
        "schedule": {"valid_from": index[0], "valid_to": index[t.window - 1], "session_constraint": "MARKET_HOURS"},
        "event_conditions": [],
    }
    if t.volume_ratio_min:
        conditions["volume"] = {"volume_ratio_min": t.volume_ratio_min}
    return {
        "branch_id": t.name, "conditions": conditions,
        "action_template": {
            "action": "BUY", "order_type": "LIMIT", "time_in_force": "DAY", "limit_price": round(limit, 4),
            "stop_loss": round(stop, 4), "take_profit": round(limit + t.reward_risk * (limit - stop), 4), "position_size_pct": 0.03,
        },
    }


SCAN_FIELDS = ("stage", "return", "hold_benchmark", "exit_kind", "r_multiple", "ambiguous", "triggered", "attempts",
               "trigger_date", "entry_date", "exit_date", "sessions_held", "matched_hold")


def scan_frame(frame: pd.DataFrame, symbol: str, templates: Iterable[Template], variants: Iterable[Rules], *, start: str | None = None,
               end: str | None = None, step: int = 5, book: Any = None, force_minutes: bool = False,
               only: Any = None) -> list[dict[str, Any]]:
    """Every ``step``-th session of one split-consistent price frame, each template under each variant.

    ``book`` (a ``minutes.MinuteBook`` for this symbol) resolves sessions a daily bar cannot settle; rows list
    the sessions that needed minutes (``minute_days``) and those left on the daily rule (``minute_missing``)."""
    templates, variants = list(templates), list(variants)
    need = max(t.window for t in templates) + max(v.extra_window for v in variants) + max(v.max_hold for v in variants) + 2
    days = list(frame.index)
    hold, cost = variants[0].max_hold, 2 * variants[0].cost_bps / 1e4
    rows = []
    for i in range(MIN_PAST, len(days) - need, step):
        day = days[i]
        if (start and day < start) or (end and day > end):
            continue
        if only is not None and not any((symbol, day, t.name) in only for t in templates):
            continue
        past, future = frame.iloc[max(0, i - MIN_PAST) : i + 1], frame.iloc[i + 1 : i + 1 + need]
        # The no-skill yardstick: buy every sampled session at the next open, hold ``hold`` sessions.
        always = float(future["Close"].iloc[hold - 1]) / float(future["Open"].iloc[0]) - 1.0 - cost
        for t in templates:
            if only is not None and (symbol, day, t.name) not in only:
                continue
            rows.append({"symbol": symbol, "date": day, "template": t.name, "variant": "always_in", "stage": "filled",
                         "return": always, "hold_benchmark": always, "exit_kind": "horizon", "r_multiple": None, "ambiguous": False,
                         "triggered": True, "sessions_held": hold, "matched_hold": always})
            branch = template_branch(past, future.index, t)
            if branch is None:
                continue
            cache: dict = {}
            for rules in variants:
                kw = {"minutes": book, "force_minutes": force_minutes, "cache": cache} if rules.engine == "managed" else {}
                out = branch_outcome(branch, past, future, rules, **kw)
                row = {"symbol": symbol, "date": day, "template": t.name, "variant": rules.name, **{k: out.get(k) for k in SCAN_FIELDS}}
                if rules.engine != "managed":
                    row["triggered"] = out["stage"] in {"filled", "not_filled", "triggered_too_late"}
                for k in ("minute_days", "minute_missing"):
                    if out.get(k):
                        row[k] = ";".join(out[k])
                rows.append(row)
    return rows


def _scan_symbol(args: tuple) -> list[dict[str, Any]]:
    store_root, minute_root, symbol, templates, variants, kw = args
    from verumtrade.backtest import minutes as mn

    store = FrozenStore(store_root, read_only=True)
    raw = load_history(store, symbol)
    basis_day = raw.index[-1]
    frame = as_of_basis(raw, basis_day)
    frame = frame[(frame["Volume"] > 0) & frame["Open"].notna()]
    book = None
    if minute_root:
        book = mn.MinuteBook(FrozenStore(minute_root, read_only=True), symbol, mn.adjusted_basis_factor(raw, basis_day))
    rows = scan_frame(frame, symbol, templates, variants, book=book, **kw)
    if book is not None:
        rows.append({"symbol": symbol, "variant": "__minute_stats__", **book.stats, "problems": " | ".join(book.problems[:5])})
    return rows


def scan(store: FrozenStore, symbols: Iterable[str], templates: Iterable[Template], variants: Iterable[Rules], *, workers: int = 1,
         minute_root: Any = None, **kw: Any) -> list[dict[str, Any]]:
    """The template scan over ``symbols``; ``workers`` > 1 runs symbols in parallel processes."""
    templates, variants = list(templates), list(variants)
    jobs = [(str(store.root), None if minute_root is None else str(minute_root), s, templates, variants, kw) for s in symbols]
    if workers <= 1:
        return [row for job in jobs for row in _scan_symbol(job)]
    from concurrent.futures import ProcessPoolExecutor

    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for part in pool.map(_scan_symbol, jobs):
            rows.extend(part)
    return rows


# --- summaries and report -------------------------------------------------


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    longs = [r for r in rows if r.get("stage") != "not_long"]
    stages = Counter(r.get("stage") for r in longs)
    filled = [r for r in longs if r.get("stage") == "filled"]
    triggered = stages["filled"] + stages["not_filled"] + stages["triggered_too_late"]
    rets = [r["return"] for r in filled]
    edges = [r["return"] - r["hold_benchmark"] for r in filled if r.get("hold_benchmark") is not None]
    rs = [r["r_multiple"] for r in filled if r.get("r_multiple") is not None]
    out: dict[str, Any] = {
        "branches": len(longs), "triggered": triggered, "filled": len(filled),
        "trigger_rate": triggered / len(longs) if longs else None,
        "fill_given_trigger": len(filled) / triggered if triggered else None,
        "exits": dict(Counter(r.get("exit_kind") for r in filled)), "ambiguous": sum(1 for r in filled if r.get("ambiguous")),
    }
    if rets:
        sd = statistics.stdev(rets) if len(rets) > 1 else None
        out.update(
            win_rate=sum(1 for x in rets if x > 0) / len(rets), mean_return=statistics.fmean(rets), median_return=statistics.median(rets),
            se_mean=None if sd is None else sd / math.sqrt(len(rets)), mean_edge_vs_hold=statistics.fmean(edges) if edges else None,
            mean_r=statistics.fmean(rs) if rs else None, sum_return=sum(rets),
        )
    return out


def _pct(x: Any, digits: int = 1) -> str:
    return "–" if x is None else f"{100 * x:+.{digits}f}%" if isinstance(x, float) and abs(x) < 50 else str(x)


def _rate(x: Any) -> str:
    return "–" if x is None else f"{100 * x:.0f}%"


def summary_table(groups: dict[str, list[dict[str, Any]]], variants: dict[str, Rules]) -> list[str]:
    lines = [
        "| variant | branches | triggered | filled | fill/trigger | win | mean ret ± se | median | edge vs hold | mean R | exits |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, rows in groups.items():
        s = summarize(rows)
        se = f" ± {100 * s['se_mean']:.1f}" if s.get("se_mean") is not None else ""
        mean_r = "–" if s.get("mean_r") is None else f"{s['mean_r']:+.2f}"
        lines.append(
            f"| {name} | {s['branches']} | {s['triggered']} ({_rate(s['trigger_rate'])}) | {s['filled']} | {_rate(s['fill_given_trigger'])} | "
            f"{_rate(s.get('win_rate'))} | {_pct(s.get('mean_return'), 2)}{se} | {_pct(s.get('median_return'), 2)} | "
            f"{_pct(s.get('mean_edge_vs_hold'), 2)} | {mean_r} | "
            f"{', '.join(f'{k} {v}' for k, v in sorted(s['exits'].items())) or '–'} |"
        )
    lines.append("")
    lines += [f"- `{k}`: {v.note}" for k, v in variants.items() if k in groups]
    return lines


def to_markdown(runs: list[dict[str, Any]], scan_rows: list[dict[str, Any]] | None, variants: dict[str, Rules], *, title: str,
                notes: Iterable[str] = ()) -> str:
    lines = [f"# Trading-plan backtest: {title}", "", "Research tooling, not investment advice. Conventions are in `plans.py`'s docstring.", ""]
    lines += [f"> {n}" for n in notes] + ([""] if notes else [])
    by_variant: dict[str, list[dict[str, Any]]] = {}
    for run in runs:
        by_variant.setdefault(run["variant"], []).extend(run["branches"])
    decisions = {(r["run_set"], r["run_id"]) for r in runs}
    lines += [
        "## Agent plans", "",
        f"{len(decisions)} finished runs, {len({(r['run_set'], r['run_id']) for r in runs if r['buy_branches']})} with at least one BUY branch; "
        "every BUY branch is replayed on its own. With this few plans the numbers describe these plans, not the pipeline.", "",
    ]
    lines += summary_table(by_variant, variants)
    arms = sorted({r["arm"] for r in runs})
    if len(arms) > 1:
        lines += ["", "### By arm (events_assumed)", ""]
        base = [r for r in runs if r["variant"] == "events_assumed"]
        lines += summary_table({arm: [b for r in base if r["arm"] == arm for b in r["branches"]] for arm in arms}, {})[:-1]
    lines += ["", "### Every branch (events_assumed)", "",
              "| run | branch | trigger | level vs ref | vol ≥ | window | events | limit vs level | stop risk | plan R:R | outcome |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for run in runs:
        if run["variant"] != "events_assumed":
            continue
        for b in run["branches"]:
            if b.get("stage") == "filled":
                outcome = f"filled {b['entry_date']} → {b['exit_kind']} {_pct(b['return'], 2)} (hold {_pct(b['hold_benchmark'], 2)})"
            elif b.get("stage") == "not_filled":
                close = b.get("trigger_close")
                outcome = (f"triggered {b.get('trigger_date') or 'now'}" + (f" close {close:.2f}" if close else "")
                           + f"; next low {b.get('next_low'):.2f} vs limit {b.get('order_limit')}: not filled")
            elif b.get("stage") == "no_trigger":
                outcome = f"no trigger (window closes {b.get('window_min_close') or 0:.2f}–{b.get('window_max_close') or 0:.2f})"
            else:
                outcome = str(b.get("stage"))
            rr = b.get("planned_reward_risk")
            in_atr = "–" if b.get("level_vs_ref_atr") is None else f"{b['level_vs_ref_atr']:+.1f} ATR"
            lines.append(
                f"| {run['run_set']}/{run['run_id']} | {b.get('branch_id')} | {b.get('trigger')} {b.get('level')} | "
                f"{_pct(b.get('level_vs_ref_pct'))} ({in_atr}) | "
                f"{b.get('volume_ratio_min') or '–'} | {b.get('window_sessions') or '–'} | {len(b.get('events') or [])} | "
                f"{_pct(b.get('limit_vs_level_pct'), 2)} | {_pct(b.get('planned_risk_pct'))} | {'–' if rr is None else f'{rr:.1f}'} | {outcome} |"
            )
    no_plan = [r for r in runs if r["variant"] == "events_assumed" and not r["buy_branches"]]
    if no_plan:
        lines += ["", "Runs with no BUY branch: " + ", ".join(f"{r['run_set']}/{r['run_id']} ({r['decision']}, {r['intent']})" for r in no_plan)]
    if scan_rows:
        templates = sorted({r["template"] for r in scan_rows})
        symbols = sorted({r["symbol"] for r in scan_rows})
        dates = sorted(r["date"] for r in scan_rows)
        lines += [
            "", "## Template scan", "",
            f"{len(symbols)} symbols, {dates[0]} to {dates[-1]}. Mechanical plans of the agents' usual shape, one per sampled session; "
            "events overlap and share regimes, so standard errors understate the uncertainty.", "",
        ]
        for t in templates:
            rows = [r for r in scan_rows if r["template"] == t]
            names = ["always_in", *[v for v in variants if v != "as_written"]]
            lines += [f"### {t}", "", *summary_table({v: [r for r in rows if r["variant"] == v] for v in names}, {})[:-1], ""]
            lines += ["By period:", "", "| period | variant | filled | win | mean ret | edge vs hold |", "|---|---|---|---|---|---|"]
            for lo, hi in (("", "2019-12-31"), ("2020-01-01", "2022-12-31"), ("2023-01-01", "9999")):
                for v in ("always_in", "events_assumed", "next_open_entry", "next_open_no_target", "combined"):
                    if v not in names:
                        continue
                    s = summarize([r for r in rows if r["variant"] == v and (not lo or r["date"] >= lo) and r["date"] <= hi])
                    lines.append(f"| {lo or 'start'}–{hi[:4] if hi != '9999' else 'end'} | {v} | {s['filled']} | {_rate(s.get('win_rate'))} | "
                                 f"{_pct(s.get('mean_return'), 2)} | {_pct(s.get('mean_edge_vs_hold'), 2)} |")
            lines.append("")
        lines += [f"- template `{k}`: {asdict(v)}" for k, v in TEMPLATES.items() if k in templates]
        lines += ["- `always_in`: buy every sampled session at the next open and hold the same number of sessions; "
                  "a variant's mean return is only edge to the extent it beats this"]
        lines += [f"- `{k}`: {v.note}" for k, v in variants.items() if k != "as_written"]
    return "\n".join(lines) + "\n"
