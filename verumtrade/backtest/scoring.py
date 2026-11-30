"""Scores a finished run against frozen future daily bars the agents never saw.

Conventions
* Decision after the close of the as-of date; the first tradable price is the next session's open.
* Bars are in the as-of share basis (later splits undone), so agent levels compare directly.
* Long only, starting flat: a SELL or HOLD holds no position. A SELL still counts as a bearish view.
* Daily bars cannot order events inside a day. The primary score is pessimistic: when a bar reaches
  both stop and target the stop is assumed first, and a target touched on the entry bar counts only
  if it must have followed the fill. ``optimistic`` resolves the same ambiguities the other way; the
  truth lies between.
* Gaps fill at the open. A position still open at the horizon exits at that close.
* v2 plans: branch conditions are evaluated on each daily close with the pipeline's own evaluator; an
  order placed on that close can fill from the next session. DAY orders last one session, GTC until
  the horizon. A branch needing an event confirmation cannot be checked from prices: it is treated as
  unconfirmed in the primary score and as confirmed in ``events_assumed``.
"""

from __future__ import annotations

import json
import math
from types import SimpleNamespace
from typing import Any

import pandas as pd

from verumtrade.backtest import plan
from verumtrade.backtest.pit import as_of_basis, load_history
from verumtrade.backtest.store import FrozenStore

COST_BPS = 5.0  # per side, on every simulated fill and on buy-and-hold
VOL_WINDOW = 60


def future_bars(store: FrozenStore, symbol: str, as_of: str, horizon: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(history through as_of, exactly ``horizon`` later sessions), both in the as-of share basis."""
    frame = as_of_basis(load_history(store, symbol), as_of)
    past, future = frame[frame.index <= as_of], frame[frame.index > as_of]
    if past.empty or past.index[-1] != as_of:
        raise ValueError(f"{symbol} has no bar on {as_of}")
    if len(future) < horizon:
        raise ValueError(f"{symbol} {as_of}: only {len(future)} of {horizon} later sessions stored")
    return past, future.iloc[:horizon]


def total_return(past: pd.DataFrame, future: pd.DataFrame, *, from_open: bool) -> float:
    start = float(future["Open"].iloc[0]) if from_open else float(past["Close"].iloc[-1])
    dividends = float(future["Dividends"].iloc[1:].sum() if from_open else future["Dividends"].sum()) if "Dividends" in future else 0.0
    return (float(future["Close"].iloc[-1]) + dividends) / start - 1.0


def trailing_sigma(past: pd.DataFrame, horizon: int, window: int = VOL_WINDOW) -> float | None:
    """Horizon volatility known on the as-of date: the yardstick for a 'large' move."""
    rets = past["Close"].pct_change().dropna().iloc[-window:]
    return float(rets.std(ddof=1) * math.sqrt(horizon)) if len(rets) >= 20 else None


# --- order simulation -----------------------------------------------------


def _fill(order: dict[str, Any], bar: pd.Series) -> tuple[float, str, bool] | None:
    """(price, kind, ambiguous) for a BUY on one bar, or None."""
    kind = str(order.get("order_type") or "MARKET").upper()
    o, h, low = float(bar["Open"]), float(bar["High"]), float(bar["Low"])
    limit, stop = order.get("limit_price"), order.get("stop_price")
    if kind == "MARKET":
        return o, "open", False
    if kind == "LIMIT" and limit is not None:
        if o <= limit:
            return o, "open", False
        return (float(limit), "limit", False) if low <= limit else None
    if kind == "STOP" and stop is not None:
        if o >= stop:
            return o, "open", False
        return (float(stop), "stop", False) if h >= stop else None
    if kind == "STOP_LIMIT" and stop is not None and limit is not None:
        if o >= stop:
            if o <= limit:
                return o, "open", False
            return (float(limit), "limit", False) if low <= limit else None
        if h < stop:
            return None
        if stop <= limit:
            return float(stop), "stop", False
        # Triggered above the limit: whether price returned to the limit afterwards is unknowable.
        return (float(limit), "limit", True) if low <= limit else None
    return None


def _exit(bar: pd.Series, stop: float | None, target: float | None, *, entry_kind: str | None, optimistic: bool) -> tuple[float, str, bool] | None:
    """First exit on one bar. ``entry_kind`` is set only on the entry bar."""
    o, h, low = float(bar["Open"]), float(bar["High"]), float(bar["Low"])
    if entry_kind is None:
        if stop is not None and o <= stop:
            return o, "stop_gap", False
        if target is not None and o >= target:
            return o, "target_gap", False
    stop_hit = stop is not None and low <= stop
    target_hit = target is not None and h >= target
    ambiguous = False
    if entry_kind == "limit" and target_hit:
        # The high may have come before the pullback that filled the order.
        ambiguous = True
        target_hit = optimistic
    if entry_kind == "stop" and stop_hit:
        # The low may have come before the breakout that filled the order.
        ambiguous = True
        stop_hit = not optimistic
    if stop_hit and target_hit:
        return (float(target), "target", True) if optimistic else (float(stop), "stop", True)
    if stop_hit:
        return float(stop), "stop", ambiguous
    if target_hit:
        return float(target), "target", ambiguous
    return None if not ambiguous else (math.nan, "none", True)


def simulate_long(order: dict[str, Any], bars: pd.DataFrame, *, first_index: int = 0, optimistic: bool = False, cost_bps: float = COST_BPS) -> dict[str, Any]:
    """Enter with ``order`` from ``bars[first_index]`` and manage its stop and target to the horizon."""
    out: dict[str, Any] = {"entered": False, "return": 0.0, "ambiguous": False}
    kind = str(order.get("order_type") or "").upper()
    if kind == "TRAILING_STOP":
        return {**out, "unevaluable": "trailing-stop entry cannot be simulated on daily bars"}
    last = len(bars) if str(order.get("time_in_force") or "DAY").upper() == "GTC" else min(first_index + 1, len(bars))
    entry_i, entry = None, None
    for i in range(first_index, last):
        entry = _fill(order, bars.iloc[i])
        if entry:
            entry_i = i
            break
    if entry_i is None:
        return {**out, "reason": "order not filled"}
    price, entry_kind, ambiguous = entry
    stop, target = order.get("stop_loss"), order.get("take_profit")
    stop = None if stop is None else float(stop)
    target = None if target is None else float(target)
    out.update(entered=True, entry_date=bars.index[entry_i], entry_price=price, entry_kind=entry_kind)
    if (stop is not None and price <= stop) or (target is not None and price >= target):
        # Filled beyond its own exit level (a gap): the bracket closes it at once for the cost only.
        through_stop = stop is not None and price <= stop
        return {
            **out, "levels_crossed_at_entry": True, "exit_date": bars.index[entry_i], "exit_price": price,
            "exit_kind": "stop_at_entry" if through_stop else "target_at_entry", "ambiguous": ambiguous, "sessions_held": 1,
            "return": -2 * cost_bps / 1e4, "stop_hit": through_stop, "target_hit": not through_stop, "mae": 0.0, "mfe": 0.0,
        }
    exit_price, exit_kind, exit_i = float(bars["Close"].iloc[-1]), "horizon", len(bars) - 1
    lows, highs = [], []
    for i in range(entry_i, len(bars)):
        bar = bars.iloc[i]
        first = i == entry_i
        # An order filled at the open experienced the whole bar; only intraday fills are ordering-limited.
        hit = _exit(bar, stop, target, entry_kind=entry_kind if first else None, optimistic=optimistic)
        lows.append(float(bar["Low"]))
        highs.append(float(bar["High"]) if not (first and entry_kind == "limit") else price)
        if hit:
            ambiguous = ambiguous or hit[2]
            if not math.isnan(hit[0]):
                exit_price, exit_kind, exit_i = hit[0], hit[1], i
                break
    dividends = float(bars["Dividends"].iloc[entry_i + 1 : exit_i + 1].sum()) if "Dividends" in bars else 0.0
    cost = 2 * cost_bps / 1e4
    out.update({
        "exit_date": bars.index[exit_i], "exit_price": exit_price, "exit_kind": exit_kind, "ambiguous": ambiguous,
        "sessions_held": exit_i - entry_i + 1, "return": (exit_price + dividends) / price - 1.0 - cost,
        "stop_hit": exit_kind.startswith("stop"), "target_hit": exit_kind.startswith("target"),
        # Bars are cut at the exit price so moves after leaving are not attributed to the position.
        "mae": min([*lows[:-1], max(lows[-1], exit_price) if exit_kind.startswith("stop") else lows[-1]]) / price - 1.0,
        "mfe": max([*highs[:-1], min(highs[-1], exit_price) if exit_kind.startswith("target") else highs[-1]]) / price - 1.0,
    })
    return out


# --- decision interpretation ----------------------------------------------


def _strip_events(branch: dict[str, Any]) -> dict[str, Any]:
    conditions = {k: v for k, v in (branch.get("conditions") or {}).items() if k != "event_conditions"}
    return {**branch, "conditions": {**conditions, "event_conditions": []}, "event_conditions": []}


def first_trigger(decision: dict[str, Any], past: pd.DataFrame, bars: pd.DataFrame, *, assume_events: bool) -> dict[str, Any] | None:
    """First daily close on which a BUY branch matches, using the pipeline's own evaluator."""
    from verumtrade.agents.journal.evaluation.decision_plan_evaluator import evaluate_decision_plan

    branches = decision.get("execution_plan") or []
    if assume_events:
        branches = [_strip_events(b) for b in branches]
    plan_json = json.dumps({**decision, "execution_plan": branches}, default=str)
    volumes = pd.concat([past["Volume"], bars["Volume"]])
    for i, (day, bar) in enumerate(bars.iterrows()):
        pos = len(past) + i
        average = float(volumes.iloc[pos - 20 : pos].mean()) if pos >= 20 else math.nan
        ratio = float(bar["Volume"]) / average if average and not math.isnan(average) else None
        match = evaluate_decision_plan(
            thesis=SimpleNamespace(decision_plan_json=plan_json),
            snapshot=SimpleNamespace(current_price=float(bar["Close"]), timestamp=f"{day}T16:00:00"),
            market_session="market_hours", volume_ratio=ratio,
        )
        if match and str((match["action_template"] or {}).get("action") or "").upper() == "BUY":
            return {"index": i, "date": day, "branch_id": match["branch_id"], "order": match["action_template"]}
    return None


def position_outcome(decision: dict[str, Any], past: pd.DataFrame, bars: pd.DataFrame, *, optimistic: bool = False, assume_events: bool = False) -> dict[str, Any]:
    flat = {"entered": False, "return": 0.0, "ambiguous": False}
    version = str(decision.get("decision_version") or "v1").lower()
    if version == "v1":
        if str(decision.get("action") or "").upper() != "BUY":
            return {**flat, "reason": "no long position requested"}
        return simulate_long(decision, bars, optimistic=optimistic)
    for branch in decision.get("execution_plan") or []:
        if branch.get("branch_id") == decision.get("immediate_branch_id") and (branch.get("action_template") or {}).get("action") == "BUY":
            return {**simulate_long(branch["action_template"], bars, optimistic=optimistic), "branch_id": branch["branch_id"], "triggered": True}
    if isinstance(decision.get("default_action"), dict) and decision["default_action"].get("action") == "BUY":
        return simulate_long(decision["default_action"], bars, optimistic=optimistic)
    trigger = first_trigger(decision, past, bars, assume_events=assume_events)
    if trigger is None:
        return {**flat, "triggered": False, "reason": "no buy branch triggered"}
    if trigger["index"] + 1 >= len(bars):
        return {**flat, "triggered": True, "trigger_date": trigger["date"], "reason": "triggered on the last session"}
    sim = simulate_long(trigger["order"], bars, first_index=trigger["index"] + 1, optimistic=optimistic)
    return {**sim, "triggered": True, "trigger_date": trigger["date"], "branch_id": trigger["branch_id"]}


def stance(outputs: dict[str, Any]) -> str:
    """What the run asked for: BUY_NOW, BUY_IF_TRIGGERED, SELL, HOLD or NONE (no usable decision)."""
    decision = outputs.get("decision")
    if not isinstance(decision, dict) or outputs.get("decision_error"):
        return "NONE"
    action = str(decision.get("action") or "").upper()
    if action == "BUY":
        return "BUY_NOW"
    branch_actions = {str((b.get("action_template") or {}).get("action") or "").upper() for b in decision.get("execution_plan") or []}
    if "BUY" in branch_actions:
        return "BUY_IF_TRIGGERED"
    return "SELL" if action == "SELL" or "SELL" in branch_actions else "HOLD"


# --- forecasts ------------------------------------------------------------


def score_scenarios(scenarios: list[dict[str, Any]], quantiles: dict[str, float], realized: float) -> dict[str, Any]:
    """Interval coverage, plus a proxy Brier score when every scenario carries a probability.

    Scenario intervals are conditional on events nobody has adjudicated, so these are unconditional
    proxies: whether the realized return fell in the span the thesis allowed, and what direction its
    probability-weighted intervals implied (returns spread uniformly inside each interval).
    """
    rows = []
    for s in scenarios or []:
        reaction = s.get("price_reaction") or {}
        if reaction.get("basis") == "historical_distribution":
            low, high = quantiles.get(str(reaction.get("low"))), quantiles.get(str(reaction.get("high")))
        else:
            low, high = reaction.get("low_pct"), reaction.get("high_pct")
        try:
            low, high = sorted((float(low), float(high)))
        except (TypeError, ValueError):
            continue
        prob = s.get("probability")
        prob = prob.get("value") if isinstance(prob, dict) else prob
        rows.append((low, high, float(prob) if isinstance(prob, (int, float)) and not isinstance(prob, bool) else None))
    out: dict[str, Any] = {"scenarios": len(scenarios or []), "with_interval": len(rows), "events_needing_adjudication": len(scenarios or [])}
    if not rows:
        return out
    out["any_interval_contains"] = any(lo <= realized <= hi for lo, hi, _ in rows)
    out["span_contains"] = min(r[0] for r in rows) <= realized <= max(r[1] for r in rows)
    out["span_width"] = max(r[1] for r in rows) - min(r[0] for r in rows)
    probs = [p for _, _, p in rows]
    total = sum(p for p in probs if p is not None)
    out["probabilities_complete"] = all(p is not None for p in probs) and abs(total - 1.0) <= 0.05
    if out["probabilities_complete"]:
        up = sum((p / total) * ((1.0 if lo > 0 else 0.0) if hi == lo else min(1.0, max(0.0, hi / (hi - lo)))) for lo, hi, p in rows)
        happened = 1.0 if realized > 0 else 0.0
        out.update(
            implied_p_up=up, proxy_brier=(up - happened) ** 2, coin_flip_brier=0.25,
            probability_on_containing_intervals=sum(p / total for lo, hi, p in rows if lo <= realized <= hi),
        )
    return out


# --- one run --------------------------------------------------------------


def market_context(store: FrozenStore, ticker: str, as_of: str, horizon: int) -> dict[str, Any]:
    past, future = future_bars(store, ticker, as_of, horizon)
    spy = future_bars(store, "SPY", as_of, horizon)
    sector = future_bars(store, plan.sector_etf(ticker), as_of, horizon)
    close_ret, open_ret = total_return(past, future, from_open=False), total_return(past, future, from_open=True)
    spy_open, sector_open = total_return(*spy, from_open=True), total_return(*sector, from_open=True)
    sigma = trailing_sigma(past, horizon)
    return {
        "horizon": horizon, "window_end": future.index[-1], "as_of_close": float(past["Close"].iloc[-1]),
        "return_from_close": close_ret, "return_from_open": open_ret,
        "spy_return": spy_open, "sector_return": sector_open,
        "excess_vs_spy": open_ret - spy_open, "excess_vs_sector": open_ret - sector_open,
        "sigma": sigma, "large_move": None if sigma is None else abs(open_ret) > sigma,
        "buy_hold_net": open_ret - 2 * COST_BPS / 1e4,
    }


def score_run(store: FrozenStore, result: dict[str, Any], horizons: tuple[int, ...] = plan.HORIZONS) -> dict[str, Any]:
    outputs = result.get("outputs") or {}
    ok = result.get("status") == "ok"
    view = stance(outputs) if ok else "NONE"
    usage = result.get("usage") or {}
    access = (result.get("data_access") or {}).get("counts") or {}
    out: dict[str, Any] = {
        "run_id": result.get("run_id"), "arm": result["arm"], "ticker": result["ticker"], "date": result["date"],
        "repeat": result["repeat"], "status": result.get("status"), "leakage": result.get("leakage"), "stance": view,
        "thesis_action": (outputs.get("thesis") or {}).get("action"),
        "process": {
            "seconds": result.get("seconds"), "llm_calls": usage.get("calls"), "input_tokens": usage.get("input_tokens"),
            "output_tokens": usage.get("output_tokens"), "misses": access.get("miss", 0), "blocked": access.get("blocked", 0),
            "unavailable": access.get("unavailable", 0),
            "tasks_total": (outputs.get("research") or {}).get("tasks_total"),
            "tasks_resolved": (outputs.get("research") or {}).get("tasks_resolved"),
            "thesis_valid": (outputs.get("thesis") or {}).get("valid"),
            "contract_errors": sum((outputs.get("contract_errors") or {}).values()) if outputs else None,
            **{f"evidence_{k}": v for k, v in (outputs.get("evidence") or {}).items()},
        },
        "horizons": {},
    }
    for h in horizons:
        ctx = market_context(store, result["ticker"], result["date"], h)
        past, bars = future_bars(store, result["ticker"], result["date"], h)
        row: dict[str, Any] = {**ctx, "position": None, "strategy_return": None}
        if ok and view != "NONE":
            decision = outputs["decision"]
            primary = position_outcome(decision, past, bars)
            best = position_outcome(decision, past, bars, optimistic=True)
            events = position_outcome(decision, past, bars, assume_events=True)
            size = (decision.get("position_size_pct") if view == "BUY_NOW" else None)
            row.update(
                position=primary, strategy_return=primary["return"], strategy_return_optimistic=best["return"],
                strategy_return_events_assumed=events["return"], events_assumed_entered=events["entered"],
                regret_vs_buy_hold=ctx["buy_hold_net"] - primary["return"], position_size_pct=size,
            )
            if view in {"BUY_NOW", "BUY_IF_TRIGGERED"}:
                row["directional_correct"] = ctx["excess_vs_spy"] > 0 if primary["entered"] else None
            elif view == "SELL":
                row["directional_correct"] = ctx["excess_vs_spy"] < 0
            if not primary["entered"] and ctx["sigma"] is not None:
                row["abstention"] = (
                    "missed_rise" if ctx["return_from_open"] > ctx["sigma"]
                    else "avoided_fall" if ctx["return_from_open"] < -ctx["sigma"] else "quiet"
                )
        if ok:
            row["forecast"] = score_scenarios((outputs.get("thesis") or {}).get("scenarios") or [], outputs.get("return_quantiles") or {}, ctx["return_from_close"])
        out["horizons"][str(h)] = row
    return out


def baselines(store: FrozenStore, tickers: list[str], dates: list[str], horizon: int = plan.PRIMARY_HORIZON) -> list[dict[str, Any]]:
    """Buy-and-hold, always-HOLD and SPY over the same windows (same entry, exit and cost rules)."""
    rows = []
    for day in dates:
        for ticker in tickers:
            ctx = market_context(store, ticker, day, horizon)
            rows.append({
                "ticker": ticker, "date": day, "buy_and_hold": ctx["buy_hold_net"], "always_hold": 0.0,
                "spy": ctx["spy_return"] - 2 * COST_BPS / 1e4, "sector": ctx["sector_return"] - 2 * COST_BPS / 1e4,
            })
    return rows
