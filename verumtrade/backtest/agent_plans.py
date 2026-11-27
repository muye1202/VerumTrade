"""Paper P&L of the agents' own trade plans, replayed on frozen later daily bars.

For every finished run in one or more run sets this module takes the stored final decision and replays each
long plan in it:

* **v1 decisions**: the single BUY order (entry/limit, stop loss, take profit, size, horizon), placed after the
  as-of close (``plans.plan_branches`` turns it into an immediate pseudo-branch).
* **v2 decisions**: every BUY branch of ``execution_plan`` on its own (conditions, ``action_template``, window),
  plus a BUY ``default_action``.

Each plan runs under one or more **mechanics**:

* ``legacy``: the plan exactly as written (the written order type and limit, DAY unless GTC, stop + full-size
  target + a time exit at the horizon). This is ``plans.DESIGN_VARIANTS["legacy"]``.
* ``compiled``: the plan through ``graph.plan_mechanics`` with the shipped defaults (``compile_branch`` with the
  ATR of the bars up to the decision date, then ``compile_entry_order`` at the trigger close: a marketable limit,
  the chase cap, one attempt; exits = stop + time exit, the target is a reference only). v1 decisions are not
  compiled by the pipeline, so they run as written under ``compiled`` too.
* ``*_novol``: the same with the volume-ratio condition dropped (a sensitivity check: the live monitor passes no
  volume ratio, so a volume-gated branch cannot fire live).

No fill or exit logic lives here. Triggers are the pipeline's own evaluator on each daily close
(``plans.find_trigger`` via ``plans.branch_outcome``); fills and exits are ``exits.simulate_managed``, which applies
``scoring._fill`` and ``scoring``'s same-day rules (stop before target when one bar touches both, a limit fill
cannot count a target from the same bar) and, with the E0 policy, reproduces ``scoring.simulate_long``. With a
``minutes.MinuteBook`` a session the daily bar cannot settle is re-run on its minute bars; the count is reported.

Event gates cannot be checked from prices, so they are treated as confirmed (as ``plans``' default variants do).
A decision whose outcome is not known yet (window or holding period running past the last stored bar) is kept
with ``status="open"``: a position is marked to the last close, a pending trigger or order has no return.

Paper testing only: no broker, no executor, no model calls. Research tooling, not investment advice.
"""

from __future__ import annotations

import math
import statistics
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from verumtrade.backtest import plans as pl
from verumtrade.backtest import scoring
from verumtrade.backtest.store import FrozenStore
from verumtrade.graph import plan_mechanics as pm

DEFAULT_MAX_HOLD = 10
DEFAULT_NOTIONAL = 100_000.0


# --- mechanics ------------------------------------------------------------


def mechanics_rules(name: str, *, max_hold: int = DEFAULT_MAX_HOLD, cost_bps: float = scoring.COST_BPS,
                    optimistic: bool = False) -> pl.Rules:
    """``legacy`` | ``compiled`` | ``legacy_novol`` | ``compiled_novol`` as a managed-engine ``plans.Rules``."""
    base, _, suffix = name.partition("_")
    if base not in {"legacy", "compiled"} or suffix not in {"", "novol"}:
        raise ValueError(f"unknown mechanics '{name}'; use legacy, compiled, legacy_novol or compiled_novol")
    if base == "legacy":
        rules = replace(pl.DESIGN_VARIANTS["legacy"], name=name)
    else:
        d = pm.DEFAULTS
        rules = replace(
            pl.DESIGN_VARIANTS["legacy"], name=name, entry="compiled", exits="managed",
            buffer_atr=float(d["entry"]["buffer_atr"]), max_chase_atr=float(d["entry"]["max_chase_atr"]),
            max_attempts=int(d["entry"]["max_attempts"]), take_profit_fraction=float(d["exit"]["take_profit_fraction"]),
            trail_atr_mult=d["exit"]["trail_atr_mult"],
            note="graph.plan_mechanics defaults: marketable limit (trigger close + 0.25 ATR), 1-ATR chase cap, one attempt; stop + time exit",
        )
    if suffix == "novol":
        rules = replace(rules, volume_gate=False, note=(rules.note + "; volume gate dropped").lstrip("; "))
    return replace(rules, max_hold=max_hold, cost_bps=cost_bps, optimistic=optimistic)


def horizon_sessions(result: dict[str, Any], template: dict[str, Any] | None = None, default: int = DEFAULT_MAX_HOLD) -> int:
    """Upper end of the run's holding period in sessions (the time exit).

    The horizon label's upper bound comes first, as ``plan_mechanics.apply_to_final_state`` uses it; the stored
    ``horizon_trading_days`` (not written by every arm) is only a fallback, so arms are held equally long."""
    from verumtrade.agents.utils.agent_runtime.time_horizon import get_time_horizon_spec

    outputs = result.get("outputs") or {}
    for label in (outputs.get("time_horizon"), (template or {}).get("time_horizon")):
        if label:
            try:
                return int(get_time_horizon_spec(label).trading_days_range[1])
            except Exception:  # an unknown label: try the next one
                continue
    days = outputs.get("horizon_trading_days")
    if isinstance(days, (list, tuple)) and days:
        days = days[-1]
    if isinstance(days, (int, float)) and not isinstance(days, bool) and days >= 1:
        return int(days)
    return default


# --- one plan -------------------------------------------------------------


_STOPS = {"stop", "stop_gap", "stop_at_entry"}
_TARGETS = {"target", "target_gap", "target_at_entry"}


def exit_reason(exit_kind: str | None, sessions_held: int | None, max_hold: int, open_: bool) -> str | None:
    if exit_kind is None:
        return None
    if open_:
        return "data_end"
    kinds = set(str(exit_kind).split("+"))
    if kinds & _STOPS:
        return "stop" if not kinds & _TARGETS else "target+stop"
    if kinds & _TARGETS:
        return "target" if "horizon" not in kinds else "target+time"
    return "time"


def excursions(bars: pd.DataFrame, entry_date: str, exit_date: str, entry_price: float, exit_price: float,
               reason: str | None, entry_kind: str | None = None) -> tuple[float | None, float | None]:
    """(max adverse, max favourable) excursion from the entry price, held sessions only.

    As ``scoring.simulate_long``: a limit filled inside the entry bar does not own that bar's high, and the exit bar
    is cut at the exit price (a stop exit does not see lows below the stop, a target exit no highs above it)."""
    if not entry_price:
        return None, None
    held = bars[(bars.index >= entry_date) & (bars.index <= exit_date)]
    if held.empty:
        return None, None
    lows = [float(x) for x in held["Low"]]
    highs = [float(x) for x in held["High"]]
    if entry_kind == "limit":
        highs[0] = min(highs[0], entry_price)
    if reason and "stop" in reason:
        lows[-1] = max(lows[-1], exit_price)
    if reason and reason.startswith("target"):
        highs[-1] = min(highs[-1], exit_price)
    return min(min(lows), entry_price) / entry_price - 1.0, max(max(highs), entry_price) / entry_price - 1.0


def _window_open_at_data_end(branch: dict[str, Any], future: pd.DataFrame, max_hold: int) -> bool:
    """True when the branch's trigger window (or the default window) runs past the last stored session."""
    if future.empty:
        return True
    valid_to = str(((branch.get("conditions") or {}).get("schedule") or {}).get("valid_to") or "").strip()
    if valid_to:
        return valid_to > str(future.index[-1])
    return len(future) < max_hold


def replay_plan(branch: dict[str, Any], past: pd.DataFrame, future: pd.DataFrame, rules: pl.Rules, *, immediate: bool = False,
                book: Any = None, notional: float = DEFAULT_NOTIONAL) -> dict[str, Any]:
    """One plan under one mechanics: the ``plans.branch_outcome`` row plus P&L fields."""
    out = pl.branch_outcome(branch, past, future, rules, immediate=immediate, minutes=book)
    stage = out.get("stage")
    size = out.get("size")
    row: dict[str, Any] = {
        "branch_id": out.get("branch_id"), "stage": stage, "atr": out.get("atr"),
        "trigger": out.get("trigger"), "level": out.get("level"), "limit": out.get("limit"), "stop": out.get("stop"),
        "target": out.get("target"), "valid_to": out.get("valid_to"), "size": size,
        "triggered": bool(out.get("triggered")) or stage in {"filled", "not_filled", "triggered_too_late"},
        "trigger_date": out.get("trigger_date"), "trigger_close": out.get("trigger_close"),
        "order_type": out.get("order_type_used") or out.get("order_type"), "order_limit": out.get("order_limit"),
        "fill_date": None, "fill_price": None, "no_fill_reason": None, "exit_date": None, "exit_price": None,
        "exit_reason": None, "gross_return": None, "net_return": None, "sessions_held": None, "mae": None, "mfe": None,
        "notional": None, "pnl": None, "status": "no_trade", "ambiguous": bool(out.get("ambiguous")),
        "matched_hold": out.get("matched_hold"),
        "minute_days": len(out.get("minute_days") or []), "minute_resolved": len(out.get("minute_resolved") or []),
        "minute_missing": len(out.get("minute_missing") or []),
    }
    if immediate:
        row["triggered"] = True
    if stage == "not_long":
        return {**row, "status": "not_long"}
    if stage == "no_trigger":
        pending = _window_open_at_data_end(branch, future, rules.max_hold)
        return {**row, "status": "open" if pending else "no_trade", "no_fill_reason": "trigger_pending" if pending else "no_trigger"}
    if stage == "triggered_too_late":
        return {**row, "status": "open", "no_fill_reason": "order_pending_at_data_end"}
    if stage == "not_filled":
        reason = str(out.get("reason") or "order not filled")
        if reason == "order not filled":
            reason = "window_end_unfilled" if _rests(branch, rules, out.get("atr")) else "limit_not_reached"
        return {**row, "status": "no_trade", "no_fill_reason": reason}
    # filled
    held = int(out.get("sessions_held") or 0)
    last_day = str(future.index[-1])
    open_ = str(out.get("exit_date")) == last_day and held < rules.max_hold and "horizon" in str(out.get("exit_kind"))
    reason = exit_reason(out.get("exit_kind"), held, rules.max_hold, open_)
    net = float(out["return"])
    gross = net + 2 * rules.cost_bps / 1e4
    mae, mfe = excursions(future, out["entry_date"], out["exit_date"], float(out["entry_price"]), float(out["exit_price"]), reason,
                          entry_kind=_entry_kind(out, future))
    dollars = None if size is None else notional * size
    row.update(
        fill_date=out["entry_date"], fill_price=out["entry_price"], exit_date=out["exit_date"], exit_price=out["exit_price"],
        exit_reason=reason, gross_return=gross, net_return=net, sessions_held=held, mae=mae, mfe=mfe,
        notional=dollars, pnl=None if dollars is None else dollars * net, status="open" if open_ else "closed",
    )
    return row


def _rests(branch: dict[str, Any], rules: pl.Rules, atr: float | None) -> bool:
    """Whether the entry order rests through the window (GTC as written, or a compiled pullback limit)."""
    template = branch.get("action_template") or {}
    if rules.entry == "compiled":
        template = pm.compile_branch(branch, atr=atr, horizon_sessions=rules.max_hold, cfg=pl.mechanics_cfg(rules))[0].get("action_template") or {}
    return str(template.get("time_in_force") or "").upper() == "GTC"


def _entry_kind(out: dict[str, Any], future: pd.DataFrame) -> str | None:
    """'limit' when the fill price is inside the entry bar (not its open): the entry bar's high is not owned."""
    try:
        bar = future.loc[out["entry_date"]]
    except KeyError:
        return None
    return "limit" if abs(float(out["entry_price"]) - float(bar["Open"])) > 1e-9 else "open"


# --- run sets -------------------------------------------------------------


def results_from(path_or_name: str, *, root: str | Path | None = None) -> tuple[str, Path, list[dict[str, Any]]]:
    """(label, dir, results) for a run-set name or a directory holding ``result.json`` files (searched recursively)."""
    import json

    from verumtrade.backtest.runner import RunSet

    path = Path(path_or_name)
    if not path.is_dir():
        path = RunSet(path_or_name, root=root).dir
    if not path.is_dir():
        raise FileNotFoundError(f"no run set or results directory '{path_or_name}'")
    results = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(path.rglob("result.json"))]
    return path.name, path, results


def replay_result(store: FrozenStore, result: dict[str, Any], mechanics: Iterable[str], *, run_set: str = "", notional: float = DEFAULT_NOTIONAL,
                  cost_bps: float = scoring.COST_BPS, max_hold: int | None = None, minute_store: FrozenStore | None = None,
                  optimistic: bool = False) -> list[dict[str, Any]]:
    """Every long plan of one finished run under each mechanics; one row per (plan, mechanics)."""
    from verumtrade.backtest import minutes as mn
    from verumtrade.backtest.pit import as_of_basis, load_history

    if result.get("status") != "ok":
        return []
    outputs = result.get("outputs") or {}
    decision = outputs.get("decision") if isinstance(outputs.get("decision"), dict) else {}
    if not decision:
        return []
    ticker, as_of = result["ticker"], result["date"]
    raw = load_history(store, ticker)
    frame = as_of_basis(raw, as_of)
    past, future = frame[frame.index <= as_of], frame[frame.index > as_of]
    version = str(decision.get("decision_version") or "v1").lower()
    rows = []
    for branch, immediate in pl.plan_branches(decision):
        template = branch.get("action_template") or {}
        if str(template.get("action") or "").upper() != "BUY":
            continue
        hold = max_hold or horizon_sessions(result, template)
        for name in mechanics:
            # v1 decisions are never compiled by the pipeline (compile_plan_mechanics is v2 only).
            effective = name.replace("compiled", "legacy") if version == "v1" else name
            rules = mechanics_rules(effective, max_hold=hold, cost_bps=cost_bps, optimistic=optimistic)
            book = None
            if minute_store is not None:
                book = mn.MinuteBook(minute_store, ticker, mn.adjusted_basis_factor(raw, as_of))
            row = replay_plan(branch, past, future, rules, immediate=immediate, book=book, notional=notional)
            rows.append({
                "run_set": run_set, "run_id": result.get("run_id"), "arm": result.get("arm"), "symbol": ticker,
                "decision_date": as_of, "decision_version": version, "mechanics": name,
                "mechanics_applied": effective, "immediate": immediate, "max_hold": hold, "cost_bps": cost_bps, **row,
            })
    return rows


def replay_runs(store: FrozenStore, sources: Iterable[tuple[str, list[dict[str, Any]]]], mechanics: Iterable[str], **kw: Any) -> list[dict[str, Any]]:
    mechanics = list(mechanics)
    return [row for label, results in sources for result in results for row in replay_result(store, result, mechanics, run_set=label, **kw)]


# --- summary --------------------------------------------------------------


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Funnel and P&L for one group of rows. Per-trade statistics use closed trades; open ones are marked to market."""
    plans_ = [r for r in rows if r.get("status") != "not_long"]
    triggered = [r for r in plans_ if r.get("triggered")]
    filled = [r for r in plans_ if r.get("fill_date")]
    closed = [r for r in filled if r.get("status") == "closed"]
    open_pos = [r for r in filled if r.get("status") == "open"]
    known_triggers = [r for r in triggered if r.get("status") != "open"]
    rets = [float(r["net_return"]) for r in closed]
    pnl_closed = sum(float(r["pnl"]) for r in closed if r.get("pnl") is not None)
    pnl_open = sum(float(r["pnl"]) for r in open_pos if r.get("pnl") is not None)
    return {
        "plans": len(plans_), "triggers": len(triggered), "fills": len(filled),
        "fill_rate": len(filled) / len(triggered) if triggered else None,
        "closed": len(closed), "open_positions": len(open_pos),
        "pending": sum(1 for r in plans_ if r.get("status") == "open" and not r.get("fill_date")),
        "win_rate": sum(1 for x in rets if x > 0) / len(rets) if rets else None,
        "mean_return": statistics.fmean(rets) if rets else None,
        "median_return": statistics.median(rets) if rets else None,
        # Unfilled triggers count as 0; open positions are left out (their outcome is unknown).
        "return_per_trigger": sum(rets) / len(known_triggers) if known_triggers else None,
        "pnl_closed": pnl_closed, "pnl_open_mtm": pnl_open, "pnl_total": pnl_closed + pnl_open,
        "exit_reasons": dict(Counter(r.get("exit_reason") for r in filled)),
        "no_fill_reasons": dict(Counter(r.get("no_fill_reason") for r in triggered if not r.get("fill_date"))),
        "ambiguous": sum(1 for r in filled if r.get("ambiguous")),
        "minute_days": sum(int(r.get("minute_days") or 0) for r in plans_),
        "minute_resolved": sum(int(r.get("minute_resolved") or 0) for r in plans_),
        "minute_missing": sum(int(r.get("minute_missing") or 0) for r in plans_),
    }


def summary_rows(rows: list[dict[str, Any]], mechanics: list[str]) -> list[dict[str, Any]]:
    """By mechanics, then by mechanics x run set when more than one run set is present."""
    sets = sorted({r["run_set"] for r in rows})
    out = []
    for m in mechanics:
        group = [r for r in rows if r["mechanics"] == m]
        out.append({"mechanics": m, "run_set": "all", **summarize(group)})
        if len(sets) > 1:
            out += [{"mechanics": m, "run_set": s, **summarize([r for r in group if r["run_set"] == s])} for s in sets]
    return out


# --- report ---------------------------------------------------------------


def _pct(x: Any, digits: int = 2) -> str:
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * float(x):+.{digits}f}%"


def _rate(x: Any) -> str:
    return "–" if x is None else f"{100 * x:.0f}%"


def _size(x: Any) -> str:
    return "–" if x is None else f"{100 * float(x):.3g}%"


def _usd(x: Any) -> str:
    return "–" if x is None else f"{float(x):+,.0f}"


def _reasons(d: dict[str, Any]) -> str:
    return ", ".join(f"{k} {v}" for k, v in sorted(d.items(), key=lambda kv: str(kv[0])) if k is not None) or "–"


def to_markdown(rows: list[dict[str, Any]], mechanics: list[str], *, notional: float, cost_bps: float, title: str = "",
                notes: Iterable[str] = ()) -> str:
    sums = summary_rows(rows, mechanics)
    runs = {(r["run_set"], r["run_id"]) for r in rows}
    lines = [
        f"# Agent-plan paper P&L{': ' + title if title else ''}", "",
        "Paper replay of the agents' own plans on frozen later daily bars. No orders, no executor, no model calls. "
        "Research tooling, not investment advice.", "",
        f"- {len(runs)} finished runs with at least one long plan; {len({(r['run_set'], r['run_id'], r['branch_id']) for r in rows})} long plans.",
        f"- Notional {notional:,.0f} per decision; P&L = notional × the plan's position size × net return. Costs {cost_bps:g} bps a side.",
        "- Event gates are treated as confirmed (they cannot be checked from prices). Same-day stop and target: stop first.",
        "- Per-trade statistics use closed trades. Return per trigger counts an unfilled trigger as 0 and leaves open positions out.",
    ]
    lines += [f"- {n}" for n in notes]
    lines += ["", "## Summary", "",
              "| mechanics | run set | plans | triggers | fills (rate) | closed / open | win | mean / median per trade | per trigger | P&L closed | P&L open (MTM) | exits | not filled |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in sums:
        lines.append(
            f"| {s['mechanics']} | {s['run_set']} | {s['plans']} | {s['triggers']} | {s['fills']} ({_rate(s['fill_rate'])}) | "
            f"{s['closed']} / {s['open_positions']} | {_rate(s['win_rate'])} | {_pct(s['mean_return'])} / {_pct(s['median_return'])} | "
            f"{_pct(s['return_per_trigger'])} | {_usd(s['pnl_closed'])} | {_usd(s['pnl_open_mtm'])} | {_reasons(s['exit_reasons'])} | "
            f"{_reasons(s['no_fill_reasons'])} |"
        )
    minute = [s for s in sums if s["run_set"] == "all"]
    if any(s["minute_days"] for s in minute):
        lines += ["", "Sessions a daily bar could not settle: " + "; ".join(
            f"{s['mechanics']} {s['minute_days']} (settled on minutes {s['minute_resolved']}, left on the daily rule {s['minute_missing']})"
            for s in minute) + "."]
    else:
        lines += ["", "No session needed minute bars (no same-day ambiguity in any traded session)."]
    lines += ["", "## Every triggered plan", "",
              "| run | plan | mechanics | trigger | fill | exit | reason | held | gross / net | MAE / MFE | size | P&L | status |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if not r.get("triggered") and r.get("status") != "open":
            continue
        fill = f"{r['fill_date']} @ {r['fill_price']:.2f}" if r.get("fill_date") else f"– ({r.get('no_fill_reason')})"
        exit_ = f"{r['exit_date']} @ {r['exit_price']:.2f}" if r.get("exit_date") else "–"
        trig = "immediate" if r.get("immediate") else (f"{r['trigger_date']} close {r['trigger_close']:.2f}" if r.get("trigger_date") else "–")
        lines.append(
            f"| {r['run_set']}/{r['run_id']} | {r['branch_id']} | {r['mechanics']} | {trig} | {fill} | {exit_} | {r.get('exit_reason') or '–'} | "
            f"{r.get('sessions_held') or '–'} | {_pct(r.get('gross_return'))} / {_pct(r.get('net_return'))} | {_pct(r.get('mae'))} / {_pct(r.get('mfe'))} | "
            f"{_size(r.get('size'))} | {_usd(r.get('pnl'))} | {r['status']} |"
        )
    for a, b in (("legacy", "compiled"), ("legacy_novol", "compiled_novol")):
        if a in mechanics and b in mechanics:
            fired = {m: {(r["run_set"], r["run_id"], r["branch_id"]) for r in rows if r["mechanics"] == m and r.get("triggered")} for m in (a, b)}
            only_a, only_b = sorted(fired[a] - fired[b]), sorted(fired[b] - fired[a])
            if only_a or only_b:
                lines += ["", f"Trigger sets differ between `{a}` and `{b}` (the compiler adds `close_below` = the chase cap, so a close "
                          f"more than 1 ATR past the level does not trigger): only `{a}`: "
                          + (", ".join(f"{s}/{rid} {br}" for s, rid, br in only_a) or "none") + f"; only `{b}`: "
                          + (", ".join(f"{s}/{rid} {br}" for s, rid, br in only_b) or "none") + "."]
    untriggered = sorted({(r["run_set"], r["run_id"], r["branch_id"]) for r in rows
                          if r["mechanics"] == mechanics[0] and not r.get("triggered") and r.get("status") != "open"})
    if untriggered:
        lines += ["", f"Plans that never triggered under `{mechanics[0]}` ({len(untriggered)}): "
                  + ", ".join(f"{s}/{rid} {b}" for s, rid, b in untriggered) + "."]
    return "\n".join(lines) + "\n"


TRADE_COLUMNS = (
    "run_set", "run_id", "arm", "symbol", "decision_date", "decision_version", "branch_id", "immediate", "mechanics", "mechanics_applied",
    "status", "stage", "trigger", "level", "limit", "stop", "target", "valid_to", "max_hold", "atr", "triggered", "trigger_date",
    "trigger_close", "order_type", "order_limit", "fill_date", "fill_price", "no_fill_reason", "exit_date", "exit_price", "exit_reason",
    "gross_return", "net_return", "sessions_held", "mae", "mfe", "matched_hold", "size", "notional", "pnl", "cost_bps", "ambiguous",
    "minute_days", "minute_resolved", "minute_missing",
)


def write_outputs(rows: list[dict[str, Any]], mechanics: list[str], out_dir: str | Path, *, notional: float, cost_bps: float,
                  title: str = "", notes: Iterable[str] = (), stem: str = "agent_pnl") -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {"trades": out / f"{stem}_trades.csv", "summary": out / f"{stem}_summary.csv", "report": out / f"{stem}.md"}
    pd.DataFrame(rows, columns=list(TRADE_COLUMNS)).to_csv(paths["trades"], index=False)
    summary = pd.DataFrame(summary_rows(rows, mechanics))
    for col in ("exit_reasons", "no_fill_reasons"):
        if col in summary:
            summary[col] = summary[col].map(_reasons)
    summary.to_csv(paths["summary"], index=False)
    paths["report"].write_text(to_markdown(rows, mechanics, notional=notional, cost_bps=cost_bps, title=title, notes=notes), encoding="utf-8")
    return paths
