"""Statistics and the predefined decision rules for the plan-mechanics comparison.

The rules are the ones fixed in the design (section 5) before any results were seen; ``decide`` applies them
mechanically so the dev choice is not a judgement made after looking.

* Per event (every sampled session where the template produced a plan): value = the trade's return, or 0 when
  no trade. Paired differences between two variants are over the same events; their standard error is
  cluster-robust over **calendar months** (events overlap and share regimes, so a naive SE is too small).
* Per filled trade (the exit comparison, where every exit variant shares one entry): paired over events filled
  under both. ``p05`` is the 5th percentile of per-trade returns.

Research tooling, not investment advice.
"""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from typing import Any, Iterable, Optional

DEV_END = "2023-12-31"
HOLDOUT_START = "2024-01-01"


def _key(r: dict[str, Any]) -> tuple[str, str, str]:
    return (r["symbol"], r["date"], r["template"])


def _value(r: dict[str, Any]) -> float:
    return float(r["return"]) if r.get("stage") == "filled" and r.get("return") is not None else 0.0


def _p(xs: list[float], q: float) -> Optional[float]:
    if not xs:
        return None
    xs = sorted(xs)
    pos = q * (len(xs) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def by_variant(rows: Iterable[dict[str, Any]], template: str) -> dict[str, dict[tuple, dict[str, Any]]]:
    out: dict[str, dict[tuple, dict[str, Any]]] = defaultdict(dict)
    for r in rows:
        if r.get("template") == template and r.get("variant") and not str(r["variant"]).startswith("__"):
            out[r["variant"]][_key(r)] = r
    return out


def metrics(rows: dict[tuple, dict[str, Any]], drift: Optional[float] = None) -> dict[str, Any]:
    """``drift``: always_in's mean return per session; ``ev_drift_adjusted`` removes it from every session held
    (report only: separates a variant that earns more per unit of exposure from one that simply trades more)."""
    events = list(rows.values())
    filled = [r for r in events if r.get("stage") == "filled" and r.get("return") is not None]
    triggered = [r for r in events if r.get("triggered") in (True, "True", 1)]
    rets = [float(r["return"]) for r in filled]
    held = [float(r["sessions_held"]) for r in filled if r.get("sessions_held") not in (None, "")]
    per_session = [float(r["return"]) / float(r["sessions_held"]) for r in filled if r.get("sessions_held") not in (None, "", 0)]
    edges = [float(r["return"]) - float(r["matched_hold"]) for r in filled if r.get("matched_hold") not in (None, "")]
    marked = sum(1 for r in events if r.get("minute_days"))
    missing = sum(1 for r in events if r.get("minute_missing"))
    return {
        "events": len(events), "triggered": len(triggered), "filled": len(filled),
        "fill_given_trigger": len(filled) / len(triggered) if triggered else None,
        "ev_per_trigger": sum(rets) / len(triggered) if triggered else None,
        "ev_per_event": sum(rets) / len(events) if events else None,
        "mean": statistics.fmean(rets) if rets else None, "median": statistics.median(rets) if rets else None,
        "win": sum(1 for x in rets if x > 0) / len(rets) if rets else None, "p05": _p(rets, 0.05),
        "sessions_held": statistics.fmean(held) if held else None,
        "per_session": statistics.fmean(per_session) if per_session else None,
        "edge_vs_matched_hold": statistics.fmean(edges) if edges else None,
        "events_needing_minutes": marked, "events_with_unresolved_minutes": missing,
        "ev_drift_adjusted": None if drift is None or not events else
        sum(float(r["return"]) - drift * float(r.get("sessions_held") or 0) for r in filled) / len(events),
    }


def cluster_diff(pairs: list[tuple[str, float]]) -> dict[str, Any]:
    """Mean of paired differences with a cluster-robust (CR0) SE; ``pairs`` = (cluster, difference)."""
    n = len(pairs)
    if n < 2:
        return {"n": n, "mean": None, "se": None, "z": None, "clusters": 0}
    mean = sum(d for _, d in pairs) / n
    sums: dict[str, float] = defaultdict(float)
    for c, d in pairs:
        sums[c] += d - mean
    se = math.sqrt(sum(v * v for v in sums.values())) / n
    return {"n": n, "mean": mean, "se": se, "z": mean / se if se else None, "clusters": len(sums)}


def paired_events(a: dict[tuple, dict], b: dict[tuple, dict]) -> dict[str, Any]:
    """Per-event value of ``a`` minus ``b`` (no trade = 0)."""
    keys = a.keys() & b.keys()
    return cluster_diff([(k[1][:7], _value(a[k]) - _value(b[k])) for k in keys])


def paired_trades(a: dict[tuple, dict], b: dict[tuple, dict]) -> dict[str, Any]:
    keys = [k for k in a.keys() & b.keys() if a[k].get("stage") == "filled" and b[k].get("stage") == "filled"]
    out = cluster_diff([(k[1][:7], float(a[k]["return"]) - float(b[k]["return"])) for k in keys])
    ra, rb = [float(a[k]["return"]) for k in keys], [float(b[k]["return"]) for k in keys]
    out["p05_diff"] = None if not keys else _p(ra, 0.05) - _p(rb, 0.05)
    return out


def _beats(d: dict[str, Any], z: float) -> bool:
    return d.get("mean") is not None and d.get("se") is not None and d["mean"] > z * d["se"]


def decide(rows: list[dict[str, Any]], templates: list[str], *, entry_ref: str = "legacy") -> dict[str, Any]:
    """Section 5 rules 1 and 2, applied to ``rows`` (one period, one resolution)."""
    per = {t: by_variant(rows, t) for t in templates}
    log: list[str] = []
    m = {}
    for t in templates:
        always = metrics(per[t]["always_in"]) if "always_in" in per[t] else {}
        drift = None if always.get("mean") is None else always["mean"] / max(1.0, always["sessions_held"] or 1.0)
        m[t] = {v: metrics(per[t][v], drift) for v in per[t]}
    # Rule 1: entry.
    entry = entry_ref
    ok = []
    for t in templates:
        fill = m[t].get("mkt25", {}).get("fill_given_trigger")
        diff = paired_events(per[t]["mkt25"], per[t][entry_ref])
        ok.append(bool(fill is not None and fill >= 0.85 and _beats(diff, 2.0)))
        log.append(f"rule 1 [{t}]: mkt25 fill|trigger {fill if fill is None else round(fill, 3)}; "
                   f"mkt25 - {entry_ref} per event {_fmt(diff)} -> {'pass' if ok[-1] else 'fail'}")
    if all(ok):
        entry = "mkt25"
        better = []
        for alt in ("mkt50", "next_open", "stop_limit"):
            if not all(alt in per[t] for t in templates):
                continue
            diffs = [paired_events(per[t][alt], per[t]["mkt25"]) for t in templates]
            passed = all(_beats(d, 2.0) for d in diffs)
            log.append(f"rule 1 alt {alt} - mkt25: " + "; ".join(f"{t} {_fmt(d)}" for t, d in zip(templates, diffs)) + (" -> pass" if passed else ""))
            if passed:
                better.append((statistics.fmean(d["mean"] for d in diffs), alt))
        if better:
            entry = max(better)[1]
        if entry == "mkt25" and all("mkt25_once" in per[t] for t in templates):
            diffs = [paired_events(per[t]["mkt25"], per[t]["mkt25_once"]) for t in templates]
            keep = all(_beats(d, 1.0) for d in diffs)
            log.append("rule 1 re-arm (mkt25 - mkt25_once): " + "; ".join(f"{t} {_fmt(d)}" for t, d in zip(templates, diffs))
                       + (" -> keep re-arm" if keep else " -> single attempt"))
            if not keep:
                entry = "mkt25_once"
    # Rule 2: exit (exit variants all use compiled entry).
    exit_choice = "E1"
    if all("E0" in per[t] and "E1" in per[t] for t in templates):
        diffs = [paired_trades(per[t]["E0"], per[t]["E1"]) for t in templates]
        if all(_beats(d, 2.0) for d in diffs):
            exit_choice = "E0"
        log.append("rule 2 E0 - E1: " + "; ".join(f"{t} {_fmt(d)}" for t, d in zip(templates, diffs)) + f" -> start from {exit_choice}")
        better = []
        for alt in ("E2k3", "E2k2", "E3E1", "E3E2"):
            if not all(alt in per[t] for t in templates):
                continue
            diffs = [paired_trades(per[t][alt], per[t][exit_choice]) for t in templates]
            passed = all(_beats(d, 2.0) and (d["p05_diff"] is None or d["p05_diff"] >= -0.005) for d in diffs)
            log.append(f"rule 2 {alt} - {exit_choice}: " + "; ".join(f"{t} {_fmt(d)} p05 {_pp(d['p05_diff'])}" for t, d in zip(templates, diffs))
                       + (" -> pass" if passed else ""))
            if passed:
                better.append((statistics.fmean(d["mean"] for d in diffs), alt))
        if better:
            exit_choice = max(better)[1]
    return {"entry": entry, "exit": exit_choice, "log": log, "metrics": m}


def _fmt(d: dict[str, Any]) -> str:
    if d.get("mean") is None:
        return "n/a"
    return f"{100 * d['mean']:+.3f}pp ± {100 * d['se']:.3f} (z {'–' if d['z'] is None else format(d['z'], '+.1f')}, n {d['n']}, {d['clusters']} months)"


def _pp(x: Optional[float]) -> str:
    return "–" if x is None else f"{100 * x:+.2f}pp"


def _pct(x: Any, digits: int = 2) -> str:
    return "–" if x is None else f"{100 * float(x):+.{digits}f}%"


def _rate(x: Any) -> str:
    return "–" if x is None else f"{100 * float(x):.0f}%"


def metrics_table(m: dict[str, dict[str, Any]], order: Iterable[str]) -> list[str]:
    lines = ["| variant | events | triggered | filled | fill/trig | EV/trigger | EV/event | mean/trade | median | win | p05 | held | per session | vs matched hold | drift-adj EV/event | need min. | unresolved |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for v in order:
        s = m.get(v)
        if not s:
            continue
        lines.append(
            f"| {v} | {s['events']} | {s['triggered']} | {s['filled']} | {_rate(s['fill_given_trigger'])} | {_pct(s['ev_per_trigger'], 3)} | "
            f"{_pct(s['ev_per_event'], 3)} | {_pct(s['mean'])} | {_pct(s['median'])} | {_rate(s['win'])} | {_pct(s['p05'])} | "
            f"{'–' if s['sessions_held'] is None else round(s['sessions_held'], 1)} | {_pct(s['per_session'], 3)} | "
            f"{_pct(s['edge_vs_matched_hold'], 3)} | {_pct(s['ev_drift_adjusted'], 3)} | {s['events_needing_minutes']} | {s['events_with_unresolved_minutes']} |"
        )
    return lines


def report(rows: list[dict[str, Any]], *, title: str, templates: list[str], order: list[str], notes: Iterable[str] = ()) -> tuple[str, dict[str, Any]]:
    decision = decide(rows, templates)
    lines = [f"# Plan mechanics: {title}", "", "Research tooling, not investment advice.", ""]
    lines += [f"> {n}" for n in notes] + ([""] if notes else [])
    for t in templates:
        lines += [f"## {t}", "", *metrics_table(decision["metrics"][t], ["always_in", *order]), ""]
    lines += ["## Decision rules (design section 5, applied mechanically)", ""]
    lines += [f"- {entry}" for entry in decision["log"]]
    lines += ["", f"**Entry: `{decision['entry']}`. Exit: `{decision['exit']}`.**", ""]
    stats = [r for r in rows if r.get("variant") == "__minute_stats__"]
    if stats:
        tot = defaultdict(int)
        for r in stats:
            for k in ("resolved", "mismatch", "missing"):
                tot[k] += int(r.get(k) or 0)
        lines += [f"Minute sessions looked up: {tot['resolved']} resolved, {tot['mismatch']} mismatched the daily bar, {tot['missing']} not stored.", ""]
    return "\n".join(lines) + "\n", decision
