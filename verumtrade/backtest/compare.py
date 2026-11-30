"""Paired comparison of arms with model noise and honest uncertainty.

The unit of evidence is a ticker/date cell. Repeats of one cell measure model noise and are averaged;
they are not extra market evidence. Cells on one date share the same market, so intervals resample
whole dates. With a handful of dates nothing here can be proof, and the report says so.
"""

from __future__ import annotations

import itertools
import math
import random
import statistics
from collections import Counter, defaultdict
from typing import Any, Callable

MIN_DATES_FOR_CLAIM = 20

Metric = Callable[[dict[str, Any]], float | None]


def _h(row: dict[str, Any], horizon: int, key: str) -> float | None:
    value = ((row.get("horizons") or {}).get(str(horizon)) or {}).get(key)
    return None if value is None else float(value)


def _p(key: str) -> Metric:
    return lambda row: None if (row.get("process") or {}).get(key) is None else float(row["process"][key])


def metrics(horizon: int) -> dict[str, Metric]:
    def forecast(key: str) -> Metric:
        def get(row):
            value = (((row.get("horizons") or {}).get(str(horizon)) or {}).get("forecast") or {}).get(key)
            return None if value is None else float(value)
        return get

    def abstained_as(kind: str) -> Metric:
        def get(row):
            data = (row.get("horizons") or {}).get(str(horizon)) or {}
            return None if data.get("position") is None else float(data.get("abstention") == kind)
        return get

    return {
        "strategy_return": lambda r: _h(r, horizon, "strategy_return"),
        "strategy_return_optimistic": lambda r: _h(r, horizon, "strategy_return_optimistic"),
        "strategy_return_events_assumed": lambda r: _h(r, horizon, "strategy_return_events_assumed"),
        "regret_vs_buy_hold": lambda r: _h(r, horizon, "regret_vs_buy_hold"),
        "directional_correct": lambda r: _h(r, horizon, "directional_correct"),
        "entered": lambda r: None if ((r["horizons"].get(str(horizon)) or {}).get("position")) is None else float(r["horizons"][str(horizon)]["position"]["entered"]),
        "missed_rise": abstained_as("missed_rise"),
        "avoided_fall": abstained_as("avoided_fall"),
        "forecast_span_contains": forecast("span_contains"),
        "forecast_span_width": forecast("span_width"),
        "forecast_proxy_brier": forecast("proxy_brier"),
        "completed": lambda r: float(r.get("status") == "ok"),
        "thesis_valid": _p("thesis_valid"), "tasks_total": _p("tasks_total"), "tasks_resolved": _p("tasks_resolved"),
        "contract_errors": _p("contract_errors"), "evidence_accepted": _p("evidence_accepted"),
        "evidence_primary_source_items": _p("evidence_primary_source_items"),
        "llm_calls": _p("llm_calls"), "input_tokens": _p("input_tokens"), "output_tokens": _p("output_tokens"),
        "seconds": _p("seconds"), "cache_misses": _p("misses"),
    }


def cell_values(rows: list[dict[str, Any]], arm: str, metric: Metric) -> dict[tuple[str, str], list[float]]:
    cells: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in rows:
        if row["arm"] == arm and (value := metric(row)) is not None:
            cells[(row["ticker"], row["date"])].append(value)
    return dict(cells)


def cluster_bootstrap(diffs: dict[tuple[str, str], float], *, n: int = 4000, seed: int = 7, level: float = 0.9) -> tuple[float, float] | None:
    """Percentile interval for the mean, resampling dates. None with fewer than two dates."""
    by_date: dict[str, list[float]] = defaultdict(list)
    for (_, day), value in diffs.items():
        by_date[day].append(value)
    days = sorted(by_date)
    if len(days) < 2:
        return None
    rng = random.Random(seed)
    means = []
    for _ in range(n):
        sample = [v for day in rng.choices(days, k=len(days)) for v in by_date[day]]
        means.append(sum(sample) / len(sample))
    means.sort()
    lo = int((1 - level) / 2 * n)
    return means[lo], means[n - 1 - lo]


def sign_flip_p(diffs: dict[tuple[str, str], float]) -> float | None:
    """Exact two-sided sign-flip test on per-date mean differences."""
    by_date: dict[str, list[float]] = defaultdict(list)
    for (_, day), value in diffs.items():
        by_date[day].append(value)
    means = [sum(v) / len(v) for v in by_date.values()]
    if len(means) < 2 or len(means) > 16 or not any(means):
        return None
    observed = abs(sum(means))
    flips = [abs(sum(s * m for s, m in zip(signs, means))) for signs in itertools.product((1, -1), repeat=len(means))]
    return sum(f >= observed - 1e-12 for f in flips) / len(flips)


def paired(rows: list[dict[str, Any]], arm_a: str, arm_b: str, metric: Metric) -> dict[str, Any]:
    """B minus A over cells where both arms have a value."""
    a, b = cell_values(rows, arm_a, metric), cell_values(rows, arm_b, metric)
    shared = sorted(set(a) & set(b))
    out: dict[str, Any] = {"cells": len(shared), "cells_only_a": len(set(a) - set(b)), "cells_only_b": len(set(b) - set(a))}
    if not shared:
        return out
    diffs = {c: statistics.fmean(b[c]) - statistics.fmean(a[c]) for c in shared}
    values = list(diffs.values())
    within = [statistics.variance(v[c]) for v in (a, b) for c in shared if len(v[c]) > 1]
    noise_sd = math.sqrt(statistics.fmean(within)) if within else None
    noise_se = None
    if noise_sd is not None:
        # Standard error of the mean difference that repeat-to-repeat noise alone would produce.
        noise_se = noise_sd * math.sqrt(sum(1 / len(a[c]) + 1 / len(b[c]) for c in shared)) / len(shared)
    mean = statistics.fmean(values)
    interval = cluster_bootstrap(diffs)
    out.update(
        mean_a=statistics.fmean(statistics.fmean(a[c]) for c in shared),
        mean_b=statistics.fmean(statistics.fmean(b[c]) for c in shared),
        mean_diff=mean, median_diff=statistics.median(values), b_higher=sum(v > 0 for v in values),
        a_higher=sum(v < 0 for v in values), ties=sum(v == 0 for v in values),
        dates=len({c[1] for c in shared}), interval_90=interval, sign_flip_p=sign_flip_p(diffs),
        repeat_noise_sd=noise_sd, repeat_noise_se_of_mean_diff=noise_se,
    )
    out["reading"] = _reading(out)
    return out


def _reading(r: dict[str, Any]) -> str:
    parts = []
    if r["dates"] < MIN_DATES_FOR_CLAIM:
        parts.append(f"descriptive only: {r['cells']} cells on {r['dates']} dates is too few to establish a difference")
    if r["repeat_noise_se_of_mean_diff"] is None:
        parts.append("model noise not measured (needs repeats >= 2)")
    elif abs(r["mean_diff"]) <= 2 * r["repeat_noise_se_of_mean_diff"]:
        parts.append("difference is within model noise")
    else:
        parts.append("difference exceeds model noise on these cells")
    if r["interval_90"] and r["interval_90"][0] <= 0 <= r["interval_90"][1]:
        parts.append("date-resampled interval includes zero")
    return "; ".join(parts)


def decision_agreement(rows: list[dict[str, Any]], arm: str) -> dict[str, Any]:
    """How often repeats of one cell reach the same stance: the plainest view of model noise."""
    cells: dict[tuple[str, str], list[str]] = defaultdict(list)
    for row in rows:
        if row["arm"] == arm:
            cells[(row["ticker"], row["date"])].append(row["stance"])
    repeated = {c: s for c, s in cells.items() if len(s) > 1}
    if not repeated:
        return {"cells_with_repeats": 0, "agreement": None}
    pairs = [x == y for s in repeated.values() for x, y in itertools.combinations(s, 2)]
    return {"cells_with_repeats": len(repeated), "agreement": sum(pairs) / len(pairs)}


def compare(rows: list[dict[str, Any]], arm_a: str, arm_b: str, *, horizon: int, baseline_rows: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    subsets = {"all_dates": rows, "clean_dates_only": [r for r in rows if str(r.get("leakage", "")).startswith("clean")]}
    out: dict[str, Any] = {"arm_a": arm_a, "arm_b": arm_b, "horizon": horizon, "arms": {}, "subsets": {}}
    for arm in (arm_a, arm_b):
        own = [r for r in rows if r["arm"] == arm]
        out["arms"][arm] = {
            "runs": len(own), "status": dict(Counter(r["status"] for r in own)), "stances": dict(Counter(r["stance"] for r in own)),
            "cache_misses": sum((r["process"]["misses"] or 0) for r in own), "blocked": sum((r["process"]["blocked"] or 0) for r in own),
            "repeat_agreement": decision_agreement(rows, arm),
        }
    for name, subset in subsets.items():
        out["subsets"][name] = {key: paired(subset, arm_a, arm_b, fn) for key, fn in metrics(horizon).items()}
    if baseline_rows:
        cells = {(r["ticker"], r["date"]) for r in rows}
        used = [b for b in baseline_rows if (b["ticker"], b["date"]) in cells]
        out["baselines"] = {k: statistics.fmean(b[k] for b in used) for k in ("buy_and_hold", "always_hold", "spy", "sector")} if used else {}
    return out


def to_markdown(report: dict[str, Any], *, run_set: str = "") -> str:
    a, b = report["arm_a"], report["arm_b"]
    lines = [
        f"# Backtest comparison: {a} vs {b}{f' ({run_set})' if run_set else ''}", "",
        "Research output, not investment advice. Historical replay mainly tests workflow and evidence handling; a small "
        "set of overlapping, correlated cases cannot establish that either arm makes money. Positions are unit-sized, long "
        f"only, net of 5 bps per side, over {report['horizon']} sessions.", "", "## Runs", "",
        "| Arm | Runs | Status | Stances | Misses | Blocked | Repeat agreement |", "|---|---|---|---|---|---|---|",
    ]
    for arm, info in report["arms"].items():
        agree = info["repeat_agreement"]["agreement"]
        lines.append(f"| {arm} | {info['runs']} | {info['status']} | {info['stances']} | {info['cache_misses']} | {info['blocked']} | {'n/a' if agree is None else f'{agree:.0%}'} |")
    if report.get("baselines"):
        lines += ["", "## Baselines on the same cells (mean return)", "", "| Buy and hold | Always hold | SPY | Sector ETF |", "|---|---|---|---|",
                  "| " + " | ".join(f"{report['baselines'][k]:+.2%}" for k in ("buy_and_hold", "always_hold", "spy", "sector")) + " |"]
    for name, table in report["subsets"].items():
        lines += ["", f"## {name.replace('_', ' ')}", "", f"| Metric | {a} | {b} | Diff (B-A) | 90% interval | Cells/dates | Reading |", "|---|---|---|---|---|---|---|"]
        for key, r in table.items():
            if not r["cells"]:
                lines.append(f"| {key} | | | | | 0 | no paired cells |")
                continue
            ci = "n/a" if not r["interval_90"] else f"[{r['interval_90'][0]:.4g}, {r['interval_90'][1]:.4g}]"
            lines.append(f"| {key} | {r['mean_a']:.4g} | {r['mean_b']:.4g} | {r['mean_diff']:+.4g} | {ci} | {r['cells']}/{r['dates']} | {r['reading']} |")
    return "\n".join(lines) + "\n"
