"""``python -m verumtrade.backtest {plan,fetch,verify,sweep,estimate,run,score,plans,mechanics,minutes,agent-pnl}``"""

from __future__ import annotations

import argparse
import os
import json
import sys
from pathlib import Path
from typing import Any

from verumtrade.backtest import plan
from verumtrade.backtest.runner import LLM_KEY_ENV, RunSet, RunnerError, estimate
from verumtrade.backtest.store import FrozenStore, default_root


def load_env(path: str | None) -> dict[str, str]:
    """Credentials from a .env file; never exported to the process or printed."""
    from dotenv import dotenv_values

    candidates = [Path(path)] if path else [default_root().parents[1] / ".env", Path.cwd() / ".env"]
    for candidate in candidates:
        if candidate.is_file():
            return {k: v for k, v in dotenv_values(candidate).items() if v}
    return {}


def _csv(text: str | None, default: list[str]) -> list[str]:
    return [x.strip() for x in text.split(",") if x.strip()] if text else default


def _selection(args: argparse.Namespace) -> tuple[list[str], list[str]]:
    pilot = getattr(args, "pilot", False)
    tickers = _csv(args.tickers, list(plan.PILOT_TICKERS) if pilot else [t.ticker for t in plan.TICKERS])
    dates = _csv(args.dates, list(plan.PILOT_DATES) if pilot else [d.date for d in plan.DATES])
    return tickers, dates


def _arms(names: list[str], code_dirs: list[str]) -> dict[str, dict[str, Any]]:
    overrides = dict(item.split("=", 1) for item in code_dirs)
    out = {}
    for name in names:
        base, _, label = name.partition("@")
        if base not in plan.ARMS:
            raise RunnerError(f"unknown arm '{base}'; choose from {sorted(plan.ARMS)}")
        out[name] = dict(plan.ARMS[base])
        if name in overrides:
            out[name]["code_dir"] = overrides[name]
        elif label:
            raise RunnerError(f"arm '{name}' needs --code-dir {name}=PATH")
    return out


def cmd_plan(args) -> int:
    print("Tickers:")
    for t in plan.TICKERS:
        print(f"  {t.ticker:5} vs {t.sector_etf:4} {t.reason}")
    print("Dates:")
    for d in plan.DATES:
        print(f"  {d.date} [{plan.leakage_label(d.date)}] {d.reason}")
    print("Arms:")
    for name, arm in plan.ARMS.items():
        print(f"  {name}: {arm['description']}")
    print(f"Pilot: {plan.PILOT_TICKERS} x {plan.PILOT_DATES}")
    print(f"Model: {plan.MODEL_NOTES[plan.LLM['model']]['note']}")
    return 0


def cmd_fetch(args) -> int:
    from verumtrade.backtest.fetch import Fetcher

    env = load_env(args.env)
    store = FrozenStore(secrets=[v for k, v in env.items() if k.endswith(("KEY", "SECRET"))])
    for key in store.drop_unreadable():
        print(f"corrupt blob dropped, will be downloaded again: {key}")
    fetcher = Fetcher(store, env)
    fetcher.all(only=set(args.only.split(",")) if args.only else None)
    return 1 if fetcher.errors else 0


def cmd_verify(args) -> int:
    from verumtrade.backtest.coverage import report

    env = load_env(args.env)
    store = FrozenStore(read_only=True, secrets=[v for k, v in env.items() if k.endswith(("KEY", "SECRET"))])
    problems = store.verify()
    out = {"integrity_problems": problems, **report(store)}
    path = store.root.parent / "coverage.json"
    path.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    for cell in out["cells"]:
        if cell["problems"]:
            print(cell["ticker"], cell["date"], cell["problems"])
    print(json.dumps({k: v for k, v in out.items() if k != "cells"}, indent=1, default=str))
    print(f"written: {path}")
    return 1 if problems else 0


def cmd_sweep(args) -> int:
    import tempfile

    from verumtrade.backtest.coverage import tool_sweep

    tickers, dates = _selection(args)
    store, rows = FrozenStore(read_only=True), []
    for day in dates:
        for ticker in tickers:
            with tempfile.TemporaryDirectory(prefix="vbt", ignore_cleanup_errors=True) as work:
                rows.append(tool_sweep(store, ticker, day, work))
            row = rows[-1]
            print(ticker, day, row["counts"], row["problems"], [d for d in row["details"] if d["status"] in {"miss", "blocked"}])
    (store.root.parent / "tool_sweep.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return int(any(r["counts"].get("miss") or r["counts"].get("blocked") for r in rows))


def cmd_estimate(args) -> int:
    tickers, dates = _selection(args)
    print(json.dumps(estimate(_csv(args.arms, ["current", "legacy"]), tickers, dates, args.repeats), indent=1))
    return 0


def cmd_run(args) -> int:
    tickers, dates = _selection(args)
    arm_names = _csv(args.arms, ["current", "legacy"])
    print(json.dumps(estimate(arm_names, tickers, dates, args.repeats), indent=1))
    if args.llm == "live" and not args.confirm_paid:
        print("Dry run only. A live run spends money: add --confirm-paid and --max-usd N.")
        return 0
    llm = {**plan.LLM, "mode": args.llm}
    secrets = {}
    if args.llm == "live":
        key = LLM_KEY_ENV[llm["llm_provider"]]
        secrets = {key: load_env(args.env).get(key, "")}
        if not secrets[key]:
            raise RunnerError(f"{key} is not configured")
    run_set = RunSet(args.name)
    run_set.prepare(arms=_arms(arm_names, args.code_dir), tickers=tickers, dates=dates, repeats=args.repeats, llm=llm)
    caps = {"calls": args.max_calls_per_run, "input_tokens": args.max_input_tokens_per_run, "output_tokens": args.max_output_tokens_per_run}
    counts = run_set.execute(
        plan.expand(arm_names, tickers, dates, args.repeats), caps=caps, max_runs=args.max_runs, max_usd=args.max_usd,
        timeout_s=args.timeout_minutes * 60, retry_failed=args.retry_failed, secrets=secrets,
    )
    print(json.dumps(counts))
    return 0 if not counts["not_ok"] else 1


def cmd_score(args) -> int:
    from verumtrade.backtest.compare import compare, to_markdown
    from verumtrade.backtest.scoring import baselines, score_run

    run_set = RunSet(args.name)
    store = FrozenStore(run_set.store_root, read_only=True)
    if store.content_hash() != run_set.meta()["identity"]["store_hash"]:
        raise RunnerError("store content differs from the one this run set used")
    rows = [score_run(store, r) for r in run_set.results()]
    (run_set.dir / "scores.json").write_text(json.dumps(rows, indent=1, default=str), encoding="utf-8")
    tickers, dates = sorted({r["ticker"] for r in rows}), sorted({r["date"] for r in rows})
    arms = _csv(args.arms, list(run_set.meta()["identity"]["arms"]))
    for b in arms[1:]:
        rep = compare(rows, arms[0], b, horizon=args.horizon, baseline_rows=baselines(store, tickers, dates, args.horizon))
        stem = f"compare_{arms[0]}_vs_{b}_{args.horizon}d".replace("@", "_")
        (run_set.dir / f"{stem}.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
        (run_set.dir / f"{stem}.md").write_text(to_markdown(rep, run_set=args.name), encoding="utf-8")
        print(to_markdown(rep, run_set=args.name))
    return 0


def cmd_plans(args) -> int:
    from dataclasses import replace

    from verumtrade.backtest import plans as pl

    variants = {k: replace(v, max_hold=args.max_hold) for k, v in pl.VARIANTS.items() if k in _csv(args.variants, list(pl.VARIANTS))}
    if not variants:
        raise RunnerError(f"no known variants; choose from {sorted(pl.VARIANTS)}")
    runs, store, notes = [], None, []
    for name in args.name:
        run_set = RunSet(name)
        store = FrozenStore(run_set.store_root, read_only=True)
        if store.content_hash() != run_set.meta()["identity"]["store_hash"]:
            if not args.allow_other_store:
                raise RunnerError(f"store content differs from the one run set '{name}' used (--allow-other-store replays its plans on today's prices)")
            notes.append(f"Run set `{name}` was made with an older store; its plans are replayed on the current store's daily bars.")
        for result in run_set.results():
            if result.get("status") == "ok":
                runs += [pl.evaluate_result(store, result, rules, run_set=name) for rules in variants.values()]
    scan_rows = None
    if args.scan:
        store = store or FrozenStore(read_only=True)
        symbols = _csv(args.scan_symbols, [t.ticker for t in plan.TICKERS])
        scan_rows = pl.scan(store, symbols, pl.TEMPLATES.values(), variants.values(), start=args.scan_start, step=args.scan_step)
    out_dir = Path(args.out) if args.out else RunSet(args.name[0]).dir
    stem = "plans_" + "+".join(args.name) + ("_scan" if args.scan else "")
    (out_dir / f"{stem}.json").write_text(json.dumps({"runs": runs, "scan": scan_rows}, indent=1, default=str), encoding="utf-8")
    report = pl.to_markdown(runs, scan_rows, variants, title=", ".join(args.name), notes=notes)
    (out_dir / f"{stem}.md").write_text(report, encoding="utf-8")
    print(report)
    print(f"written: {out_dir / (stem + '.md')}")
    return 0


def _scan_symbols(store: FrozenStore) -> list[str]:
    """Stocks and ETFs with stored daily history (futures, FX, crypto and index levels excluded)."""
    symbols = {r["params"]["symbol"] for r in store.records("yfinance", "history")}
    return sorted(s for s in symbols if not any(c in s for c in "=^") and not s.endswith(("-USD", ".NYB")))


def cmd_mechanics(args) -> int:
    from dataclasses import replace

    from verumtrade.backtest import mechanics_report as mr
    from verumtrade.backtest import minutes as mn
    from verumtrade.backtest import plans as pl

    store = FrozenStore(read_only=True)
    symbols = _csv(args.symbols, _scan_symbols(store))
    names = _csv(args.variants, [*pl.ENTRY_GRID, *pl.EXIT_GRID])
    combos = [c.split("+") for c in _csv(args.combo, [])]
    variants = [replace(pl.DESIGN_VARIANTS[n], max_hold=args.max_hold, optimistic=args.optimistic) for n in names]
    variants += [replace(pl.combo(e, x), max_hold=args.max_hold, optimistic=args.optimistic) for e, x in combos]
    start, end = (None, mr.DEV_END) if args.period == "dev" else (mr.HOLDOUT_START, None)
    only = None
    if args.only_events:
        only = {tuple(e) for e in json.loads(Path(args.only_events).read_text(encoding="utf-8"))}
        symbols = sorted({e[0] for e in only})
    minute_root = mn.default_minute_root() if args.minutes else None
    rows = pl.scan(store, symbols, pl.TEMPLATES.values(), variants, workers=args.workers, minute_root=minute_root,
                   start=start, end=end, step=args.scan_step, force_minutes=args.force_minutes, only=only)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.stem or f"mechanics_{args.period}_{'minutes' if args.minutes else 'daily'}{'_optimistic' if args.optimistic else ''}"
    marks = sorted({(r["symbol"], d) for r in rows if r.get("minute_days") for d in str(r["minute_days"]).split(";") if d})
    months = mn.months_needed(marks)
    (out_dir / f"{stem}_marks.json").write_text(json.dumps({"pairs": marks, "months": months}), encoding="utf-8")
    if args.marks_only:
        # Only which sessions need minutes: no results are written, so a hold-out can be fetched before it is looked at.
        print(f"marks only: {len(marks)} sessions, {sum(len(v) for v in months.values())} symbol-months -> {out_dir / (stem + '_marks.json')}")
        return 0
    import pandas as pd

    pd.DataFrame(rows).to_csv(out_dir / f"{stem}.csv", index=False)
    notes = [f"{len(symbols)} symbols, period {args.period} ({start or 'start'} to {end or 'end'}), step {args.scan_step}, "
             f"max_hold {args.max_hold}, {'optimistic' if args.optimistic else 'pessimistic'} same-bar ordering, "
             f"{'minute-resolved' if args.minutes else 'daily bars only'}.",
             f"Sessions a daily bar could not settle: {len(marks)} (symbol, day) pairs in {sum(len(v) for v in months.values())} symbol-months "
             f"from {mn.FIRST_MONTH} (earlier ones stay on the daily rule)."]
    text, decision = mr.report(rows, title=stem, templates=list(pl.TEMPLATES), order=[v.name for v in variants], notes=notes)
    (out_dir / f"{stem}.md").write_text(text, encoding="utf-8")
    (out_dir / f"{stem}_decision.json").write_text(json.dumps({k: v for k, v in decision.items() if k != "metrics"}, indent=1), encoding="utf-8")
    print(text)
    print(f"written: {out_dir / (stem + '.md')}")
    return 0


def cmd_agent_pnl(args) -> int:
    """Paper P&L of the agents' own plans (no orders, no executor, no model calls)."""
    from verumtrade.backtest import agent_plans as ap
    from verumtrade.backtest import minutes as mn

    mechanics = _csv(args.mechanics, ["legacy", "compiled"])
    if args.no_volume_gate:
        mechanics += [f"{m}_novol" for m in mechanics if not m.endswith("_novol") and f"{m}_novol" not in mechanics]
    for m in mechanics:
        ap.mechanics_rules(m)  # validates the name
    store = FrozenStore(read_only=True)
    current_hash, sources, notes = store.content_hash(), [], []
    for item in args.runs:
        label, path, results = ap.results_from(item)
        meta = path / "runset.json"
        pinned = json.loads(meta.read_text(encoding="utf-8"))["identity"]["store_hash"] if meta.is_file() else None
        if pinned and pinned != current_hash:
            notes.append(f"Run set `{label}` was made with an older store; its plans are replayed on the current store's daily bars.")
        ok = [r for r in results if r.get("status") == "ok"]
        notes.append(f"`{label}`: {len(ok)} of {len(results)} runs finished ok (failed runs have no decision to replay).")
        sources.append((label, results))
    minute_store = None
    if args.minutes:
        root = mn.default_minute_root()
        if root.is_dir():
            minute_store = FrozenStore(root, read_only=True)
        else:
            notes.append(f"No minute store at {root}: ambiguous sessions stay on the daily rule.")
    rows = ap.replay_runs(store, sources, mechanics, notional=args.notional, cost_bps=args.cost_bps, max_hold=args.max_hold,
                          minute_store=minute_store, optimistic=args.optimistic)
    if args.max_hold:
        notes.append(f"Time exit fixed at {args.max_hold} sessions.")
    else:
        notes.append("Time exit at the upper end of each run's holding period (sessions).")
    if args.optimistic:
        notes.append("Optimistic same-day ordering (target first): the upper bound, not the primary result.")
    title = ", ".join(label for label, _ in sources)
    paths = ap.write_outputs(rows, mechanics, args.out, notional=args.notional, cost_bps=args.cost_bps, title=title, notes=notes,
                             stem=args.stem)
    print(paths["report"].read_text(encoding="utf-8"))
    for kind, path in paths.items():
        print(f"written {kind}: {path}")
    return 0


def cmd_minutes(args) -> int:
    from verumtrade.backtest import minutes as mn

    env = load_env(args.env)
    key, secret = env.get("ALPACA_API_KEY"), env.get("ALPACA_SECRET_KEY")
    if not key or not secret:
        raise RunnerError("ALPACA_API_KEY / ALPACA_SECRET_KEY not configured")
    months: dict[str, set[str]] = {}
    for path in args.marks:
        for symbol, wanted in json.loads(Path(path).read_text(encoding="utf-8"))["months"].items():
            months.setdefault(symbol, set()).update(wanted)
    store = FrozenStore(mn.default_minute_root(), secrets=[key, secret])
    plan_ = {s: sorted(m) for s, m in sorted(months.items())}
    total = sum(len(v) for v in plan_.values())
    missing = sum(1 for s, ms in plan_.items() for m in ms if not store.has(mn.VENDOR, mn.ENDPOINT, mn.params_for(s, m)))
    print(f"minute store {store.root}: {total} symbol-months wanted, {missing} to fetch")
    if args.dry_run:
        return 0
    fetcher = mn.AlpacaMinuteFetcher(store, key, secret, per_minute=args.per_minute)
    summary = fetcher.fetch(plan_, workers=args.workers)
    for err in fetcher.errors[:20]:
        print("error:", err)
    print(json.dumps(summary))
    return 0 if not fetcher.errors else 1


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="verumtrade.backtest")
    parser.add_argument("--env", help=".env file with credentials (default: main checkout)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan").set_defaults(fn=cmd_plan)
    p = sub.add_parser("fetch")
    p.add_argument("--only", help="comma list: prices,insider,twelve_data,sec,finra,news,short_interest,ratings,intraday,dolthub,alpaca_options")
    p.set_defaults(fn=cmd_fetch)
    sub.add_parser("verify").set_defaults(fn=cmd_verify)

    def selection(q):
        q.add_argument("--pilot", action="store_true")
        q.add_argument("--tickers")
        q.add_argument("--dates")
        q.add_argument("--arms")
        q.add_argument("--repeats", type=int, default=2)

    p = sub.add_parser("sweep", help="call every agent tool under replay, no model")
    selection(p)
    p.set_defaults(fn=cmd_sweep)
    p = sub.add_parser("estimate")
    selection(p)
    p.set_defaults(fn=cmd_estimate)
    p = sub.add_parser("run")
    selection(p)
    p.add_argument("--name", required=True)
    p.add_argument("--llm", choices=["stub", "live"], default="live")
    p.add_argument("--confirm-paid", action="store_true")
    p.add_argument("--max-usd", type=float)
    p.add_argument("--max-runs", type=int)
    p.add_argument("--max-calls-per-run", type=int, default=120)
    p.add_argument("--max-input-tokens-per-run", type=int, default=1_500_000)
    p.add_argument("--max-output-tokens-per-run", type=int, default=800_000)
    p.add_argument("--timeout-minutes", type=float, default=120)
    p.add_argument("--retry-failed", action="store_true")
    p.add_argument("--code-dir", action="append", default=[], metavar="ARM@LABEL=PATH", help="run an arm from another checkout")
    p.set_defaults(fn=cmd_run)
    p = sub.add_parser("score")
    p.add_argument("--name", required=True)
    p.add_argument("--arms")
    p.add_argument("--horizon", type=int, default=plan.PRIMARY_HORIZON)
    p.set_defaults(fn=cmd_score)
    p = sub.add_parser("plans", help="replay every plan branch under execution-rule variants; --scan adds a template scan of history")
    p.add_argument("--name", action="append", required=True, help="run set (repeatable)")
    p.add_argument("--variants", help="comma list (default: all)")
    p.add_argument("--max-hold", type=int, default=10, help="sessions a filled position is held at most")
    p.add_argument("--scan", action="store_true", help="also scan stored price history with mechanical plans of the same shape")
    p.add_argument("--scan-symbols", help="comma list (default: the plan's eight tickers)")
    p.add_argument("--scan-start", help="first as-of date to sample")
    p.add_argument("--scan-step", type=int, default=5, help="sample every Nth session")
    p.add_argument("--out", help="output directory (default: the first run set's)")
    p.add_argument("--allow-other-store", action="store_true", help="include run sets made with an older store (prices only are used)")
    p.set_defaults(fn=cmd_plans)
    p = sub.add_parser("mechanics", help="plan-mechanics design grid (entry and exit variants) over the template scan")
    p.add_argument("--period", choices=["dev", "holdout"], required=True, help="dev: signals to 2023-12-31; holdout: from 2024-01-01")
    p.add_argument("--symbols", help="comma list (default: every stored stock and ETF)")
    p.add_argument("--variants", help="comma list of design variants (default: the entry and exit grids)")
    p.add_argument("--combo", help="extra ENTRY+EXIT combinations, e.g. mkt25+E1 (comma list)")
    p.add_argument("--max-hold", type=int, default=10)
    p.add_argument("--scan-step", type=int, default=5)
    p.add_argument("--optimistic", action="store_true", help="optimistic same-bar ordering (the other bound)")
    p.add_argument("--minutes", action="store_true", help="resolve marked sessions with the minute store")
    p.add_argument("--force-minutes", action="store_true", help="resolve every held session on minutes (full-path audit)")
    p.add_argument("--only-events", help="JSON list of [symbol, date, template] to evaluate (audit sample)")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p.add_argument("--stem", help="output file stem")
    p.add_argument("--marks-only", action="store_true", help="write only the sessions needing minutes (no results)")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_mechanics)
    p = sub.add_parser("agent-pnl", help="paper P&L of the agents' own plans on frozen later bars (no orders, no model calls)")
    p.add_argument("--runs", action="append", required=True, help="run-set name or directory of result.json files (repeatable)")
    p.add_argument("--mechanics", help="comma list of legacy, compiled, legacy_novol, compiled_novol (default: legacy,compiled)")
    p.add_argument("--no-volume-gate", action="store_true", help="also run each mechanics with the volume gate dropped")
    p.add_argument("--notional", type=float, default=100_000.0, help="dollars per decision; P&L = notional x plan size x net return")
    p.add_argument("--cost-bps", type=float, default=5.0, help="cost per side in basis points")
    p.add_argument("--max-hold", type=int, help="fixed time exit in sessions (default: each run's holding period)")
    p.add_argument("--minutes", action="store_true", help="settle ambiguous sessions with the minute store when it has them")
    p.add_argument("--optimistic", action="store_true", help="optimistic same-day ordering (the upper bound)")
    p.add_argument("--stem", default="agent_pnl", help="output file stem")
    p.add_argument("--out", required=True, help="output directory (CSV + Markdown)")
    p.set_defaults(fn=cmd_agent_pnl)
    p = sub.add_parser("minutes", help="fetch Alpaca one-minute bars for marked months into the separate minute store")
    p.add_argument("--marks", action="append", required=True, help="*_marks.json from a mechanics run (repeatable)")
    p.add_argument("--per-minute", type=float, default=80, help="months requested per minute (about 2 HTTP pages each)")
    p.add_argument("--workers", type=int, default=4, help="fetch threads sharing the rate limit")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=cmd_minutes)
    args = parser.parse_args(argv)
    try:
        return args.fn(args)
    except RunnerError as exc:
        print(f"error: {exc}")
        return 2
