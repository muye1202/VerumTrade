"""``python -m verumtrade.backtest {plan,fetch,verify,sweep,estimate,run,score}``"""

from __future__ import annotations

import argparse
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
    args = parser.parse_args(argv)
    try:
        return args.fn(args)
    except RunnerError as exc:
        print(f"error: {exc}")
        return 2
