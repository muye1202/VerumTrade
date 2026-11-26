"""Arms x tickers x dates x repeats, each in its own process and directory. Resumable and capped."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from verumtrade.backtest import plan
from verumtrade.backtest.store import FrozenStore, default_root

CHILD = Path(__file__).with_name("run_one.py")
REPO = Path(__file__).resolve().parents[2]
FINAL = {"ok", "failed", "budget_exceeded", "timeout"}
LLM_KEY_ENV = {"deepseek": "DEEPSEEK_API_KEY", "openai": "OPENAI_API_KEY", "qwen3-cn": "DASHSCOPE_API_KEY", "openrouter": "OPENROUTER_API_KEY", "glm": "ZHIPUAI_API_KEY"}
_PASS_ENV = ("PATH", "SYSTEMROOT", "SYSTEMDRIVE", "TEMP", "TMP", "HOME", "USERPROFILE", "LOCALAPPDATA", "APPDATA", "PROGRAMDATA", "COMSPEC", "PATHEXT", "NUMBER_OF_PROCESSORS", "LANG", "TZ", "VIRTUAL_ENV")


class RunnerError(RuntimeError):
    pass


def code_identity(code_dir: str | Path) -> dict[str, Any]:
    """Commit plus a hash of everything uncommitted that could change behaviour."""
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(code_dir), *args], capture_output=True, text=True, encoding="utf-8", errors="replace").stdout

    diff = git("diff", "HEAD", "--", "verumtrade")
    untracked = sorted(p for p in git("ls-files", "--others", "--exclude-standard", "--", "verumtrade").splitlines() if not p.startswith("verumtrade/backtest/"))
    digest = hashlib.sha256(diff.encode())
    for rel in untracked:
        digest.update(rel.encode())
        digest.update((Path(code_dir) / rel).read_bytes())
    return {
        "commit": git("rev-parse", "HEAD").strip(), "branch": git("rev-parse", "--abbrev-ref", "HEAD").strip(),
        "dirty": bool(diff.strip() or untracked), "working_tree_hash": digest.hexdigest()[:16],
    }


def harness_hash() -> str:
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        # Scoring and reporting can improve without invalidating finished runs.
        if path.name not in {"scoring.py", "compare.py", "cli.py", "__main__.py", "coverage.py"}:
            digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()[:16]


def run_cost(usage: dict[str, Any], model: str, *, peak: bool = True) -> float | None:
    price = plan.PRICES.get(model)
    if not price:
        return None
    i = 1 if peak else 0
    return (usage.get("input_tokens", 0) * price["input"][i] + usage.get("output_tokens", 0) * price["output"][i]) / 1e6


def estimate(arms: list[str], tickers: list[str], dates: list[str], repeats: int, *, workers: int = 1, model: str = plan.LLM["model"]) -> dict[str, Any]:
    runs = len(arms) * len(tickers) * len(dates) * repeats
    usage = {"input_tokens": plan.PER_RUN["input_tokens"] * runs, "output_tokens": plan.PER_RUN["output_tokens"] * runs}
    low, high = run_cost(usage, model, peak=False), run_cost(usage, model, peak=True)
    return {
        "runs": runs, "llm_calls": plan.PER_RUN["llm_calls"] * runs, **usage,
        "hours": round(plan.PER_RUN["minutes"] * runs / 60 / workers, 1), "workers": workers,
        "cost_usd_off_peak": None if low is None else round(low, 2),
        "cost_usd_peak": None if high is None else round(high, 2),
        "basis": "one measured run per arm type; actual runs varied roughly 17-44 minutes, so treat as +/- 50%",
    }


class RunSet:
    def __init__(self, name: str, *, root: str | Path | None = None, store_root: str | Path | None = None) -> None:
        base = Path(root) if root else default_root()
        self.name = name
        self.dir = base / "runs" / name
        self.store_root = Path(store_root) if store_root else base / "store"

    @property
    def meta_path(self) -> Path:
        return self.dir / "runset.json"

    def prepare(self, *, arms: dict[str, dict[str, Any]], tickers: list[str], dates: list[str], repeats: int, llm: dict[str, Any], time_horizon: str | None = None) -> dict[str, Any]:
        """Create the set, or reopen it only if every input is identical."""
        store = FrozenStore(self.store_root, read_only=True)
        if not store.records():
            raise RunnerError(f"frozen store at {self.store_root} is empty; run fetch first")
        resolved = {}
        for name, arm in arms.items():
            code_dir = str(Path(arm.get("code_dir") or REPO).resolve())
            resolved[name] = {"env": arm["env"], "code_dir": code_dir, "code": code_identity(code_dir), "description": arm.get("description", "")}
        identity = {
            "arms": resolved, "llm": llm, "time_horizon": time_horizon, "data_vendors": plan.DATA_VENDORS,
            "decision_time_et": plan.DECISION_TIME_ET, "store_hash": store.content_hash(), "harness_hash": harness_hash(),
        }
        meta = {"name": self.name, "identity": identity, "tickers": tickers, "dates": dates, "repeats": repeats}
        if self.meta_path.exists():
            existing = json.loads(self.meta_path.read_text(encoding="utf-8"))
            if existing["identity"] != json.loads(json.dumps(identity)):
                changed = [k for k in identity if existing["identity"].get(k) != json.loads(json.dumps(identity))[k]]
                raise RunnerError(f"run set '{self.name}' exists with different {changed}; use a new name so results stay comparable")
            meta = {**existing, "tickers": sorted({*existing["tickers"], *tickers}), "dates": sorted({*existing["dates"], *dates}), "repeats": max(existing["repeats"], repeats)}
        else:
            meta["created_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self.dir.mkdir(parents=True, exist_ok=True)
        self.meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
        return meta

    def meta(self) -> dict[str, Any]:
        return json.loads(self.meta_path.read_text(encoding="utf-8"))

    def run_dir(self, spec: plan.RunSpec) -> Path:
        return self.dir / spec.arm / spec.ticker / spec.date / f"r{spec.repeat}"

    def result(self, spec: plan.RunSpec) -> dict[str, Any] | None:
        path = self.run_dir(spec) / "result.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def results(self) -> list[dict[str, Any]]:
        return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(self.dir.glob("*/*/*/r*/result.json"))]

    def spent(self) -> dict[str, float]:
        """Everything already used, including attempts whose result was later replaced."""
        total = {"input_tokens": 0, "output_tokens": 0, "calls": 0, "usd": 0.0}
        model = self.meta()["identity"]["llm"]["model"]
        for attempt in self.dir.glob("*/*/*/r*/attempt-*"):
            produced = attempt / "child_result.json"
            if produced.exists():
                usage = json.loads(produced.read_text(encoding="utf-8")).get("usage") or {}
            else:  # killed before reporting: assume a typical run rather than nothing
                usage = {k: plan.PER_RUN[k] for k in ("input_tokens", "output_tokens")}
            for key in ("input_tokens", "output_tokens", "calls"):
                total[key] += usage.get(key, 0)
            total["usd"] += run_cost(usage, model) or 0.0
        return total

    def execute(
        self,
        specs: list[plan.RunSpec],
        *,
        caps: dict[str, Any] | None = None,
        max_runs: int | None = None,
        max_usd: float | None = None,
        timeout_s: float = 3 * 3600,
        retry_failed: bool = False,
        secrets: dict[str, str] | None = None,
        log: Callable[[str], None] = print,
        launch: Callable[..., int] | None = None,
    ) -> dict[str, int]:
        meta = self.meta()
        identity = meta["identity"]
        stub = identity["llm"]["mode"] == "stub"
        if not stub and max_usd is None:
            raise RunnerError("a live run needs an explicit cost cap (max_usd)")
        per_run = run_cost({k: plan.PER_RUN[k] for k in ("input_tokens", "output_tokens")}, identity["llm"]["model"]) or 0.0
        counts = {"skipped": 0, "ran": 0, "ok": 0, "not_ok": 0, "stopped_by_cap": 0}
        for i, spec in enumerate(specs):
            existing = self.result(spec)
            if existing and (existing["status"] == "ok" or not retry_failed):
                counts["skipped"] += 1
                continue
            spent = self.spent()["usd"] if not stub else 0.0
            if (max_runs is not None and counts["ran"] >= max_runs) or (max_usd is not None and not stub and spent + per_run > max_usd):
                counts["stopped_by_cap"] = len(specs) - i
                log(f"cap reached (spent ${spent:.2f}); {len(specs) - i} runs left")
                break
            result = self._run(spec, identity, caps or {}, timeout_s, secrets or {}, launch or _launch)
            counts["ran"] += 1
            counts["ok" if result["status"] == "ok" else "not_ok"] += 1
            misses = (result.get("data_access") or {}).get("counts", {})
            log(f"[{i + 1}/{len(specs)}] {spec.run_id}: {result['status']} {result.get('seconds', 0)}s misses={misses.get('miss', 0)} blocked={misses.get('blocked', 0)} {result.get('error') or ''}"[:300])
        return counts

    def _run(self, spec: plan.RunSpec, identity: dict[str, Any], caps: dict[str, Any], timeout_s: float, secrets: dict[str, str], launch: Callable[..., int]) -> dict[str, Any]:
        run_dir = self.run_dir(spec)
        run_dir.mkdir(parents=True, exist_ok=True)
        attempt = 1 + max([int(p.name.split("-")[1]) for p in run_dir.glob("attempt-*")], default=0)
        out = run_dir / f"attempt-{attempt}"
        out.mkdir()
        arm = identity["arms"][spec.arm]
        child = {
            "run_id": spec.run_id, "arm": spec.arm, "ticker": spec.ticker, "date": spec.date, "repeat": spec.repeat,
            "code_dir": arm["code_dir"], "store": str(self.store_root), "store_hash": identity["store_hash"],
            "decision_time_et": identity["decision_time_et"], "data_vendors": identity["data_vendors"],
            "llm": identity["llm"], "time_horizon": identity["time_horizon"], "caps": caps,
        }
        (out / "spec.json").write_text(json.dumps(child, indent=1), encoding="utf-8")
        started = time.time()
        code = launch(out / "spec.json", child_env(arm["env"], identity["llm"], secrets), out, timeout_s)
        produced = out / "child_result.json"
        if produced.exists():
            result = json.loads(produced.read_text(encoding="utf-8"))
        else:
            result = {"status": "timeout" if code is None else "failed", "error": f"child exited {code} without a result"}
            # Tokens already spent by a killed child are unknown; say so rather than count zero.
            result["usage_unknown"] = True
        result.update(
            run_id=spec.run_id, arm=spec.arm, ticker=spec.ticker, date=spec.date, repeat=spec.repeat, attempt=attempt,
            seconds=result.get("seconds", round(time.time() - started, 1)), code=arm["code"], store_hash=identity["store_hash"],
            harness_hash=identity["harness_hash"], leakage=plan.leakage_label(spec.date, identity["llm"]["model"]),
        )
        tmp = run_dir / "result.json.tmp"
        tmp.write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
        os.replace(tmp, run_dir / "result.json")
        return result


def child_env(arm_env: dict[str, str], llm: dict[str, Any], secrets: dict[str, str]) -> dict[str, str]:
    """Only what a run needs: no broker, vendor or unrelated LLM credentials."""
    env = {k: os.environ[k] for k in _PASS_ENV if k in os.environ}
    env.update(
        PYTHONIOENCODING="utf-8", PYTHONUTF8="1", PYTHONHASHSEED="0", ANONYMIZED_TELEMETRY="False",
        LANGCHAIN_TRACING_V2="false", LANGSMITH_TRACING="false", JOURNAL_EXECUTION_ENABLED="false",
        # Placeholders: the router answers these vendors; a real key is never present.
        FINNHUB_API_KEY="replay", TWELVE_DATA_API_KEY="replay", ALPHA_VANTAGE_API_KEY="replay",
    )
    env.update(arm_env)
    key = LLM_KEY_ENV.get(llm["llm_provider"])
    if key:
        env[key] = secrets.get(key, "stub") if llm["mode"] == "live" else "stub"
    return env


def _launch(spec_path: Path, env: dict[str, str], out: Path, timeout_s: float) -> int | None:
    with open(out / "child.log", "w", encoding="utf-8", errors="replace") as handle:
        proc = subprocess.Popen([sys.executable, str(CHILD), str(spec_path)], env=env, stdout=handle, stderr=subprocess.STDOUT, cwd=str(out))
        try:
            return proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            return None
