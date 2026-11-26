"""Child process: one arm x ticker x date x repeat, in isolation.

Launched by the runner as a script with a spec file. ``spec["code_dir"]`` decides which checkout's
pipeline runs; this package is found next to this file, so arms may come from other worktrees.
``verumtrade`` is a namespace package, so both directories contribute to it, code_dir first.
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path


def _bootstrap(spec: dict) -> None:
    here = Path(__file__).resolve()
    own_repo = here.parents[2]
    sys.path[:] = [p for p in sys.path if p and Path(p).resolve() != here.parent]
    code = str(Path(spec["code_dir"]).resolve())
    sys.path[:0] = [code] if Path(code) == own_repo else [code, str(own_repo)]
    import dotenv
    import dotenv.main

    # The parent passes exactly the variables a run may see; a stray .env must not add more.
    dotenv.load_dotenv = dotenv.main.load_dotenv = lambda *a, **k: False
    import verumtrade.default_config as dc

    if not Path(dc.__file__).resolve().is_relative_to(Path(code)):
        raise RuntimeError(f"pipeline code loaded from {dc.__file__}, expected {code}")


class BudgetExceeded(BaseException):
    """BaseException so pipeline error handling cannot swallow it and keep spending."""


class UsageMeter:
    def __init__(self, caps: dict) -> None:
        import threading

        self.caps = caps
        self.usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cached_input_tokens": 0, "reasoning_tokens": 0}
        self.models: dict[str, int] = {}
        self._lock = threading.Lock()

    def check(self) -> None:
        for name, cap in self.caps.items():
            if cap is not None and self.usage.get(name, 0) >= cap:
                raise BudgetExceeded(f"{name} reached cap {cap}")

    def record(self, result) -> None:
        with self._lock:
            self.usage["calls"] += 1
            for gen in getattr(result, "generations", []) or []:
                message = getattr(gen, "message", None)
                meta = getattr(message, "usage_metadata", None) or {}
                self.usage["input_tokens"] += int(meta.get("input_tokens") or 0)
                self.usage["output_tokens"] += int(meta.get("output_tokens") or 0)
                self.usage["cached_input_tokens"] += int((meta.get("input_token_details") or {}).get("cache_read") or 0)
                self.usage["reasoning_tokens"] += int((meta.get("output_token_details") or {}).get("reasoning") or 0)
                info = getattr(message, "response_metadata", None) or {}
                served = f"{info.get('model_name') or '?'}|{info.get('system_fingerprint') or ''}"
                self.models[served] = self.models.get(served, 0) + 1

    def install(self) -> None:
        from langchain_core.language_models.chat_models import BaseChatModel

        meter = self
        real, areal = BaseChatModel._generate_with_cache, BaseChatModel._agenerate_with_cache

        def generate(model, *args, **kwargs):
            meter.check()
            result = real(model, *args, **kwargs)
            meter.record(result)
            return result

        async def agenerate(model, *args, **kwargs):
            meter.check()
            result = await areal(model, *args, **kwargs)
            meter.record(result)
            return result

        BaseChatModel._generate_with_cache, BaseChatModel._agenerate_with_cache = generate, agenerate


def build_config(spec: dict, work: Path) -> dict:
    import copy

    from verumtrade.default_config import DEFAULT_CONFIG

    cfg = copy.deepcopy(DEFAULT_CONFIG)
    llm = spec["llm"]
    cfg.update(
        llm_provider=llm["llm_provider"], backend_url=llm["backend_url"],
        deep_think_llm=llm["model"], quick_think_llm=llm["model"],
        project_dir=str(work / "project"), results_dir=str(work / "results"),
        data_cache_dir=str(work / "data_cache"), data_dir=str(work / "no_local_data"),
        research_source_store_path=str(work / "source_store.db"),
    )
    cfg["data_vendors"], cfg["tool_vendors"] = dict(spec["data_vendors"]), {}
    cfg["alpaca_execution"] = {**cfg.get("alpaca_execution", {}), "enabled": False}
    cfg["thesis_store"] = {**(cfg.get("thesis_store") or {}), "path": str(work / "thesis_store.db")}
    return cfg


def config_fingerprint(cfg: dict) -> str:
    import hashlib

    paths = {"project_dir", "results_dir", "data_cache_dir", "data_dir", "research_source_store_path", "provider_settings"}
    kept = {k: v for k, v in cfg.items() if k not in paths}
    if isinstance(kept.get("thesis_store"), dict):
        kept["thesis_store"] = {k: v for k, v in kept["thesis_store"].items() if k != "path"}
    return hashlib.sha256(json.dumps(kept, sort_keys=True, default=str).encode()).hexdigest()


def execute(spec: dict, out: Path) -> dict:
    from urllib.parse import urlsplit

    from verumtrade.backtest.pit import PointInTime
    from verumtrade.backtest.replay import AccessLog, replay
    from verumtrade.backtest.store import FrozenStore

    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)  # the pipeline writes eval_results/ relative to the working directory
    store = FrozenStore(spec["store"], read_only=True)
    if spec.get("store_hash") and store.content_hash() != spec["store_hash"]:
        raise RuntimeError("store content changed since the run set was created")
    pit = PointInTime(store, spec["date"], spec["decision_time_et"])
    log = AccessLog(out / "access.jsonl")
    meter = UsageMeter(spec.get("caps") or {})
    result: dict = {"status": "ok", "error": None}
    stub = spec["llm"]["mode"] == "stub"
    host = urlsplit(spec["llm"]["backend_url"]).hostname
    started = time.monotonic()
    state = None
    with replay(pit, log=log, work_dir=work, allowed_hosts=[] if stub else [host]):
        import verumtrade.graph.verumtrade_graph as vg

        cfg = build_config(spec, work)
        result["config_hash"] = config_fingerprint(cfg)
        result["code_file"] = vg.__file__
        meter.install()
        if stub:
            from verumtrade.backtest.stub_llm import StubChatModel

            opts = spec["llm"].get("stub") or {}
            reference = float(pit.quote(spec["ticker"])["c"])
            factory = lambda *a, **k: StubChatModel(  # noqa: E731
                ticker=spec["ticker"], as_of=spec["date"], reference_price=reference, **opts
            )
            for name in ("DeepSeekCompatibleChatOpenAI", "ChatOpenAI"):
                setattr(vg, name, factory)
        try:
            graph = vg.VerumtradeGraph(config=cfg)
            # propagate only: nothing here can reach the execution path.
            state, decision = graph.propagate(spec["ticker"], spec["date"], portfolio_context="", time_horizon=spec.get("time_horizon"))
            result["decision"] = decision
        except (Exception, BudgetExceeded) as exc:
            result.update(status="budget_exceeded" if isinstance(exc, BudgetExceeded) else "failed",
                          error=f"{type(exc).__name__}: {str(exc)[:2000]}")
            (out / "traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
    result["seconds"] = round(time.monotonic() - started, 1)
    result["usage"], result["models_served"] = meter.usage, meter.models
    result["data_access"] = log.summary()
    if state is not None:
        with open(out / "state.json", "w", encoding="utf-8") as handle:
            json.dump(state, handle, default=str, ensure_ascii=False)
        from verumtrade.backtest.extract import extract_outputs

        result["outputs"] = extract_outputs(state)
    return result


def main() -> int:
    spec_path = Path(sys.argv[1]).resolve()
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    out = spec_path.parent
    try:
        _bootstrap(spec)
        result = execute(spec, out)
    except BaseException as exc:
        result = {"status": "failed", "error": f"{type(exc).__name__}: {str(exc)[:2000]}", "usage": {}}
        (out / "traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
    tmp = out / "child_result.json.tmp"
    tmp.write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, out / "child_result.json")
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
