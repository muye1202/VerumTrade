import json
import tempfile
from pathlib import Path

import pytest

from verumtrade.backtest import plan, runner
from verumtrade.backtest.runner import RunnerError, RunSet, child_env, estimate

from .conftest import AS_OF, SYMBOL

STUB = {**plan.LLM, "mode": "stub"}
ARMS = {k: plan.ARMS[k] for k in ("current", "legacy")}


@pytest.fixture()
def short_tmp():
    # The pipeline's log path is long; pytest's nested temp names exceed Windows' 260 characters.
    with tempfile.TemporaryDirectory(prefix="vbt", ignore_cleanup_errors=True) as path:
        yield Path(path)


def make(tmp_path, store_root, name="s", llm=STUB, **kw):
    run_set = RunSet(name, root=tmp_path, store_root=store_root)
    run_set.prepare(arms=ARMS, tickers=[SYMBOL], dates=[AS_OF], repeats=1, llm=llm, **kw)
    return run_set


def specs(repeats=1):
    return plan.expand(list(ARMS), [SYMBOL], [AS_OF], repeats)


def fake_launch(calls, status="ok", usage=None):
    def launch(spec_path, env, out, timeout):
        calls.append(json.loads(spec_path.read_text(encoding="utf-8"))["run_id"])
        body = {"status": status, "usage": usage or {}, "seconds": 1}
        (out / "child_result.json").write_text(json.dumps(body), encoding="utf-8")
        return 0

    return launch


def test_resume_skips_finished_runs_and_keeps_failures(tmp_path, store_root):
    run_set, calls = make(tmp_path, store_root), []
    run_set.execute(specs(), max_runs=1, launch=fake_launch(calls), log=lambda m: None)
    assert calls == [f"current/{SYMBOL}/{AS_OF}/r1"]
    counts = run_set.execute(specs(), launch=fake_launch(calls, status="failed"), log=lambda m: None)
    assert counts["skipped"] == 1 and counts["not_ok"] == 1 and len(calls) == 2
    counts = run_set.execute(specs(), launch=fake_launch(calls), log=lambda m: None)
    assert counts["skipped"] == 2  # failures are kept, not silently retried
    run_set.execute(specs(), retry_failed=True, launch=fake_launch(calls), log=lambda m: None)
    assert len(calls) == 3
    attempts = list((tmp_path / "runs" / "s" / "legacy" / SYMBOL / AS_OF / "r1").glob("attempt-*"))
    assert len(attempts) == 2 and [r["status"] for r in run_set.results()] == ["ok", "ok"]


def test_killed_child_is_recorded_and_interrupted_attempt_is_redone(tmp_path, store_root):
    run_set = make(tmp_path, store_root)
    run_set.execute(specs()[:1], launch=lambda *a: None, log=lambda m: None)
    result = run_set.result(specs()[0])
    assert result["status"] == "timeout" and result["usage_unknown"]
    other = make(tmp_path, store_root, name="s2")
    (other.run_dir(specs()[0]) / "attempt-1").mkdir(parents=True)  # crashed before any result
    calls = []
    other.execute(specs()[:1], launch=fake_launch(calls), log=lambda m: None)
    assert len(calls) == 1 and other.result(specs()[0])["attempt"] == 2


def test_run_set_refuses_changed_inputs(tmp_path, store_root):
    make(tmp_path, store_root)
    with pytest.raises(RunnerError, match="time_horizon"):
        make(tmp_path, store_root, time_horizon="2-4 weeks")


def test_live_runs_need_a_cap_and_stop_at_it(tmp_path, store_root):
    run_set = make(tmp_path, store_root, llm={**plan.LLM, "mode": "live"})
    with pytest.raises(RunnerError, match="cost cap"):
        run_set.execute(specs(), launch=fake_launch([]), log=lambda m: None)
    calls = []
    heavy = {"input_tokens": 1_000_000, "output_tokens": 1_000_000}  # $1.50 at peak prices
    counts = run_set.execute(specs(3), max_usd=3.2, launch=fake_launch(calls, usage=heavy), log=lambda m: None)
    assert len(calls) == 3 - 1 and counts["stopped_by_cap"] == 4
    assert run_set.spent()["usd"] == pytest.approx(3.0)


def test_spend_counts_attempts_that_never_reported(tmp_path, store_root):
    run_set = make(tmp_path, store_root, llm={**plan.LLM, "mode": "live"})
    run_set.execute(specs()[:1], max_usd=10, launch=lambda *a: None, log=lambda m: None)
    assert run_set.spent()["usd"] > 0


def test_child_environment_has_no_broker_or_vendor_credentials(monkeypatch):
    for name in ("ALPACA_API_KEY", "APCA_API_SECRET_KEY", "FINNHUB_API_KEY", "OPENAI_API_KEY", "VERUMTRADE_ENABLE_POSITIONING_GATE"):
        monkeypatch.setenv(name, "REALSECRET")
    live = child_env(plan.ARMS["legacy"]["env"], {**plan.LLM, "mode": "live"}, {"DEEPSEEK_API_KEY": "llmkey"})
    assert "REALSECRET" not in live.values() and live["DEEPSEEK_API_KEY"] == "llmkey"
    assert live["JOURNAL_EXECUTION_ENABLED"] == "false" and live["VERUMTRADE_SCENARIO_MODE"] == "legacy_heuristic"
    assert child_env({}, STUB, {"DEEPSEEK_API_KEY": "llmkey"})["DEEPSEEK_API_KEY"] == "stub"


def test_estimate_scales():
    one, many = estimate(["a"], ["x"], ["d"], 1), estimate(["a", "b"], ["x", "y"], ["d", "e"], 2)
    assert many["runs"] == 16 and many["cost_usd_peak"] == pytest.approx(16 * one["cost_usd_peak"], rel=0.05)
    assert many["cost_usd_off_peak"] < many["cost_usd_peak"]


def test_code_identity_and_harness_hash_are_stable():
    assert runner.code_identity(runner.REPO)["commit"] and runner.harness_hash() == runner.harness_hash()


def test_budget_meter_stops_before_the_next_call():
    from verumtrade.backtest.run_one import BudgetExceeded, UsageMeter

    meter = UsageMeter({"calls": 2, "input_tokens": None})
    meter.check()
    meter.usage["calls"] = 2
    with pytest.raises(BudgetExceeded):
        meter.check()
    assert not issubclass(BudgetExceeded, Exception)  # pipeline error handling cannot swallow it


@pytest.mark.parametrize("arm", ["current", "legacy"])
def test_stub_end_to_end_runs_the_whole_pipeline_offline(short_tmp, store_root, arm):
    """Real child process, real graph, real vendor code; stub model; network guarded."""
    run_set = RunSet("e2e", root=short_tmp, store_root=store_root)
    run_set.prepare(arms={arm: plan.ARMS[arm]}, tickers=[SYMBOL], dates=[AS_OF], repeats=1, llm=STUB)
    spec = plan.expand([arm], [SYMBOL], [AS_OF], 1)[0]
    run_set.execute([spec], timeout_s=600)
    result = run_set.result(spec)
    log = (run_set.run_dir(spec) / "attempt-1" / "child.log").read_text(encoding="utf-8", errors="replace")[-3000:]
    assert result["status"] == "ok", (result["error"], log)
    assert result["outputs"]["decision"]["action"] == "BUY" and result["outputs"]["reference_price"] > 100
    assert result["usage"]["calls"] > 10 and result["data_access"]["counts"]["hit"] > 20
    assert result["data_access"]["counts"].get("blocked", 0) == 0, result["data_access"]["details"]
    work = run_set.run_dir(spec) / "attempt-1" / "work"
    assert (work / "eval_results").exists() and result["config_hash"]
    state = (run_set.run_dir(spec) / "attempt-1" / "state.json").read_text(encoding="utf-8")
    assert "LEAK AFTER CUTOFF" not in state and "0000000042-26-000004" not in state

    from verumtrade.backtest.scoring import score_run
    from verumtrade.backtest.store import FrozenStore

    row = score_run(FrozenStore(store_root, read_only=True), result)
    assert row["stance"] == "BUY_NOW" and row["horizons"]["10"]["position"] is not None
