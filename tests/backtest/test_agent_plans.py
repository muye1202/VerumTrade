import pandas as pd
import pytest

from verumtrade.backtest import agent_plans as ap
from verumtrade.backtest import pit, scoring


def frame(rows, start="2026-01-01", volume=1000.0):
    """rows of (open, high, low, close); business days from ``start``."""
    days = [d.date().isoformat() for d in pd.bdate_range(start, periods=len(rows))]
    out = pd.DataFrame([(*r[:4], volume) for r in rows], columns=["Open", "High", "Low", "Close", "Volume"], index=days)
    out["Dividends"], out["Stock Splits"] = 0.0, 0.0
    return out


def flat_past(n=30, price=100.0):
    # True range 2 every session: ATR 2, so the compiled buffer is 0.5 and the chase cap level + 2.
    return frame([(price, price + 1, price - 1, price)] * n, start="2025-11-01")


def branch(level=101.0, limit=101.0, stop=97.0, target=110.0, valid=("2026-01-01", "2026-01-07"), tif="DAY", size=0.03):
    cond = {"price": {"close_above": level},
            "schedule": {"valid_from": valid[0], "valid_to": valid[1], "session_constraint": "MARKET_HOURS"}, "event_conditions": []}
    return {"branch_id": "b", "conditions": cond, "action_template": {
        "action": "BUY", "order_type": "LIMIT", "time_in_force": tif, "limit_price": limit, "stop_loss": stop,
        "take_profit": target, "position_size_pct": size}}


def run(rows, b=None, mech="legacy", max_hold=10, cost_bps=0.0, notional=100_000.0, immediate=False):
    rules = ap.mechanics_rules(mech, max_hold=max_hold, cost_bps=cost_bps)
    return ap.replay_plan(b or branch(), flat_past(), frame(rows), rules, immediate=immediate, notional=notional)


TRIGGER = (100, 102.5, 99.5, 102)  # 2026-01-01: close 102 above the 101 level
FILL = (100.5, 101, 100, 100.5)  # 2026-01-02: opens below the 101 limit, fills at the open
QUIET = (100.5, 101.5, 100, 100.8)
TAIL = [QUIET] * 12


def test_stop_hit():
    out = run([TRIGGER, FILL, (100, 100.5, 96, 97.5), *TAIL])
    assert out["status"] == "closed" and out["exit_reason"] == "stop"
    assert out["fill_date"] == "2026-01-02" and out["fill_price"] == 100.5 and out["exit_price"] == 97.0
    assert out["net_return"] == pytest.approx(97 / 100.5 - 1)
    assert out["mae"] == pytest.approx(97 / 100.5 - 1)  # the exit bar is cut at the stop
    assert out["pnl"] == pytest.approx(100_000 * 0.03 * (97 / 100.5 - 1))


def test_target_hit_and_costs():
    out = run([TRIGGER, FILL, (101, 111, 100.5, 108), *TAIL], cost_bps=5.0)
    assert out["exit_reason"] == "target" and out["exit_price"] == 110.0 and out["sessions_held"] == 2
    assert out["gross_return"] == pytest.approx(110 / 100.5 - 1)
    assert out["net_return"] == pytest.approx(110 / 100.5 - 1 - 0.001)
    assert out["mfe"] == pytest.approx(110 / 100.5 - 1)


def test_stop_and_target_same_day_is_pessimistic():
    out = run([TRIGGER, FILL, (101, 111, 96, 100), *TAIL])
    assert out["exit_reason"] == "stop" and out["exit_price"] == 97.0 and out["ambiguous"]
    rules = ap.mechanics_rules("legacy", cost_bps=0.0, optimistic=True)
    best = ap.replay_plan(branch(), flat_past(), frame([TRIGGER, FILL, (101, 111, 96, 100), *TAIL]), rules)
    assert best["exit_reason"] == "target" and best["exit_price"] == 110.0


def test_no_trigger():
    out = run([QUIET] * 15)
    assert not out["triggered"] and out["status"] == "no_trade" and out["no_fill_reason"] == "no_trigger" and out["pnl"] is None


def test_no_trigger_with_window_past_the_data_is_open():
    out = run([QUIET] * 3, b=branch(valid=("2026-01-01", "2026-01-30")))
    assert out["status"] == "open" and out["no_fill_reason"] == "trigger_pending"


def test_trigger_without_fill_legacy_but_compiled_fills():
    # Close 102 triggers; the next session opens 103 and never trades down to the 101 limit.
    rows = [TRIGGER, (103, 104, 102.5, 103.5), *TAIL]
    legacy = run(rows)
    assert legacy["triggered"] and legacy["fill_date"] is None and legacy["no_fill_reason"] == "limit_not_reached"
    compiled = run(rows, mech="compiled")
    # Compiled: limit = trigger close 102 + 0.25 * ATR 2 = 102.5, reached by the low.
    assert compiled["fill_date"] == "2026-01-02" and compiled["fill_price"] == pytest.approx(102.5)
    assert compiled["order_limit"] == pytest.approx(102.5)


def test_compiled_time_exit_holds_through_the_target():
    rows = [TRIGGER, FILL, (101, 111, 100.5, 108), (108, 109, 107, 108.5), (108.5, 109, 108, 109), *TAIL]
    out = run(rows, mech="compiled", max_hold=3)
    assert out["exit_reason"] == "time" and out["sessions_held"] == 3
    assert out["exit_date"] == "2026-01-06" and out["exit_price"] == 108.5
    assert run(rows, max_hold=3)["exit_reason"] == "target"  # legacy keeps the full-size target


def test_open_position_is_marked_to_market():
    out = run([TRIGGER, FILL, (100.5, 104, 100.5, 103)], max_hold=10)
    assert out["status"] == "open" and out["exit_reason"] == "data_end"
    assert out["exit_price"] == 103 and out["net_return"] == pytest.approx(103 / 100.5 - 1)
    s = ap.summarize([{**out, "mechanics": "legacy", "run_set": "x"}])
    assert s["open_positions"] == 1 and s["closed"] == 0 and s["return_per_trigger"] is None
    assert s["pnl_open_mtm"] == pytest.approx(out["pnl"]) and s["pnl_closed"] == 0


def test_volume_gate_sensitivity():
    b = branch()
    b["conditions"]["volume"] = {"volume_ratio_min": 1.5}  # constant volume: ratio 1.0 never passes
    rows = [TRIGGER, FILL, *TAIL]
    assert not run(rows, b=b)["triggered"]
    assert run(rows, b=b, mech="legacy_novol")["fill_date"] == "2026-01-02"


def test_summary_counts_unfilled_triggers_as_zero():
    filled = {**run([TRIGGER, FILL, (101, 111, 100.5, 108), *TAIL]), "mechanics": "legacy", "run_set": "a"}
    missed = {**run([TRIGGER, (103, 104, 102.5, 103.5), *TAIL]), "mechanics": "legacy", "run_set": "a"}
    s = ap.summarize([filled, missed])
    assert s["triggers"] == 2 and s["fills"] == 1 and s["fill_rate"] == 0.5 and s["win_rate"] == 1.0
    assert s["return_per_trigger"] == pytest.approx(filled["net_return"] / 2)
    assert s["pnl_total"] == pytest.approx(filled["pnl"])


def _v1_result(decision):
    return {"status": "ok", "run_id": "legacy/T/2026-01-01/r1", "arm": "legacy", "ticker": "T", "date": "2025-12-12",
            "outputs": {"decision": decision, "time_horizon": "1-2 weeks"}}


def test_v1_decision_and_compiled_falls_back_to_as_written(monkeypatch):
    past = flat_past()
    future = frame([(100.5, 101, 100, 100.5), (100.5, 106.5, 100, 106), *TAIL], start="2025-12-15")
    history = pd.concat([past[past.index <= "2025-12-12"], future])
    monkeypatch.setattr(pit, "load_history", lambda store, symbol: history)
    monkeypatch.setattr(pit, "as_of_basis", lambda frame_, as_of: frame_)
    decision = {"decision_version": "v1", "action": "BUY", "order_type": "MARKET", "time_in_force": "DAY",
                "stop_loss": 97.0, "take_profit": 106.0, "position_size_pct": 5, "time_horizon": "1-2 weeks"}
    rows = ap.replay_result(None, _v1_result(decision), ["legacy", "compiled"], run_set="s", notional=50_000.0, cost_bps=5.0)
    assert [r["mechanics"] for r in rows] == ["legacy", "compiled"]
    assert [r["mechanics_applied"] for r in rows] == ["legacy", "legacy"]
    legacy = rows[0]
    assert legacy["branch_id"] == "v1_buy" and legacy["immediate"] and legacy["max_hold"] == 10
    assert legacy["fill_date"] == "2025-12-15" and legacy["fill_price"] == 100.5 and legacy["exit_reason"] == "target"
    ref = scoring.simulate_long(decision, history[history.index > "2025-12-12"].iloc[:10], cost_bps=5.0)
    assert legacy["net_return"] == pytest.approx(ref["return"])
    assert legacy["size"] == 0.05 and legacy["pnl"] == pytest.approx(50_000 * 0.05 * ref["return"])
    assert rows[1]["net_return"] == pytest.approx(legacy["net_return"])
    hold = ap.replay_result(None, _v1_result({**decision, "action": "HOLD"}), ["legacy"])
    assert hold == []


def test_write_outputs(tmp_path):
    rows = [{"run_set": "a", "run_id": "r", "arm": "x", "symbol": "T", "decision_date": "2025-12-31", "decision_version": "v2",
             "mechanics": m, "mechanics_applied": m, "immediate": False, "max_hold": 10, "cost_bps": 0.0,
             **run([TRIGGER, FILL, (101, 111, 100.5, 108), *TAIL], mech=m)} for m in ("legacy", "compiled")]
    paths = ap.write_outputs(rows, ["legacy", "compiled"], tmp_path, notional=100_000.0, cost_bps=0.0, title="t")
    trades = pd.read_csv(paths["trades"])
    assert len(trades) == 2 and set(trades["exit_reason"]) == {"target", "time"}
    text = paths["report"].read_text(encoding="utf-8")
    assert "not investment advice" in text and "| legacy | all |" in text and "| compiled | all |" in text
    assert len(pd.read_csv(paths["summary"])) == 2


def test_unknown_mechanics_rejected():
    with pytest.raises(ValueError):
        ap.mechanics_rules("next_open")


def test_horizon_prefers_the_label_upper_bound():
    assert ap.horizon_sessions({"outputs": {"time_horizon": "1-2 weeks", "horizon_trading_days": 8}}) == 10
    assert ap.horizon_sessions({"outputs": {"horizon_trading_days": 8}}) == 8
    assert ap.horizon_sessions({"outputs": {}}) == ap.DEFAULT_MAX_HOLD
