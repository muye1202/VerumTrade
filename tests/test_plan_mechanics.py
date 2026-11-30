import json
from types import SimpleNamespace

import pytest

from verumtrade.agents.journal.evaluation.decision_plan_evaluator import evaluate_decision_plan
from verumtrade.graph import plan_mechanics as pm
from verumtrade.graph.decision_schema import validate_structured_decision

COMPILED = {"execution": {"plan_mechanics": "compiled"}}


def branch(level=100.0, limit=100.0, order_type="LIMIT", stop=95.0, target=110.0, **template):
    return {
        "branch_id": "breakout",
        "priority": 1,
        "conditions": {"price": {"close_above": level},
                       "schedule": {"valid_from": "2026-01-05", "valid_to": "2026-01-16", "session_constraint": "MARKET_HOURS"}},
        "event_conditions": [],
        "action_template": {"action": "BUY", "order_type": order_type, "time_in_force": "DAY", "limit_price": limit,
                            "stop_loss": stop, "take_profit": target, "position_size_pct": 0.05, **template},
    }


def decision(*branches):
    return {"decision_version": "v2", "ticker": "MU", "plan_mode": "conditional", "execution_intent": "wait_for_trigger",
            "execution_plan": list(branches), "default_action": None}


# --- schema ---------------------------------------------------------------


def test_plans_without_mechanics_validate_unchanged():
    parsed, err = validate_structured_decision(decision(branch()), expected_ticker="MU")
    assert err is None
    template = parsed["execution_plan"][0]["action_template"]
    assert "entry" not in template and "exit" not in template


def test_compiled_plan_round_trips_through_validation():
    compiled = pm.compile_plan_mechanics(decision(branch()), atr=4.0, horizon_sessions=10, config=COMPILED)
    parsed, err = validate_structured_decision(compiled, expected_ticker="MU")
    assert err is None
    template = parsed["execution_plan"][0]["action_template"]
    assert template["entry"]["style"] == "breakout" and template["entry"]["max_chase_price"] == 104.0
    assert template["exit"] == {"max_hold_sessions": 10, "take_profit_fraction": 0.0, "trail": None}
    assert parsed["execution_plan"][0]["conditions"]["price"]["close_below"] == 104.0


@pytest.mark.parametrize("field, value, message", [
    ("entry", {"style": "chase"}, "entry.style"),
    ("entry", {"style": "breakout", "max_attempts": 9}, "max_attempts"),
    ("entry", {"style": "breakout", "trigger_level": 100, "max_chase_price": 99}, "max_chase_price"),
    ("exit", {"take_profit_fraction": 1.5}, "take_profit_fraction"),
    ("exit", {"max_hold_sessions": 0}, "max_hold_sessions"),
    ("exit", {"trail": {"basis": "intraday", "atr_mult": 3, "atr_ref": 2}}, "trail.basis"),
    ("exit", {"trail": {"basis": "close", "atr_mult": 9, "atr_ref": 2}}, "atr_mult"),
])
def test_invalid_mechanics_are_rejected(field, value, message):
    parsed, err = validate_structured_decision(decision(branch(**{field: value})), expected_ticker="MU")
    assert parsed is None and message in err


# --- decision-time compiler -----------------------------------------------


def test_legacy_mode_is_a_no_op():
    plan = decision(branch())
    assert pm.compile_plan_mechanics(plan, atr=4.0, horizon_sessions=10, config={}) is plan
    assert pm.prompt_rule({}) == ""
    assert "deterministic compiler" in pm.prompt_rule(COMPILED)


def test_env_flag_selects_compiled(monkeypatch):
    monkeypatch.setenv("VERUMTRADE_PLAN_MECHANICS", "compiled")
    assert pm.mechanics_config({})["plan_mechanics"] == "compiled"
    monkeypatch.setenv("VERUMTRADE_PLAN_MECHANICS", "sideways")
    with pytest.raises(ValueError):
        pm.mechanics_config({})


@pytest.mark.parametrize("limit, order_type, style", [
    (100.0, "LIMIT", "breakout"), (100.5, "LIMIT", "breakout"), (99.9, "LIMIT", "breakout"),
    (98.0, "LIMIT", "pullback"), (None, "MARKET", "breakout"),
])
def test_style_classification(limit, order_type, style):
    assert pm.classify_style(branch(limit=limit, order_type=order_type)) == style


def test_explicit_style_wins_and_no_trigger_is_immediate():
    assert pm.classify_style(branch(limit=98.0, entry={"style": "breakout"})) == "breakout"
    b = branch()
    b["conditions"] = {}
    assert pm.classify_style(b) == "immediate"


def test_compile_is_idempotent_and_keeps_written_fields():
    once = pm.compile_plan_mechanics(decision(branch()), atr=4.0, horizon_sessions=10, config=COMPILED)
    twice = pm.compile_plan_mechanics(once, atr=8.0, horizon_sessions=20, config=COMPILED)
    assert once["execution_plan"] == twice["execution_plan"]
    template = once["execution_plan"][0]["action_template"]
    assert template["limit_price"] == 100.0 and template["stop_loss"] == 95.0 and template["take_profit"] == 110.0
    assert template["entry"]["buffer"] == 1.0 and template["mechanics"]["version"] == pm.MECHANICS_VERSION


def test_pullback_rests_for_the_window_and_gets_no_cap():
    out, notes = pm.compile_branch(branch(limit=97.0), atr=4.0, horizon_sessions=10)
    assert out["action_template"]["time_in_force"] == "GTC" and out["action_template"]["entry"]["max_chase_price"] is None
    assert "close_below" not in out["conditions"]["price"] and "pullback" in notes[0]


def test_no_atr_falls_back_to_percent_buffer_and_cap():
    out, notes = pm.compile_branch(branch(), atr=None, horizon_sessions=10)
    entry = out["action_template"]["entry"]
    assert entry["buffer"] == 0.25 and entry["max_chase_price"] == 102.0 and "no ATR" in notes[0]


def test_trail_is_stamped_only_with_an_atr():
    cfg = pm.mechanics_config({"execution": {"plan_mechanics": "compiled", "exit": {"trail_atr_mult": 3.0}}})
    with_atr, _ = pm.compile_branch(branch(), atr=4.0, horizon_sessions=10, cfg=cfg)
    without, _ = pm.compile_branch(branch(), atr=None, horizon_sessions=10, cfg=cfg)
    assert with_atr["action_template"]["exit"]["trail"] == {"basis": "close", "atr_mult": 3.0, "atr_ref": 4.0}
    assert without["action_template"]["exit"]["trail"] is None


def test_sell_and_v1_are_untouched():
    sell = branch()
    sell["action_template"]["action"] = "SELL"
    out = pm.compile_plan_mechanics(decision(sell), atr=4.0, horizon_sessions=10, config=COMPILED)
    assert "entry" not in out["execution_plan"][0]["action_template"]
    v1 = {"decision_version": "v1", "action": "BUY"}
    assert pm.compile_plan_mechanics(v1, atr=4.0, horizon_sessions=10, config=COMPILED) is v1


def test_apply_to_final_state_reads_atr_and_horizon():
    state = {"price_context": {"atr_14": 4.0}, "time_horizon": "2-4 weeks"}
    out = pm.apply_to_final_state(decision(branch()), state, COMPILED)
    assert out["plan_mechanics"]["horizon_sessions"] == 20
    assert out["execution_plan"][0]["action_template"]["exit"]["max_hold_sessions"] == 20


# --- trigger-time order ---------------------------------------------------


def test_entry_order_is_a_marketable_limit_and_respects_the_cap():
    compiled, _ = pm.compile_branch(branch(), atr=4.0, horizon_sessions=10)
    template = compiled["action_template"]
    order, why = pm.compile_entry_order(template, 102.0)
    assert why == "marketable_limit" and order["order_type"] == "LIMIT" and order["limit_price"] == 103.0
    assert order["time_in_force"] == "DAY"
    assert pm.compile_entry_order(template, 104.5) == (None, "chase_exceeded")


def test_legacy_templates_pass_through_the_trigger_compiler():
    template = branch()["action_template"]
    assert pm.compile_entry_order(template, 102.0) == (template, "legacy")


def test_evaluator_honours_the_compiled_chase_cap():
    compiled = pm.compile_plan_mechanics(decision(branch()), atr=4.0, horizon_sessions=10, config=COMPILED)
    thesis = SimpleNamespace(decision_plan_json=json.dumps(compiled))

    def fires(price):
        snap = SimpleNamespace(current_price=price, timestamp="2026-01-06T16:00:00")
        return evaluate_decision_plan(thesis=thesis, snapshot=snap, market_session="market_hours") is not None

    assert not fires(99.0) and fires(101.0) and fires(104.0) and not fires(104.5)


# --- ATR ------------------------------------------------------------------


def test_atr_from_csv_uses_true_range_and_the_end_date():
    lines = ["Date,Open,High,Low,Close,Volume"] + [f"2026-01-{d:02d},10,11,9,10,1" for d in range(1, 21)]
    lines.append("2026-01-21,10,30,9,29,1")
    text = "\n".join(lines)
    assert pm.atr_from_csv(text, end="2026-01-20") == pytest.approx(2.0)
    assert pm.atr_from_csv(text) == pytest.approx((13 * 2 + 21) / 14)
    assert pm.atr_from_csv("Date,Close\n2026-01-01,10") is None
