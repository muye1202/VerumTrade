import pandas as pd
import pytest

from verumtrade.backtest import compare as cmp
from verumtrade.backtest import scoring as sc

from .conftest import AS_OF, SYMBOL


def mk(*rows):
    """rows of (open, high, low, close)"""
    days = [f"2026-04-{i + 1:02d}" for i in range(len(rows))]
    frame = pd.DataFrame(rows, columns=["Open", "High", "Low", "Close"], index=days)
    frame["Volume"], frame["Dividends"], frame["Stock Splits"] = 1000.0, 0.0, 0.0
    return frame


def buy(**kw):
    return {"action": "BUY", "order_type": "MARKET", "time_in_force": "DAY", "stop_loss": 90, "take_profit": 120, **kw}


def sim(order, frame, **kw):
    return sc.simulate_long(order, frame, cost_bps=0, **kw)


def test_market_order_fills_at_open_and_exits_at_horizon():
    out = sim(buy(), mk((100, 105, 99, 101), (101, 110, 100, 108)))
    assert out["entry_price"] == 100 and out["exit_kind"] == "horizon" and out["return"] == pytest.approx(0.08)
    assert out["mae"] == pytest.approx(-0.01) and out["mfe"] == pytest.approx(0.10)


def test_costs_and_dividends():
    frame = mk((100, 101, 99, 100), (100, 101, 99, 100))
    frame.loc["2026-04-02", "Dividends"] = 2.0
    out = sc.simulate_long(buy(), frame, cost_bps=5)
    assert out["return"] == pytest.approx(0.02 - 0.001)


def test_same_bar_stop_and_target_is_ambiguous_and_pessimistic():
    frame = mk((100, 125, 85, 110))
    worst, best = sim(buy(), frame), sim(buy(), frame, optimistic=True)
    assert worst["exit_kind"] == "stop" and worst["exit_price"] == 90 and worst["ambiguous"]
    assert best["exit_kind"] == "target" and best["exit_price"] == 120 and best["ambiguous"]


def test_gap_exits_fill_at_the_open():
    assert sim(buy(), mk((100, 101, 99, 100), (80, 85, 79, 84)))["exit_price"] == 80
    assert sim(buy(), mk((100, 101, 99, 100), (130, 131, 125, 126)))["exit_price"] == 130


def test_entry_gapping_through_its_own_stop_never_profits():
    out = sim(buy(), mk((85, 95, 84, 94)))
    assert out["exit_kind"] == "stop_at_entry" and out["return"] == 0.0 and out["stop_hit"]


def test_limit_day_order_expires_and_gtc_persists():
    frame = mk((105, 106, 104, 105), (104, 105, 99, 103))
    order = buy(order_type="LIMIT", limit_price=100)
    assert not sim(order, frame)["entered"]
    assert sim({**order, "time_in_force": "GTC"}, frame)["entry_price"] == 100


def test_limit_fill_does_not_claim_an_earlier_high():
    frame = mk((110, 125, 99, 101), (101, 102, 100, 101))
    order = buy(order_type="LIMIT", limit_price=100)
    worst = sim(order, frame)
    assert worst["exit_kind"] == "horizon" and worst["ambiguous"]
    assert sim(order, frame, optimistic=True)["exit_kind"] == "target"


def test_limit_fill_with_low_below_stop_is_certain_stop():
    out = sim(buy(order_type="LIMIT", limit_price=100), mk((105, 106, 85, 95)))
    assert out["exit_kind"] == "stop" and not out["ambiguous"]


def test_stop_and_stop_limit_entries():
    frame = mk((100, 106, 99, 104), (104, 110, 103, 109))
    assert sim(buy(order_type="STOP", stop_price=105), frame)["entry_price"] == 105
    assert not sim(buy(order_type="STOP", stop_price=107), frame)["entered"]
    assert sim(buy(order_type="STOP_LIMIT", stop_price=105, limit_price=106), frame)["entry_price"] == 105
    uncertain = sim(buy(order_type="STOP_LIMIT", stop_price=105, limit_price=103), frame)
    assert uncertain["entry_price"] == 103 and uncertain["ambiguous"]
    assert "unevaluable" in sim(buy(order_type="TRAILING_STOP"), frame)


def v2(**price):
    return {
        "decision_version": "v2", "action": "HOLD", "plan_mode": "conditional", "default_action": None, "immediate_branch_id": None,
        "execution_plan": [{"branch_id": "b", "conditions": {"price": price}, "action_template": buy()}],
    }


PAST = mk(*[(100, 101, 99, 100)] * 25)


def test_conditional_plan_enters_the_session_after_the_trigger_close():
    frame = mk((100, 101, 99, 100), (100, 106, 100, 105), (106, 108, 105, 107))
    out = sc.position_outcome(v2(close_above=104), PAST, frame)
    assert out["triggered"] and out["trigger_date"] == "2026-04-02" and out["entry_date"] == "2026-04-03" and out["entry_price"] == 106
    assert sc.position_outcome(v2(close_above=200), PAST, frame)["reason"] == "no buy branch triggered"
    late = sc.position_outcome(v2(close_above=106.5), PAST, frame)
    assert late["triggered"] and not late["entered"]


def test_volume_and_unconfirmed_event_conditions():
    frame = mk((100, 101, 99, 105), (105, 108, 105, 107))
    decision = v2(close_above=104)
    decision["execution_plan"][0]["conditions"]["volume"] = {"volume_ratio_min": 1.5}
    assert not sc.position_outcome(decision, PAST, frame)["entered"]
    frame.loc["2026-04-01", "Volume"] = 2000.0
    assert sc.position_outcome(decision, PAST, frame)["entered"]
    decision["execution_plan"][0]["conditions"]["event_conditions"] = [{"event_key": "x", "requires_confirmation": True}]
    assert not sc.position_outcome(decision, PAST, frame)["entered"]
    assert sc.position_outcome(decision, PAST, frame, assume_events=True)["entered"]


def test_hold_and_sell_take_no_long_position():
    for action in ("HOLD", "SELL"):
        out = sc.position_outcome({"decision_version": "v1", "action": action}, PAST, mk((100, 130, 90, 120)))
        assert not out["entered"] and out["return"] == 0.0


def test_stance_labels():
    assert sc.stance({"decision": {"action": "BUY"}}) == "BUY_NOW"
    assert sc.stance({"decision": v2(close_above=1)}) == "BUY_IF_TRIGGERED"
    assert sc.stance({"decision": {"action": "HOLD"}}) == "HOLD"
    assert sc.stance({"decision": {"action": "BUY"}, "decision_error": "bad"}) == "NONE"
    assert sc.stance({}) == "NONE"


def test_scenario_scoring():
    def s(low, high, p):
        return {"price_reaction": {"basis": "assumption", "low_pct": low, "high_pct": high}, "probability": {"value": p}}

    out = sc.score_scenarios([s(-0.1, 0.0, 0.4), s(0.0, 0.1, 0.6)], {}, 0.05)
    assert out["span_contains"] and out["implied_p_up"] == pytest.approx(0.6) and out["proxy_brier"] == pytest.approx(0.16)
    assert out["probability_on_containing_intervals"] == pytest.approx(0.6)
    none = sc.score_scenarios([s(-0.1, 0.0, None), s(0.0, 0.1, 0.6)], {}, 0.5)
    assert not none["probabilities_complete"] and "proxy_brier" not in none and not none["span_contains"]
    quant = [{"price_reaction": {"basis": "historical_distribution", "low": "p25", "high": "p75"}}, {"price_reaction": {}}]
    assert sc.score_scenarios(quant, {"p25": -0.02, "p75": 0.03}, 0.0)["with_interval"] == 1


def result(arm, rep=1, decision=None, status="ok", ticker=SYMBOL, day=AS_OF):
    return {
        "run_id": "x", "arm": arm, "ticker": ticker, "date": day, "repeat": rep, "status": status, "leakage": "may_leak",
        "usage": {"calls": 3}, "data_access": {"counts": {"miss": 2}},
        "outputs": {"decision": decision or {"decision_version": "v1", "action": "HOLD"}, "thesis": {}, "contract_errors": {"a": 1}},
    }


def test_score_run_uses_as_of_share_basis_across_a_later_split(store):
    row = sc.score_run(store, result("current", decision={"decision_version": "v1", **buy(stop_loss=None, take_profit=None)}))
    h10 = row["horizons"]["10"]
    assert h10["as_of_close"] > 100 and h10["position"]["entry_price"] > 100  # 8x the stored price
    assert h10["strategy_return"] == pytest.approx(h10["buy_hold_net"])
    # A window that spans the split itself must be continuous.
    crossing = sc.market_context(store, SYMBOL, "2026-05-13", 10)
    assert abs(crossing["return_from_close"]) < 0.1


def test_failed_runs_stay_in_the_results(store):
    row = sc.score_run(store, result("current", status="failed"))
    assert row["stance"] == "NONE" and row["horizons"]["10"]["strategy_return"] is None and row["process"]["misses"] == 2


def test_unelapsed_horizon_is_an_error_not_a_partial_score(store):
    with pytest.raises(ValueError, match="later sessions"):
        sc.market_context(store, SYMBOL, "2026-06-29", 10)


def test_baselines(store):
    row = sc.baselines(store, [SYMBOL], [AS_OF])[0]
    assert row["always_hold"] == 0.0 and row["buy_and_hold"] != 0.0


# --- comparison -----------------------------------------------------------


def row(arm, ticker, day, value, rep=1, leakage="may_leak", stance="HOLD"):
    return {"arm": arm, "ticker": ticker, "date": day, "repeat": rep, "leakage": leakage, "stance": stance, "status": "ok", "process": {"v": value, "misses": 0, "blocked": 0}, "horizons": {}}


def metric(r):
    return r["process"]["v"]


def test_paired_difference_averages_repeats_and_reports_noise():
    rows = []
    for day in ("d1", "d2", "d3"):
        rows += [row("A", "T", day, 1.0, 1), row("A", "T", day, 3.0, 2), row("B", "T", day, 2.5, 1), row("B", "T", day, 2.5, 2)]
    out = cmp.paired(rows, "A", "B", metric)
    assert out["cells"] == 3 and out["mean_diff"] == pytest.approx(0.5) and out["repeat_noise_sd"] == pytest.approx(1.0)
    assert "too few" in out["reading"] and "within model noise" in out["reading"]


def test_unpaired_cells_are_excluded_and_counted():
    out = cmp.paired([row("A", "T", "d1", 1), row("B", "T", "d1", 2), row("A", "T", "d2", 9)], "A", "B", metric)
    assert out["cells"] == 1 and out["cells_only_a"] == 1 and out["interval_90"] is None and out["sign_flip_p"] is None
    assert cmp.paired([row("A", "T", "d1", 1)], "A", "B", metric)["cells"] == 0


def test_dates_are_the_cluster_so_many_tickers_on_one_date_add_no_certainty():
    rows = [r for t in range(50) for r in (row("A", f"T{t}", "d1", 0), row("B", f"T{t}", "d1", 1))]
    out = cmp.paired(rows, "A", "B", metric)
    assert out["cells"] == 50 and out["interval_90"] is None and "too few" in out["reading"]


def test_sign_flip_floor_with_four_dates():
    diffs = {("T", f"d{i}"): 1.0 for i in range(4)}
    assert cmp.sign_flip_p(diffs) == pytest.approx(2 / 16)


def test_compare_report_separates_clean_dates_and_renders(store):
    rows = [sc.score_run(store, result(arm, rep)) for arm in ("a", "b") for rep in (1, 2)]
    rep = cmp.compare(rows, "a", "b", horizon=10, baseline_rows=sc.baselines(store, [SYMBOL], [AS_OF]))
    assert rep["subsets"]["clean_dates_only"]["strategy_return"]["cells"] == 0
    assert rep["arms"]["a"]["repeat_agreement"]["agreement"] == 1.0 and rep["arms"]["a"]["cache_misses"] == 4
    text = cmp.to_markdown(rep)
    assert "not investment advice" in text and "Buy and hold" in text
