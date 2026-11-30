import pandas as pd
import pytest

from verumtrade.backtest import plans as pl


def frame(rows, start="2026-01-01", volume=1000.0):
    """rows of (open, high, low, close[, volume]); business days from ``start``."""
    days = [d.date().isoformat() for d in pd.bdate_range(start, periods=len(rows))]
    data = [(*r[:4], r[4] if len(r) > 4 else volume) for r in rows]
    out = pd.DataFrame(data, columns=["Open", "High", "Low", "Close", "Volume"], index=days)
    out["Dividends"], out["Stock Splits"] = 0.0, 0.0
    return out


def flat_past(n=30, price=100.0):
    return frame([(price, price + 1, price - 1, price)] * n, start="2025-11-01")


def branch(level=101.0, limit=101.0, stop=97.0, target=109.0, vol=None, events=(), valid=("2026-01-01", "2026-01-14")):
    cond = {"price": {"close_above": level}, "schedule": {"valid_from": valid[0], "valid_to": valid[1], "session_constraint": "MARKET_HOURS"},
            "event_conditions": [{"event_key": e, "requires_confirmation": True, "expected_value": "true"} for e in events]}
    if vol:
        cond["volume"] = {"volume_ratio_min": vol}
    return {"branch_id": "b", "conditions": cond, "action_template": {
        "action": "BUY", "order_type": "LIMIT", "time_in_force": "DAY", "limit_price": limit, "stop_loss": stop,
        "take_profit": target, "position_size_pct": 0.03}}


def rules(**kw):
    return pl.Rules("t", cost_bps=0, **kw)


# A breakout close at 103, then a gap up that never returns to the 101 limit, then a drift to 108.
GAP_UP = [(100, 101, 99, 100), (100, 103.5, 99.5, 103), (104, 106, 103.5, 105), (105, 108, 104, 107), (107, 110, 106, 108)]


def test_close_above_then_limit_at_level_misses_a_gap_up():
    out = pl.branch_outcome(branch(), flat_past(), frame(GAP_UP), rules())
    assert out["stage"] == "not_filled" and out["trigger_date"] == "2026-01-02" and out["next_low"] == 103.5


def test_marketable_and_next_open_entries_fill_the_same_trigger():
    m = pl.branch_outcome(branch(), flat_past(), frame(GAP_UP), rules(entry="marketable"))
    n = pl.branch_outcome(branch(), flat_past(), frame(GAP_UP), rules(entry="next_open"))
    assert m["stage"] == n["stage"] == "filled"
    # ATR is 2, so the marketable limit is 103 + 0.5: below the 104 open, filled when the low touches it.
    assert n["entry_price"] == 104 and m["entry_price"] == pytest.approx(103.5) and m["order_limit"] == pytest.approx(103.5)
    assert n["exit_kind"] == "target" and n["return"] == pytest.approx(109 / 104 - 1)


def test_volume_gate_blocks_and_no_volume_gate_triggers():
    quiet = frame([(r[0], r[1], r[2], r[3], 900.0) for r in GAP_UP])
    b = branch(vol=1.5, limit=110)
    assert pl.branch_outcome(b, flat_past(), quiet, rules())["stage"] == "no_trigger"
    assert pl.branch_outcome(b, flat_past(), quiet, rules(volume_gate=False))["stage"] == "filled"


def test_unconfirmed_events_block_only_in_as_written():
    b = branch(events=("tender_offer_non_adverse",), limit=110)
    written = pl.branch_outcome(b, flat_past(), frame(GAP_UP), rules(events_assumed=False))
    assert written["stage"] == "no_trigger" and written["blocked_by"] == "events"
    assert pl.branch_outcome(b, flat_past(), frame(GAP_UP), rules())["stage"] == "filled"


def test_window_extension_reaches_a_late_trigger():
    late = [(100, 101, 99, 100)] * 4 + [(100, 103, 99.5, 102.5), (102.5, 104, 100.5, 103)]
    b = branch(valid=("2026-01-01", "2026-01-02"), limit=110)
    assert pl.branch_outcome(b, flat_past(), frame(late), rules())["stage"] == "no_trigger"
    assert pl.branch_outcome(b, flat_past(), frame(late), rules(extra_window=5))["trigger_date"] == "2026-01-07"


def test_stop_exit_and_r_multiple():
    down = [(100, 101, 99, 100), (100, 102, 99.5, 101.5), (101, 101.2, 96, 96.5)]
    out = pl.branch_outcome(branch(limit=101.0), flat_past(), frame(down), rules())
    assert out["exit_kind"] == "stop" and out["return"] == pytest.approx(97 / 101 - 1)
    assert out["r_multiple"] == pytest.approx(-1.0)


def test_atr_bracket_replaces_levels():
    out = pl.branch_outcome(branch(), flat_past(), frame(GAP_UP), rules(entry="next_open", exits="atr"))
    assert out["order_stop"] == pytest.approx(103 - 1.5 * out["atr"]) and out["order_target"] == pytest.approx(103 + 3 * out["atr"])


def test_immediate_branch_enters_at_the_first_open_and_sell_is_not_long():
    imm = pl.branch_outcome({"branch_id": "now", "conditions": {}, "action_template": {"action": "BUY", "order_type": "MARKET"}},
                            flat_past(), frame(GAP_UP), rules(), immediate=True)
    assert imm["stage"] == "filled" and imm["entry_price"] == 100
    sell = branch()
    sell["action_template"]["action"] = "SELL"
    assert pl.branch_outcome(sell, flat_past(), frame(GAP_UP), rules())["stage"] == "not_long"


def test_plan_branches_includes_default_buy():
    decision = {"decision_version": "v2", "execution_plan": [branch()], "default_action": {"action": "BUY", "order_type": "MARKET"}}
    pairs = pl.plan_branches(decision)
    assert [b["branch_id"] for b, _ in pairs] == ["b", "default_action"] and [i for _, i in pairs] == [False, True]


def test_template_scan_uses_only_past_data_for_levels():
    rows = [(100 + i * 0.1, 101 + i * 0.1, 99 + i * 0.1, 100 + i * 0.1) for i in range(150)]
    f = frame(rows, start="2025-01-01")
    out = pl.scan_frame(f, "X", [pl.TEMPLATES["breakout_20d_high"]], [pl.VARIANTS["events_assumed"], pl.VARIANTS["next_open_entry"]], step=10)
    assert out and {r["variant"] for r in out} == {"always_in", "events_assumed", "next_open_entry"}
    first = out[0]
    assert first["variant"] == "always_in" and first["return"] == pytest.approx(
        float(f["Close"].iloc[list(f.index).index(first["date"]) + 10]) / float(f["Open"].iloc[list(f.index).index(first["date"]) + 1]) - 1 - 0.001)
    i = list(f.index).index(out[0]["date"])
    b = pl.template_branch(f.iloc[i - 59 : i + 1], f.index[i + 1 : i + 30], pl.TEMPLATES["breakout_20d_high"])
    assert b["conditions"]["price"]["close_above"] == pytest.approx(float(f["High"].iloc[i - 19 : i + 1].max()))


def test_summary_counts_the_funnel():
    rows = [{"stage": "no_trigger"}, {"stage": "not_filled"},
            {"stage": "filled", "return": 0.02, "hold_benchmark": 0.01, "exit_kind": "target", "r_multiple": 1.0},
            {"stage": "filled", "return": -0.01, "hold_benchmark": 0.0, "exit_kind": "stop", "r_multiple": -1.0}, {"stage": "not_long"}]
    s = pl.summarize(rows)
    assert (s["branches"], s["triggered"], s["filled"]) == (4, 3, 2)
    assert s["win_rate"] == 0.5 and s["mean_return"] == pytest.approx(0.005) and s["mean_edge_vs_hold"] == pytest.approx(0.0)
