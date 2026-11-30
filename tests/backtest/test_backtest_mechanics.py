import random

import pandas as pd
import pytest

from verumtrade.backtest import exits, mechanics_report as mr, minutes as mn, plans as pl, scoring
from verumtrade.backtest.store import FrozenStore


def frame(rows, start="2026-01-01", volume=1000.0):
    days = [d.date().isoformat() for d in pd.bdate_range(start, periods=len(rows))]
    out = pd.DataFrame([(*r[:4], volume) for r in rows], columns=["Open", "High", "Low", "Close", "Volume"], index=days)
    out["Dividends"], out["Stock Splits"] = 0.0, 0.0
    return out


def flat_past(n=30, price=100.0):
    return frame([(price, price + 1, price - 1, price)] * n, start="2025-11-01")


def order(**kw):
    return {"order_type": "MARKET", "time_in_force": "DAY", "stop_loss": 95.0, "take_profit": 110.0, **kw}


# --- exits engine ---------------------------------------------------------


def test_e0_matches_simulate_long_on_random_paths():
    rng = random.Random(3)
    for _ in range(400):
        rows, p = [], 100.0
        for _ in range(12):
            o = p * (1 + rng.gauss(0, 0.01))
            c = o * (1 + rng.gauss(0, 0.015))
            rows.append((o, max(o, c) * (1 + abs(rng.gauss(0, 0.008))), min(o, c) * (1 - abs(rng.gauss(0, 0.008))), c))
            p = c
        bars = frame(rows)
        o = order(order_type=rng.choice(["MARKET", "LIMIT", "STOP", "STOP_LIMIT"]), limit_price=100 * (1 + rng.uniform(-0.01, 0.02)),
                  stop_price=100 * (1 + rng.uniform(-0.01, 0.01)), stop_loss=100 * (1 - rng.uniform(0.01, 0.05)),
                  take_profit=100 * (1 + rng.uniform(0.01, 0.06)))
        for optimistic in (False, True):
            a = scoring.simulate_long(o, bars.iloc[:11], first_index=1, optimistic=optimistic)
            b = exits.simulate_managed(o, bars, first_index=1, policy=exits.ExitPolicy(max_hold=10), optimistic=optimistic)
            assert a["entered"] == b["entered"]
            if a["entered"]:
                assert b["return"] == pytest.approx(a["return"]) and b["exit_date"] == a["exit_date"]


def test_time_exit_without_target_holds_through_the_target():
    bars = frame([(100, 101, 99, 100), (100, 112, 99, 111), (111, 113, 110, 112), (112, 113, 111, 112)])
    e0 = exits.simulate_managed(order(), bars, policy=exits.ExitPolicy(max_hold=3), cost_bps=0)
    e1 = exits.simulate_managed(order(), bars, policy=exits.ExitPolicy(max_hold=3, take_profit_fraction=0.0), cost_bps=0)
    assert e0["exit_kind"] == "target" and e0["return"] == pytest.approx(0.10)
    assert e1["exit_kind"] == "horizon" and e1["exit_date"] == bars.index[2] and e1["return"] == pytest.approx(0.12)


def test_close_trail_ratchets_never_loosens_and_fills_on_a_gap():
    # Closes 104, 108, 106 with a 3-point trail (k=1.5, ATR 2): trail 101, 105, stays 105; then a gap open 103.
    bars = frame([(100, 105, 99, 104), (104, 109, 103.5, 108), (108, 108.5, 105.5, 106), (103, 104, 102, 103)])
    out = exits.simulate_managed(order(stop_loss=90.0, take_profit=None), bars, policy=exits.ExitPolicy(max_hold=10, take_profit_fraction=0.0,
                                 trail_atr_mult=1.5), atr=2.0, cost_bps=0)
    assert out["exit_kind"] == "stop_gap" and out["exit_price"] == 103 and out["exit_date"] == bars.index[3]


def test_trail_never_drops_below_the_initial_stop():
    bars = frame([(100, 101, 97, 98), (98, 99, 96.5, 97), (97, 98, 94, 96)])
    out = exits.simulate_managed(order(stop_loss=95.0), bars, policy=exits.ExitPolicy(max_hold=10, take_profit_fraction=0.0, trail_atr_mult=3.0),
                                 atr=2.0, cost_bps=0)
    assert out["exit_kind"] == "stop" and out["exit_price"] == 95.0


def test_partial_target_weights_the_two_legs():
    bars = frame([(100, 101, 99, 100), (100, 111, 99, 108), (108, 109, 107, 107)])
    out = exits.simulate_managed(order(), bars, policy=exits.ExitPolicy(max_hold=3, take_profit_fraction=0.5), cost_bps=0)
    assert out["exit_kind"] == "horizon+target" and out["return"] == pytest.approx(0.5 * 0.10 + 0.5 * 0.07)


def test_ambiguous_bar_is_resolved_on_minutes():
    # The entry bar's limit fill and the target can't be ordered on one bar; minutes show the dip came first.
    bars = frame([(101, 111, 99, 105), (105, 106, 104, 105)])
    o = order(order_type="LIMIT", limit_price=100.0)
    daily = exits.simulate_managed(o, bars, cost_bps=0)
    assert daily["ambiguous"] and daily["exit_kind"] == "horizon" and daily["minute_days"] == [bars.index[0]]
    minutes = {bars.index[0]: [(101, 101, 99.5), (100, 111, 100, ), (105, 106, 104)]}
    resolved = exits.simulate_managed(o, bars, cost_bps=0, minutes=lambda day, bar: [s[:3] for s in minutes[day]] if day in minutes else None)
    assert resolved["exit_kind"] == "target" and resolved["minute_resolved"] == [bars.index[0]]


def test_missing_minutes_fall_back_to_the_daily_rule():
    bars = frame([(101, 111, 99, 105), (105, 106, 104, 105)])
    out = exits.simulate_managed(order(order_type="LIMIT", limit_price=100.0), bars, cost_bps=0, minutes=lambda day, bar: None)
    assert out["minute_missing"] == [bars.index[0]] and out["exit_kind"] == "horizon"


# --- managed plan replay --------------------------------------------------


def branch(level=101.0, limit=101.0, stop=97.0, target=109.0, valid=("2026-01-01", "2026-01-14"), **template):
    return {"branch_id": "b", "conditions": {"price": {"close_above": level}, "schedule": {
        "valid_from": valid[0], "valid_to": valid[1], "session_constraint": "MARKET_HOURS"}, "event_conditions": []},
        "action_template": {"action": "BUY", "order_type": "LIMIT", "time_in_force": "DAY", "limit_price": limit, "stop_loss": stop,
                            "take_profit": target, "position_size_pct": 0.03, **template}}


GAP_UP = [(100, 101, 99, 100), (100, 103.5, 99.5, 103), (104, 106, 103.5, 105), (105, 108, 104, 107), (107, 110, 106, 108)]


def rules(name, **kw):
    return pl.replace(pl.DESIGN_VARIANTS[name], cost_bps=0, **kw)


def test_legacy_misses_the_gap_and_compiled_entry_fills_it():
    legacy = pl.branch_outcome(branch(), flat_past(), frame(GAP_UP), rules("legacy"))
    compiled = pl.branch_outcome(branch(), flat_past(), frame(GAP_UP), rules("mkt25"))
    assert legacy["stage"] == "not_filled"
    # ATR 2: limit = trigger close 103 + 0.5 = 103.5, filled when the 103.5 low touches it.
    assert compiled["stage"] == "filled" and compiled["order_limit"] == pytest.approx(103.5) and compiled["entry_price"] == pytest.approx(103.5)


def test_chase_cap_skips_a_close_far_above_the_level():
    rows = [(100, 101, 99, 100), (100, 106, 99.5, 105.5), (105, 106, 104, 105), (105, 106, 104.5, 105)]
    out = pl.branch_outcome(branch(), flat_past(), frame(rows), rules("mkt25"))
    nocap = pl.branch_outcome(branch(), flat_past(), frame(rows), rules("mkt25_nocap"))
    assert out["stage"] == "no_trigger" and nocap["stage"] == "filled"


def test_missed_fill_re_arms_once():
    # Trigger 103, next day opens 106 and never comes back; a later close of 102.5 re-arms, the next day fills.
    rows = [(100, 101, 99, 100), (100, 103.5, 99.5, 103), (106, 107, 105, 102.5), (102, 103, 101.5, 102.5), (102.5, 104, 102, 103)]
    twice = pl.branch_outcome(branch(), flat_past(), frame(rows), rules("mkt25"))
    once = pl.branch_outcome(branch(), flat_past(), frame(rows), rules("mkt25_once"))
    assert once["stage"] == "not_filled" and twice["stage"] == "filled" and twice["attempts"] == 2


def test_pullback_limit_rests_through_the_window():
    rows = [(100, 101, 99, 100), (100, 102.5, 99.5, 102), (102, 103, 101.5, 102.5), (102.5, 103, 99.8, 100.5), (100.5, 102, 100, 101)]
    legacy = pl.branch_outcome(branch(limit=100.0), flat_past(), frame(rows), rules("legacy"))
    compiled = pl.branch_outcome(branch(limit=100.0), flat_past(), frame(rows), rules("mkt25"))
    assert legacy["stage"] == "not_filled" and compiled["stage"] == "filled" and compiled["entry_date"] == frame(rows).index[3]


def test_stop_limit_entry_needs_no_close_confirmation():
    rows = [(100, 101.5, 99, 100.5), (100.5, 102, 100, 101.5), (101.5, 103, 101, 102)]
    out = pl.branch_outcome(branch(), flat_past(), frame(rows), rules("stop_limit"))
    assert out["stage"] == "filled" and out["entry_date"] == frame(rows).index[0] and out["entry_price"] == 101.0


class FakeBook:
    def __init__(self, sessions):
        self.sessions, self.stats = sessions, {"resolved": 0, "mismatch": 0, "missing": 0}

    def session(self, day, bar=None):
        rows = self.sessions.get(day)
        return None if rows is None else pd.DataFrame(rows, columns=["ts_et", "open", "high", "low", "close"])

    def subs(self, day, bar):
        rows = self.session(day, bar)
        return None if rows is None else list(zip(rows["open"], rows["high"], rows["low"]))


def test_tick_trigger_fires_on_a_15_minute_sample_and_fills_the_same_day():
    future = frame([(100, 102, 99, 100.5), (100.5, 100.8, 100, 100.5), (100.5, 100.8, 100, 100.5)])
    day = future.index[0]
    minutes = [(f"{day} 09:{30 + i:02d}", 100, 100.2, 99.9, 100.1) for i in range(14)]
    minutes += [(f"{day} 09:44", 100.5, 101.6, 100.4, 101.5), (f"{day} 09:45", 101.5, 102, 101.2, 101.4), (f"{day} 09:46", 101.4, 101.5, 100.9, 101)]
    out = pl.branch_outcome(branch(), flat_past(), future, rules("tick_trigger"), minutes=FakeBook({day: minutes}))
    assert out["stage"] == "filled" and out["trigger_close"] == 101.5 and out["entry_date"] == day
    assert out["entry_price"] == 101.5  # first minute after the 09:45 sample opens at the limit's level, below 101.5 + 0.5
    marked = pl.branch_outcome(branch(), flat_past(), future, rules("tick_trigger"))
    assert marked["stage"] == "needs_minutes" and marked["minute_days"] == [day]


def test_scan_rows_carry_trigger_and_minute_marks():
    raw = frame([(100 + i * 0.1, 101 + i * 0.1, 99 + i * 0.1, 100 + i * 0.1) for i in range(120)])
    rows = pl.scan_frame(raw, "X", [pl.TEMPLATES["reclaim_half_atr"]], [rules("legacy"), rules("E1"), rules("tick_trigger")], step=20)
    variants = {r["variant"] for r in rows}
    assert {"always_in", "legacy", "E1", "tick_trigger"} <= variants
    assert all("triggered" in r for r in rows)


# --- minute book and fetcher ----------------------------------------------


def test_basis_factor_undoes_later_splits():
    raw = frame([(10, 11, 9, 10)] * 4)
    raw.loc[raw.index[2], "Stock Splits"] = 4.0
    factor = mn.adjusted_basis_factor(raw, raw.index[-1])
    assert factor(raw.index[0]) == pytest.approx(0.25) and factor(raw.index[2]) == 1.0
    assert mn.adjusted_basis_factor(raw, raw.index[0])(raw.index[0]) == 1.0


def test_to_session_csv_keeps_the_regular_session_in_eastern_time():
    ts = pd.to_datetime(["2024-06-03 13:29", "2024-06-03 13:30", "2024-06-03 19:59", "2024-06-03 20:00"], utc=True)
    df = pd.DataFrame({"symbol": "X", "timestamp": ts, "open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5, "volume": 10}).set_index(["symbol", "timestamp"])
    lines = mn.to_session_csv(df).strip().splitlines()
    assert lines[0].startswith("ts_et") and [l[:16] for l in lines[1:]] == ["2024-06-03 09:30", "2024-06-03 15:59"]


class FakeClient:
    def __init__(self):
        self.calls = 0

    def get_stock_bars(self, request):
        self.calls += 1
        days = pd.bdate_range("2024-06-03", periods=2)
        ts = [pd.Timestamp(f"{d.date()} 09:30", tz="America/New_York").tz_convert("UTC") + pd.Timedelta(minutes=m) for d in days for m in range(390)]
        df = pd.DataFrame({"symbol": "X", "timestamp": ts, "open": 10.0, "high": 10.5, "low": 9.5, "close": 10.2, "volume": 5})
        return type("R", (), {"df": df.set_index(["symbol", "timestamp"])})()


def test_fetcher_stores_months_once_in_its_own_store(tmp_path):
    store = FrozenStore(tmp_path / "minutes")
    client = FakeClient()
    fetcher = mn.AlpacaMinuteFetcher(store, "k", "s", per_minute=10_000, client=client, log=lambda *_: None)
    assert fetcher.fetch({"X": ["2024-06"]}) == {"fetched": 1, "stored": 0, "failed": 0}
    assert fetcher.fetch({"X": ["2024-06"]})["stored"] == 1 and client.calls == 1
    rec = store.find(mn.VENDOR, mn.ENDPOINT, mn.params_for("X", "2024-06"))
    assert rec["meta"]["rows"] == 780 and "scoring only" in rec["pit_rule"]
    book = mn.MinuteBook(store, "X", lambda day: 1.0)
    good = pd.Series({"High": 10.5, "Low": 9.5, "Close": 10.2})
    assert book.session("2024-06-03", good) is not None
    assert book.session("2024-06-03", pd.Series({"High": 11.0, "Low": 9.5, "Close": 10.2})) is None
    assert book.session("2024-06-10", good) is None
    assert book.stats == {"resolved": 1, "mismatch": 1, "missing": 1}


def test_tick_samples_and_months_needed():
    rows = pd.DataFrame({"ts_et": [f"2024-06-03 {9 + (30 + m) // 60:02d}:{(30 + m) % 60:02d}" for m in range(390)], "close": range(390)})
    samples = mn.tick_samples(rows)
    assert samples[0] == (14, 14.0) and len(samples) == 26 and samples[-1][0] == 389
    assert mn.months_needed([("x", "2015-06-01"), ("x", "2016-02-03"), ("x", "2016-02-09"), ("y", "2024-01-02")]) == {"X": ["2016-02"], "Y": ["2024-01"]}


# --- statistics and decision rules ----------------------------------------


def test_cluster_se_is_larger_when_months_move_together():
    spread = mr.cluster_diff([(f"2020-{(i // 2) % 12 + 1:02d}", 0.01 if i % 2 else -0.01) for i in range(240)])
    lumped = mr.cluster_diff([(f"2020-{i // 20 + 1:02d}", 0.01 if (i // 20) % 2 else -0.01) for i in range(240)])
    assert spread["mean"] == pytest.approx(0) and lumped["se"] > spread["se"]


def _rows(variant, values, template="t", filled=True):
    return [{"symbol": "X", "date": f"20{10 + i // 12:02d}-{i % 12 + 1:02d}-01", "template": template, "variant": variant,
             "stage": "filled" if filled else "not_filled", "return": v, "triggered": True, "sessions_held": 5, "matched_hold": v}
            for i, v in enumerate(values)]


def test_decide_adopts_compiled_entry_and_keeps_e1_without_evidence():
    rng = random.Random(5)
    n = 120
    base = [rng.gauss(0, 0.01) for _ in range(n)]
    rows = (_rows("legacy", [0.0] * n, filled=False) + _rows("mkt25", [b + 0.01 for b in base]) + _rows("mkt25_once", [b + 0.01 for b in base])
            + _rows("E0", base) + _rows("E1", [b + rng.gauss(0, 0.001) for b in base]))
    out = mr.decide(rows, ["t"])
    assert out["entry"] == "mkt25_once" and out["exit"] == "E1"
