"""SNDK live run 2026-11-24: split guessing, stale anchor, and a BUY branch as a HOLD's default."""
import copy
from datetime import date, datetime, timedelta, timezone

import pytest

from verumtrade.agents.trader.decision_brief import _anchor_is_not_executable
from verumtrade.agents.utils.agent_runtime.evidence_graph import format_evidence_projection
from verumtrade.execution.decision_guard import (
    apply_verified_close_fallback,
    build_market_snapshot,
    reference_quote_from_state,
    stale_anchor_gap_limit,
)
from verumtrade.graph.decision_schema import validate_structured_decision
from verumtrade.research.price_integrity import (
    build_price_integrity,
    classify_split_continuity,
    fetch_reference_quote,
    format_price_integrity,
    parse_history,
)

SPLIT_DAY = "2026-11-20"
NOW = datetime(2026, 11, 24, 17, 30, tzinfo=timezone.utc)


def _series(adjusted=True, after_move=0.84, factor=8.0):
    out, day = [], date(2026, 11, 2)
    while day <= date(2026, 11, 23):
        if day.weekday() < 5:
            post = day.isoformat() >= SPLIT_DAY
            price = 100.0 * (after_move if post else 1.0)
            out.append((day.isoformat(), price if adjusted or post else price * factor))
        day += timedelta(days=1)
    return out


def _csv(series, factor=8.0):
    return "# header\n\nDate,Open,Close,Stock Splits\n" + "\n".join(
        f"{d},1,{c},{factor if d == SPLIT_DAY else 0.0}" for d, c in series
    )


def _build(primary, second=None, factor=8.0, **kw):
    def second_fetch(*_a):
        if second is None:
            raise RuntimeError("down")
        return second

    return build_price_integrity("SNDK", "2026-11-24", history_fetch=lambda *_a: _csv(primary, factor),
                                 second_fetch=second_fetch, quote_fetch=kw.get("quote", lambda _t: {}), now=NOW)


@pytest.mark.parametrize(
    "primary,second,verdict",
    [
        (_series(), _series(), "verified_adjusted"),
        (_series(), None, "adjusted_single_source"),
        (_series(adjusted=False), _series(), "unadjusted"),
        (_series(adjusted=False), _series(adjusted=False), "unadjusted"),
        (_series(), _series(adjusted=False), "vendor_conflict"),
    ],
)
def test_split_verdicts(primary, second, verdict):
    assert _build(primary, second)["splits"][0]["verdict"] == verdict


def test_real_drop_on_split_day_is_not_called_an_artifact():
    text = format_price_integrity(_build(_series(), _series()))
    assert "VERIFIED" in text and "-16.0%" in text and "real return" in text


def test_small_ratio_split_with_large_move_stays_unresolved():
    result = classify_split_continuity(_series(after_move=0.82), SPLIT_DAY, 1.5)
    assert result["status"] == "ambiguous"


def test_reverse_split_is_classified():
    series = _series(after_move=1.0, adjusted=False, factor=0.1)
    assert classify_split_continuity(series, SPLIT_DAY, 0.1)["status"] == "unadjusted"


def test_history_after_as_of_is_ignored():
    closes, splits = parse_history(_csv(_series()), "2026-11-18")
    assert closes[-1][0] == "2026-11-18" and splits == []


def test_no_split_and_no_quote_adds_only_the_reference_close():
    info = build_price_integrity("X", "2026-11-24", history_fetch=lambda *_a: "Date,Close\n2026-11-23,5",
                                 quote_fetch=lambda _t: {}, now=NOW)
    text = format_price_integrity(info)
    assert "split" not in text.lower() and "Current quote" not in text
    assert "Reference price: last verified daily close 5.00 on 2026-11-23" in text


def test_nothing_known_adds_nothing_to_prompts():
    assert format_price_integrity({"splits": [], "quote": None, "last_close": None}) == ""


def test_verdict_reaches_debate_projection():
    info = _build(_series(), _series())
    assert "VERIFIED split-adjusted" in format_evidence_projection({"price_integrity": info}, "research_manager")


# --- Reference quote ---


def _quote(age=timedelta(minutes=1), price=78.14):
    return lambda _t: {"c": price, "pc": 87.71, "t": (NOW - age).timestamp()}


def test_quote_only_for_todays_analysis():
    assert fetch_reference_quote("SNDK", "2026-11-24", fetch=_quote(), now=NOW)["reference_price"] == 78.14
    assert fetch_reference_quote("SNDK", "2026-11-20", fetch=_quote(), now=NOW) is None


@pytest.mark.parametrize("age", [timedelta(days=6), timedelta(hours=-2)])
def test_old_or_future_quote_is_refused(age):
    assert fetch_reference_quote("SNDK", "2026-11-24", fetch=_quote(age), now=NOW) is None


def test_quote_failure_does_not_log_the_key(caplog):
    def boom(_t):
        raise RuntimeError("https://host/quote?token=SECRET")

    assert fetch_reference_quote("SNDK", "2026-11-24", fetch=boom, now=NOW) is None
    assert "SECRET" not in caplog.text


def test_quote_becomes_the_anchor_and_is_limit_only():
    state = {"price_integrity": _build(_series(), _series(), quote=_quote())}
    snap = build_market_snapshot(symbol="SNDK", market_report="Last close: 87.71", quote=reference_quote_from_state(state))
    assert snap["reference_price"] == 78.14 and snap["source"] == "finnhub_quote"
    assert snap["price_anchor_conflict"] is False, "an ordinary daily move is not an anchor error for a live quote"
    close = {"value": 87.71, "date": "2026-11-23"}
    assert apply_verified_close_fallback(snap, close)["reference_price"] == 78.14
    assert _anchor_is_not_executable(snap) is True


def test_stale_close_conflict_scales_with_volatility():
    assert stale_anchor_gap_limit(0.01) == 0.05
    assert stale_anchor_gap_limit(0.067) == pytest.approx(0.134)
    assert stale_anchor_gap_limit(0.5) == stale_anchor_gap_limit(None) == 0.35
    snap = {"reference_price": None, "analysis_price_hint": 75.9}
    sndk = apply_verified_close_fallback(snap, {"value": 87.71, "daily_volatility": 0.06713})
    assert sndk["price_anchor_conflict"] is True
    volatile = apply_verified_close_fallback(snap, {"value": 87.71, "daily_volatility": 0.10})
    assert not volatile.get("price_anchor_conflict")


# --- Default action ---

ORDER = {"action": "BUY", "ticker": "SNDK", "order_type": "LIMIT", "limit_price": 87.75, "time_in_force": "DAY",
         "stop_loss": 80.0, "take_profit": 96.0, "position_size_pct": 0.01}
PLAN = {
    "decision_version": "v2", "ticker": "SNDK", "execution_intent": "wait_for_trigger", "plan_mode": "conditional",
    "time_horizon": "1-2 weeks", "confidence": "MEDIUM", "rationale": "wait", "action": "HOLD",
    "execution_plan": [{"branch_id": "starter", "priority": 1, "conditions": {"price": {"close_above": 86.96}},
                        "action_template": ORDER}],
    "default_action": None,
}


def _plan(**kw):
    return {**copy.deepcopy(PLAN), **kw}


def test_default_naming_a_conditional_order_is_cleared():
    norm, err = validate_structured_decision(_plan(default_action="starter"), expected_ticker="SNDK")
    assert err is None
    assert norm["default_action"] is None and "cleared" in norm["default_action_note"]
    assert norm["action"] == "HOLD"


def test_order_template_default_is_rejected_for_repair():
    norm, err = validate_structured_decision(_plan(default_action=dict(ORDER)), expected_ticker="SNDK")
    assert norm is None and "cannot be a BUY or SELL" in err


def test_null_default_is_unchanged():
    norm, err = validate_structured_decision(_plan(), expected_ticker="SNDK")
    assert err is None and norm["default_action"] is None and "default_action_note" not in norm
