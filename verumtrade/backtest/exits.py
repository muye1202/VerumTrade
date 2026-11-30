"""Managed long positions: entry order, protective stop, partial target, close-based ATR trail, time exit.

``scoring.simulate_long`` stays the reference scorer. This engine adds the exit policies the plan-mechanics
design compares, and can resolve a session on its minute bars when one daily bar cannot settle it.

One session is a sequence of sub-bars (one daily bar, or that day's regular-session minutes with the first open
replaced by the official daily open). Each sub-bar applies ``scoring``'s rules: gaps fill at the open; a limit
filled inside a sub-bar cannot count a target from the same sub-bar (the high may have come first); a stop entry
cannot count the stop from the same sub-bar; stop and target in one sub-bar are ambiguous and settled
pessimistically (stop first) unless ``optimistic``. Close-based rules (trail ratchet, time exit) run after the
session, on its daily close. A session that is ambiguous on its daily bar is re-run on minutes when a
``minutes(day, bar)`` lookup supplies them; the result records which sessions needed that and whether it worked.

Partial take-profit: ``take_profit_fraction`` of the position exits at ``take_profit``; the rest is managed by the
stop, the trail and the time exit. The trail: after each close, ``trail = highest close since entry - k * atr``;
the stop becomes ``max(stop, trail)`` from the next session, as a resting sell stop. Research tooling, not
investment advice.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import pandas as pd

from verumtrade.backtest import scoring

SubBar = tuple[float, float, float]  # open, high, low
MinuteLookup = Callable[[str, pd.Series], Optional[Sequence[SubBar]]]


@dataclass(frozen=True)
class ExitPolicy:
    name: str = "E0"
    max_hold: int = 10  # sessions from the entry session, inclusive; the last one exits at its close
    take_profit_fraction: float = 1.0  # 1 = legacy full bracket, 0 = target is a reference only
    trail_atr_mult: Optional[float] = None


E0 = ExitPolicy("E0")
E1 = ExitPolicy("E1", take_profit_fraction=0.0)


class _State:
    __slots__ = ("pending", "entry", "entry_i", "entry_kind", "stop", "target", "rem_t", "rem_f", "legs", "high_close", "held")

    def __init__(self, stop: Optional[float], target: Optional[float], fraction: float) -> None:
        self.pending = True
        self.entry: Optional[float] = None
        self.entry_i: Optional[int] = None
        self.entry_kind: Optional[str] = None
        self.stop = stop
        self.target = target
        self.rem_t = fraction if target is not None else 0.0
        self.rem_f = 1.0 - self.rem_t
        self.legs: list[tuple[float, float, str, int]] = []  # (fraction, price, kind, session index)
        self.high_close: Optional[float] = None
        self.held = 0

    def copy(self) -> "_State":
        out = _State.__new__(_State)
        for k in self.__slots__:
            value = getattr(self, k)
            setattr(out, k, list(value) if isinstance(value, list) else value)
        return out

    @property
    def open(self) -> bool:
        return not self.pending and (self.rem_t + self.rem_f) > 1e-12

    def close_all(self, price: float, kind: str, i: int) -> None:
        total = self.rem_t + self.rem_f
        if total > 1e-12:
            self.legs.append((total, price, kind, i))
        self.rem_t = self.rem_f = 0.0

    def close_target(self, price: float, kind: str, i: int) -> None:
        if self.rem_t > 1e-12:
            self.legs.append((self.rem_t, price, kind, i))
        self.rem_t = 0.0


def _session(state: _State, order: dict[str, Any], subs: Sequence[SubBar], i: int, *, optimistic: bool) -> tuple[_State, bool]:
    """Run one session's sub-bars from ``state``; returns (new state, ambiguous)."""
    st = state.copy()
    ambiguous = False
    for o, h, low in subs:
        entered_now = False
        if st.pending:
            fill = scoring._fill(order, {"Open": o, "High": h, "Low": low})
            if not fill:
                continue
            price, kind, amb = fill
            ambiguous = ambiguous or amb
            st.pending, st.entry, st.entry_i, st.entry_kind, entered_now = False, float(price), i, kind, True
            if st.stop is not None and price <= st.stop:
                st.close_all(price, "stop_at_entry", i)
                return st, ambiguous
            if st.rem_t and price >= st.target:
                st.close_target(price, "target_at_entry", i)
        if not st.open:
            if not st.pending:
                return st, ambiguous
            continue
        if not entered_now:
            if st.stop is not None and o <= st.stop:
                st.close_all(o, "stop_gap", i)
                return st, ambiguous
            if st.rem_t and o >= st.target:
                st.close_target(o, "target_gap", i)
        stop_hit = st.stop is not None and low <= st.stop
        target_hit = bool(st.rem_t) and h >= st.target
        if entered_now and st.entry_kind == "limit" and target_hit:
            ambiguous, target_hit = True, optimistic
        if entered_now and st.entry_kind == "stop" and stop_hit:
            ambiguous, stop_hit = True, not optimistic
        if stop_hit and target_hit:
            ambiguous = True
            if optimistic:
                st.close_target(st.target, "target", i)
            else:
                st.close_all(st.stop, "stop", i)
                return st, ambiguous
        elif stop_hit:
            st.close_all(st.stop, "stop", i)
            return st, ambiguous
        elif target_hit:
            st.close_target(st.target, "target", i)
        if not st.open:
            return st, ambiguous
    return st, ambiguous


def _daily_sub(bar: pd.Series) -> list[SubBar]:
    return [(float(bar["Open"]), float(bar["High"]), float(bar["Low"]))]


def simulate_managed(
    order: dict[str, Any],
    bars: pd.DataFrame,
    *,
    first_index: int = 0,
    last_order_index: Optional[int] = None,
    policy: ExitPolicy = E0,
    atr: Optional[float] = None,
    optimistic: bool = False,
    cost_bps: float = scoring.COST_BPS,
    minutes: Optional[MinuteLookup] = None,
    first_session_subs: Optional[Sequence[SubBar]] = None,
    force_minutes: bool = False,
) -> dict[str, Any]:
    """Enter with ``order`` from ``bars[first_index]`` and manage it under ``policy`` until flat or out of bars.

    The order rests through ``last_order_index`` (default: one session, or every session for GTC).
    ``first_session_subs`` replaces the first session's bars (an order placed intraday after a tick trigger).
    ``force_minutes`` resolves every held session on minutes when available (the full-path audit).
    """
    out: dict[str, Any] = {"entered": False, "return": 0.0, "ambiguous": False, "minute_days": [], "minute_resolved": [], "minute_missing": []}
    kind = str(order.get("order_type") or "").upper()
    if kind == "TRAILING_STOP":
        return {**out, "unevaluable": "trailing-stop entry cannot be simulated on daily bars"}
    if last_order_index is None:
        gtc = str(order.get("time_in_force") or "DAY").upper() == "GTC"
        last_order_index = len(bars) - 1 if gtc else first_index
    stop, target = order.get("stop_loss"), order.get("take_profit")
    stop = None if stop is None else float(stop)
    target = None if target is None or policy.take_profit_fraction <= 0 else float(target)
    st = _State(stop, target, policy.take_profit_fraction)
    days = list(bars.index)
    for i in range(first_index, len(bars)):
        if st.pending and i > last_order_index:
            return {**out, "reason": "order not filled"}
        bar = bars.iloc[i]
        day = days[i]
        if i == first_index and first_session_subs is not None:
            subs: Sequence[SubBar] = first_session_subs
            new, amb = _session(st, order, subs, i, optimistic=optimistic)
        else:
            new, amb = _session(st, order, _daily_sub(bar), i, optimistic=optimistic)
            if (amb or (force_minutes and (st.open or new.open or not new.pending))) and minutes is not None:
                out["minute_days"].append(day)
                minute_subs = minutes(day, bar)
                if minute_subs:
                    subs = [(float(bar["Open"]), *minute_subs[0][1:]), *minute_subs[1:]]
                    new, amb = _session(st, order, subs, i, optimistic=optimistic)
                    out["minute_resolved"].append(day)
                else:
                    out["minute_missing"].append(day)
            elif amb:
                out["minute_days"].append(day)
        out["ambiguous"] = out["ambiguous"] or amb
        st = new
        if not st.pending and not out["entered"]:
            out.update(entered=True, entry_date=days[st.entry_i], entry_price=st.entry, entry_kind=st.entry_kind)
        if not st.open:
            if not st.pending:
                break
            continue
        # After the close: count the session, ratchet the trail, apply the time exit.
        close = float(bar["Close"])
        st.held += 1
        if policy.trail_atr_mult and atr:
            st.high_close = close if st.high_close is None else max(st.high_close, close)
            trail = st.high_close - policy.trail_atr_mult * atr
            st.stop = trail if st.stop is None else max(st.stop, trail)
        if st.held >= policy.max_hold:
            st.close_all(close, "horizon", i)
            break
    if st.pending:
        return {**out, "reason": "order not filled"}
    if st.open:
        st.close_all(float(bars["Close"].iloc[-1]), "horizon", len(bars) - 1)
    divs = bars["Dividends"].astype(float).to_numpy() if "Dividends" in bars else None
    gross = 0.0
    for fraction, price, _, exit_i in st.legs:
        dividends = float(divs[st.entry_i + 1 : exit_i + 1].sum()) if divs is not None else 0.0
        gross += fraction * ((price + dividends) / st.entry - 1.0)
    last = max(st.legs, key=lambda leg: leg[3])
    kinds = sorted({leg[2] for leg in st.legs})
    out.update(
        exit_date=days[last[3]], exit_price=last[1], exit_kind="+".join(kinds) if len(kinds) > 1 else kinds[0],
        sessions_held=last[3] - st.entry_i + 1, legs=[(f, p, k, days[j]) for f, p, k, j in st.legs],
        **{"return": gross - 2 * cost_bps / 1e4},
    )
    return out


def entry_matched_hold(bars: pd.DataFrame, entry_index: int, entry_price: float, max_hold: int, cost_bps: float = scoring.COST_BPS) -> Optional[float]:
    """Same fill, held ``max_hold`` sessions to the close: the yardstick that isolates the exit rules."""
    last = min(entry_index + max_hold - 1, len(bars) - 1)
    if last < entry_index or not entry_price:
        return None
    dividends = float(bars["Dividends"].iloc[entry_index + 1 : last + 1].sum()) if "Dividends" in bars else 0.0
    value = (float(bars["Close"].iloc[last]) + dividends) / entry_price - 1.0 - 2 * cost_bps / 1e4
    return value if math.isfinite(value) else None
