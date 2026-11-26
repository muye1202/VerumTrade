"""Local technical indicators matching Twelve Data's (TA-Lib) conventions.

Computed from bars that end at the as-of date, so no value can depend on a later bar or split.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _ema(series: pd.Series, n: int) -> pd.Series:
    """EMA seeded with the simple average of the first ``n`` values (TA-Lib)."""
    values = series.to_numpy(dtype=float)
    out = np.full(len(values), np.nan)
    valid = np.flatnonzero(~np.isnan(values))
    if len(valid) < n:
        return pd.Series(out, index=series.index)
    start = valid[0]
    out[start + n - 1] = values[start : start + n].mean()
    alpha = 2.0 / (n + 1)
    for i in range(start + n, len(values)):
        out[i] = alpha * values[i] + (1 - alpha) * out[i - 1]
    return pd.Series(out, index=series.index)


def _wilder(series: pd.Series, n: int) -> pd.Series:
    """Wilder smoothing seeded with the simple average of the first ``n`` values."""
    values = series.to_numpy(dtype=float)
    out = np.full(len(values), np.nan)
    valid = np.flatnonzero(~np.isnan(values))
    if len(valid) < n:
        return pd.Series(out, index=series.index)
    start = valid[0]
    out[start + n - 1] = values[start : start + n].mean()
    for i in range(start + n, len(values)):
        out[i] = (out[i - 1] * (n - 1) + values[i]) / n
    return pd.Series(out, index=series.index)


def _true_range(bars: pd.DataFrame) -> pd.Series:
    prev = bars["close"].shift(1)
    tr = pd.concat([bars["high"] - bars["low"], (bars["high"] - prev).abs(), (bars["low"] - prev).abs()], axis=1).max(axis=1)
    tr.iloc[0] = np.nan
    return tr


def _rsi(close: pd.Series, n: int) -> pd.Series:
    delta = close.diff()
    gain, loss = _wilder(delta.clip(lower=0), n), _wilder((-delta).clip(lower=0), n)
    return 100.0 * gain / (gain + loss)


def _adx(bars: pd.DataFrame, n: int) -> pd.Series:
    up, down = bars["high"].diff(), -bars["low"].diff()
    plus = up.where((up > down) & (up > 0), 0.0)
    minus = down.where((down > up) & (down > 0), 0.0)
    plus.iloc[0] = minus.iloc[0] = np.nan
    atr = _wilder(_true_range(bars), n)
    pdi, mdi = 100 * _wilder(plus, n) / atr, 100 * _wilder(minus, n) / atr
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi)
    return _wilder(dx, n)


def _mfi(bars: pd.DataFrame, n: int) -> pd.Series:
    typical = (bars["high"] + bars["low"] + bars["close"]) / 3
    flow, change = typical * bars["volume"], typical.diff()
    pos = flow.where(change > 0, 0.0).rolling(n).sum()
    neg = flow.where(change < 0, 0.0).rolling(n).sum()
    out = 100 - 100 / (1 + pos / neg.replace(0, np.nan))
    out.iloc[:n] = np.nan
    return out


def compute(endpoint: str, bars: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Columns named like the vendor's response fields for ``endpoint``."""
    close = bars["close"]
    n = int(float(params.get("time_period") or {"sma": 9, "ema": 9, "bbands": 20}.get(endpoint, 14)))
    if endpoint == "sma":
        return pd.DataFrame({"sma": close.rolling(n).mean()})
    if endpoint == "ema":
        return pd.DataFrame({"ema": _ema(close, n)})
    if endpoint == "macd":
        fast, slow = int(params.get("fast_period") or 12), int(params.get("slow_period") or 26)
        line = _ema(close, fast) - _ema(close, slow)
        signal = _ema(line, int(params.get("signal_period") or 9))
        return pd.DataFrame({"macd": line, "macd_signal": signal, "macd_hist": line - signal})
    if endpoint == "rsi":
        return pd.DataFrame({"rsi": _rsi(close, n)})
    if endpoint == "adx":
        return pd.DataFrame({"adx": _adx(bars, n)})
    if endpoint == "bbands":
        width = float(params.get("sd") or 2)
        mid, dev = close.rolling(n).mean(), close.rolling(n).std(ddof=0)
        return pd.DataFrame({"upper_band": mid + width * dev, "middle_band": mid, "lower_band": mid - width * dev})
    if endpoint == "atr":
        return pd.DataFrame({"atr": _wilder(_true_range(bars), n)})
    if endpoint == "mfi":
        return pd.DataFrame({"mfi": _mfi(bars, n)})
    raise KeyError(endpoint)


ENDPOINTS = {"sma", "ema", "macd", "rsi", "adx", "bbands", "atr", "mfi"}
