"""Technical indicators — pure functions, no external dependencies.

All functions operate on plain Python lists and never mutate inputs.
"""

from __future__ import annotations

import math


def clamp(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def squash(x: float, scale: float = 1.0) -> float:
    """Squash any real number into [-1, 1] with tanh."""
    return math.tanh(x / scale)


def pct(a: float, b: float) -> float:
    """Percentage change from a to b (as a fraction, 0.01 == 1%)."""
    if a == 0:
        return 0.0
    return (b - a) / a


def sma(values: list[float], period: int) -> list[float]:
    out: list[float] = []
    s = 0.0
    for i, v in enumerate(values):
        s += v
        if i >= period:
            s -= values[i - period]
        out.append(s / period if i >= period - 1 else float("nan"))
    return out


def ema_series(values: list[float], period: int) -> list[float]:
    """EMA seeded with SMA(period); first `period-1` entries are NaN."""
    out = [float("nan")] * len(values)
    n = len(values)
    if n < period:
        return out
    k = 2.0 / (period + 1)
    prev = sum(values[:period]) / period
    for i in range(period - 1, n):
        if i == period - 1:
            prev = sum(values[:period]) / period
        else:
            prev = values[i] * k + prev * (1 - k)
        out[i] = prev
    return out


def rsi(closes: list[float], period: int = 14) -> list[float]:
    """Wilder's RSI. First `period` entries are NaN."""
    out = [float("nan")] * len(closes)
    if len(closes) <= period:
        return out
    gains, losses = [], []
    for i in range(1, len(closes)):
        ch = closes[i] - closes[i - 1]
        gains.append(max(ch, 0.0))
        losses.append(max(-ch, 0.0))
    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period
    out[period] = _rsi_from_avgs(avg_gain, avg_loss)
    for i in range(period + 1, len(closes)):
        avg_gain = (avg_gain * (period - 1) + gains[i - 1]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i - 1]) / period
        out[i] = _rsi_from_avgs(avg_gain, avg_loss)
    return out


def _rsi_from_avgs(avg_gain: float, avg_loss: float) -> float:
    if avg_gain == 0 and avg_loss == 0:
        return 50.0  # flat market -> neutral
    if avg_loss == 0:
        return 100.0
    if avg_gain == 0:
        return 0.0
    return 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)


def macd(closes: list[float], fast: int = 12, slow: int = 26, signal: int = 9):
    """Returns (macd_line, signal_line, histogram). NaN until enough data."""
    n = len(closes)
    ef = ema_series(closes, fast)
    es = ema_series(closes, slow)
    macd_line = [ef[i] - es[i] if not (math.isnan(ef[i]) or math.isnan(es[i])) else float("nan") for i in range(n)]
    valid = [m for m in macd_line if not math.isnan(m)]
    sig: list[float] = [float("nan")] * n
    if len(valid) >= signal:
        k = 2.0 / (signal + 1)
        prev = sum(valid[:signal]) / signal
        idx = 0
        for i in range(n):
            if math.isnan(macd_line[i]):
                continue
            if idx >= signal:
                prev = macd_line[i] * k + prev * (1 - k)
            sig[i] = prev
            idx += 1
    hist = [float("nan") if math.isnan(macd_line[i]) or math.isnan(sig[i]) else macd_line[i] - sig[i] for i in range(n)]
    return macd_line, sig, hist


def true_range(highs: list[float], lows: list[float], closes: list[float]) -> list[float]:
    tr: list[float] = []
    for i in range(len(closes)):
        if i == 0:
            tr.append(highs[i] - lows[i])
        else:
            tr.append(max(highs[i] - lows[i],
                          abs(highs[i] - closes[i - 1]),
                          abs(lows[i] - closes[i - 1])))
    return tr


def atr(highs: list[float], lows: list[float], closes: list[float], period: int = 14) -> list[float]:
    """Wilder's ATR. First `period` entries are NaN."""
    tr = true_range(highs, lows, closes)
    out = [float("nan")] * len(closes)
    if len(tr) < period:
        return out
    a = sum(tr[:period]) / period
    out[period - 1] = a
    for i in range(period, len(tr)):
        a = (a * (period - 1) + tr[i]) / period
        out[i] = a
    return out


def bollinger(closes: list[float], period: int = 20, k: float = 2.0):
    """Returns (upper, middle, lower) band series."""
    mid = sma(closes, period)
    upper: list[float] = []
    lower: list[float] = []
    for i in range(len(closes)):
        if math.isnan(mid[i]):
            upper.append(float("nan"))
            lower.append(float("nan"))
            continue
        window = closes[i - period + 1:i + 1]
        mean = mid[i]
        sd = math.sqrt(sum((x - mean) ** 2 for x in window) / period)
        upper.append(mean + k * sd)
        lower.append(mean - k * sd)
    return upper, mid, lower


def linreg_slope(values: list[float], window: int = 5) -> float:
    """Slope of the least-squares line over the last `window` values, normalized
    by the mean so it is roughly comparable across price levels."""
    ys = values[-window:]
    if len(ys) < 2 or not any(ys):
        return 0.0
    xs = list(range(len(ys)))
    n = len(ys)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    slope = num / den if den else 0.0
    return slope / my


def last_valid(series: list[float], default: float = 0.0) -> float:
    for v in reversed(series):
        if not math.isnan(v):
            return v
    return default
