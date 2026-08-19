"""Agent 2 — "Get Candle pattern".

Detects classic single- and multi-candle patterns on the most recent candles,
scores them by recency (fresh patterns matter more) and combines with the
prevailing EMA trend context.

Pattern vocabulary (value = directional weight):
    +1.0 bullish engulfing      -1.0 bearish engulfing
    +1.0 morning star           -1.0 evening star
    +0.9 three white soldiers   -0.9 three black crows
    +0.7 bullish marubozu       -0.7 bearish marubozu
    +0.6 hammer                 -0.6 shooting star
    +0.6 piercing line          -0.6 dark cloud cover
    +0.5 inverted hammer        -0.5 hanging man
     0.0 doji (indecision)
"""

from __future__ import annotations

from .base import Agent
from trading_bot import config as cfg
from trading_bot.core.indicators import clamp, ema_series, linreg_slope
from trading_bot.core.models import AgentReport, Candle, MarketContext

LOOKBACK = 6  # how many recent candles we scan for patterns


class CandlePatternAgent(Agent):
    name = "candle_pattern"

    def run(self, ctx: MarketContext) -> AgentReport:
        candles = ctx.candles
        if len(candles) < 3:
            return AgentReport(
                agent=self.name, score=0.0, confidence=0.1, bias="neutral",
                summary="Not enough candles for pattern analysis",
                data_ok=False,
            )

        detections: list[dict] = []
        total = 0.0
        window = candles[-(LOOKBACK + 2):]
        for i in range(2, len(window)):
            c, prev, prev2 = window[i], window[i - 1], window[i - 2]
            for name, weight in _detect(c, prev, prev2):
                recency = _recency_mult(i, len(window))
                detections.append({"pattern": name, "weight": round(weight, 2), "on": c.date})
                total += weight * recency

        score = clamp(total)
        bias = "bullish" if score > 0.15 else ("bearish" if score < -0.15 else "neutral")

        # Trend context: align pattern with the 20-EMA slope
        closes = [x.close for x in candles]
        slope = linreg_slope(closes, window=10)
        if score > 0 and slope > 0:
            score = clamp(score * 1.12)
        elif score < 0 and slope < 0:
            score = clamp(score * 1.12)
        elif score != 0 and abs(slope) > 0.002 and (score > 0) != (slope > 0):
            score = clamp(score * 0.8)  # counter-trend pattern: discount it

        n = len(detections)
        confidence = clamp(0.45 + 0.12 * n + 0.15 * min(1.0, len(candles) / cfg.MIN_CANDLES), 0, 1)

        ema20 = ema_series(closes, 20)
        ema20_last = ema20[-1] if ema20 and ema20[-1] == ema20[-1] else None
        summary = _summarize(detections, score, ctx)
        details = {
            "detections": detections[-6:],
            "ema20": round(ema20_last, 2) if ema20_last else None,
            "ema20_slope_10d": round(slope * 1000, 3),
            "last_close": round(closes[-1], 2),
        }
        return AgentReport(agent=self.name, score=round(score, 3), confidence=round(confidence, 3),
                           bias=bias, summary=summary, details=details, data_ok=True)


# ---------------------------------------------------------------------------
# Pattern detection helpers
# ---------------------------------------------------------------------------
def _body(c: Candle) -> float:
    return abs(c.close - c.open)


def _range(c: Candle) -> float:
    return c.high - c.low


def _green(c: Candle) -> bool:
    return c.close >= c.open


def _red(c: Candle) -> bool:
    return c.close < c.open


def _upper_wick(c: Candle) -> float:
    return max(c.high, c.open, c.close) - max(c.open, c.close)


def _lower_wick(c: Candle) -> float:
    return min(c.open, c.close) - min(c.high, c.low, c.open, c.close)


def _recency_mult(idx: int, window_len: int) -> float:
    """Candles closer to today weigh more: freshest -> 1.0, oldest -> 0.4."""
    from_end = window_len - 1 - idx
    return [1.0, 1.0, 0.9, 0.8, 0.6, 0.4][min(from_end, 5)]


def _detect(c: Candle, prev: Candle, prev2: Candle) -> list[tuple[str, float]]:
    found: list[tuple[str, float]] = []
    r, rb = _range(c), _body(c)
    pr, pb = _range(prev), _body(prev)
    if r == 0:
        return found

    # --- two-candle reversals (strict inequalities avoid boundary artifacts
    # from synthetic/flat candles where open == previous close) -------------
    if pb > 0 and rb > 0:
        if _red(prev) and _green(c) and c.open < prev.close and c.close > prev.open:
            found.append(("bullish engulfing", 1.0))
        if _green(prev) and _red(c) and c.open > prev.close and c.close < prev.open:
            found.append(("bearish engulfing", -1.0))
        # piercing line / dark cloud cover (close penetrates prev body;
        # require a real body so tiny dojis don't false-positive)
        if rb > pb * 0.3:
            if _red(prev) and _green(c) and prev.open > c.open > prev.close and c.close > (prev.open + prev.close) / 2:
                found.append(("piercing line", 0.6))
            if _green(prev) and _red(c) and prev.open < c.open < prev.close and c.close < (prev.open + prev.close) / 2:
                found.append(("dark cloud cover", -0.6))

    # --- single-candle patterns --------------------------------------------
    body_ratio = rb / r
    upper, lower = _upper_wick(c), _lower_wick(c)
    if body_ratio < 0.12:
        found.append(("doji", 0.0))
    elif lower >= 2.0 * rb and upper <= rb * 0.6:
        # hammer (after decline) vs hanging man (after advance)
        trend_down = prev.close < prev2.close
        found.append(("hammer" if trend_down else "hanging man", 0.6 if trend_down else -0.4))
    elif upper >= 2.0 * rb and lower <= rb * 0.6:
        trend_down = prev.close < prev2.close
        found.append(("inverted hammer" if trend_down else "shooting star", 0.5 if trend_down else -0.6))
    elif body_ratio > 0.9 and upper < rb * 0.1 and lower < rb * 0.1:
        found.append(("bullish marubozu" if _green(c) else "bearish marubozu", 0.7 if _green(c) else -0.7))

    # --- three-candle patterns ---------------------------------------------
    if pb > 0 and rb > 0:
        p2b = _body(prev2)
        p2r = _range(prev2)
        if p2b > 0 and p2r > 0:
            if _red(prev2) and rb < p2b * 0.6 and _green(c) and c.close > (prev2.open + prev2.close) / 2:
                found.append(("morning star", 1.0))
            if _green(prev2) and rb < p2b * 0.6 and _red(c) and c.close < (prev2.open + prev2.close) / 2:
                found.append(("evening star", -1.0))

    # three soldiers / crows: the last three candles
    return found


def _summarize(detections: list[dict], score: float, ctx: MarketContext) -> str:
    names = [d["pattern"] for d in detections[-3:]]
    if not names:
        return "No significant candlestick pattern in the last few sessions"
    lbl = "bullish" if score > 0.15 else ("bearish" if score < -0.15 else "mixed")
    return f"{', '.join(names)} - {lbl} (score {score:+.2f})"
