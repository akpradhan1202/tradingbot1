"""Agent 4 — "Do technical analysis".

Computes classic indicators on the daily candle series and blends them into a
directional score:

  * Trend        — price vs EMA20 vs EMA50 alignment + 10-day slope
  * RSI(14)      — momentum zone: healthy bull 55-70, overbought >80, oversold <30
  * MACD         — line/signal crossovers + histogram momentum
  * Bollinger    — squeeze (low bandwidth percentile) = breakout setup, cheap
                   premium for option buyers; late expansion = fade
  * Momentum     — 5-day & 20-day price change
"""

from __future__ import annotations

from .base import Agent
from trading_bot import config as cfg
from trading_bot.core.indicators import (
    atr, bollinger, clamp, ema_series, linreg_slope, macd, pct, rsi, squash,
)
from trading_bot.core.models import AgentReport, MarketContext

_W = cfg.TA_WEIGHTS


class TechnicalAnalysisAgent(Agent):
    name = "technical_analysis"

    def run(self, ctx: MarketContext) -> AgentReport:
        candles = ctx.candles
        n = len(candles)
        if n < 5:
            return AgentReport(agent=self.name, score=0.0, confidence=0.1, bias="neutral",
                               summary="Not enough candles for technical analysis", data_ok=False)

        closes = [c.close for c in candles]
        highs = [c.high for c in candles]
        lows = [c.low for c in candles]
        price = closes[-1]

        ema9 = ema_series(closes, cfg.EMA_FAST)
        ema20 = ema_series(closes, cfg.EMA_MID)
        ema50 = ema_series(closes, cfg.EMA_SLOW)

        # --- trend ---------------------------------------------------------
        trend = 0.0
        e20, e50 = ema20[-1], ema50[-1]
        if e20 == e20 and e50 == e50:
            if price > e20 > e50:
                trend = 1.0
            elif price < e20 < e50:
                trend = -1.0
            else:
                trend = 0.5 * ((price > e20) - (price < e20) + (e20 > e50) - (e20 < e50))
        slope = linreg_slope(closes[-10:], window=10)
        trend += clamp(slope * 25, -0.5, 0.5)
        trend_score = clamp(trend)

        # --- RSI -----------------------------------------------------------
        r = rsi(closes, cfg.RSI_PERIOD)
        r_last = _last(r)
        if r_last is None:
            rsi_score = 0.0
        elif r_last < 30:
            rsi_score = 0.30      # oversold: reversal / mean-reversion setup
        elif r_last < 45:
            rsi_score = 0.10
        elif r_last < 55:
            rsi_score = 0.0
        elif r_last < 70:
            rsi_score = 0.55      # healthy bullish momentum
        elif r_last < 80:
            rsi_score = 0.20
        else:
            rsi_score = -0.25     # overbought: chasing risk

        # --- MACD ----------------------------------------------------------
        ml, sl, hist = macd(closes)
        m, s, h = ml[-1], sl[-1], hist[-1]
        h_prev = hist[-2] if len(hist) > 1 else 0.0
        if any(v != v for v in (m, s, h)):
            macd_score = 0.0
        elif m > 0 and h > 0 and h > h_prev:
            macd_score = 0.70
        elif m > 0 and h > 0:
            macd_score = 0.45
        elif m > s and h > h_prev:
            macd_score = 0.30
        elif m > s:
            macd_score = 0.15
        elif m < 0 and h < 0 and h < h_prev:
            macd_score = -0.70
        elif m < 0 and h < 0:
            macd_score = -0.45
        elif m < s and h < h_prev:
            macd_score = -0.30
        else:
            macd_score = -0.10

        # --- Bollinger squeeze ---------------------------------------------
        bb_score = 0.0
        squeeze_rank: float | None = None
        if n >= 30:
            upper, mid, lower = bollinger(closes)
            bandwidth = [((u - l) / m) for u, m, l in zip(upper, mid, lower)
                         if u == u and m == m and l == l and m != 0]
            if len(bandwidth) >= 30:
                last_bw = bandwidth[-1]
                squeeze_rank = sum(1 for b in bandwidth if b <= last_bw) / len(bandwidth)
                if squeeze_rank < 0.20:
                    bb_score = 0.5    # squeeze -> breakout, cheap premium
                elif squeeze_rank > 0.90:
                    bb_score = -0.3   # expansion late -> volatility already spent
                if price > _last(upper):
                    bb_score = clamp(bb_score + 0.2)  # upside break

        # --- momentum ------------------------------------------------------
        m5 = pct(closes[-6], price) if n >= 6 else 0.0
        m20 = pct(closes[-21], price) if n >= 21 else 0.0
        mom_score = clamp(0.6 * squash(m5, 0.02) + 0.4 * squash(m20, 0.03))

        score = clamp(
            _W["trend"] * trend_score
            + _W["rsi"] * rsi_score
            + _W["macd"] * macd_score
            + _W["bollinger"] * bb_score
            + _W["momentum"] * mom_score
        )

        enough = n >= cfg.MIN_CANDLES
        confidence = clamp(0.5 + 0.3 * min(1.0, n / cfg.MIN_CANDLES) + 0.2 * (0.5 + 0.5 * abs(score)))
        a = atr(highs, lows, closes)
        details = {
            "close": round(price, 2),
            "ema9": round(_last(ema9) or price, 2),
            "ema20": round(e20, 2) if e20 == e20 else None,
            "ema50": round(e50, 2) if e50 == e50 else None,
            "trend_score": round(trend_score, 3),
            "rsi": round(r_last, 2) if r_last is not None else None,
            "macd": round(m, 3) if m == m else None,
            "macd_hist": round(h, 3) if h == h else None,
            "bollinger_squeeze_rank": round(squeeze_rank, 3) if squeeze_rank is not None else None,
            "momentum_5d_pct": round(m5 * 100, 2),
            "momentum_20d_pct": round(m20 * 100, 2),
            "atr_14_pct": round((_last(a) or 0) / price * 100, 2) if price else None,
        }
        summary = (
            f"Trend {trend_score:+.2f} | RSI {r_last:.0f} | MACD {m:+.1f} | "
            f"5d {m5*100:+.1f}%" if r_last is not None else "Trend incomplete"
        )
        return AgentReport(agent=self.name, score=round(score, 3), confidence=round(confidence, 3),
                           bias="bullish" if score > 0.15 else ("bearish" if score < -0.15 else "neutral"),
                           summary=summary, details=details, data_ok=enough)


def _last(series: list[float]) -> float | None:
    for v in reversed(series):
        if v == v:
            return v
    return None
