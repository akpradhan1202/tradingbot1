"""Agent 6 — "Intraday momentum / early breakout".

The one FAST input in the vote. Every other agent reads DAILY candles (candle
patterns, technical analysis) or slow OI metrics (PCR, walls, seller flow), so
a sharp intraday move in the index — NIFTY ripping 200 points in half an hour —
barely moves the composite. That is exactly when a BUY-signal bot is supposed
to act, and it must act at the START of the move, not after the move has
finished. So this agent scores the LIVE 5-minute session for BOTH:

  * completed move   — how far spot has travelled from the previous session's
                       close, in units of the 5-minute ATR (full credit at
                       INTRADAY_MOVE_FULL_ATR = 1.0, so a move that is only
                       starting still scores instead of needing 1.5 ATR)
  * EARLY breakout   — spot poking beyond TODAY'S recent consolidation range
                       (the last ~hour of 5-min bars). The spot is the freshest
                       price available (the server appends the live quote every
                       ~30-45s), so a break of the hour's range registers
                       within a minute of the move starting — even when the
                       whole day is still inside YESTERDAY's range and the
                       completed-move read is small.

Plus prior-session range breakout, last-bars consistency and volume
confirmation of the move. When 5-minute candles are unavailable (CLI /
non-Upstox paths) the agent reports ``data_ok=False`` and drops out of the
weighted vote cleanly.
"""

from __future__ import annotations

from trading_bot import config as cfg
from trading_bot.core.indicators import atr, clamp
from trading_bot.core.models import AgentReport, MarketContext

from .base import Agent

_SIGN = lambda x: 1.0 if x > 0 else (-1.0 if x < 0 else 0.0)  # noqa: E731


class IntradayMomentumAgent(Agent):
    name = "intraday_momentum"

    def run(self, ctx: MarketContext) -> AgentReport:
        candles = ctx.intraday
        if not candles or len(candles) < cfg.INTRADAY_MIN_BARS:
            return AgentReport(
                agent=self.name, score=0.0, confidence=0.1, bias="neutral",
                summary="No intraday (5-min) candles - momentum read unavailable",
                data_ok=False,
            )

        closes = [float(c.close) for c in candles]
        highs = [float(c.high) for c in candles]
        lows = [float(c.low) for c in candles]
        vols = [float(c.volume or 0.0) for c in candles]
        n = len(candles)

        # ---- split sessions (the last one is today) -----------------------
        sessions: dict[str, list[int]] = {}
        for i, c in enumerate(candles):
            sessions.setdefault(str(c.date)[:10], []).append(i)
        dates = sorted(sessions)
        today = sessions[dates[-1]]
        prev_idx = sessions[dates[-2]] if len(dates) > 1 else today

        prev_high = max(highs[i] for i in prev_idx)
        prev_low = min(lows[i] for i in prev_idx)
        prev_close = closes[prev_idx[-1]]
        t_open = closes[today[0]]  # first bar of today closes as the anchor

        # Freshest price. The server (and UpstoxProvider.fetch_intraday)
        # append today's live quote as the last candle — that close IS the
        # latest traded price, refreshed every ~30-45s, so it beats the chain
        # spot (cached up to the 5-min poll TTL). In CLI/offline paths it is
        # simply the last real 5-minute close, still the freshest price we
        # have. Every level term below reads THIS price, so the agent reacts
        # to a move as it happens, not at the next 5-minute bar.
        spot = float(closes[-1]) if closes[-1] and closes[-1] > 0 else float(ctx.spot or 0.0)
        if spot <= 0:
            spot = float(ctx.spot or 0.0)
        ref = prev_close if len(dates) > 1 else t_open
        if ref <= 0:
            return AgentReport(agent=self.name, score=0.0, confidence=0.1,
                               bias="neutral", summary="Bad intraday reference",
                               data_ok=False)

        # ---- 5-min ATR ----------------------------------------------------
        atr_series = atr(highs, lows, closes, cfg.INTRADAY_ATR_PERIOD)
        atr_now = next((v for v in reversed(atr_series)
                        if v == v and v > 0), None)

        # ---- 1) completed move vs ATR ------------------------------------
        if atr_now is not None:
            move_atr = (spot - ref) / atr_now
        else:  # fallback: percentage move (0.4% full strength)
            move_atr = (spot - ref) / ref / 0.004
        mom = clamp(move_atr / cfg.INTRADAY_MOVE_FULL_ATR)

        # ---- 2) range breakout vs the previous session -------------------
        brk = 0.0
        scale = (atr_now or (ref * 0.004)) * cfg.INTRADAY_BREAKOUT_ATR
        if scale > 0:
            if spot > prev_high:
                brk = clamp((spot - prev_high) / scale)
            elif spot < prev_low:
                brk = clamp((spot - prev_low) / scale)

        # ---- 3) EARLY breakout: spot beyond TODAY's recent range ----------
        # The server may append a synthetic current-day candle (whole-day
        # OHLC) as today's last bar; its range is a day's range, not a
        # 5-minute bar, so drop it from the range window (the LIVE spot above
        # still measures the break). Without an appended bar we drop the last
        # real 5-min bar — a 5-minute range loss is negligible next to the
        # freshness of the spot-based break.
        recent = today[:-1] if len(today) > 1 else today
        r_high = max(highs[i] for i in recent) if recent else spot
        r_low = min(lows[i] for i in recent) if recent else spot
        scale_e = (atr_now or (ref * 0.004)) * cfg.INTRADAY_EARLY_BREAK_ATR
        early = 0.0
        if scale_e > 0 and recent:
            if spot > r_high:
                early = clamp((spot - r_high) / scale_e)
            elif spot < r_low:
                early = clamp((spot - r_low) / scale_e)

        # ---- 4) consistency of the last bars -----------------------------
        k = min(cfg.INTRADAY_CONSISTENCY_BARS, n - 1)
        if k > 0:
            cons = sum(_SIGN(closes[n - 1 - i] - closes[n - 2 - i])
                       for i in range(k)) / k
        else:
            cons = 0.0

        # ---- 5) volume confirmation of the move --------------------------
        move_bars = vols[-cfg.INTRADAY_MOVE_BARS:]
        base = vols[-cfg.INTRADAY_MOVE_BARS - cfg.INTRADAY_VOLUME_WINDOW:
                     -cfg.INTRADAY_MOVE_BARS] or vols
        avg_base = (sum(base) / len(base)) if base else 0.0
        avg_move = (sum(move_bars) / len(move_bars)) if move_bars else 0.0
        vr = (avg_move / avg_base) if avg_base > 1e-9 else 1.0
        vr = clamp(vr, 0.0, 3.0)
        vol = clamp((vr - 1.0)) * _SIGN(move_atr)  # amplifies only the move side

        # Weighted terms. The EARLY break and the completed move carry the
        # most weight: the bot must react to a fresh breakout of the hour's
        # range, not only to a finished 1-ATR move.
        score = clamp(0.30 * mom + 0.15 * brk + 0.20 * early
                      + 0.15 * cons + 0.20 * vol)

        # ---- confidence: data-driven from move size + agreement ----------
        strength = min(1.0, abs(move_atr) / cfg.INTRADAY_MOVE_FULL_ATR)
        confidence = clamp(
            0.35 + 0.35 * strength + 0.15 * abs(cons) + 0.15 * min(1.0, vr - 1.0)
        )

        bias = "bullish" if score > 0.15 else ("bearish" if score < -0.15 else "neutral")
        if abs(early) > 0.3:
            early_txt = (f"early breakout {'above' if spot > r_high else 'below'} "
                         f"hour-range ({early:.2f})")
        elif spot > r_high or spot < r_low:
            early_txt = (f"poking {'above' if spot > r_high else 'below'} hour-range")
        else:
            early_txt = "inside hour-range"
        summary = (
            f"5-min move {move_atr:+.2f} ATR | "
            f"{'breakout above' if spot > prev_high else 'breakout below' if spot < prev_low else 'inside'} "
            f"prev range | {early_txt} | last {k} bars {cons:+.2f} | vol {vr:.1f}x"
        )
        return AgentReport(agent=self.name, score=round(score, 3),
                           confidence=round(confidence, 3), bias=bias,
                           summary=summary, data_ok=True,
                           details={
                               "move_atr": round(move_atr, 3),
                               "breakout": round(brk, 3),
                               "early_break": round(early, 3),
                               "consistency": round(cons, 3),
                               "volume_ratio": round(vr, 2),
                               "atr_5m": round(atr_now, 2) if atr_now else None,
                               "prev_session_high": round(prev_high, 2),
                               "prev_session_low": round(prev_low, 2),
                               "recent_high": round(r_high, 2),
                               "recent_low": round(r_low, 2),
                               "spot": round(spot, 2),
                           })
