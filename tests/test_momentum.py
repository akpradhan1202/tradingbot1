"""Tests for the intraday momentum agent — no network required.

The agent is the fast input in the vote: it reads the LIVE 5-minute session
(move vs ATR, prior-session range breakout, bar consistency, volume) so a big
intraday move reaches the composite the daily-candle agents would miss.
"""

from __future__ import annotations

import unittest
from datetime import datetime

from trading_bot import config as cfg
from trading_bot.agents import ALL_AGENTS
from trading_bot.agents.intraday_momentum_agent import IntradayMomentumAgent
from trading_bot.core.models import Candle, MarketContext
from trading_bot.engine.signal_engine import SignalEngine
from trading_bot.tests.fixtures import FixtureProvider

PREV, TODAY = "2026-08-14", "2026-08-17"


def _bars(dates, base, drift=0.0, bars_per_day=30, vol=1.0, surge_last=0,
          range_pts=5.0):
    """Deterministic 5-min candle series: each bar closes `drift` points
    higher than the previous; range is ~2*range_pts points so the 14-bar
    ATR ≈ 2*range_pts. `surge_last` multiplies volume on the day's final 3
    bars (breakout volume expanding), which the agent reads as volume
    confirmation."""
    out, px = [], float(base)
    for day in dates:
        for i in range(bars_per_day):
            v = vol * (surge_last if i >= bars_per_day - 3 else 1.0)
            open_ = px
            close = open_ + drift
            high = max(open_, close) + range_pts
            low = min(open_, close) - range_pts
            out.append(Candle(date=day, open=open_, high=high, low=low,
                              close=close, volume=1000.0 * v))
            px = close
    return out


def _fresh_break(direction: str) -> list[Candle]:
    """The EARLY-entry scenario: yesterday closed 24000 inside a WIDE range
    (high 24015 / low 23985, ATR ~15-20). Today consolidates TIGHTLY around
    24002 — still inside yesterday's range, so the prior-session breakout term
    is ~0 — then the final bar pokes ABOVE (or below) the hour's range with
    2x volume. The live spot (24016 / 23986) already sits beyond the break,
    so the agent should fire on the fresh hour-range break while the day's
    completed move is still small."""
    prev = _bars([PREV], 24000.0, drift=0.0, range_pts=15.0)
    today: list[Candle] = []
    px = 24002.0
    for i in range(30):
        v = 2000.0 if i >= 27 else 1000.0
        if i < 28:          # tight consolidation, inside yesterday's range
            today.append(Candle(date=TODAY, open=px, high=px + 5.0,
                                low=px - 5.0, close=px, volume=v))
        elif i == 28:       # first poke out of the hour-range
            today.append(Candle(date=TODAY, open=px, high=px + 7.0,
                                low=px - 5.0, close=px + 2.0, volume=v))
            px += 2.0
        else:               # last bar (dropped from the range window): the break
            if direction == "up":
                today.append(Candle(date=TODAY, open=px, high=px + 13.0,
                                    low=px - 2.0, close=px + 10.0, volume=v))
                px += 10.0
            else:
                today.append(Candle(date=TODAY, open=px, high=px + 2.0,
                                    low=px - 15.0, close=px - 12.0, volume=v))
                px -= 12.0
    return prev + today


def _up_move() -> list[Candle]:
    """A big intraday up move: prior session flat at 24000, today +60 points
    (~6x the ~10-point 5-min ATR), with 2x volume on the breakout bars."""
    prev = _bars([PREV], 24000.0, drift=0.0)
    today = _bars([TODAY], prev[-1].close, drift=2.0, surge_last=2.0)
    return prev + today


def _down_move() -> list[Candle]:
    prev = _bars([PREV], 24000.0, drift=0.0)
    today = _bars([TODAY], prev[-1].close, drift=-2.0, surge_last=2.0)
    return prev + today


def _flat() -> list[Candle]:
    prev = _bars([PREV], 24000.0, drift=0.0)
    today = _bars([TODAY], prev[-1].close, drift=0.0)
    return prev + today


class TestIntradayMomentumAgent(unittest.TestCase):
    def _ctx(self, candles, spot=None):
        return MarketContext(symbol="NIFTY", spot=spot or candles[-1].close,
                             chain=None, candles=candles[-60:],
                             intraday=candles, data_source="fixture")

    def test_big_up_move_is_strongly_bullish(self):
        r = IntradayMomentumAgent().run(self._ctx(_up_move()))
        self.assertTrue(r.data_ok)
        self.assertGreaterEqual(r.score, 0.5)
        self.assertEqual(r.bias, "bullish")
        self.assertGreaterEqual(r.confidence, 0.5)
        self.assertIn("breakout above", r.summary)

    def test_big_down_move_is_strongly_bearish(self):
        r = IntradayMomentumAgent().run(self._ctx(_down_move()))
        self.assertTrue(r.data_ok)
        self.assertLessEqual(r.score, -0.5)
        self.assertEqual(r.bias, "bearish")
        self.assertIn("breakout below", r.summary)

    def test_quiet_session_is_neutral(self):
        r = IntradayMomentumAgent().run(self._ctx(_flat()))
        self.assertTrue(r.data_ok)
        self.assertLess(abs(r.score), 0.3)

    def test_no_intraday_data_drops_out(self):
        r = IntradayMomentumAgent().run(MarketContext(
            symbol="NIFTY", spot=24000.0, chain=None, candles=[],
            intraday=None, data_source="fixture"))
        self.assertFalse(r.data_ok)
        self.assertEqual(r.score, 0.0)

    def test_too_few_bars_drops_out(self):
        few = _bars([TODAY], 24000.0, drift=1.0, bars_per_day=5)
        r = IntradayMomentumAgent().run(self._ctx(few))
        self.assertFalse(r.data_ok)

    def test_early_breakout_fires_inside_prev_range(self):
        """The redesign's core promise: a fresh break of TODAY'S hour-range is
        a directional read even while the day sits inside YESTERDAY's range
        (prior-session breakout ~0) and the completed move is small — the bot
        leans as the move STARTS, not after it finishes."""
        candles = _fresh_break("up")
        r = IntradayMomentumAgent().run(self._ctx(candles, spot=candles[-1].close))
        self.assertTrue(r.data_ok)
        self.assertGreaterEqual(r.score, 0.5)
        self.assertEqual(r.bias, "bullish")
        self.assertIn("early breakout above", r.summary)
        # the fresh-range break is what fired it, not a prior-session breakout
        self.assertLess(r.details["breakout"], 0.3)
        self.assertGreaterEqual(r.details["early_break"], 0.5)

    def test_early_breakdown_fires_inside_prev_range(self):
        candles = _fresh_break("down")
        r = IntradayMomentumAgent().run(self._ctx(candles, spot=candles[-1].close))
        self.assertTrue(r.data_ok)
        self.assertLessEqual(r.score, -0.5)
        self.assertEqual(r.bias, "bearish")
        self.assertIn("early breakout below", r.summary)
        self.assertLess(r.details["breakout"], 0.3)
        self.assertLessEqual(r.details["early_break"], -0.5)


class TestIntradayInEngine(unittest.TestCase):
    """The redesign's core promise: a big intraday move flips a neutral
    composite into a directional BUY — the daily-candle agents alone would
    leave it at NO TRADE."""

    def _engine_signal(self, intraday, spot, require_confidence=True):
        provider = FixtureProvider("range")  # neutral fixture composite
        chain = provider.fetch_option_chain("NIFTY")
        candles = provider.fetch_candles("NIFTY")
        ctx = MarketContext(symbol="NIFTY", spot=spot, chain=chain,
                            candles=candles, intraday=intraday,
                            data_source="fixture")
        reports = [cls().run(ctx) for cls in ALL_AGENTS]
        engine = SignalEngine(provider=provider,
                              require_confidence=require_confidence)
        return engine._combine(ctx, reports, []), reports

    def test_up_move_flips_range_to_buy_call(self):
        sig, reports = self._engine_signal(_up_move(), _up_move()[-1].close,
                                           require_confidence=False)
        mom = {r.agent: r for r in reports}["intraday_momentum"]
        self.assertGreaterEqual(mom.score, 0.5)
        self.assertEqual(sig.direction, "BUY CALL")
        self.assertGreaterEqual(sig.score, cfg.BUY_CALL_THRESHOLD)

    def test_down_move_flips_range_to_buy_put(self):
        sig, reports = self._engine_signal(_down_move(), _down_move()[-1].close,
                                           require_confidence=False)
        mom = {r.agent: r for r in reports}["intraday_momentum"]
        self.assertLessEqual(mom.score, -0.5)
        self.assertEqual(sig.direction, "BUY PUT")
        self.assertLessEqual(sig.score, cfg.BUY_PUT_THRESHOLD)

    def test_range_fixture_without_intraday_stays_no_trade(self):
        provider = FixtureProvider("range")
        sig = SignalEngine(provider=provider).run("NIFTY")
        self.assertEqual(sig.direction, "NO TRADE")
