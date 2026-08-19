"""Tests for the walk-forward self-test (core/self_test.py)."""

from __future__ import annotations

import os
import tempfile
import unittest
from datetime import datetime

from trading_bot.core.learning import PredictionJournal
from trading_bot.core.models import (Candle, OptionChain, OptionLeg,
                                     OptionStrike)
from trading_bot.core.self_test import atr, run_intraday_self_test, run_self_test, scan_intraday
from trading_bot.tests.fixtures import fixture_candles


def _candles(n: int = 120, start: float = 100.0, drift: float = 0.01) -> list[Candle]:
    out = []
    p = start
    for i in range(n):
        o = p
        c = p * (1 + drift + (0.01 if i % 3 else -0.01))
        out.append(Candle(f"2026-01-{1 + i:02d}", o, max(o, c) * 1.005,
                          min(o, c) * 0.995, c, volume=1_000_000.0))
        p = c
    return out


def _mixed_candles(n_up: int = 60, n_down: int = 60,
                   start: float = 100.0) -> list[Candle]:
    """A clear up leg followed by a clear down leg, so a walk-forward replay
    sees BOTH regimes and must emit BUY CALL and BUY PUT predictions."""
    out = []
    p = start
    for i in range(n_up):
        o = p
        c = p * (1 + 0.015 + (0.01 if i % 3 else -0.005))
        out.append(Candle(f"2026-01-{1 + i:02d}", o, max(o, c) * 1.005,
                          min(o, c) * 0.995, c, volume=1_000_000.0))
        p = c
    for i in range(n_down):
        o = p
        c = p * (1 - 0.015 + (0.005 if i % 3 else -0.005))
        out.append(Candle(f"2026-02-{1 + i:02d}", o, max(o, c) * 1.005,
                          min(o, c) * 0.995, c, volume=1_000_000.0))
        p = c
    return out


def _intraday_candles(days: int = 12, bars: int = 13,
                      drift: float = 0.001) -> list[Candle]:
    """Synthetic 15-min candles: `days` trading days x `bars` bars each, with
    a small upward drift so intraday signals fire."""
    out = []
    p = 100.0
    for d in range(days):
        date = f"2026-03-{1 + d:02d}"
        for b in range(bars):
            o = p
            c = p * (1 + drift + (0.002 if b % 4 == 0 else -0.001))
            hour = 9 + (b * 15) // 60
            minute = 15 + (b * 15) % 60
            ts = f"{date}T{hour:02d}:{minute:02d}:00"
            out.append(Candle(ts, o, max(o, c) * 1.004,
                              min(o, c) * 0.996, c, volume=1_000_000.0))
            p = c
    return out


class TestAtr(unittest.TestCase):
    def test_atr_basic(self):
        c = _candles(20)
        v = atr(c, 14)
        self.assertIsNotNone(v)
        self.assertGreater(v, 0)

    def test_atr_too_few(self):
        self.assertIsNone(atr(_candles(5), 14))


class TestSelfTest(unittest.TestCase):
    def _tmp_journal(self):
        d = tempfile.mkdtemp()
        return PredictionJournal(os.path.join(d, "learning.json"))

    def test_bullish_fixture_produces_predictions(self):
        candles = fixture_candles("NIFTY", days=120, scenario="bullish")
        j = self._tmp_journal()
        res = run_self_test(candles, "NIFTY", j, min_history=45, mode="legacy")
        self.assertTrue(res["ok"])
        self.assertGreater(res["predictions"], 0)
        self.assertEqual(res["wins"] + res["losses"] + res["expired"],
                         res["predictions"])
        self.assertEqual(res["backfilled"], res["predictions"])
        self.assertIsNotNone(res["direction_win_rate"])

    def test_backfills_journal_with_resolved_entries(self):
        candles = fixture_candles("NIFTY", days=120, scenario="bullish")
        j = self._tmp_journal()
        run_self_test(candles, "NIFTY", j, min_history=45, mode="legacy")
        stats = j.stats()
        self.assertGreaterEqual(stats["resolved"], 1)
        self.assertGreater(stats["total"], 0)
        # every backfilled entry is already resolved
        for e in j._entries:
            self.assertTrue(e["evaluated"])
            self.assertIn(e["outcome"], ("win", "loss", "expired"))

    def test_too_few_candles(self):
        res = run_self_test(_candles(10), "NIFTY", None)
        self.assertFalse(res["ok"])
        self.assertIn("candles", res["reason"])

    def test_no_journal_still_runs(self):
        candles = fixture_candles("NIFTY", days=120, scenario="bullish")
        res = run_self_test(candles, "NIFTY", None, min_history=45)
        self.assertTrue(res["ok"])
        self.assertEqual(res["backfilled"], 0)

    def test_mixed_regime_backfills_both_directions(self):
        """The walk-forward over an up-then-down series must backfill BUY PUT
        entries as well as BUY CALL — this is what grows the put side's real
        resolved track record from past data (the user's ask before Monday)."""
        candles = _mixed_candles()
        j = self._tmp_journal()
        res = run_self_test(candles, "NIFTY", j, min_history=45, mode="legacy")
        self.assertTrue(res["ok"])
        self.assertEqual(res["backfilled"], res["predictions"])
        by_dir = j.stats()["by_direction"]
        self.assertGreater(by_dir["BUY CALL"]["total"], 0)
        self.assertGreater(by_dir["BUY PUT"]["total"], 0)
        self.assertGreaterEqual(by_dir["BUY PUT"]["resolved"], 1)

    def test_put_side_learning_activates(self):
        """With enough resolved put outcomes, the per-direction learned blend
        and calibration activate for BUY PUT on their own."""
        candles = _mixed_candles()
        j = self._tmp_journal()
        run_self_test(candles, "NIFTY", j, min_history=45, mode="legacy")
        self.assertIsNotNone(j.learned_weights("BUY PUT"))
        # the put side has enough resolved outcomes to calibrate its own
        # confidence (the gate calibration() requires per direction)
        from trading_bot import config as cfg
        self.assertGreaterEqual(j._calibration_samples("BUY PUT"),
                                cfg.LEARNING_MIN_BIN_SAMPLES)

    # -- full-ensemble replay (historical option chains) ------------------
    @staticmethod
    def _chains_for(candles: list[Candle]) -> dict[str, OptionChain]:
        """One synthetic chain per day: strikes span spot +-350, CIOI present
        so the seller agent is active."""
        out = {}
        for c in candles:
            strikes = []
            for k in range(-7, 8):
                strike = round(c.close / 50.0) * 50.0 + k * 50.0
                oi = 12_000.0 + abs(k) * 300.0
                strikes.append(OptionStrike(
                    strike=strike,
                    ce=OptionLeg(strike=strike, side="CE", oi=oi + 1500.0,
                                 cioi=400.0, volume=1e6, ltp=55.0),
                    pe=OptionLeg(strike=strike, side="PE", oi=oi,
                                 cioi=-120.0, volume=1e6, ltp=45.0)))
            out[c.date] = OptionChain(
                symbol="NIFTY", spot=c.close,
                timestamp=datetime.fromisoformat(c.date + "T15:00:00"),
                source="upstox_history", expiries=["2026-08-25"],
                expiry="2026-08-25", strikes=strikes)
        return out

    def test_chain_ensemble_replay_runs_all_agents(self):
        candles = fixture_candles("NIFTY", days=120, scenario="bullish")
        chains = self._chains_for(candles)
        res = run_self_test(candles, "NIFTY", None, min_history=45,
                            chains=chains, mode="legacy")
        self.assertTrue(res["ok"])
        # every walk-forward day had a usable chain -> no data skips, and
        # each day either produced a prediction or was a no-edge skip
        self.assertEqual(res["chain_skipped"], 0)
        self.assertEqual(res["chain_days"], len(candles) - 1 - 45)
        self.assertEqual(res["predictions"] + res["skipped"],
                         len(candles) - 1 - 45)
        self.assertGreater(res["chain_days"], 0)
        self.assertEqual(res["chain_predictions"], res["predictions"])
        for t in res["trades"]:
            self.assertTrue(t["chain_used"])
            self.assertIn("option_chain_analysis", t["agents"])
            self.assertIn("option_seller_position", t["agents"])
            self.assertIn("candle_pattern", t["agents"])
            self.assertIn("technical_analysis", t["agents"])

    def test_chain_replay_backfills_into_journal(self):
        candles = fixture_candles("NIFTY", days=120, scenario="bullish")
        chains = self._chains_for(candles)
        j = self._tmp_journal()
        res = run_self_test(candles, "NIFTY", j, min_history=45, chains=chains,
                            mode="legacy")
        self.assertEqual(res["backfilled"], res["predictions"])
        stats = j.stats()
        self.assertGreaterEqual(stats["resolved"], 1)

    def test_chain_missing_days_fall_back_to_candle_only(self):
        candles = fixture_candles("NIFTY", days=120, scenario="bullish")
        chains = self._chains_for(candles)
        # drop the chains for the first 30 walk-forward days
        for c in candles[45:75]:
            chains.pop(c.date, None)
        res = run_self_test(candles, "NIFTY", None, min_history=45,
                            chains=chains, mode="legacy")
        self.assertTrue(res["ok"])
        # only the 44 days that kept their chain replayed the full ensemble
        self.assertEqual(res["chain_days"], 44)
        self.assertEqual(res["chain_skipped"], 0)
        self.assertEqual(res["predictions"] + res["skipped"],
                         len(candles) - 1 - 45)
        self.assertGreater(res["skipped"], 0)  # candle-only days + no-edge


class TestIntradaySelfTest(unittest.TestCase):
    def _tmp_journal(self):
        d = tempfile.mkdtemp()
        return PredictionJournal(os.path.join(d, "learning.json"))

    def test_rejects_daily_candles(self):
        candles = fixture_candles("NIFTY", days=30, scenario="bullish")
        res = run_intraday_self_test(candles, "NIFTY", None)
        self.assertFalse(res["ok"])
        self.assertIn("intraday", res["reason"])

    def test_requires_min_history(self):
        candles = _intraday_candles(days=2, bars=13)
        res = run_intraday_self_test(candles, "NIFTY", None, min_history=3)
        self.assertTrue(res["ok"])
        self.assertEqual(res["predictions"], 0)

    def test_bullish_intraday_produces_predictions(self):
        candles = _intraday_candles(days=12, bars=13, drift=0.004)
        j = self._tmp_journal()
        res = run_intraday_self_test(candles, "NIFTY", j, min_history=2,
                                     min_confidence=0.0)
        self.assertTrue(res["ok"])
        self.assertGreater(res["predictions"], 0)
        self.assertEqual(res["wins"] + res["losses"] + res["expired"],
                         res["predictions"])
        self.assertEqual(res["backfilled"], res["predictions"])
        self.assertIn("days", res)
        self.assertEqual(res["days"], 12)

    def test_no_journal_still_runs(self):
        candles = _intraday_candles(days=12, bars=13)
        res = run_intraday_self_test(candles, "NIFTY", None, min_history=2,
                                     min_confidence=0.0)
        self.assertTrue(res["ok"])
        self.assertEqual(res["backfilled"], 0)


class TestScanIntraday(unittest.TestCase):
    def test_rejects_daily_candles(self):
        candles = fixture_candles("NIFTY", days=30, scenario="bullish")
        res = scan_intraday(candles, "NIFTY")
        self.assertFalse(res["ok"])
        self.assertIn("intraday", res["reason"])

    def test_rejects_empty(self):
        res = scan_intraday([], "NIFTY")
        self.assertFalse(res["ok"])

    def test_no_trade_when_neutral(self):
        # The helper's default drift (0.001 = ~1.3%/day) is a genuine up-move
        # fixture — it reads BUY CALL once the technical agent's share of the
        # two-agent blend grew. A neutral market needs a neutral fixture.
        candles = _intraday_candles(days=4, bars=13, drift=0.0002)
        res = scan_intraday(candles, "NIFTY", min_confidence=0.0)
        self.assertTrue(res["ok"])
        self.assertEqual(res["direction"], "NO TRADE")
        self.assertIn("analysis", res)
        self.assertGreaterEqual(len(res["analysis"]), 2)

    def test_trade_when_bullish(self):
        candles = _intraday_candles(days=6, bars=13, drift=0.004)
        res = scan_intraday(candles, "NIFTY", min_confidence=0.0)
        self.assertTrue(res["ok"])
        self.assertEqual(res["direction"], "BUY CALL")
        self.assertIn("entry", res)
        self.assertIn("target", res)
        self.assertIn("stop", res)
        self.assertGreater(res["target"], res["entry"])
        self.assertLess(res["stop"], res["entry"])


if __name__ == "__main__":
    unittest.main()
