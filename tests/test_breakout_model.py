"""Tests for the breakout model (core/breakout_model.py)."""
import unittest

from trading_bot.core.breakout_model import BreakoutModel, _measured_targets
from trading_bot.core.models import Candle


def _day(i: int, o, h, l, c, v=100.0) -> Candle:
    return Candle(date=f"2026-01-{i + 1:02d}", open=o, high=h, low=l, close=c,
                  volume=v)


def _series(days: list[Candle]) -> list[Candle]:
    return days


class BreakoutModelTests(unittest.TestCase):
    def test_strong_breakout_with_retest_scores_aplus(self):
        # 40 days of base building/testing ~100 inside a 91-100 box, then break
        # above on 2x volume, retest 100 (becomes support), bounce to 102.
        # Box height 8.9 -> measured T2 = 99.9 + 8.9 = 108.8, which pays > 2:1
        # from the retest entry -> A+ with R:R intact.
        days = []
        for i in range(40):
            days.append(_day(i, 96 + (i % 5) * 0.5, 99.9, 91.0, 98.0 + (i % 5) * 0.4))
        days.append(_day(40, 99.0, 100.8, 98.8, 100.4, v=200.0))   # breakout day
        days.append(_day(41, 100.5, 100.6, 99.7, 100.9))           # retest low
        days.append(_day(42, 101.0, 102.3, 100.5, 102.0, v=180.0))  # bounce
        idx = [_day(i, 100.0 + i * 0.01, 100.1 + i * 0.01, 99.9, 100.0 + i * 0.01)
               for i in range(len(days))]  # index basically flat -> RS positive
        m = BreakoutModel("")
        r = m.analyze("STKA", days, index_candles=idx, delivery_pct=65.0)
        self.assertTrue(r["ok"])
        self.assertTrue(r["close_above"])
        self.assertFalse(r["close_below"])       # one direction, not both
        self.assertTrue(r["retest"])
        self.assertTrue(r["broke_major"])
        self.assertGreaterEqual(r["vol_ratio"], 1.5)
        self.assertEqual(r["grade"], "A+")
        self.assertGreaterEqual(r["score"], 12)
        self.assertTrue(r["rr_ok"])
        self.assertIsNotNone(r["sl"])
        self.assertIsNotNone(r["target"])
        self.assertLess(r["sl"], 100.0)          # SL below the retest low
        # measured-move targets from the box (user's formula)
        self.assertAlmostEqual(r["support"], 91.0, delta=0.01)
        self.assertAlmostEqual(r["range_height"], 99.9 - 91.0, delta=0.05)
        self.assertAlmostEqual(r["target_1"], 99.9 + (99.9 - 91.0) / 2.0, delta=0.05)
        self.assertAlmostEqual(r["target_2"], 99.9 + (99.9 - 91.0), delta=0.05)
        self.assertFalse(r["target_blocked"])
        risk = r["entry"] - r["sl"]
        self.assertAlmostEqual(r["rr"], (r["target_2"] - r["entry"]) / risk, delta=0.02)
        self.assertIn("STKA", m.state["open"])   # tradeable signal recorded
        self.assertTrue(r["momentum_ok"])
        self.assertFalse(any("RSI extremely" in f for f in r["flags"]))

    def test_strong_breakdown_with_retest_scores_aplus(self):
        # Mirror of the breakout test: a 40-day base testing ~100 inside a
        # 100-109 box, then break BELOW support on 2x volume, retest 100
        # (becomes resistance), resume down to 98. Box height 9 -> measured
        # T2 = 100 - 9 = 91, which pays > 2:1 from the retest entry -> A+.
        days = []
        for i in range(40):
            days.append(_day(i, 101.0 + (i % 5) * 0.5, 109.0, 100.0,
                             102.0 + (i % 5) * 0.4))
        days.append(_day(40, 101.0, 101.2, 99.2, 99.6, v=200.0))   # breakdown day
        days.append(_day(41, 99.5, 100.4, 99.3, 99.1))             # retest high
        days.append(_day(42, 99.0, 99.5, 98.0, 98.2, v=180.0))     # resume down
        # index in a clear downtrend -> the stock's decline is RELATIVE
        # strength (the stock fell less than the market over 5 days)
        idx = [_day(i, 100.0 - i * 1.2, 100.1 - i * 1.2, 99.9 - i * 1.2,
                    100.0 - i * 1.2) for i in range(len(days))]
        m = BreakoutModel("")
        r = m.analyze("STKD", days, index_candles=idx, delivery_pct=65.0,
                      direction="down")
        self.assertTrue(r["ok"])
        self.assertEqual(r["direction"], "down")
        self.assertTrue(r["close_below"])
        self.assertFalse(r["close_above"])       # one direction, not both
        self.assertTrue(r["retest"])
        self.assertTrue(r["broke_major"])
        self.assertGreaterEqual(r["vol_ratio"], 1.5)
        self.assertEqual(r["grade"], "A+")
        self.assertGreaterEqual(r["score"], 12)
        self.assertTrue(r["rr_ok"])
        self.assertIsNotNone(r["sl"])
        self.assertIsNotNone(r["target"])
        self.assertGreater(r["sl"], 100.0)          # SL above the retest high
        self.assertLess(r["target"], 100.0)         # targets below support
        # measured-move targets projected DOWNWARD from the 100-109 box
        self.assertAlmostEqual(r["support"], 100.0, delta=0.01)
        self.assertAlmostEqual(r["range_height"], 109.0 - 100.0, delta=0.05)
        self.assertAlmostEqual(r["target_1"], 100.0 - (109.0 - 100.0) / 2.0,
                               delta=0.05)
        self.assertAlmostEqual(r["target_2"], 100.0 - (109.0 - 100.0),
                               delta=0.05)
        risk = r["sl"] - r["entry"]
        self.assertAlmostEqual(r["rr"], (r["entry"] - r["target_2"]) / risk,
                               delta=0.02)
        self.assertIn("STKD", m.state["open"])     # tradeable signal recorded
        self.assertTrue(m.state["open"]["STKD"]["band"].startswith("down:"))
        self.assertTrue(r["momentum_ok"])

    def test_measured_move_targets_down(self):
        # user's formula mirrored: 450-500 box (height 50), breakdown below
        # 450 -> T1 425, T2 400
        t1, t2, blk = _measured_targets(450.0, 50.0, [500.0, 470.0, 510.0], "down")
        self.assertAlmostEqual(t1, 425.0)
        self.assertAlmostEqual(t2, 400.0)
        self.assertIsNone(blk)
        # a prior low at 410 blocks the downward move -> T2 capped to 410
        t1, t2, blk = _measured_targets(450.0, 50.0,
                                        [500.0, 470.0, 410.0, 405.0], "down")
        self.assertAlmostEqual(t1, 425.0)
        self.assertAlmostEqual(t2, 410.0)
        self.assertAlmostEqual(blk, 410.0)

    def test_wick_below_but_close_above_is_fake(self):
        # Low pierces 100 but closes back at 101 -> NOT a breakdown (rule 3).
        days = []
        for i in range(40):
            days.append(_day(i, 101.0, 110.0, 100.0, 102.0))
        days.append(_day(40, 101.5, 102.0, 99.5, 101.2, v=50.0))  # wick + low vol
        m = BreakoutModel("")
        r = m.analyze("STKC", days, direction="down")
        self.assertFalse(r["close_below"])
        self.assertEqual(r["grade"], "Avoid")
        self.assertTrue(any("NOT close below" in f for f in r["flags"]))
        self.assertTrue(any("volume below" in f for f in r["flags"]))
        self.assertNotIn("STKC", m.state["open"])

    def test_measured_move_targets_helper(self):
        # user's example: 450-500 box (height 50) -> T1 525, T2 550
        t1, t2, blk = _measured_targets(500.0, 50.0, [450.0, 480.0, 420.0])
        self.assertAlmostEqual(t1, 525.0)
        self.assertAlmostEqual(t2, 550.0)
        self.assertIsNone(blk)
        # a prior high at 535 blocks the measured move -> T2 capped to 535
        t1, t2, blk = _measured_targets(500.0, 50.0, [450.0, 480.0, 535.0, 540.0])
        self.assertAlmostEqual(t1, 525.0)          # blocker above T1
        self.assertAlmostEqual(t2, 535.0)          # capped at next resistance
        self.assertAlmostEqual(blk, 535.0)
        # blocker inside T1 too -> both capped
        t1, t2, blk = _measured_targets(500.0, 50.0, [510.0, 535.0])
        self.assertAlmostEqual(t1, 510.0)
        self.assertAlmostEqual(t2, 510.0)
        self.assertAlmostEqual(blk, 510.0)

    def test_tight_box_measured_move_fails_rr(self):
        # tight 98.4-99.9 box (height 1.5) -> measured T2 ~101.4, already below
        # the 102 bounce -> the box move is exhausted, R:R bar fails
        days = []
        for i in range(40):
            days.append(_day(i, 97.0, 99.9, 98.4, 98.0))
        days.append(_day(40, 99.0, 100.8, 98.8, 100.4, v=200.0))   # breakout
        days.append(_day(41, 100.5, 100.6, 99.7, 100.9))           # retest
        days.append(_day(42, 101.0, 102.3, 100.5, 102.0, v=180.0))  # bounce
        r = BreakoutModel("").analyze("TIGHT", days, delivery_pct=65.0)
        self.assertTrue(r["close_above"])
        self.assertFalse(r["rr_ok"])
        self.assertTrue(any("measured" in f for f in r["flags"]))

    def test_wick_above_but_close_below_is_fake(self):
        # High pierces 100 but closes back at 99 -> NOT a breakout (rule 3).
        days = []
        for i in range(40):
            days.append(_day(i, 97.0, 99.8, 96.0, 98.0))
        days.append(_day(40, 99.5, 100.8, 98.5, 98.9, v=50.0))  # wick + low volume
        m = BreakoutModel("")
        r = m.analyze("STKB", days)
        self.assertFalse(r["close_above"])
        self.assertEqual(r["grade"], "Avoid")
        self.assertTrue(any("NOT close above" in f for f in r["flags"]))
        self.assertTrue(any("volume below" in f for f in r["flags"]))
        self.assertNotIn("STKB", m.state["open"])

    def test_learning_resolves_win_and_loss(self):
        def flat(n):
            return [_day(i, 100.0 + i * 0.01, 100.1 + i * 0.01, 99.9,
                         100.0 + i * 0.01) for i in range(n)]
        days = []
        for i in range(40):
            days.append(_day(i, 96.0, 99.8, 95.5, 98.0))
        days.append(_day(40, 99.0, 101.0, 98.8, 100.4, v=200.0))  # breakout
        m = BreakoutModel("")
        m.analyze("WIN", days, index_candles=flat(len(days)))
        band = m.state["open"]["WIN"]["band"]
        self.assertEqual(m.stats()["resolved"], 0)

        # stop hit on the first follow-up day -> loss
        lose = days + [_day(41, 100.0, 100.2, 96.0, 96.2),
                       _day(42, 96.0, 96.5, 95.0, 95.2)]
        m.analyze("WIN", lose, index_candles=flat(len(lose)))
        self.assertEqual(m.stats()["resolved"], 1)
        self.assertEqual(m.state["bands"][band]["wins"], 0)

        # fresh breakout signal (same setup, same band)
        fresh = days[:40] + [_day(40, 99.0, 101.0, 98.8, 100.4, v=200.0)]
        m.analyze("WIN", fresh, index_candles=flat(len(fresh)))
        self.assertEqual(m.stats()["resolved"], 1)
        self.assertEqual(m.state["bands"][band]["n"], 1)

        # one big day that reaches the target -> win
        hit = fresh + [_day(41, 100.5, 105.5, 100.2, 105.0)]
        m.analyze("WIN", hit, index_candles=flat(len(hit)))
        self.assertEqual(m.stats()["resolved"], 2)
        self.assertEqual(m.state["bands"][band]["wins"], 1)

    def test_extended_gap_is_flagged_not_recorded(self):
        days = []
        for i in range(40):
            days.append(_day(i, 96.0, 99.8, 95.5, 98.0))
        days.append(_day(40, 105.0, 106.0, 104.5, 105.5, v=300.0))  # +7% gap
        m = BreakoutModel("")
        r = m.analyze("STKE", days)
        self.assertTrue(r["extended"])
        self.assertTrue(any("extended" in f for f in r["flags"]))
        self.assertNotIn("STKE", m.state["open"])

    def test_relative_strength_filter(self):
        days = []
        for i in range(40):
            days.append(_day(i, 96.0, 99.8, 95.5, 98.0))
        days.append(_day(40, 99.0, 101.0, 98.8, 100.4, v=200.0))
        strong_idx = [_day(i, 100.0 + i * 0.5, 100.1 + i * 0.5, 99.9,
                           100.0 + i * 0.5) for i in range(len(days))]  # +20% index
        m = BreakoutModel("")
        r = m.analyze("STKR", days, index_candles=strong_idx)
        self.assertFalse(r["rs_ok"])
        self.assertIsNotNone(r["rs_edge"])


if __name__ == "__main__":
    unittest.main()
