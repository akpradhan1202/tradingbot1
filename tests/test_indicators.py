"""Tests for core/indicators.py — pure math, no network."""

from __future__ import annotations

import math
import unittest

from trading_bot.core.indicators import (
    atr, bollinger, clamp, ema_series, linreg_slope, macd, rsi, sma, squash,
)


class TestSma(unittest.TestCase):
    def test_simple(self):
        out = sma([1.0, 2.0, 3.0, 4.0, 5.0], 3)
        self.assertTrue(math.isnan(out[0]) and math.isnan(out[1]))
        self.assertAlmostEqual(out[2], 2.0)
        self.assertAlmostEqual(out[3], 3.0)
        self.assertAlmostEqual(out[4], 4.0)


class TestEma(unittest.TestCase):
    def test_length_and_na(self):
        out = ema_series([float(i) for i in range(1, 31)], 5)
        self.assertEqual(len(out), 30)
        for v in out[:4]:
            self.assertTrue(math.isnan(v))
        for v in out[4:]:
            self.assertFalse(math.isnan(v))

    def test_constant_series(self):
        out = ema_series([5.0] * 20, 5)
        self.assertAlmostEqual(out[-1], 5.0)


class TestRsi(unittest.TestCase):
    def test_uptrend_is_100(self):
        out = rsi([float(i) for i in range(1, 30)], 14)
        self.assertAlmostEqual(out[-1], 100.0)

    def test_downtrend_is_0(self):
        out = rsi([float(i) for i in range(29, 0, -1)], 14)
        self.assertAlmostEqual(out[-1], 0.0)

    def test_flat_is_50(self):
        out = rsi([10.0] * 30, 14)
        self.assertAlmostEqual(out[-1], 50.0, places=5)

    def test_nan_prefix(self):
        out = rsi([float(i) for i in range(1, 20)], 14)
        self.assertTrue(math.isnan(out[13]))
        self.assertFalse(math.isnan(out[14]))


class TestMacd(unittest.TestCase):
    def test_shape_and_uptrend(self):
        # compounding growth -> accelerating trend -> MACD line and histogram up
        closes = [100.0 * 1.01 ** i for i in range(60)]
        ml, sl, hist = macd(closes)
        self.assertEqual(len(ml), 60)
        self.assertGreater(ml[-1], 0)
        self.assertGreater(hist[-1], 0)

    def test_downtrend_negative(self):
        # accelerating decline -> MACD line and histogram both negative
        closes = [100.0 - 0.02 * i * i for i in range(60)]
        ml, sl, hist = macd(closes)
        self.assertLess(ml[-1], 0)
        self.assertLess(hist[-1], 0)


class TestBollinger(unittest.TestCase):
    def test_bands(self):
        closes = [float(i) for i in range(1, 41)]
        upper, mid, lower = bollinger(closes, 20)
        self.assertEqual(len(upper), 40)
        self.assertGreater(upper[-1], mid[-1] > lower[-1])
        self.assertTrue(math.isnan(upper[10]))


class TestAtr(unittest.TestCase):
    def test_constant_range(self):
        highs = [11.0] * 20
        lows = [9.0] * 20
        closes = [10.0] * 20
        out = atr(highs, lows, closes, 14)
        self.assertAlmostEqual(out[-1], 2.0)


class TestHelpers(unittest.TestCase):
    def test_clamp(self):
        self.assertEqual(clamp(5), 1.0)
        self.assertEqual(clamp(-5), -1.0)
        self.assertEqual(clamp(0.5), 0.5)

    def test_squash(self):
        self.assertAlmostEqual(squash(0), 0.0)
        self.assertAlmostEqual(squash(1e9), 1.0)

    def test_linreg_slope_positive(self):
        self.assertGreater(linreg_slope([1.0, 2.0, 3.0, 4.0]), 0)
        self.assertLess(linreg_slope([4.0, 3.0, 2.0, 1.0]), 0)


if __name__ == "__main__":
    unittest.main()
