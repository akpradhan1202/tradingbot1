"""Tests for the multi-timeframe stock forecaster (core/stock_forecast.py)."""
import os
import random
import tempfile
import unittest

from datetime import date, timedelta

from trading_bot.core.stock_forecast import StockForecaster, _time_of_day
from trading_bot.core.models import Candle


def _days(closes: list[float]) -> list[Candle]:
    """Daily candles (oldest first) on real calendar dates (weekend-free)."""
    out = []
    prev = closes[0]
    day = date(2026, 1, 1)
    for c in closes:
        while day.weekday() >= 5:
            day += timedelta(days=1)
        hi = max(prev, c) * 1.004
        lo = min(prev, c) * 0.996
        out.append(Candle(date=day.isoformat(), open=prev, high=hi,
                          low=lo, close=c, volume=100.0))
        prev = c
        day += timedelta(days=1)
    return out


def _intraday(closes: list[float]) -> list[Candle]:
    """5-minute candles (oldest first), 75 bars per trading day."""
    out = []
    prev = closes[0]
    day, bar = 1, 0
    for c in closes:
        minutes = 9 * 60 + 15 + (bar % 75) * 5
        hh, mm = minutes // 60, minutes % 60
        out.append(Candle(date=f"2026-01-{day:02d}T{hh:02d}:{mm:02d}:00",
                          open=prev, high=max(prev, c) * 1.001,
                          low=min(prev, c) * 0.999, close=c, volume=100.0))
        prev = c
        bar += 1
        if bar % 75 == 0:
            day += 1
    return out


def _trend(n_bars: int, step: float, base: float = 100.0) -> list[float]:
    return [base + i * step for i in range(n_bars)]


def _intraday_trend(n_days: int, step: float, base: float = 100.0) -> list[Candle]:
    """A steady climb on 5-min bars over n trading days (75 bars each)."""
    return _intraday(_trend(n_days * 75, step, base))


class StockForecastTests(unittest.TestCase):
    def _fresh(self):
        return StockForecaster(os.path.join(tempfile.mkdtemp(), "sf.json"))

    # ------------------------------------------------------------ intraday
    def test_intraday_trend_up_up_15_30_60(self):
        # 30 days x 75 bars of a steady climb -> all intraday horizons UP and
        # the expected move grows with the horizon
        f = self._fresh().forecast("UPINTR", _intraday_trend(30, 0.2))
        self.assertTrue(f["available"])
        self.assertEqual(f["timeframe"], "intraday")
        for label in ("15min", "30min", "1hr"):
            h = f["horizons"][label]
            self.assertTrue(h["available"], label)
            self.assertEqual(h["direction"], "UP", label)
            self.assertGreater(h["points"], 0)
        self.assertGreater(f["horizons"]["1hr"]["points"],
                           f["horizons"]["15min"]["points"])
        self.assertGreater(f["horizons"]["1hr"]["predicted_close"], f["spot"])

    def test_intraday_trend_down(self):
        f = self._fresh().forecast("DNINTR", _intraday_trend(30, -0.2, base=500.0))
        for label in ("15min", "30min", "1hr"):
            self.assertEqual(f["horizons"][label]["direction"], "DOWN")

    # --------------------------------------------------------------- daily
    def test_daily_trend_up_1d_2d(self):
        closes = _trend(130, 0.25)
        f = self._fresh().forecast("UPDLY", _days(closes))
        self.assertTrue(f["available"])
        self.assertEqual(f["timeframe"], "daily")
        self.assertEqual(f["horizons"]["1day"]["direction"], "UP")
        self.assertEqual(f["horizons"]["2day"]["direction"], "UP")
        self.assertGreater(f["horizons"]["2day"]["points"],
                           f["horizons"]["1day"]["points"])

    # ------------------------------------------- compounding consistency
    def test_intraday_horizons_compound_consistently(self):
        # On a steady climb the row must be monotonic AND scale ~2x per step:
        # 30m ~ 2x15m, 1h ~ 2x30m (this was the bug - 1h could read BELOW 30m).
        f = self._fresh().forecast("CMPINTR", _intraday_trend(40, 0.1))
        p15 = f["horizons"]["15min"]["points"]
        p30 = f["horizons"]["30min"]["points"]
        p1h = f["horizons"]["1hr"]["points"]
        self.assertGreater(p30, p15)
        self.assertGreater(p1h, p30)
        self.assertTrue(1.2 < p30 / p15 < 3.2, f"30m/15m={p30 / p15:.2f}")
        self.assertTrue(1.2 < p1h / p30 < 3.2, f"1h/30m={p1h / p30:.2f}")

    def test_daily_horizons_compound(self):
        f = self._fresh().forecast("CMPDLY", _days(_trend(130, 0.25)))
        p1 = f["horizons"]["1day"]["points"]
        p2 = f["horizons"]["2day"]["points"]
        self.assertGreater(p2, p1)
        self.assertTrue(1.2 < p2 / p1 < 3.2, f"2d/1d={p2 / p1:.2f}")

    # ---------------------------------------------- confidence calibration
    def test_confidence_capped_and_humble(self):
        # Random walk: nothing to predict -> no horizon may claim a high
        # confidence, and none may exceed the hard cap.
        rng = random.Random(3)
        closes, p = [], 100.0
        for _ in range(40 * 75):
            p *= (1.0 + rng.gauss(0.0, 0.001))
            closes.append(p)
        f = self._fresh().forecast("RNDWALK", _intraday(closes))
        for label in ("15min", "30min", "1hr"):
            h = f["horizons"][label]
            if h.get("available"):
                self.assertLessEqual(h["confidence"], 0.85, label)
                self.assertGreaterEqual(h["confidence"], 0.5, label)

    def test_confidence_rises_with_resolved_track_record(self):
        # The bot must EARN confidence: with a strong realized win rate the
        # confidence should sit above the no-track-record baseline.
        dc = self._fresh()
        base = _intraday_trend(30, 0.2)
        closes = [c.close for c in base]
        f1 = dc.forecast("EARNER", base)
        low = f1["horizons"]["15min"]["confidence"]
        # a long winning streak resolves many forecasts in its favour
        ext = closes + _trend(75 * 8, 0.2, closes[-1] + 0.2)
        f2 = dc.forecast("EARNER", _intraday(ext))
        high = f2["horizons"]["15min"]["confidence"]
        self.assertGreaterEqual(high, low)
        self.assertGreaterEqual(f2["horizons"]["15min"]["track"]["resolved"], 1)

    # --------------------------------------- robustness (no linear blow-up)
    def test_extreme_bar_does_not_blow_up(self):
        # A +10% spike in the last few bars must not linearly extrapolate into
        # a nonsense 200-point crash: standardized features are winsorized, so
        # every horizon stays within a sane multiple of the current price.
        closes = _trend(40 * 75, 0.02, 100.0)
        spike = closes[:-3] + [closes[-4] * 1.1, closes[-4] * 1.09,
                               closes[-4] * 1.08]
        f = self._fresh().forecast("SPIKE", _intraday(spike))
        for label in ("15min", "30min", "1hr"):
            h = f["horizons"][label]
            if h.get("available"):
                self.assertLess(abs(h["points"]), 0.3 * f["spot"], label)

    # ------------------------------------------------ time-of-day feature
    def test_time_of_day_feature(self):
        self.assertAlmostEqual(_time_of_day("2026-01-01T09:15:00"), 0.0)
        self.assertAlmostEqual(_time_of_day("2026-01-01T15:30:00"), 1.0)
        self.assertAlmostEqual(_time_of_day("2026-01-01 12:22:00"),
                               (12 * 60 + 22 - 555) / 375.0)
        self.assertEqual(_time_of_day("2026-01-01"), 0.5)  # daily bar

    def test_flat_series_is_flat_or_tiny(self):
        closes = [50.0 + (0.01 if i % 2 else -0.01) for i in range(130)]
        f = self._fresh().forecast("FLATCO", _days(closes))
        for label in ("1day", "2day"):
            self.assertLess(abs(f["horizons"][label]["points"]), 2.0)

    def test_insufficient_history(self):
        f = self._fresh().forecast("NEWSTOCK", _days(_trend(30, 1.0)))
        self.assertFalse(f["available"])
        self.assertIn("reason", f["horizons"]["1day"])
        self.assertIn("reason", f["horizons"]["2day"])

    # ------------------------------------------------------------- learning
    def test_intraday_learning_resolves_old_forecasts(self):
        dc = self._fresh()
        base = _intraday_trend(30, 0.2)
        closes = [c.close for c in base]
        f1 = dc.forecast("LRNIN", base)
        self.assertTrue(f1["horizons"]["15min"]["available"])
        # advance the series by a day's worth of bars -> 15m/30m/1h resolve
        ext_closes = closes + _trend(75, 0.2, closes[-1] + 0.2)
        ext = _intraday(ext_closes)
        f2 = dc.forecast("LRNIN", ext)
        for label in ("15min", "30min", "1hr"):
            tr = f2["horizons"][label]["track"]
            self.assertGreaterEqual(tr["resolved"], 1, label)
            self.assertIsNotNone(tr["win_rate"], label)
        # state persists across instances
        dc2 = StockForecaster(dc.path)
        f3 = dc2.forecast("LRNIN", ext)
        self.assertGreaterEqual(f3["horizons"]["15min"]["track"]["resolved"], 1)

    def test_daily_learning_resolves(self):
        dc = self._fresh()
        base = _trend(130, 0.25)
        dc.forecast("LRNDY", _days(base))
        ext = base + _trend(3, 0.25, base[-1] + 0.25)
        f2 = dc.forecast("LRNDY", _days(ext))
        self.assertGreaterEqual(f2["horizons"]["1day"]["track"]["resolved"], 1)
        self.assertGreaterEqual(f2["horizons"]["2day"]["track"]["resolved"], 1)

    def test_deterministic_output(self):
        a = self._fresh().forecast("DETCO", _intraday_trend(40, 0.1))
        b = self._fresh().forecast("DETCO", _intraday_trend(40, 0.1))
        self.assertEqual(a["horizons"]["15min"]["points"],
                         b["horizons"]["15min"]["points"])
        self.assertEqual(a["horizons"]["1hr"]["points"],
                         b["horizons"]["1hr"]["points"])


if __name__ == "__main__":
    unittest.main()
