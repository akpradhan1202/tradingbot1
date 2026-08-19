"""Tests for the live self-learning candle forecaster (core/live_learner.py)."""

from __future__ import annotations

import math
import os
import tempfile
import unittest

from trading_bot.core.live_learner import LiveLearner, _FEATURE_NAMES, _feature_rows
from trading_bot.core.models import Candle
from trading_bot.tests.fixtures import fixture_candles


def _intraday_candles(n: int = 120, drift: float = 0.00015) -> list[Candle]:
    """Deterministic 5-minute-like candles with a slight upward drift."""
    candles: list[Candle] = []
    price = 24450.0
    for i in range(n):
        minutes = 9 * 60 + 15 + i * 5
        hh, mm = minutes // 60, minutes % 60
        date = f"2026-08-14T{hh:02d}:{mm:02d}:00"
        o = price
        c = price * (1.0 + drift + (0.0004 if i % 3 else -0.0002))
        hi = max(o, c) * 1.0008
        lo = min(o, c) * 0.9992
        candles.append(Candle(date=date, open=o, high=hi, low=lo, close=c,
                              volume=1000.0 + (i % 7) * 50.0))
        price = c
    return candles


class FeatureRowsTest(unittest.TestCase):
    def test_row_count_and_finiteness(self):
        candles = _intraday_candles(120)
        rows = _feature_rows(candles)
        self.assertEqual(len(rows), 120 - 1 - 20)  # _WARMUP + target shift
        self.assertEqual(len(rows[0][0]), len(_FEATURE_NAMES))
        for feats, y in rows:
            self.assertTrue(all(math.isfinite(f) for f in feats))
            self.assertTrue(math.isfinite(y))

    def test_too_few_candles_gives_no_rows(self):
        self.assertEqual(_feature_rows(_intraday_candles(10)), [])


class LiveLearnerTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self._tmp.name, "learner.json")

    def tearDown(self):
        self._tmp.cleanup()

    def test_forecast_available_and_wellformed(self):
        ll = LiveLearner(self.path)
        fc = ll.update("NIFTY", _intraday_candles(90), "5minute")
        self.assertTrue(fc["available"])
        self.assertIn(fc["direction"], ("UP", "DOWN", "FLAT"))
        self.assertTrue(isinstance(fc["points"], (int, float)))
        self.assertGreaterEqual(fc["samples"], 40)
        self.assertEqual(fc["interval"], "5minute")
        self.assertEqual(fc["interval_label"], "5 min")
        self.assertTrue(0.0 <= fc["confidence"] <= 1.0)
        self.assertAlmostEqual(fc["predicted_close"], fc["spot"] + fc["points"], places=1)

    def test_withheld_when_too_few_samples(self):
        ll = LiveLearner(self.path)
        fc = ll.update("NIFTY", _intraday_candles(30), "5minute")
        self.assertFalse(fc["available"])
        self.assertIn("need at least", fc["reason"])

    def test_daily_interval_fallback_label(self):
        ll = LiveLearner(self.path)
        fc = ll.update("NIFTY", fixture_candles("NIFTY", days=90), "1day")
        self.assertTrue(fc["available"])
        self.assertEqual(fc["interval"], "1day")
        self.assertEqual(fc["interval_label"], "1 day")

    def test_track_record_resolves_previous_forecast(self):
        ll = LiveLearner(self.path)
        candles = _intraday_candles(100)
        fc1 = ll.update("NIFTY", candles[:-1], "5minute")
        self.assertTrue(fc1["available"])
        self.assertEqual(fc1["track"]["resolved"], 0)
        fc2 = ll.update("NIFTY", candles, "5minute")
        self.assertEqual(fc2["track"]["resolved"], 1)
        self.assertIn(fc2["track"]["wins"], (0, 1))
        self.assertIn(fc2["track"]["win_rate"], (0.0, 1.0))

    def test_resolution_uses_first_candle_after_base(self):
        """A forecast is scored against the FIRST bar after the base candle,
        not against the newest candle (so 5-min forecasts aren't judged on
        multi-hour moves when the server was offline)."""
        ll = LiveLearner(self.path)
        candles = _intraday_candles(100)
        fc1 = ll.update("NIFTY", candles[:-2], "5minute")  # base = candles[-3]
        base_close = candles[-3].close
        fc2 = ll.update("NIFTY", candles, "5minute")       # first after base = candles[-2]
        tr = fc2["track"]
        self.assertEqual(tr["resolved"], 1)
        expected = round(candles[-2].close - base_close, 2)
        resolved = [e for e in ll.stats()["track"]["NIFTY|5minute"]["recent"]
                    if e.get("resolved")]
        self.assertEqual(resolved[-1]["realized"], expected)

    def test_deterministic(self):
        a = LiveLearner(self.path)
        b = LiveLearner(self.path)
        candles = _intraday_candles(90)
        fa = a.update("NIFTY", candles, "5minute")
        fb = b.update("NIFTY", candles, "5minute")
        self.assertEqual(fa["direction"], fb["direction"])
        self.assertEqual(fa["points"], fb["points"])
        self.assertEqual(fa["prob_up"], fb["prob_up"])

    def test_persistence_roundtrip(self):
        ll = LiveLearner(self.path)
        ll.update("NIFTY", _intraday_candles(90), "5minute")
        ll.update("BANKNIFTY", fixture_candles("BANKNIFTY", days=80), "1day")
        stats = ll.stats()
        self.assertEqual(len(stats["models"]), 2)

        reloaded = LiveLearner(self.path)  # fresh instance, same file
        st2 = reloaded.stats()
        self.assertEqual(st2["models"]["NIFTY|5minute"]["samples"],
                         stats["models"]["NIFTY|5minute"]["samples"])
        self.assertEqual(st2["models"]["BANKNIFTY|1day"]["samples"],
                         stats["models"]["BANKNIFTY|1day"]["samples"])
        self.assertEqual(st2["track"]["NIFTY|5minute"]["total"], 1)

    def test_stats_shape(self):
        ll = LiveLearner(self.path)
        ll.update("NIFTY", _intraday_candles(90), "5minute")
        st = ll.stats()
        self.assertTrue(st["enabled"])
        self.assertIn("models", st)
        self.assertIn("track", st)
        m = st["models"]["NIFTY|5minute"]
        self.assertIn("samples", m)
        self.assertIn("trained_at", m)
        self.assertIn("last_forecast", m)

    def test_disabled_when_path_empty(self):
        ll = LiveLearner("")
        fc = ll.update("NIFTY", _intraday_candles(90), "5minute")
        self.assertTrue(fc["available"])  # still predicts in-memory
        self.assertFalse(ll.stats()["enabled"])

    def test_large_six_month_history_trains(self):
        """A ~6-month 5-minute history (thousands of bars) fits and predicts."""
        ll = LiveLearner(self.path)
        fc = ll.update("NIFTY", _intraday_candles(2000), "5minute")
        self.assertTrue(fc["available"])
        self.assertGreaterEqual(fc["samples"], 1900)
        self.assertIn(fc["direction"], ("UP", "DOWN", "FLAT"))
        # history window is reported so the UI can show training coverage
        self.assertIn("start", fc["history"])
        self.assertIn("end", fc["history"])

    def test_skip_refit_when_no_new_bar(self):
        """Same candles twice -> the fitted model is reused (same trained_at),
        so the 2s auto-refresh doesn't refit thousands of rows every tick."""
        ll = LiveLearner(self.path)
        candles = _intraday_candles(120)
        fc1 = ll.update("NIFTY", candles, "5minute")
        fc2 = ll.update("NIFTY", candles, "5minute")
        self.assertEqual(fc1["trained_at"], fc2["trained_at"])
        self.assertEqual(fc1["points"], fc2["points"])

    def test_refit_when_bar_moves(self):
        """The live (forming) bar ticking -> the model refits and the forecast
        tracks the new close instead of serving the stale cached one."""
        ll = LiveLearner(self.path)
        candles = _intraday_candles(120)
        ll.update("NIFTY", candles, "5minute")
        moved = [c for c in candles]
        last = moved[-1]
        moved[-1] = Candle(date=last.date, open=last.open, high=last.high,
                           low=last.low, close=last.close * 1.0005,
                           volume=last.volume)
        fc = ll.update("NIFTY", moved, "5minute")
        self.assertAlmostEqual(fc["spot"], round(moved[-1].close, 2), places=1)

    def test_calibration_bins_learned_from_training_data(self):
        ll = LiveLearner(self.path)
        ll.update("NIFTY", _intraday_candles(300), "5minute")
        calib = ll._models["NIFTY|5minute"]["calib"]
        self.assertGreaterEqual(len(calib), 1)
        lo, hi, rate, n = calib[0]
        self.assertTrue(0.0 <= lo < hi <= 1.0)
        self.assertTrue(0.0 <= rate <= 1.0)
        self.assertGreaterEqual(n, 20)

    def test_learns_from_prediction_error_magnitude(self):
        """After a run of resolved forecasts where the bot overshot the actual
        move, the next forecast is scaled down (learned magnitude scale) and
        the card-level note explains it."""
        def _resolved(pred_pts: float, real_pts: float) -> list[dict]:
            return [{"base_date": f"2026-08-0{i}T09:15:00", "base_close": 24450.0,
                     "direction": "UP" if pred_pts > 0 else "DOWN",
                     "points": pred_pts, "prob_up": 0.6, "flat_tol": 3.0,
                     "resolved": True, "win": False, "realized": real_pts}
                    for i in range(2, 40)]  # 38 resolved entries

        # strong drift so the raw model predicts a real (non-FLAT) move
        strong = lambda n: _intraday_candles(n, drift=0.0008)

        clean = LiveLearner(self.path)
        fc_clean = clean.update("NIFTY", strong(90), "5minute")
        self.assertNotEqual(fc_clean["points"], 0)

        # NOTE: use a different-length candle series than `clean` so the refit
        # actually runs (update() skips the refit when nothing changed).
        seeded = LiveLearner(self.path)
        seeded._track["NIFTY|5minute"] = _resolved(50.0, 5.0)
        fc = seeded.update("NIFTY", strong(120), "5minute")

        # predicted 50 pts vs actual ~5 -> ratio 0.1 -> scale clamped at 0.5
        self.assertLessEqual(fc["magnitude_scale"], 0.5)
        self.assertLess(abs(fc["points"]), abs(fc_clean["points"]))
        self.assertIn("learned scale", fc["note"])

        # undershooting the other way -> scale boosts the forecast (clamped
        # 2.0); 130 candles differ from the 120 above so the refit runs
        seeded2 = LiveLearner(self.path)
        seeded2._track["NIFTY|5minute"] = _resolved(5.0, 50.0)
        fc2 = seeded2.update("NIFTY", strong(130), "5minute")
        self.assertGreaterEqual(fc2["magnitude_scale"], 2.0)

    def test_no_magnitude_scale_without_resolved_forecasts(self):
        ll = LiveLearner(self.path)
        fc = ll.update("NIFTY", _intraday_candles(90), "5minute")
        self.assertEqual(fc["magnitude_scale"], 1.0)
        self.assertIsNone(fc["note"])

    def test_track_breakdown_by_direction(self):
        """The self-track record is split UP / DOWN / FLAT so the model's
        accuracy on down-moves is measured separately from up-moves — the bot
        trains both sides of the market."""
        ll = LiveLearner(self.path)
        candles = _intraday_candles(100)
        fc1 = ll.update("NIFTY", candles[:-1], "5minute")
        self.assertEqual(fc1["track"]["by_direction"], {})
        fc2 = ll.update("NIFTY", candles, "5minute")
        bd = fc2["track"]["by_direction"]
        self.assertEqual(sum(d["resolved"] for d in bd.values()), 1)
        # the resolved forecast's direction matches the emitted side
        resolved = [e for e in ll.stats()["track"]["NIFTY|5minute"]["recent"]
                    if e.get("resolved")][-1]
        self.assertIn(resolved["direction"], bd)
        self.assertEqual(bd[resolved["direction"]]["resolved"], 1)
        # stats() carries the same split
        st = ll.stats()["track"]["NIFTY|5minute"]
        self.assertEqual(st["by_direction"][resolved["direction"]]["wins"],
                         bd[resolved["direction"]]["wins"])


if __name__ == "__main__":
    unittest.main()
