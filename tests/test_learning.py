"""Tests for the self-learning prediction journal (core/learning.py)."""

from __future__ import annotations

import os
import tempfile
import unittest

from trading_bot import config as cfg
from trading_bot.core.learning import PredictionJournal
from trading_bot.core.models import AgentReport, Candle


class _Sig:
    def __init__(self, direction="BUY CALL", score=0.7, confidence=0.85,
                 strike=24500.0, spot=24400.0, expiry="2026-08-20",
                 target=24700.0, stop=24200.0, agents=None):
        self.direction = direction
        self.score = score
        self.confidence = confidence
        self.strike = strike
        self.spot = spot
        self.expiry = expiry
        self.agents = agents or [
            AgentReport("option_seller_position", 0.8, 0.9, "bullish", ""),
            AgentReport("technical_analysis", -0.5, 0.8, "bearish", ""),
        ]
        self.trade_plan = {"levels": {"target_strike": target, "stop_strike": stop}}


def _candles(dates_close_hl=None, base=24400.0):
    """Candles: (date, close, high, low)."""
    out = []
    for d, c, h, l in dates_close_hl or []:
        out.append(Candle(d, c, h, l, c, volume=1_000_000.0))
    return out


class _TmpJournal(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.path = os.path.join(self.dir, "learning.json")

    def tearDown(self):
        try:
            os.remove(self.path)
        except OSError:
            pass
        try:
            os.remove(self.path + ".tmp")
        except OSError:
            pass


class TestRecordAndEvaluate(_TmpJournal):
    def test_records_directional_only(self):
        j = PredictionJournal(self.path)
        j.record("NIFTY", _Sig(direction="NO TRADE"))
        j.record("NIFTY", _Sig())
        self.assertEqual(len(j), 1)

    def test_win_when_target_hit(self):
        j = PredictionJournal(self.path)
        j.record("NIFTY", _Sig(), ts="2026-08-10T10:00:00")
        candles = _candles([("2026-08-11", 24800, 24900, 24300)])  # high >= 24700
        self.assertEqual(j.evaluate(candles), 1)
        s = j.stats()
        self.assertEqual(s["outcomes"]["win"], 1)
        self.assertEqual(s["outcome_win_rate"], 1.0)
        self.assertTrue(s["direction_win_rate"] == 1.0)  # close 24800 > 24400

    def test_loss_when_stop_hit(self):
        j = PredictionJournal(self.path)
        j.record("NIFTY", _Sig(), ts="2026-08-10T10:00:00")
        candles = _candles([("2026-08-11", 24100, 24250, 24000)])  # low <= 24200
        j.evaluate(candles)
        s = j.stats()
        self.assertEqual(s["outcomes"]["loss"], 1)
        self.assertFalse(s["direction_win_rate"] == 1.0)  # market fell, call was wrong

    def test_expired_after_expiry(self):
        j = PredictionJournal(self.path)
        j.record("NIFTY", _Sig(expiry="2026-08-14"), ts="2026-08-10T10:00:00")
        candles = _candles([("2026-08-15", 24450, 24500, 24350)])  # neither target nor stop
        j.evaluate(candles)
        s = j.stats()
        self.assertEqual(s["outcomes"]["expired"], 1)

    def test_open_until_future_data(self):
        j = PredictionJournal(self.path)
        j.record("NIFTY", _Sig(), ts="2026-08-10T10:00:00")
        # no candles after the entry -> stays open
        self.assertEqual(j.evaluate(_candles([("2026-08-10", 24400, 24500, 24300)])), 0)
        self.assertEqual(j.stats()["resolved"], 0)


class TestLearnedWeights(_TmpJournal):
    def test_good_agent_gets_more_weight(self):
        j = PredictionJournal(self.path)
        # 12 resolved entries: seller always right, technical always wrong
        for i in range(12):
            j.record("NIFTY", _Sig(score=0.7), ts=f"2026-08-{5+i:02d}T10:00:00")
        candles = _candles([(f"2026-08-{17+i:02d}", 25000, 25100, 24900)
                            for i in range(12)])
        j.evaluate(candles)
        w = j.learned_weights()
        self.assertIsNotNone(w)
        # entries resolve when expiry < latest? entries have expiry 2026-08-20,
        # latest candle is 2026-08-28 -> expired, but target 24700 was hit (high 25100) -> win
        # learned weights are renormalised to sum 1.0, so assert the invariant
        # that matters: the always-right agent outweighs the always-wrong one.
        self.assertGreater(w["option_seller_position"],
                           w["technical_analysis"])
        self.assertLess(w["technical_analysis"], 0.5)  # clearly underweighted
        self.assertAlmostEqual(sum(w.values()), 1.0, places=3)

    def test_no_weights_below_min_samples(self):
        j = PredictionJournal(self.path)
        for i in range(3):
            j.record("NIFTY", _Sig(), ts=f"2026-08-{5+i:02d}T10:00:00")
        j.evaluate(_candles([("2026-08-17", 24800, 24900, 24300)]))
        self.assertIsNone(j.learned_weights())
        self.assertFalse(j.stats()["weights_active"])


class TestCalibration(_TmpJournal):
    def test_calibration_returns_bucket_rate(self):
        j = PredictionJournal(self.path)
        # 4 wins (entry 08-05, target hit on 08-06) and 2 losses (entry 08-08,
        # stop hit on 08-09) at confidence 0.85 (bucket 9)
        for _ in range(4):
            j.record("NIFTY", _Sig(confidence=0.85), ts="2026-08-05T10:00:00")
        for _ in range(2):
            j.record("NIFTY", _Sig(confidence=0.85), ts="2026-08-08T10:00:00")
        candles = (_candles([("2026-08-06", 24800, 24900, 24300)]) * 4
                   + _candles([("2026-08-09", 24100, 24250, 24000)]) * 2)
        j.evaluate(candles)
        rate, n = j.calibration(0.85)
        self.assertEqual(n, 6)
        self.assertAlmostEqual(rate, 4 / 6, places=2)

    def test_no_calibration_without_samples(self):
        j = PredictionJournal(self.path)
        self.assertIsNone(j.calibration(0.85))


class TestPerDirectionLearning(_TmpJournal):
    """Calls and puts are learned SEPARATELY: per-direction stats, agent
    weights and confidence calibration, so one side's track record never
    distorts the other's (the fix for call-heavy journals hiding put
    learning)."""

    @staticmethod
    def _entry(ts, direction, outcome, dir_win, conf=0.85, score=0.7,
               agents=None):
        return {"ts": ts, "symbol": "NIFTY", "direction": direction,
                "score": score, "confidence": conf, "spot": 24400.0,
                "strike": 24400.0, "expiry": "2026-08-20",
                "target": 24700.0 if direction == "BUY CALL" else 24100.0,
                "stop": 24200.0 if direction == "BUY CALL" else 24700.0,
                "agents": agents or {}, "evaluated": True,
                "outcome": outcome, "direction_win": dir_win,
                "resolved_at": ts[:10]}

    @staticmethod
    def _call(ts, outcome, dir_win, agents):
        return TestPerDirectionLearning._entry(ts, "BUY CALL", outcome,
                                               dir_win, agents=agents)

    @staticmethod
    def _put(ts, outcome, dir_win, agents):
        return TestPerDirectionLearning._entry(ts, "BUY PUT", outcome,
                                               dir_win, score=-0.7,
                                               agents=agents)

    def test_stats_breakdown_by_direction(self):
        j = PredictionJournal(self.path)
        j.backfill([
            self._call("2026-08-01T10:00:00", "win", True, {}),
            self._call("2026-08-02T10:00:00", "win", True, {}),
            self._call("2026-08-03T10:00:00", "loss", False, {}),
            self._put("2026-08-04T10:00:00", "win", True, {}),
            self._put("2026-08-05T10:00:00", "loss", False, {}),
            self._put("2026-08-06T10:00:00", "expired", None, {}),
        ])
        bd = j.stats()["by_direction"]
        self.assertEqual(bd["BUY CALL"]["total"], 3)
        self.assertEqual(bd["BUY CALL"]["outcomes"]["win"], 2)
        self.assertEqual(bd["BUY CALL"]["outcomes"]["loss"], 1)
        self.assertAlmostEqual(bd["BUY CALL"]["outcome_win_rate"], 2 / 3, places=3)
        self.assertAlmostEqual(bd["BUY CALL"]["direction_win_rate"], 2 / 3, places=3)
        self.assertEqual(bd["BUY PUT"]["total"], 3)
        self.assertEqual(bd["BUY PUT"]["outcomes"]["expired"], 1)
        self.assertEqual(bd["BUY PUT"]["outcome_win_rate"], 0.5)
        self.assertEqual(bd["BUY PUT"]["direction_win_rate"], 0.5)

    def test_learned_weights_per_direction(self):
        j = PredictionJournal(self.path)
        # calls: seller right in 5/6 -> seller boosted for BUY CALL
        call_agents = lambda i: {
            "option_seller_position": 0.8 if i % 6 != 0 else -0.8,
            "technical_analysis": -0.5 if i % 6 != 0 else 0.5,
        }
        # puts: technical right in 5/6 -> technical boosted for BUY PUT
        put_agents = lambda i: {
            "option_seller_position": -0.8 if i % 6 != 0 else 0.8,
            "technical_analysis": -0.5 if i % 6 != 0 else 0.5,
        }
        entries = [self._call(f"2026-07-{i+1:02d}T10:00:00", "win",
                              i % 6 != 0, call_agents(i)) for i in range(6)]
        entries += [self._put(f"2026-07-{i+1:02d}T11:00:00", "win",
                              i % 6 != 0, put_agents(i)) for i in range(6)]
        j.backfill(entries)

        w_call = j.learned_weights("BUY CALL")
        w_put = j.learned_weights("BUY PUT")
        w_all = j.learned_weights()
        self.assertIsNotNone(w_call)
        self.assertIsNotNone(w_put)
        self.assertIsNotNone(w_all)
        # the direction-specific blends go opposite ways
        self.assertGreater(w_call["option_seller_position"],
                           w_put["option_seller_position"])
        self.assertLess(w_call["technical_analysis"],
                        w_put["technical_analysis"])
        # the combined blend sits between the two sides
        self.assertLessEqual(w_put["option_seller_position"],
                             w_all["option_seller_position"])
        self.assertGreaterEqual(w_call["option_seller_position"],
                                w_all["option_seller_position"])
        for w in (w_call, w_put, w_all):
            self.assertAlmostEqual(sum(w.values()), 1.0, places=3)

    def test_learned_weights_per_direction_need_fewer_samples(self):
        """A side with only LEARNING_MIN_DIR_SAMPLES resolved entries gets its
        own blend even though the combined blend is not active yet."""
        j = PredictionJournal(self.path)
        put_agents = {"option_seller_position": -0.8,
                      "technical_analysis": -0.5}
        entries = [self._put(f"2026-07-{i+1:02d}T11:00:00", "win", True,
                             put_agents) for i in range(5)]
        j.backfill(entries)
        self.assertIsNotNone(j.learned_weights("BUY PUT"))
        self.assertIsNone(j.learned_weights("BUY CALL"))   # no call samples
        self.assertIsNone(j.learned_weights())              # combined < 10
        bd = j.stats()["by_direction"]
        self.assertTrue(bd["BUY PUT"]["weights_active"])
        self.assertFalse(bd["BUY CALL"]["weights_active"])

    def test_calibration_per_direction(self):
        j = PredictionJournal(self.path)
        entries = [self._call(f"2026-07-{i+1:02d}T10:00:00",
                              "win" if i < 4 else "loss",
                              i < 4, {}) for i in range(6)]  # 4/6 calls win
        entries += [self._put(f"2026-07-{i+1:02d}T12:00:00",
                              "win" if i == 0 else "loss",
                              i == 0, {}) for i in range(5)]  # 1/5 puts win
        j.backfill(entries)
        rate_call, n_call = j.calibration(0.85, "BUY CALL")
        rate_put, n_put = j.calibration(0.85, "BUY PUT")
        self.assertEqual(n_call, 6)
        self.assertEqual(n_put, 5)
        self.assertAlmostEqual(rate_call, 4 / 6, places=2)
        self.assertAlmostEqual(rate_put, 1 / 5, places=2)
        # combined view is neither side
        rate_all, n_all = j.calibration(0.85)
        self.assertEqual(n_all, 11)
        self.assertAlmostEqual(rate_all, 5 / 11, places=2)


class TestPersistence(_TmpJournal):
    def test_backfill_dedupes(self):
        j = PredictionJournal(self.path)
        e = {"ts": "2026-04-29T15:00:00", "symbol": "NIFTY",
             "direction": "BUY CALL", "score": 0.4, "confidence": 0.6,
             "spot": 24100.0, "strike": 24100.0, "target": 24500.0,
             "stop": 23900.0, "agents": {}, "evaluated": True,
             "outcome": "win", "direction_win": True,
             "resolved_at": "2026-04-29"}
        self.assertEqual(j.backfill([e, dict(e)]), 1)          # dup skipped
        self.assertEqual(j.backfill([dict(e)]), 0)              # already there
        e2 = dict(e); e2["strike"] = 24200.0
        self.assertEqual(j.backfill([e2]), 1)                   # distinct strike added
        self.assertEqual(len(j), 2)

    def test_reload_from_disk(self):
        j = PredictionJournal(self.path)
        j.record("NIFTY", _Sig(), ts="2026-08-10T10:00:00")
        j2 = PredictionJournal(self.path)  # fresh instance reads the file
        self.assertEqual(len(j2), 1)
        self.assertEqual(j2._entries[0]["direction"], "BUY CALL")

    def test_disabled_when_path_empty(self):
        j = PredictionJournal(path="")
        j.record("NIFTY", _Sig())
        self.assertEqual(len(j), 0)
        self.assertFalse(j.stats()["enabled"])
        self.assertIsNone(j.calibration(0.8))


if __name__ == "__main__":
    unittest.main()
