"""Tests for the quick-scalping plan builder."""

import unittest

from trading_bot.core import scalping


def _fc(direction="UP", conf=0.65, prob_up=0.65, points=12.0, available=True):
    return {
        "available": available, "direction": direction, "confidence": conf,
        "prob_up": prob_up, "points": points, "predicted_close": 24378.0,
    }


LEVELS = {"ema20": 24310.0, "ema50": 24240.0,
          "price_high_10d": 24490.0, "price_low_10d": 24180.0}
RESISTANCE = [{"strike": 24400.0, "oi": 1e7, "type": "major", "source": "OI"},
              {"strike": 24500.0, "oi": 1e7, "type": "secondary", "source": "OI"}]
SUPPORT = [{"strike": 24200.0, "oi": 1e7, "type": "major", "source": "OI"},
           {"strike": 24300.0, "oi": 1e7, "type": "secondary", "source": "OI"}]


class ScalpingPlanTest(unittest.TestCase):
    def test_buy_scalp_when_model_and_trend_agree(self):
        p = scalping.build_scalping_plan(
            24350.0, _fc("UP", 0.65), LEVELS, RESISTANCE, SUPPORT,
            "NIFTY", interval=50.0)
        self.assertEqual(p["direction"], "BUY")
        self.assertAlmostEqual(p["entry"], 24350.0)
        # 50-pt target (NIFTY scale)
        self.assertAlmostEqual(p["target_points"], 50.0)
        self.assertAlmostEqual(p["target"], 24400.0, places=1)
        # structural stop from EMA20, clamped to [20, 30] pts
        self.assertGreaterEqual(p["stop_points"], 20.0)
        self.assertLessEqual(p["stop_points"], 30.0)
        self.assertIn("EMA20", p["stop_basis"])
        self.assertTrue(p["risk_reward"].startswith("1:"))
        # alternate reference is the opposite direction
        self.assertEqual(p["alt"]["direction"], "SELL")
        self.assertAlmostEqual(p["alt"]["target"], 24300.0, places=1)
        # exit rule present
        self.assertIn("30 min", p["exit_rule"])

    def test_sell_scalp_when_model_and_trend_agree(self):
        p = scalping.build_scalping_plan(
            24260.0, _fc("DOWN", 0.68, prob_up=0.32), LEVELS, RESISTANCE,
            SUPPORT, "NIFTY", interval=50.0)
        self.assertEqual(p["direction"], "SELL")
        self.assertAlmostEqual(p["target"], 24210.0, places=1)
        self.assertAlmostEqual(p["target_points"], 50.0)
        self.assertGreater(p["stop"], p["entry"])
        self.assertEqual(p["alt"]["direction"], "BUY")

    def test_flat_forecast_falls_back_to_ema20_trend(self):
        # model flat, but spot clearly above EMA20 -> technical BUY scalp
        p = scalping.build_scalping_plan(
            24350.0, _fc("FLAT", 0.5), LEVELS, RESISTANCE, SUPPORT,
            "NIFTY", interval=50.0)
        self.assertEqual(p["direction"], "BUY")
        self.assertIn("FLAT", p["reason"])

    def test_no_trade_when_nothing_votes(self):
        # model unavailable AND spot on EMA20 -> no edge
        p = scalping.build_scalping_plan(
            24310.0, None, LEVELS, RESISTANCE, SUPPORT,
            "NIFTY", interval=50.0)
        self.assertEqual(p["direction"], "NO TRADE")
        self.assertEqual(p["target"], None)
        self.assertIn("No scalp edge", p["reason"])
        # still hands back reference levels to watch
        self.assertIn("24,400", p["reason"])

    def test_sensex_gets_proportional_target(self):
        # SENSEX ~78k: same % move as 50 NIFTY pts is ~156 pts -> rounds to 200
        p = scalping.build_scalping_plan(
            78000.0, _fc("UP", 0.7), {"ema20": 77900.0, "ema50": 77700.0},
            [{"strike": 78200.0}, {"strike": 78500.0}],
            [{"strike": 77600.0}, {"strike": 77900.0}],
            "SENSEX", interval=100.0)
        self.assertEqual(p["direction"], "BUY")
        self.assertEqual(p["target_points"], 200.0)
        self.assertAlmostEqual(p["target"], 78200.0, places=1)

    def test_stop_clamped_to_keep_sane_risk_reward(self):
        # EMA20 only 5 pts below spot: structural stop must not be razor thin
        p = scalping.build_scalping_plan(
            24350.0, _fc("UP", 0.7), {"ema20": 24345.0, "ema50": 24300.0},
            RESISTANCE, SUPPORT, "NIFTY", interval=50.0)
        self.assertEqual(p["direction"], "BUY")
        # clamped to min 0.4 * 50 = 20 pts
        self.assertAlmostEqual(p["stop_points"], 20.0)
        self.assertIn("buffer", p["stop_basis"])

    def test_model_dominates_when_technical_conflicts(self):
        # model says UP confidently, spot below EMA20 -> still BUY (70/30)
        p = scalping.build_scalping_plan(
            24290.0, _fc("UP", 0.7), LEVELS, RESISTANCE, SUPPORT,
            "NIFTY", interval=50.0)
        self.assertEqual(p["direction"], "BUY")

    def test_forecast_summary_included(self):
        p = scalping.build_scalping_plan(
            24350.0, _fc("UP", 0.65), LEVELS, RESISTANCE, SUPPORT,
            "NIFTY", interval=50.0)
        self.assertEqual(p["forecast"]["direction"], "UP")
        self.assertIsNotNone(p["forecast"]["prob_up"])


if __name__ == "__main__":
    unittest.main()
