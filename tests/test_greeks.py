"""Tests for Black-76 greeks + chain-level aggregation (no network)."""

from __future__ import annotations

import unittest
from datetime import datetime, timedelta

from trading_bot.agents.option_chain_analyzer import OptionChainAnalyzer
from trading_bot.core.ai_analysis import build_ai_analysis
from trading_bot.tests.fixtures import fixture_chain
from trading_bot.core.greeks import (chain_greeks, days_to_expiry, greeks_regime,
                                     leg_greeks, normal_cdf)
from trading_bot.core.models import AgentReport, Candle, MarketContext, OptionChain


class TestBlack76(unittest.TestCase):
    def test_normal_cdf(self):
        self.assertAlmostEqual(normal_cdf(0.0), 0.5, places=6)
        self.assertAlmostEqual(normal_cdf(1.96), 0.97500, places=4)
        self.assertAlmostEqual(normal_cdf(-1.96), 0.02500, places=4)
        self.assertGreater(normal_cdf(1.0), normal_cdf(0.0))

    def test_atm_greeks(self):
        # spot == strike, 14 days to expiry, 15% IV
        g = leg_greeks(24500, 24500, 14, 0.15, "CE")
        self.assertAlmostEqual(g["delta"], 0.5, delta=0.08)
        self.assertGreater(g["gamma"], 0)
        self.assertLess(g["theta"], 0)
        self.assertGreater(g["vega"], 0)

    def test_put_call_delta_parity(self):
        c = leg_greeks(24500, 24500, 14, 0.15, "CE")
        p = leg_greeks(24500, 24500, 14, 0.15, "PE")
        self.assertAlmostEqual(c["delta"] - p["delta"], 1.0, delta=0.02)
        self.assertAlmostEqual(c["gamma"], p["gamma"], places=8)

    def test_delta_monotonic(self):
        itm = leg_greeks(24500, 24400, 14, 0.15, "CE")["delta"]
        atmm = leg_greeks(24500, 24500, 14, 0.15, "CE")["delta"]
        otm = leg_greeks(24500, 24600, 14, 0.15, "CE")["delta"]
        self.assertGreater(itm, atmm)
        self.assertGreater(atmm, otm)
        self.assertGreater(itm, 0.5)
        self.assertLess(otm, 0.5)

    def test_no_time_collapses_to_intrinsic(self):
        itm = leg_greeks(24500, 24400, 0.0, 0.15, "CE")  # ITM call
        self.assertEqual(itm["delta"], 1.0)
        self.assertEqual(itm["price"], 100.0)
        self.assertEqual(itm["gamma"], 0.0)
        otm = leg_greeks(24500, 24600, 0.0, 0.15, "CE")  # OTM call
        self.assertEqual(otm["delta"], 0.0)
        self.assertEqual(otm["price"], 0.0)

    def test_no_iv_collapses_to_intrinsic(self):
        g = leg_greeks(24500, 24400, 14, None, "CE")
        self.assertEqual(g["delta"], 1.0)
        self.assertEqual(g["price"], 100.0)

    def test_days_to_expiry(self):
        now = datetime(2026, 8, 14, 12, 0, 0)
        self.assertAlmostEqual(days_to_expiry("20-Aug-2026", now), 5.5, places=2)
        self.assertAlmostEqual(days_to_expiry("2026-08-20", now), 5.5, places=2)
        self.assertEqual(days_to_expiry("garbage", now), 7.0)  # fallback


def _chain_with_oi(spot: float, ce_oi: dict, pe_oi: dict, expiry: str = "20-Aug-2026") -> OptionChain:
    from trading_bot.core.models import OptionLeg, OptionStrike
    strikes = []
    for k in sorted(set(ce_oi) | set(pe_oi)):
        strikes.append(OptionStrike(
            strike=k,
            ce=OptionLeg(k, "CE", oi=ce_oi.get(k, 0.0), ltp=5.0, iv=0.15) if ce_oi.get(k) else None,
            pe=OptionLeg(k, "PE", oi=pe_oi.get(k, 0.0), ltp=5.0, iv=0.15) if pe_oi.get(k) else None,
        ))
    return OptionChain(symbol="NIFTY", spot=spot, timestamp=datetime.now(),
                       source="test", expiries=[expiry], expiry=expiry, strikes=strikes)


class TestChainAggregation(unittest.TestCase):
    def test_net_delta_sign(self):
        # writer view: call OI = call sellers (cap) -> net short delta
        g = chain_greeks(_chain_with_oi(24500, {24500: 100_000}, {}))
        self.assertLess(g["net_delta_lots"], 0)
        # put OI = put sellers (support) -> net long delta
        g = chain_greeks(_chain_with_oi(24500, {}, {24500: 100_000}))
        self.assertGreater(g["net_delta_lots"], 0)

    def test_net_gamma_balance(self):
        g = chain_greeks(_chain_with_oi(24500, {24500: 100_000}, {}))
        self.assertGreater(g["net_gamma"], 0)           # call-gamma dominance
        g = chain_greeks(_chain_with_oi(24500, {}, {24500: 100_000}))
        self.assertLess(g["net_gamma"], 0)              # put-gamma dominance

    def test_gamma_flip_at_concentration(self):
        # OI concentrated at 24,600 -> peak gamma there
        g = chain_greeks(_chain_with_oi(24500, {24500: 10_000, 24600: 200_000}, {24500: 10_000}))
        self.assertEqual(g["gamma_flip_strike"], 24600.0)

    def test_regime_text(self):
        g = chain_greeks(_chain_with_oi(24500, {24500: 100_000}, {}))
        self.assertIn("Greeks:", greeks_regime(g))


class TestAgentIntegration(unittest.TestCase):
    def test_agent_details_include_greeks(self):
        ctx = MarketContext(
            symbol="NIFTY", spot=24500,
            chain=fixture_chain("NIFTY", "bullish"),
            candles=[Candle("2026-08-14", 1, 1, 1, 1)] * 40,
        )
        rep = OptionChainAnalyzer().run(ctx)
        g = rep.details.get("greeks")
        self.assertIsNotNone(g)
        self.assertIn("net_delta_lots", g)
        self.assertIn("gamma_flip_strike", g)
        self.assertIn("theta_per_day", g)
        self.assertIsNotNone(g["gamma_flip_strike"])
        self.assertIn("gamma flip", rep.summary)

    def test_ai_analysis_has_greeks_block(self):
        ctx = MarketContext(
            symbol="NIFTY", spot=24500,
            chain=fixture_chain("NIFTY", "bullish"),
            candles=[Candle("2026-08-14", 1, 1, 1, 1)] * 40,
        )
        rep = OptionChainAnalyzer().run(ctx)
        a = build_ai_analysis(ctx, [rep])
        self.assertIn("greeks", a)
        self.assertIn("net_delta_lots", a["greeks"])
        # the plain-English chain paragraph carries the same read
        self.assertIn("sellers are positioned", a["narrative"])


if __name__ == "__main__":
    unittest.main()
