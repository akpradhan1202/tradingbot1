"""Tests for the signal engine and demo pipeline — no network required."""

from __future__ import annotations

import os
import tempfile
import unittest
from datetime import datetime

from trading_bot import config as cfg
from trading_bot.agents.option_chain_analyzer import _max_pain
from trading_bot.core.learning import PredictionJournal
from trading_bot.core.models import AgentReport, MarketContext, OptionChain, OptionLeg, OptionStrike
from trading_bot.engine.signal_engine import SignalEngine
from trading_bot.tests.fixtures import FixtureProvider


def _dir_entry(ts: str, direction: str, seller_right: bool, tech_right: bool,
               outcome="win"):
    """Already-resolved journal entry for the direction-specific learning
    tests. For a BUY CALL a right call is positive (market up); for a BUY PUT
    a right call is negative (market down)."""
    sign = 1.0 if direction == "BUY CALL" else -1.0
    return {"ts": ts, "symbol": "NIFTY", "direction": direction,
            "score": 0.7 * sign, "confidence": 0.85, "spot": 24400.0,
            "strike": 24400.0, "expiry": "2026-08-20",
            "target": 24700.0 if direction == "BUY CALL" else 24100.0,
            "stop": 24200.0 if direction == "BUY CALL" else 24700.0,
            "agents": {"option_seller_position": 0.8 * sign if seller_right
                       else -0.8 * sign,
                       "technical_analysis": 0.5 * sign if tech_right
                       else -0.5 * sign},
            "evaluated": True, "outcome": outcome, "direction_win": True,
            "resolved_at": ts[:10]}


class TestDirectionSpecificLearning(unittest.TestCase):
    """The engine blends agent weights per direction: calls and puts learn
    their own agent mix, so an uptrend full of call outcomes never hides (or
    distorts) what the bot knows about puts."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self._tmp.name, "learning.json")

    def tearDown(self):
        self._tmp.cleanup()

    def test_agent_weights_per_direction(self):
        j = PredictionJournal(self.path)
        # 6 calls: seller right 5/6, technical right 1/6
        calls = [_dir_entry(f"2026-07-{i+1:02d}T10:00:00", "BUY CALL",
                            i % 6 != 0, i % 6 == 0) for i in range(6)]
        # 6 puts: seller right 1/6, technical right 5/6
        puts = [_dir_entry(f"2026-07-{i+1:02d}T12:00:00", "BUY PUT",
                           i % 6 == 0, i % 6 != 0) for i in range(6)]
        j.backfill(calls + puts)
        engine = SignalEngine(provider=None, journal=j)
        w_call = engine._agent_weights("BUY CALL")
        w_put = engine._agent_weights("BUY PUT")
        # direction-specific blends go opposite ways
        self.assertGreater(w_call["option_seller_position"],
                           w_put["option_seller_position"])
        self.assertLess(w_call["technical_analysis"],
                        w_put["technical_analysis"])
        self.assertAlmostEqual(sum(w_call.values()), 1.0, places=3)
        self.assertAlmostEqual(sum(w_put.values()), 1.0, places=3)
        # without a journal, weights stay static
        static = SignalEngine(provider=None, journal=None)._agent_weights()
        self.assertEqual(static, cfg.AGENT_WEIGHTS)

    def test_calibration_scoped_to_direction(self):
        j = PredictionJournal(self.path)
        # 6 calls at 0.85: 4/6 win; 6 puts at 0.85: 1/6 win
        calls = [_dir_entry(f"2026-07-{i+1:02d}T10:00:00", "BUY CALL",
                            True, True, outcome=("win" if i < 4 else "loss"))
                 for i in range(6)]
        puts = [_dir_entry(f"2026-07-{i+1:02d}T12:00:00", "BUY PUT",
                           True, True, outcome=("win" if i == 0 else "loss"))
                 for i in range(6)]
        j.backfill(calls + puts)
        engine = SignalEngine(provider=None, journal=j)
        rate_call, n_call = engine.journal.calibration(0.85, "BUY CALL")
        rate_put, n_put = engine.journal.calibration(0.85, "BUY PUT")
        self.assertEqual(n_call, 6)
        self.assertEqual(n_put, 6)
        self.assertAlmostEqual(rate_call, 4 / 6, places=2)
        self.assertAlmostEqual(rate_put, 1 / 6, places=2)


def _mini_chain(spot: float = 100.0) -> OptionChain:
    """Three-strike chain with a huge put wall at 105 -> max pain at 105."""
    strikes = []
    for k in (100.0, 105.0, 110.0):
        pe_oi = 1000.0 if k == 105.0 else 10.0
        strikes.append(OptionStrike(
            strike=k,
            ce=OptionLeg(strike=k, side="CE", oi=10.0, cioi=1.0, iv=0.2),
            pe=OptionLeg(strike=k, side="PE", oi=pe_oi, cioi=1.0, iv=0.2),
        ))
    return OptionChain(symbol="TEST", spot=spot, timestamp=datetime.now(),
                       source="demo", expiries=["20-Aug-2026"], expiry="20-Aug-2026",
                       strikes=strikes)


class TestMaxPain(unittest.TestCase):
    def test_put_wall_attracts_max_pain(self):
        mp = _max_pain(_mini_chain())
        self.assertEqual(mp, 105.0)


class TestTradeParams(unittest.TestCase):
    def test_atm_rounding(self):
        chain = _mini_chain(spot=24473.0)
        chain.strikes = [OptionStrike(strike=k * 50) for k in range(470, 530)]
        chain.strikes[0].ce = OptionLeg(1, "CE", oi=1, cioi=1)
        # ensure interval detection works
        for a, b in zip(chain.strikes, chain.strikes[1:]):
            pass
        self.assertEqual(chain.strike_interval(), 50.0)
        strike, expiry = SignalEngine._trade_params(chain, "BUY CALL")
        self.assertEqual(strike, 24450.0)
        self.assertEqual(expiry, "20-Aug-2026")


class TestFixtureScenarios(unittest.TestCase):
    """Deterministic fixture data drives the same directional outcomes the old
    demo scenarios produced — bullish -> BUY CALL, bearish -> BUY PUT, range ->
    NO TRADE."""

    def _signal(self, scenario: str, gate: bool = False):
        return SignalEngine(provider=FixtureProvider(scenario),
                            require_confidence=gate).run("NIFTY")

    def test_bullish_gives_buy_call(self):
        sig = self._signal("bullish")
        self.assertEqual(sig.direction, "BUY CALL")
        self.assertGreaterEqual(sig.score, cfg.BUY_CALL_THRESHOLD)
        self.assertIsNotNone(sig.strike)

    def test_bearish_gives_buy_put(self):
        sig = self._signal("bearish")
        self.assertEqual(sig.direction, "BUY PUT")
        self.assertLessEqual(sig.score, cfg.BUY_PUT_THRESHOLD)
        self.assertIsNotNone(sig.strike)

    def test_range_gives_no_trade(self):
        sig = self._signal("range")
        self.assertEqual(sig.direction, "NO TRADE")
        self.assertLess(abs(sig.score), cfg.BUY_CALL_THRESHOLD)

    def test_confidence_gate_withholds_directional_signal(self):
        # Low-agreement, low-confidence agent votes push confidence below the
        # MIN_SIGNAL_CONFIDENCE floor even though the score is directional ->
        # withheld.
        provider = FixtureProvider("bullish")
        chain = provider.fetch_option_chain("NIFTY")
        ctx = MarketContext(symbol="NIFTY", spot=chain.spot, chain=chain,
                            candles=provider.fetch_candles("NIFTY"),
                            data_source="fixture")

        def rep(agent: str, score: float) -> AgentReport:
            return AgentReport(agent=agent, score=score, confidence=0.5,
                               bias="bullish", summary="x", data_ok=True)

        reports = [
            rep("option_chain_data", 0.0),
            rep("candle_pattern", 0.7),
            rep("option_chain_analysis", 0.7),
            rep("technical_analysis", 0.0),
            rep("option_seller_position", 0.0),
        ]
        engine = SignalEngine(provider=provider, require_confidence=True)
        sig = engine._combine(ctx, reports, [])
        self.assertGreaterEqual(sig.score, cfg.BUY_CALL_THRESHOLD)  # wanted BUY CALL
        self.assertEqual(sig.direction, "NO TRADE")
        self.assertIsNotNone(sig.withheld_reason)
        self.assertIn("confidence", sig.withheld_reason.lower())
        self.assertIsNone(sig.strike)

    def test_all_agents_report(self):
        sig = self._signal("bullish")
        names = {r.agent for r in sig.agents}
        self.assertEqual(names, {
            "option_chain_data", "candle_pattern", "option_chain_analysis",
            "technical_analysis", "option_seller_position", "intraday_momentum",
        })

    def test_reproducible(self):
        s1 = self._signal("bullish")
        s2 = self._signal("bullish")
        self.assertEqual(s1.score, s2.score)
        self.assertEqual(s1.direction, s2.direction)

    def test_supported_symbols(self):
        for sym in ("NIFTY", "BANKNIFTY", "SENSEX"):
            sig = SignalEngine(provider=FixtureProvider("bullish")).run(sym)
            self.assertIn(sig.direction, ("BUY CALL", "BUY PUT", "NO TRADE"))
            self.assertEqual(sig.data_source, "fixture")

    def test_unsupported_symbol_gates(self):
        sig = SignalEngine(provider=FixtureProvider()).run("BTCUSD")
        self.assertEqual(sig.direction, "NO TRADE")

    def test_gate_on_empty_chain(self):
        provider = FixtureProvider()
        chain = provider.fetch_option_chain("NIFTY")
        chain.strikes = []  # corrupt it
        engine = SignalEngine(provider=provider)
        from trading_bot.agents import ALL_AGENTS
        mctx = MarketContext(symbol="NIFTY", spot=chain.spot, chain=chain,
                             candles=provider.fetch_candles("NIFTY"))
        reports = [cls().run(mctx) for cls in ALL_AGENTS]
        sig = engine._combine(mctx, reports, [])
        self.assertEqual(sig.direction, "NO TRADE")


class TestAgentScoresInRange(unittest.TestCase):
    def test_scores_bounded(self):
        sig = SignalEngine(provider=FixtureProvider("bullish")).run("NIFTY")
        for r in sig.agents:
            self.assertGreaterEqual(r.score, -1.0)
            self.assertLessEqual(r.score, 1.0)
            self.assertGreaterEqual(r.confidence, 0.0)
            self.assertLessEqual(r.confidence, 1.0)


class TestSubSignals(unittest.TestCase):
    """The composite vote is broken out into four per-type signals:
    technical, option_chain, price_action and momentum."""

    def _signal(self, scenario: str = "bullish", gate: bool = False):
        return SignalEngine(provider=FixtureProvider(scenario),
                            require_confidence=gate).run("NIFTY")

    def test_four_signals_present(self):
        sig = self._signal("bullish")
        self.assertEqual(set(sig.signals),
                         {"technical", "option_chain", "price_action", "momentum"})
        for sub in sig.signals.values():
            self.assertIn(sub["direction"], ("BUY CALL", "BUY PUT", "NO TRADE"))
            self.assertIn(sub["label"],
                          ("Technical", "Option Chain", "Price Action", "Momentum"))
            self.assertTrue(-1.0 <= sub["score"] <= 1.0)
            self.assertTrue(0.0 <= sub["confidence"] <= 1.0)
            self.assertIsInstance(sub["summary"], str)

    def test_momentum_sub_signal_absent_data_is_no_trade(self):
        # Without intraday candles (fixtures) the momentum sub-signal is a
        # clean NO TRADE, not an error.
        sig = self._signal("bullish")
        self.assertEqual(sig.signals["momentum"]["direction"], "NO TRADE")
        self.assertEqual(sig.signals["momentum"]["score"], 0.0)
        self.assertIn("No data", sig.signals["momentum"]["summary"])

    def test_technical_matches_ta_agent(self):
        sig = self._signal("bullish")
        by = {r.agent: r for r in sig.agents}
        self.assertEqual(sig.signals["technical"]["score"], by["technical_analysis"].score)
        # sub-signal confidence uses the same unified formula as the composite
        exp = SignalEngine._confidence(by["technical_analysis"].score,
                                       [by["technical_analysis"].confidence], 1.0)
        self.assertEqual(sig.signals["technical"]["confidence"], round(exp, 3))

    def test_price_action_matches_candle_pattern(self):
        sig = self._signal("bullish")
        by = {r.agent: r for r in sig.agents}
        self.assertEqual(sig.signals["price_action"]["score"], by["candle_pattern"].score)
        exp = SignalEngine._confidence(by["candle_pattern"].score,
                                       [by["candle_pattern"].confidence], 1.0)
        self.assertEqual(sig.signals["price_action"]["confidence"], round(exp, 3))
        self.assertIn("candle pattern", sig.signals["price_action"]["summary"])

    def test_option_chain_is_weighted_blend(self):
        sig = self._signal("bearish")
        by = {r.agent: r for r in sig.agents}
        exp = (by["option_chain_analysis"].score * 0.5
               + by["option_seller_position"].score * 0.5)
        self.assertAlmostEqual(sig.signals["option_chain"]["score"], round(exp, 3), places=3)

    def test_composite_confidence_is_sub_signal_blend(self):
        """The composite confidence is the |score|-weighted mean of the three
        sub-signal confidences - so it can never contradict them."""
        sig = self._signal("bullish")
        w = {k: abs(v["score"]) for k, v in sig.signals.items()}
        cwsum = sum(w.values())
        exp = min(cfg.LIVE_MAX_CONFIDENCE,
                  sum(sig.signals[k]["confidence"] * w[k] for k in sig.signals) / cwsum)
        self.assertAlmostEqual(sig.confidence, round(exp, 3), places=3)

    def test_composite_confidence_between_sub_confidences(self):
        """With 3 sub-signals the composite confidence must sit between the
        weakest and strongest sub-confidence (never above all of them)."""
        sig = self._signal("range")
        confs = [v["confidence"] for v in sig.signals.values()]
        self.assertGreaterEqual(sig.confidence, min(confs) - 1e-6)
        self.assertLessEqual(sig.confidence, max(confs) + 1e-6)

    def test_gate_withholds_directional_sub_signals(self):
        # A directional read with confidence below the MIN_SIGNAL_CONFIDENCE
        # floor is downgraded to NO TRADE with a reason; above the floor it is
        # emitted.
        engine = SignalEngine(provider=FixtureProvider(), require_confidence=True)
        low = AgentReport(agent="technical_analysis", score=0.9, confidence=0.35,
                          bias="bullish", summary="", data_ok=True)
        sub = engine._sub_signal("technical", "Technical",
                                 {"technical_analysis": 1.0}, [low],
                                 {"technical_analysis": low})
        self.assertEqual(sub["direction"], "NO TRADE")
        self.assertTrue(sub["withheld_reason"])

        high = AgentReport(agent="technical_analysis", score=0.9, confidence=0.9,
                           bias="bullish", summary="", data_ok=True)
        sub2 = engine._sub_signal("technical", "Technical",
                                  {"technical_analysis": 1.0}, [high],
                                  {"technical_analysis": high})
        self.assertEqual(sub2["direction"], "BUY CALL")
        self.assertIsNone(sub2["withheld_reason"])


class TestTradePlan(unittest.TestCase):
    """The Live Trade plan: entry / stop loss / target / greeks / sellers."""

    def _signal(self, scenario: str, gate: bool = False):
        return SignalEngine(provider=FixtureProvider(scenario),
                            require_confidence=gate).run("NIFTY")

    def test_active_plan_for_buy_call(self):
        sig = self._signal("bullish")
        p = sig.trade_plan
        self.assertIsNotNone(p)
        self.assertTrue(p["active"])
        self.assertEqual(p["direction"], "BUY CALL")
        self.assertEqual(p["side"], "CE")
        self.assertGreater(p["premium"]["entry"], 0.0)
        self.assertIn("target_strike", p["levels"])
        self.assertIn("stop_strike", p["levels"])
        self.assertIn("delta", p["greeks"])
        self.assertIn("seller", p)
        self.assertIn("analysis", p)
        self.assertIn("confidence", p)

    def test_five_strike_ladder(self):
        """Every active plan carries 5 strikes (ATM-2 .. ATM+2), each with
        its own buy price, target and stop premium."""
        p = self._signal("bullish").trade_plan
        strikes = p["strikes"]
        self.assertEqual(len(strikes), 5)
        # centered on the ATM strike, one interval apart
        self.assertEqual(strikes[2]["atm"], True)
        interval = p.get("levels", {}).get("target_strike") - p.get("levels", {}).get("stop_strike")
        for i, sr in enumerate(strikes):
            self.assertIn("buy_price", sr)
            self.assertIn("target_premium", sr)
            self.assertIn("stop_premium", sr)
            self.assertIn("target_strike", sr)
            self.assertIn("stop_strike", sr)
            self.assertGreater(sr["buy_price"], 0.0)
            self.assertGreater(sr["target_premium"], 0.0)
            self.assertGreater(sr["stop_premium"], 0.0)
            self.assertLess(sr["stop_premium"], sr["buy_price"])
            # same spot target/stop levels for every strike
            self.assertEqual(sr["target_strike"], strikes[0]["target_strike"])
            self.assertEqual(sr["stop_strike"], strikes[0]["stop_strike"])
        # strikes ascending by one interval
        diffs = [round(strikes[i+1]["strike"] - strikes[i]["strike"], 2) for i in range(4)]
        self.assertEqual(len(set(diffs)), 1)

    def test_five_strike_ladder_put_mirrors(self):
        p = self._signal("bearish").trade_plan
        strikes = p["strikes"]
        self.assertEqual(len(strikes), 5)
        self.assertTrue(strikes[2]["atm"])
        atm = strikes[2]["strike"]
        for sr in strikes:
            self.assertLess(sr["target_strike"], atm)   # puts target below ATM
            self.assertGreater(sr["stop_strike"], atm)  # stop above ATM

    def test_target_is_data_driven_no_min_floor(self):
        """No minimum point floor: the target is the next OI wall's distance,
        never force-raised to an arbitrary minimum."""
        p = self._signal("bullish").trade_plan
        self.assertGreater(p["levels"]["target_points"], 0.0)
        # target must be above spot for a call
        self.assertGreater(p["levels"]["target_strike"], p["spot"])
        # stop must be below spot for a call
        self.assertLess(p["levels"]["stop_strike"], p["spot"])

    def test_buy_put_mirrors(self):
        p = self._signal("bearish").trade_plan
        self.assertTrue(p["active"])
        self.assertEqual(p["direction"], "BUY PUT")
        self.assertEqual(p["side"], "PE")
        self.assertLess(p["levels"]["target_strike"], p["spot"])
        self.assertGreater(p["levels"]["stop_strike"], p["spot"])
        self.assertGreater(p["levels"]["target_points"], 0.0)

    def test_inactive_plan_for_no_trade(self):
        p = self._signal("range").trade_plan
        self.assertIsNotNone(p)
        self.assertFalse(p["active"])
        self.assertIn("reason", p)
        self.assertTrue(p["analysis"])

    def test_greeks_and_seller_map_present(self):
        p = self._signal("bullish").trade_plan
        g = p["greeks"]
        self.assertIsNotNone(g["delta"])
        self.assertIsNotNone(g["gamma"])
        self.assertIsNotNone(g["theta"])
        self.assertIsNotNone(g["vega"])
        self.assertIsNotNone(g["net_delta_lots"])
        self.assertIsNotNone(g["gamma_flip_strike"])
        s = p["seller"]
        self.assertIn("flow_direction", s)
        self.assertIsNotNone(s.get("pe_wall"))
        self.assertIsNotNone(s.get("ce_wall"))
        self.assertIn("ce_sl_trigger", s)
        self.assertIn("pe_sl_trigger", s)

    def test_plan_in_signal_dict(self):
        sig = self._signal("bullish")
        d = sig.to_dict()
        self.assertIn("trade_plan", d)
        self.assertEqual(d["trade_plan"]["direction"], "BUY CALL")

    def test_plan_survives_no_gamma_flip(self):
        """Regression: gamma_flip_strike can be None (e.g. a chain whose
        legs carry zero OI right after market close, or a degenerate expiry)
        — the plan bullets must render 'gamma flip n/a' instead of crashing
        the auto-refresh with a TypeError formatting None (the 500 seen in
        the UI on POST /api/signal)."""
        from trading_bot.core.trade_plan import _bullets

        b = _bullets("BUY CALL", "CE", 100.0, 10.0, 110.0, 95.0, 10.0, 5.0,
                     12.0, 8.0,
                     {"delta": 0.5, "gamma": 0.01, "theta": -1.0, "vega": 0.2},
                     {"net_delta_lots": 100, "gamma_flip_strike": None},
                     {}, [], "conf text")
        self.assertTrue(any("gamma flip n/a" in x for x in b))
        self.assertFalse(any("None" in x and "gamma" in x for x in b))

    def test_rr_and_stops_sane(self):
        p = self._signal("bullish").trade_plan
        self.assertGreater(p["premium"]["stop"], 0.0)
        self.assertLess(p["premium"]["stop"], p["premium"]["entry"])
        self.assertGreater(p["premium"]["target"], p["premium"]["entry"])
        self.assertGreater(p["premium"]["risk"], 0.0)


class TestRefreshBypass(unittest.TestCase):
    """refresh=True on a provider skips the TTL cache (used by the UI's
    auto-refresh) while still writing the fresh data back to it."""

    def test_refresh_bypasses_cache(self):
        from trading_bot.core.data_cache import DataCache
        from trading_bot.engine.signal_engine import LiveProvider
        from trading_bot.tests.fixtures import FixtureProvider

        calls = {"n": 0}

        class CountingLive(LiveProvider):
            def _fetch_chain(self, symbol):
                calls["n"] += 1
                return FixtureProvider().fetch_option_chain(symbol), []

            def _fetch_candles(self, symbol, days=120):
                return FixtureProvider().fetch_candles(symbol), []

        cache = DataCache(ttl=300)
        CountingLive(cache=cache).fetch_market("NIFTY")     # fetch + cache
        CountingLive(cache=cache).fetch_market("NIFTY")     # cache hit
        self.assertEqual(calls["n"], 1)

        CountingLive(cache=cache, refresh=True).fetch_market("NIFTY")  # bypass
        self.assertEqual(calls["n"], 2)

        CountingLive(cache=cache).fetch_market("NIFTY")     # cache rewritten -> hit
        self.assertEqual(calls["n"], 2)


if __name__ == "__main__":
    unittest.main()
