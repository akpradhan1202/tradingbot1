"""Tests for the DataCache and LiveProvider caching — no network calls."""

from __future__ import annotations

import time
import unittest

from trading_bot.core.data_cache import DataCache
from trading_bot.engine.signal_engine import LiveProvider
from trading_bot.tests.fixtures import fixture_candles, fixture_chain


class TestDataCache(unittest.TestCase):
    def setUp(self):
        self.chain = fixture_chain("NIFTY", scenario="bullish")
        self.candles = fixture_candles("NIFTY", scenario="bullish")

    def test_get_set_roundtrip(self):
        c = DataCache(ttl=60)
        self.assertIsNone(c.get("NIFTY"))
        c.set("NIFTY", self.chain, self.candles, ["warn"])
        e = c.get("NIFTY")
        self.assertIs(e["chain"], self.chain)
        self.assertEqual(e["warnings"], ["warn"])

    def test_case_insensitive(self):
        c = DataCache(ttl=60)
        c.set("nifty", self.chain, self.candles, [])
        self.assertIsNotNone(c.get("NIFTY"))

    def test_expired_returns_none(self):
        c = DataCache(ttl=1)
        c.set("NIFTY", self.chain, self.candles, [])
        time.sleep(1.1)
        self.assertIsNone(c.get("NIFTY"))

    def test_info(self):
        c = DataCache(ttl=60)
        c.set("NIFTY", self.chain, self.candles, [])
        info = c.info("NIFTY")
        self.assertTrue(info["cached"])
        self.assertEqual(info["source"], "fixture")
        self.assertIsNone(c.info("SENSEX"))


class TestDataCacheDisk(unittest.TestCase):
    """The cache persists last-known-good snapshots to disk so a server
    restart (or a provider rate-limit window) still has data to serve."""

    def setUp(self):
        import tempfile
        from datetime import datetime
        from trading_bot.core.models import OptionChain, OptionLeg, OptionStrike
        self.tmpdir = tempfile.TemporaryDirectory()
        self.path = self.tmpdir.name + "/cache.json"
        # richer chain: legs with all fields + a previous snapshot
        strikes = [
            OptionStrike(strike=24350.0,
                         ce=OptionLeg(24350.0, "CE", oi=1000.0, cioi=-50.0,
                                      volume=900.0, ltp=120.5, iv=0.13,
                                      bid=119.0, ask=122.0),
                         pe=OptionLeg(24350.0, "PE", oi=2000.0, cioi=25.0,
                                      volume=300.0, ltp=95.0, iv=0.14,
                                      bid=93.0, ask=97.0)),
            OptionStrike(strike=24400.0,
                         ce=OptionLeg(24400.0, "CE", oi=800.0, cioi=10.0,
                                      ltp=70.0),
                         pe=OptionLeg(24400.0, "PE", oi=1500.0, cioi=-30.0,
                                      ltp=88.0)),
        ]
        self.chain = OptionChain(symbol="NIFTY", spot=24370.0,
                                 timestamp=datetime(2026, 8, 18, 10, 30),
                                 source="upstox", expiries=["20-Aug-2026"],
                                 expiry="20-Aug-2026", strikes=strikes,
                                 underlying_name="NIFTY 50")
        self.candles = fixture_candles("NIFTY", scenario="bullish")

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_roundtrip_preserves_snapshot(self):
        c1 = DataCache(ttl=300, path=self.path)
        c1.set("NIFTY", self.chain, self.candles, ["warn1"])
        c1.set("SENSEX", fixture_chain("SENSEX", scenario="bearish"),
               fixture_candles("SENSEX", scenario="bearish"), [])

        c2 = DataCache(ttl=300, path=self.path)  # new process: reload from disk
        e = c2.peek("NIFTY")
        self.assertIsNotNone(e)
        ch = e["chain"]
        self.assertEqual(ch.symbol, "NIFTY")
        self.assertEqual(ch.spot, 24370.0)
        self.assertEqual(ch.source, "upstox")
        self.assertEqual(ch.expiry, "20-Aug-2026")
        self.assertEqual(ch.underlying_name, "NIFTY 50")
        self.assertEqual(len(ch.strikes), 2)
        leg = ch.strikes[0].ce
        self.assertEqual(leg.oi, 1000.0)
        self.assertEqual(leg.cioi, -50.0)
        self.assertEqual(leg.ltp, 120.5)
        self.assertEqual(leg.iv, 0.13)
        self.assertEqual(leg.bid, 119.0)
        self.assertEqual(leg.ask, 122.0)
        self.assertEqual(len(e["candles"]), len(self.candles))
        self.assertEqual(e["warnings"], ["warn1"])
        # both symbols restored
        self.assertIsNotNone(c2.peek("SENSEX"))

    def test_roundtrip_keeps_prev_chain(self):
        c1 = DataCache(ttl=300, path=self.path)
        c1.set("NIFTY", self.chain, self.candles, [])
        chain2 = fixture_chain("NIFTY", scenario="bearish")
        c1.set("NIFTY", chain2, fixture_candles("NIFTY", scenario="bearish"), [])

        c2 = DataCache(ttl=300, path=self.path)
        prev = c2.prev("NIFTY")
        self.assertIsNotNone(prev)
        self.assertEqual(prev.spot, self.chain.spot)
        self.assertIsNotNone(c2.peek("NIFTY"))

    def test_no_file_means_empty(self):
        c = DataCache(ttl=300, path=self.tmpdir.name + "/missing.json")
        self.assertIsNone(c.peek("NIFTY"))
        self.assertIsNone(c.get("NIFTY"))

    def test_corrupt_file_does_not_crash(self):
        import os
        with open(self.path, "w", encoding="utf-8") as f:
            f.write("{ not valid json !!!")
        c = DataCache(ttl=300, path=self.path)  # must not raise
        self.assertIsNone(c.peek("NIFTY"))


class TestLiveProviderCache(unittest.TestCase):
    def test_serves_cached_data_without_network(self):
        cache = DataCache(ttl=3600)
        chain = fixture_chain("NIFTY", scenario="bearish")
        candles = fixture_candles("NIFTY", scenario="bearish")
        cache.set("NIFTY", chain, candles, ["cached-warning"])

        provider = LiveProvider(force="nse", cache=cache)
        got_chain, got_candles, warnings = provider.fetch_market("NIFTY")

        self.assertIs(got_chain, chain)
        self.assertIs(got_candles, candles)
        self.assertEqual(warnings, ["cached-warning"])

    def test_refetch_when_stale(self):
        cache = DataCache(ttl=0)  # everything stale immediately
        chain = fixture_chain("NIFTY", scenario="bullish")
        cache.set("NIFTY", chain, [], [])
        # force nse: without a cache hit this would hit the network, but the
        # point here is the cache entry is NOT returned (ttl 0 -> always stale).
        self.assertIsNone(cache.get("NIFTY"))


if __name__ == "__main__":
    unittest.main()
