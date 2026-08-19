"""Tests for the synthetic current-day candle (live-quote append)."""

import unittest
from datetime import datetime

from trading_bot.core import upstox_client
from trading_bot.core.models import Candle


class _StubClient:
    available = True

    def __init__(self, quote):
        self._quote = quote

    def live_quote(self, symbol):
        return self._quote


_QUOTE = {"date": "2026-08-17T10:28:08+05:30", "open": 24343.45, "high": 24357.6,
          "low": 24249.95, "close": 24258.5, "volume": 0.0}
_NOW = datetime(2026, 8, 17, 10, 30)


class AppendLiveDayCandleTest(unittest.TestCase):
    def _candles(self, last_date="2026-08-14T15:25:00"):
        return [Candle(date="2026-08-14T09:15:00", open=24400.0, high=24420.0,
                       low=24380.0, close=24390.0, volume=0.0),
                Candle(date=last_date, open=24350.0, high=24366.0,
                       low=24340.0, close=24366.0, volume=0.0)]

    def test_appends_live_candle_when_history_stale(self):
        candles, info = upstox_client.append_live_day_candle(
            self._candles(), "NIFTY", now=_NOW, client=_StubClient(_QUOTE))
        self.assertEqual(len(candles), 3)
        self.assertIsNotNone(info)
        self.assertTrue(info["appended"])
        self.assertAlmostEqual(info["close"], 24258.5)
        last = candles[-1]
        self.assertAlmostEqual(last["close"], 24258.5)
        self.assertEqual(str(last["date"])[:10], "2026-08-17")

    def test_no_append_when_last_bar_is_today(self):
        candles = self._candles("2026-08-17T09:15:00")
        out, info = upstox_client.append_live_day_candle(
            candles, "NIFTY", now=_NOW, client=_StubClient(_QUOTE))
        self.assertEqual(len(out), len(candles))
        self.assertIsNone(info)

    def test_no_append_when_quote_unavailable(self):
        out, info = upstox_client.append_live_day_candle(
            self._candles(), "NIFTY", now=_NOW, client=_StubClient(None))
        self.assertEqual(len(out), 2)
        self.assertIsNone(info)

    def test_no_append_without_client_token(self):
        class NoToken:
            available = False
        out, info = upstox_client.append_live_day_candle(
            self._candles(), "NIFTY", now=_NOW, client=NoToken())
        self.assertEqual(len(out), 2)
        self.assertIsNone(info)

    def test_make_factory_converts_to_candle_objects(self):
        candles, info = upstox_client.append_live_day_candle(
            self._candles(), "NIFTY", now=_NOW, client=_StubClient(_QUOTE),
            make=lambda d: Candle(**d))
        self.assertIsInstance(candles[-1], Candle)
        self.assertAlmostEqual(candles[-1].close, 24258.5)
        self.assertEqual(candles[-1].date[:10], "2026-08-17")

    def test_empty_history_is_unchanged(self):
        out, info = upstox_client.append_live_day_candle(
            [], "NIFTY", now=_NOW, client=_StubClient(_QUOTE))
        self.assertEqual(out, [])
        self.assertIsNone(info)


class LiveQuoteTest(unittest.TestCase):
    def setUp(self):
        # module-level TTL cache must not leak between tests
        upstox_client._quote_cache.clear()

    def test_parses_quote_payload(self):
        up = upstox_client.UpstoxClient()
        up._request_json = lambda method, path: {
            "status": "success",
            "data": {"NSE_INDEX:Nifty 50": {
                "ohlc": {"open": 24343.45, "high": 24357.6,
                         "low": 24249.95, "close": 24258.5},
                "timestamp": "2026-08-17T10:28:08.929+05:30",
                "last_price": 24258.5, "volume": 0.0,
            }},
        }
        q = up.live_quote("NIFTY")
        self.assertIsNotNone(q)
        self.assertAlmostEqual(q["open"], 24343.45)
        self.assertAlmostEqual(q["close"], 24258.5)
        self.assertEqual(q["date"][:10], "2026-08-17")

    def test_none_when_quote_empty(self):
        up = upstox_client.UpstoxClient()
        up._request_json = lambda method, path: {"status": "success", "data": {}}
        self.assertIsNone(up.live_quote("NIFTY"))

    def test_none_when_request_fails(self):
        up = upstox_client.UpstoxClient()
        up._request_json = lambda method, path: (_ for _ in ()).throw(RuntimeError("boom"))
        self.assertIsNone(up.live_quote("NIFTY"))


if __name__ == "__main__":
    unittest.main()
