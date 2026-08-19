"""Tests for the Upstox integration — mocked HTTP, no real tokens, no network."""

from __future__ import annotations

import io
import json
import time
import unittest
from contextlib import contextmanager
from unittest import mock

from trading_bot import config as cfg
from trading_bot.core.upstox_client import (UpstoxClient, parse_candles,
                                            parse_option_chain,
                                            resolve_instrument_key)
from trading_bot.engine.signal_engine import UpstoxProvider


@contextmanager
def no_upstox_auth():
    """Simulate a machine with no Upstox credentials/tokens configured, so the
    'no token' tests stay hermetic even when the developer's .env (or the
    saved token file) provides real credentials."""
    with mock.patch.object(cfg, "UPSTOX_ACCESS_TOKEN", ""), \
            mock.patch.object(cfg, "UPSTOX_REFRESH_TOKEN", ""), \
            mock.patch.object(cfg, "UPSTOX_CLIENT_ID", ""), \
            mock.patch.object(cfg, "UPSTOX_CLIENT_SECRET", ""), \
            mock.patch.object(cfg, "UPSTOX_TOKEN_FILE", ""):
        yield

SAMPLE_PAYLOAD = {
    "status": "success",
    "data": [
        {
            "expiry": "2026-08-20",
            "pcr": 1.2,
            "strike_price": 24500,
            "underlying_key": "NSE_INDEX|Nifty 50",
            "underlying_spot_price": 24450.5,
            "call_options": {
                "instrument_key": "NSE_FO|12345",
                "market_data": {"ltp": 155.0, "volume": 1000, "oi": 250000,
                                "close_price": 150.0, "bid_price": 154.0,
                                "ask_price": 156.0, "prev_oi": 200000},
                "option_greeks": {"vega": 3.1, "theta": -12.0, "gamma": 0.0009,
                                  "delta": 0.53, "iv": 13.5, "pop": 51.0},
            },
            "put_options": {
                "instrument_key": "NSE_FO|12346",
                "market_data": {"ltp": 120.0, "volume": 900, "oi": 300000,
                                "close_price": 118.0, "bid_price": 119.0,
                                "ask_price": 121.0, "prev_oi": 280000},
                "option_greeks": {"vega": 3.0, "theta": -11.0, "gamma": 0.0009,
                                  "delta": -0.47, "iv": 0.135, "pop": 49.0},
            },
        },
        {
            "expiry": "2026-08-20",
            "strike_price": 24550,
            "underlying_spot_price": 24450.5,
            "call_options": None,
            "put_options": None,
        },
    ],
}

SAMPLE_CANDLES = [
    ["2026-08-12T00:00:00+05:30", 24300.0, 24420.0, 24250.0, 24400.0, 123456],
    ["2026-08-13T00:00:00+05:30", 24400.0, 24500.0, 24360.0, 24450.0, 130000],
]


class TestParsing(unittest.TestCase):
    def test_parse_chain(self):
        out = parse_option_chain(SAMPLE_PAYLOAD, "NIFTY")
        self.assertEqual(out["spot"], 24450.5)
        self.assertEqual(out["expiry"], "2026-08-20")
        self.assertEqual(len(out["rows"]), 2)
        ce = out["rows"][0]["ce"]
        self.assertEqual(ce["oi"], 250000)
        self.assertEqual(ce["prev_oi"], 200000)
        self.assertEqual(ce["ltp"], 155.0)
        self.assertAlmostEqual(ce["iv"], 0.135, places=4)   # 13.5% -> 0.135
        pe = out["rows"][0]["pe"]
        self.assertAlmostEqual(pe["iv"], 0.135, places=4)   # already a fraction
        self.assertIsNone(out["rows"][1]["ce"])

    def test_parse_candles_oldest_first(self):
        out = parse_candles(SAMPLE_CANDLES, days=70)
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0]["date"], "2026-08-12")
        self.assertEqual(out[1]["close"], 24450.0)
        self.assertEqual(out[1]["volume"], 130000)

    def test_parse_candles_trims_to_days(self):
        rows = [["2026-08-01", 1.0, 2.0, 0.5, 1.5, 10]] * 100
        out = parse_candles(rows, days=5)
        self.assertEqual(len(out), 5)

    def test_parse_candles_normalises_newest_first_input(self):
        # Upstox returns candles newest-first; parse_candles must restore
        # chronological order so candles[-1] is the most recent bar.
        rows = [
            ["2026-08-14T00:00:00+05:30", 24600.0, 24700.0, 24550.0, 24650.0, 9999],
            ["2026-08-13T00:00:00+05:30", 24400.0, 24500.0, 24360.0, 24450.0, 130000],
            ["2026-08-12T00:00:00+05:30", 24300.0, 24420.0, 24250.0, 24400.0, 123456],
        ]
        out = parse_candles(rows, days=70)
        self.assertEqual([c["date"] for c in out],
                         ["2026-08-12", "2026-08-13", "2026-08-14"])
        self.assertEqual(out[-1]["close"], 24650.0)   # newest is last
        self.assertEqual(out[0]["close"], 24400.0)     # oldest is first


class TestClient(unittest.TestCase):
    def test_authorize_url(self):
        c = UpstoxClient()
        c.client_id = "abc"
        url = c.authorize_url(state="s1")
        self.assertIn("https://api.upstox.com/v2/login/authorization/dialog", url)
        self.assertIn("client_id=abc", url)
        self.assertIn("response_type=code", url)

    @mock.patch("urllib.request.urlopen")
    def test_exchange_code_stores_tokens(self, urlopen):
        import tempfile
        resp = mock.MagicMock()
        resp.__enter__.return_value = resp
        resp.read.return_value = b'{"access_token": "AT1", "refresh_token": "RT1", "expires_in": 86400}'
        resp.status = 200
        urlopen.return_value = resp
        c = UpstoxClient()
        c.client_id = "cid"
        c.client_secret = "sec"
        c._token_file = tempfile.mkdtemp() + "/t.json"   # never touch the real default file
        data = c.exchange_code("thecode")
        self.assertEqual(data["access_token"], "AT1")
        self.assertEqual(c.access_token, "AT1")
        self.assertEqual(c.refresh_token, "RT1")

    def test_available_no_token(self):
        with no_upstox_auth():
            self.assertFalse(UpstoxClient().available)

    def test_default_token_file_under_home(self):
        import os
        path = cfg.UPSTOX_TOKEN_FILE
        self.assertIn(".option-signal-bot", path)
        self.assertTrue(os.path.isabs(path))

    def test_token_file_round_trip(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path = tmp + "/tokens.json"
            c1 = UpstoxClient()
            c1._token_file = path
            saved = c1.save_tokens(access_token="AT_FROM_CONSOLE", refresh_token="RT1")
            self.assertEqual(saved, path)
            c2 = UpstoxClient()
            c2._token_file = path
            c2._load_token_file()
            self.assertEqual(c2.access_token, "AT_FROM_CONSOLE")
            self.assertEqual(c2.refresh_token, "RT1")

    def test_save_tokens_creates_parent_dir(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path = tmp + "/nested/deep/tokens.json"
            c = UpstoxClient()
            c._token_file = path
            self.assertTrue(c.save_tokens(access_token="x"))
            self.assertTrue(__import__("os").path.exists(path))

    def test_ensure_token_refreshes_when_expired(self):
        import tempfile
        from unittest import mock
        c = UpstoxClient()
        c._token_file = tempfile.mkdtemp() + "/t.json"
        c.access_token = "expired"
        c.refresh_token = "rt"
        c._expires_at = 1.0  # long past

        def _fake_refresh():
            c.access_token = "fresh"
            return {"access_token": "fresh"}

        with mock.patch.object(c, "refresh_access_token", side_effect=_fake_refresh) as ref:
            c.ensure_token()
        ref.assert_called_once()
        self.assertEqual(c.access_token, "fresh")


class TestProvider(unittest.TestCase):
    def test_no_token_raises_instead_of_fabricating(self):
        """Without a token the provider must raise - the bot never substitutes
        simulated data for a live read."""
        from trading_bot.core.nse_client import DataFetchError
        with no_upstox_auth():
            p = UpstoxProvider()
            self.assertFalse(p.available)
            with self.assertRaises(DataFetchError) as cm:
                p._fetch_chain("NIFTY")
        self.assertIn("token", str(cm.exception).lower())

    def test_mocked_chain_builds_upstox_chain(self):
        with mock.patch.object(UpstoxClient, "option_chain",
                               return_value=SAMPLE_PAYLOAD), \
             mock.patch.object(UpstoxClient, "candles",
                               return_value=SAMPLE_CANDLES * 8), \
             mock.patch.object(UpstoxClient, "live_quote",
                               return_value=None), \
             mock.patch("trading_bot.core.upstox_client.UpstoxClient.available",
                        new_callable=mock.PropertyMock, return_value=True):
            p = UpstoxProvider()
            chain, warnings = p._fetch_chain("NIFTY")
            self.assertEqual(chain.source, "upstox")
            self.assertEqual(chain.spot, 24450.5)
            self.assertEqual(chain.expiry, "2026-08-20")
            ce = chain.legs("CE")[0]
            self.assertEqual(ce.oi, 250000)
            self.assertEqual(ce.cioi, 50000)          # oi - prev_oi
            self.assertAlmostEqual(ce.iv, 0.135, places=4)
            candles, warnings = p._fetch_candles("NIFTY", days=70)
            self.assertEqual(len(candles), 16)
            self.assertEqual(candles[-1].close, 24450.0)
            self.assertEqual(warnings, [])

    def test_engine_upstox_flag_no_token(self):
        from trading_bot.core.nse_client import DataFetchError
        from trading_bot.engine.signal_engine import SignalEngine
        with no_upstox_auth():
            engine = SignalEngine(provider_flag="upstox")
            with self.assertRaises(DataFetchError):
                engine.run("NIFTY")


class TestBlockedRetries(unittest.TestCase):
    """429/403 (rate limit / Cloudflare block) must retry once with a short
    wait, then fail fast with a clear 'blocking' error so the server can fall
    back to cached data instead of hanging the request."""

    def _client(self):
        c = UpstoxClient()
        c.access_token = "tok"
        c._expires_at = time.time() + 3600
        return c

    @staticmethod
    def _resp(status: int, payload: dict):
        class _Resp:
            def __init__(self, status, payload):
                self.status = status
                self._p = json.dumps(payload).encode()

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return self._p

        return _Resp(status, payload)

    def test_429_then_200_retries_and_succeeds(self):
        from trading_bot.core.upstox_client import UpstoxError
        c = self._client()
        calls = {"n": 0}

        def _open(req, timeout=None):  # noqa: ANN001
            calls["n"] += 1
            if calls["n"] == 1:
                return self._resp(429, {"status": "error"})
            return self._resp(200, {"status": "success", "data": {"ok": 1}})

        with mock.patch("urllib.request.urlopen", side_effect=_open), \
                mock.patch("time.sleep"):
            out = c._request_json("GET", "/v2/test")
        self.assertEqual(out["data"]["ok"], 1)
        self.assertEqual(calls["n"], 2)

    def test_persistent_429_raises_blocked_error(self):
        from trading_bot.core.upstox_client import UpstoxError
        c = self._client()
        with mock.patch("urllib.request.urlopen",
                        return_value=self._resp(429, {"status": "error"})), \
                mock.patch("time.sleep"):
            with self.assertRaises(UpstoxError) as cm:
                c._request_json("GET", "/v2/test")
        self.assertIn("blocking", str(cm.exception))

    def test_cloudflare_403_falls_back_to_curl(self):
        # urllib is 403'd by Cloudflare's TLS-fingerprint check -> the request
        # must retry via Windows curl.exe (Schannel) and use its response.
        import urllib.error
        from trading_bot.core.upstox_client import UpstoxError
        c = self._client()

        def _boom(req, timeout=None):  # noqa: ANN001, ANN002
            raise urllib.error.HTTPError(req.full_url, 403, "Forbidden", {},
                                         io.BytesIO(b"{}"))

        with mock.patch("urllib.request.urlopen", side_effect=_boom), \
                mock.patch.object(c, "_curl_json",
                                  return_value=(200, {"status": "success",
                                                      "data": {"ok": 1}})) as cj:
            out = c._request_json("GET", "/v2/test")
        self.assertEqual(out["data"]["ok"], 1)
        cj.assert_called_once()

    def test_rate_limit_429_does_not_use_curl(self):
        # Upstox's own rate limiter (UDAPI10005) is client-agnostic - a 429
        # must NOT be replayed through curl, it just fails fast.
        import urllib.error
        from trading_bot.core.upstox_client import UpstoxError
        c = self._client()

        def _boom(req, timeout=None):  # noqa: ANN001, ANN002
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many", {},
                                         io.BytesIO(b"{}"))

        with mock.patch("urllib.request.urlopen", side_effect=_boom), \
                mock.patch.object(c, "_curl_json") as cj, \
                mock.patch("time.sleep"):
            with self.assertRaises(UpstoxError):
                c._request_json("GET", "/v2/test")
        cj.assert_not_called()


class TestCandlesEndpoints(unittest.TestCase):
    """The candles() endpoint/URL selection — verified against the live API:
    day/1minute/30minute ride v2, other minute intervals ride v3 minutes/N,
    intraday lookback is clamped to ~30 days, and stock symbols resolve to
    their ISIN instrument keys."""

    def _client(self, responses):
        c = UpstoxClient()
        calls = []

        def _req(method, path, params=None, form=None):
            calls.append((path, params))
            return responses.pop(0)

        c._request_json = _req
        return c, calls

    def test_day_uses_v2_with_resolved_isin_key(self):
        c, calls = self._client([{"data": {"candles": [["2026-08-14T00:00:00+05:30",
                                                         1, 2, 0.5, 1.5, 100]]}}])
        with mock.patch.object(cfg, "UPSTOX_INSTRUMENTS", {"INFY": "NSE_EQ|INFY"}), \
                mock.patch("trading_bot.core.upstox_client._master_cache",
                           {"fetched_at": 0.0, "symbols": {"INFY": "NSE_EQ|INE009A01021"}}):
            rows = c.candles("INFY", days=185, interval="day")
        self.assertEqual(len(rows), 1)
        path = calls[0][0]
        self.assertIn("/v2/historical-candle/NSE_EQ%7CINE009A01021/day/", path)
        # daily lookback is NOT clamped (v2 keeps months of history)
        self.assertNotIn("/2026-07-", path)

    def test_five_minute_uses_v3_and_clamps_lookback(self):
        c, calls = self._client([{"data": {"candles": [["2026-08-14T09:15:00+05:30",
                                                         1, 2, 0.5, 1.5, 100]]}}])
        with mock.patch.object(cfg, "UPSTOX_INSTRUMENTS", {"INFY": "NSE_EQ|INFY"}), \
                mock.patch("trading_bot.core.upstox_client._master_cache",
                           {"fetched_at": 0.0, "symbols": {"INFY": "NSE_EQ|INE009A01021"}}):
            rows = c.candles("INFY", days=185, interval="5minute")
        path = calls[0][0]
        self.assertIn("/v3/historical-candle/NSE_EQ%7CINE009A01021/minutes/5/", path)
        # from-date is clamped to the ~30-day intraday cap, not 185*1.6+5 days
        self.assertNotIn("/2025-", path)

    def test_thirty_minute_uses_v2_with_clamp(self):
        c, calls = self._client([{"data": {"data": {"candles": []}}}])
        with mock.patch.object(cfg, "UPSTOX_INSTRUMENTS", {"NIFTY": "NSE_INDEX|Nifty 50"}):
            c.candles("NIFTY", days=185, interval="30minute")
        path = calls[0][0]
        self.assertIn("/v2/historical-candle/NSE_INDEX%7CNifty%2050/30minute/", path)
        self.assertNotIn("/2025-", path)

    def test_index_key_passes_through_unchanged(self):
        self.assertEqual(resolve_instrument_key("NIFTY", "NSE_INDEX|Nifty 50"),
                         "NSE_INDEX|Nifty 50")
        self.assertEqual(resolve_instrument_key("INFY", "NSE_EQ|INE009A01021"),
                         "NSE_EQ|INE009A01021")

    def test_stock_symbol_resolves_via_master(self):
        with mock.patch("trading_bot.core.upstox_client._master_cache",
                        {"fetched_at": 0.0, "symbols": {"INFY": "NSE_EQ|INE009A01021"}}):
            self.assertEqual(resolve_instrument_key("INFY", "NSE_EQ|INFY"),
                             "NSE_EQ|INE009A01021")

    def test_stock_resolution_falls_back_to_symbol_key(self):
        # empty master (or unreachable) -> the configured symbol key is used
        import time
        with mock.patch("trading_bot.core.upstox_client._master_cache",
                        {"fetched_at": time.time() + 1000, "symbols": {}}):
            self.assertEqual(resolve_instrument_key("INFY", "NSE_EQ|INFY"),
                             "NSE_EQ|INFY")


if __name__ == "__main__":
    unittest.main()
