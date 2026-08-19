"""Tests for live-stock wiring: real Upstox data trains the stock models the
same way NIFTY/SENSEX are trained (config wiring + background `_train_stock`),
and the background stock API fetches are gated on the UI's Stocks tab being
open (POST /api/ui heartbeat)."""
from __future__ import annotations

import time
import unittest
from unittest import mock

from trading_bot import config as cfg
from trading_bot import server
from trading_bot.core.models import Candle


def _candles(n: int, intraday: bool = True) -> list[Candle]:
    out = []
    for i in range(n):
        if intraday:
            day = f"2026-01-{(i // 20) + 1:02d}"
            minutes = 9 * 60 + 15 + (i % 20) * 5
            hh, mm = minutes // 60, minutes % 60
            out.append(Candle(date=f"{day}T{hh:02d}:{mm:02d}:00",
                              open=100.0, high=101.0, low=99.0,
                              close=100.5, volume=100.0))
        else:
            out.append(Candle(date=f"2026-01-{i + 1:02d}", open=100.0,
                              high=101.0, low=99.0, close=100.5, volume=100.0))
    return out


class _Recorder:
    """Records what a learner / StockForecaster was asked to train on."""

    def __init__(self) -> None:
        self.update_calls: list = []
        self.forecast_calls: list = []

    def update(self, symbol, candles, interval):
        self.update_calls.append((symbol, len(candles), interval))
        return {"available": True, "direction": "UP", "points": 1.0,
                "samples": 10}

    def forecast(self, symbol, candles):
        self.forecast_calls.append((symbol, len(candles)))
        return {"available": True, "spot": 100.0,
                "horizons": {"15min": {"available": True}}}


class LiveStockWiringTests(unittest.TestCase):
    def test_default_stocks_have_instrument_keys_and_news_queries(self):
        # every configured stock must resolve on Upstox (NSE_EQ) and have a
        # news search query, so the live path works out of the box
        self.assertGreater(len(cfg.STOCK_SYMBOLS), 5)
        for sym in cfg.STOCK_SYMBOLS:
            self.assertEqual(cfg.UPSTOX_INSTRUMENTS.get(sym),
                             f"NSE_EQ|{sym}", sym)
            self.assertIn(sym, cfg.NEWS_QUERIES, sym)
            self.assertTrue(cfg.NEWS_QUERIES[sym])

    def test_train_stock_trains_learner_and_forecaster(self):
        intra = _candles(200, intraday=True)
        daily = _candles(60, intraday=False)
        rec = _Recorder()
        with mock.patch.object(server, "_stock_candles", return_value=intra), \
                mock.patch.object(server, "_stock_daily_candles",
                                  return_value=daily):
            server._train_stock("RELIANCE", "upstox", learner=rec, sfc=rec)
        # live 5-min learner fed the intraday candles with the 5-minute interval
        self.assertEqual(rec.update_calls,
                         [("RELIANCE", len(intra), cfg.LIVE_LEARNER_INTERVAL)])
        # StockForecaster fit on BOTH timeframes (15m/30m/1h + 1d/2d)
        self.assertEqual(rec.forecast_calls,
                         [("RELIANCE", len(intra)), ("RELIANCE", len(daily))])

    def test_train_stock_no_data_is_best_effort(self):
        rec = _Recorder()
        with mock.patch.object(server, "_stock_candles", return_value=None), \
                mock.patch.object(server, "_stock_daily_candles",
                                  return_value=None):
            server._train_stock("DEAD", "upstox", learner=rec, sfc=rec)
        self.assertEqual(rec.update_calls, [])
        self.assertEqual(rec.forecast_calls, [])

    def test_learner_failure_does_not_stop_forecaster(self):
        intra = _candles(200)
        daily = _candles(60, intraday=False)
        learner = _Recorder()

        def _boom(*a, **k):  # noqa: ANN002, ANN003
            raise RuntimeError("train failed")

        learner.update = _boom
        sfc = _Recorder()
        with mock.patch.object(server, "_stock_candles", return_value=intra), \
                mock.patch.object(server, "_stock_daily_candles",
                                  return_value=daily):
            server._train_stock("RELIANCE", "upstox", learner=learner, sfc=sfc)
        # the forecaster still ran even though the learner raised
        self.assertEqual(sfc.forecast_calls,
                         [("RELIANCE", len(intra)), ("RELIANCE", len(daily))])

    # ------------------------------------------- UI-tab gating of stock API --

    def test_stocks_tab_inactive_by_default(self):
        # no UI ever pinged -> the background poller must NOT fetch stocks
        server.Handler.ui = {"market": None, "at": 0.0}
        self.assertFalse(server._stocks_tab_active(300))

    def test_stocks_tab_active_after_ui_ping(self):
        server.Handler.ui = {"market": "stocks", "at": time.time()}
        self.assertTrue(server._stocks_tab_active(300))

    def test_index_tab_means_stocks_inactive(self):
        # viewing NIFTY/SENSEX (or a stale "stocks" ping) skips stock fetches
        server.Handler.ui = {"market": "nifty", "at": time.time()}
        self.assertFalse(server._stocks_tab_active(300))
        server.Handler.ui = {"market": "stocks", "at": time.time() - 1200}
        self.assertFalse(server._stocks_tab_active(300))

    def _run_one_poll(self):
        """Run one _poll_loop cycle with the index fetches mocked away so the
        test only exercises the stock gate (no real network calls). The mocked
        sleep raises a sentinel after the cycle so the infinite loop stops."""
        class _StopPoll(Exception):  # noqa: N801
            pass

        def _stop(*a, **k):  # noqa: ANN002, ANN003
            raise _StopPoll

        fake = mock.MagicMock()
        fake.fetch_market.return_value = (None, None, [])
        with mock.patch.object(server, "UpstoxProvider",
                               return_value=fake) as prov_cls, \
                mock.patch.object(server, "_train_stock") as train, \
                mock.patch.object(server.time, "sleep", side_effect=_stop):
            try:
                server._poll_loop(server.DataCache(ttl=300), 300, "upstox")
            except _StopPoll:
                pass
        self.assertEqual(prov_cls.call_count, len(cfg.SYMBOLS))
        return train

    def test_poll_loop_skips_stocks_when_tab_inactive(self):
        # when the Stocks tab is closed, _poll_loop never calls _train_stock
        server.Handler.ui = {"market": "nifty", "at": time.time()}
        server._last_stocks_tab[0] = None
        train = self._run_one_poll()
        train.assert_not_called()

    def test_poll_loop_trains_stocks_when_tab_open(self):
        server.Handler.ui = {"market": "stocks", "at": time.time()}
        server._last_stocks_tab[0] = None
        train = self._run_one_poll()
        self.assertEqual(train.call_count, len(cfg.STOCK_SYMBOLS))

    def test_ui_heartbeat_records_market(self):
        # POST /api/ui -> _record_ui sets Handler.ui for the poller's gate
        old = server.Handler.ui
        try:
            for m in ("stocks", "nifty", "sensex", "finnifty"):
                out = server._record_ui(m)
                self.assertEqual(out["market"], m)
                self.assertEqual(server.Handler.ui["market"], m)
                self.assertGreater(server.Handler.ui["at"], 0)
            # unknown markets are ignored (keeps the last known tab)
            server.Handler.ui = {"market": "finnifty", "at": 1.0}
            out = server._record_ui("bogus")
            self.assertEqual(out["market"], "finnifty")
        finally:
            server.Handler.ui = old

    # ------------------------- degraded data when the API is blocked --------

    def test_cache_peek_returns_stale_last_good_entry(self):
        # when Upstox is blocked, stale cached data beats a hard 'no data'
        cache = server.DataCache(ttl=300)
        chain, candles = object(), [object()]
        with mock.patch.object(server.time, "time", return_value=1000.0):
            cache.set("NIFTY", chain, candles, ["w"])
        with mock.patch.object(server.time, "time", return_value=2000.0):
            self.assertIsNone(cache.get("NIFTY"))       # stale -> absent
            entry = cache.peek("NIFTY")                 # but still retrievable
        self.assertIs(entry["chain"], chain)
        self.assertEqual(entry["candles"], candles)

    def test_cached_provider_serves_last_good_entry(self):
        # the degraded provider serves the cached chain+candles and drops the
        # intraday read (momentum agent sits out until live data returns)
        cache = server.DataCache(ttl=300)
        chain, candles = object(), [object()]
        with mock.patch.object(server.time, "time", return_value=1000.0):
            cache.set("NIFTY", chain, candles, ["w1", "w2"])
        prov = server._CachedProvider(cache.peek("NIFTY"))
        c, cd, w = prov.fetch_market("NIFTY")
        self.assertIs(c, chain)
        self.assertIs(cd, candles)
        self.assertEqual(w, ["w1", "w2"])
        self.assertIsNone(prov.fetch_intraday("NIFTY"))

    def test_signal_degrades_to_cache_when_provider_blocked(self):
        # when the live provider raises (blocked/rate-limited) and a last-good
        # snapshot exists, POST /api/signal must return a degraded signal
        # (status 200, degraded flag, warning) instead of dropping the request.
        import io
        import json
        from trading_bot.core.nse_client import DataFetchError
        from trading_bot.engine.signal_engine import SignalEngine

        cache = server.DataCache(ttl=300)
        chain, candles = object(), [object()]
        with mock.patch.object(server.time, "time", return_value=1000.0):
            cache.set("NIFTY", chain, candles, ["w"])
        old_cache = getattr(server.Handler, "cache", None)
        old_learner = getattr(server.Handler, "learner", None)
        server.Handler.cache = cache
        server.Handler.learner = None
        try:
            sig = mock.MagicMock()
            sig.symbol = "NIFTY"
            sig.to_dict.return_value = {
                "symbol": "NIFTY", "direction": "NO TRADE", "score": 0.0,
                "confidence": 0.0, "spot": 24000.0, "strike": None,
                "expiry": None, "data_source": "cached", "agents": [],
                "signals": {}, "rationale": [], "warnings": [],
                "withheld_reason": None, "risk_flags": [],
            }
            first = [True]

            def _run(*a, **k):  # noqa: ANN002, ANN003
                if first[0]:
                    first[0] = False
                    raise DataFetchError("Upstox blocked (429)")
                return sig

            h = server.Handler.__new__(server.Handler)
            h.path = "/api/signal"
            h.headers = {"Content-Length": "2"}
            body = json.dumps({"symbol": "NIFTY", "provider": "upstox"})
            h.rfile = io.BytesIO(body.encode())
            buf = io.BytesIO()
            h.wfile = buf
            resp = {}
            h._send_json = lambda obj, status=200: resp.update(status=status, obj=obj)
            h._forecast = lambda *a, **k: None
            h._scalping = lambda *a, **k: None
            with mock.patch.object(SignalEngine, "run", side_effect=_run), \
                    mock.patch.object(server, "_intraday_candles",
                                      return_value=None):
                h.do_POST()
            self.assertEqual(resp["status"], 200)
            out = resp["obj"]
            self.assertTrue(out["data_cache"]["degraded"])
            self.assertEqual(out["data_cache"]["source"], "cached")
            self.assertTrue(any("blocked" in w for w in out["warnings"]))
        finally:
            server.Handler.cache = old_cache
            server.Handler.learner = old_learner


if __name__ == "__main__":
    unittest.main()
