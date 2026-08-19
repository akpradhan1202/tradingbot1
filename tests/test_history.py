"""Tests for historical option-chain reconstruction (core/history.py)."""

from __future__ import annotations

import datetime
import os
import tempfile
import unittest

from trading_bot.core.history import build_chain_history
from trading_bot.core.models import OptionChain


class FakeUpstox:
    """Deterministic stand-in for UpstoxClient.

    Index candles come back newest-first (as Upstox returns them) and the
    option contracts return 7-field daily candles whose OI grows by a fixed
    1,000/day — so CIOI of every leg must come out as exactly +1,000 or -200.
    """

    SPOT = 24500.0

    def __init__(self, days: int = 40):
        self.today = datetime.date(2026, 8, 14)
        self.n_days = days
        self.requests = {"candles": 0, "chain": 0, "contract": 0}

    def _dates(self, days: int) -> list[datetime.date]:
        out, d = [], self.today
        while len(out) < days:
            if d.weekday() < 5:
                out.append(d)
            d -= datetime.timedelta(days=1)
        return out[::-1]  # ascending

    # -- client interface ------------------------------------------------
    def candles(self, symbol: str, days: int = 70, interval: str = "day"):
        self.requests["candles"] += 1
        dates = self._dates(days)
        rows = []
        for i, d in enumerate(dates):
            close = self.SPOT + (i % 5)  # small wiggle so spots vary
            rows.append([f"{d.isoformat()}T00:00:00+05:30",
                         close, close, close, close, 1_000_000])
        return rows[::-1]  # newest first

    def option_chain(self, symbol: str, expiry: str):
        self.requests["chain"] += 1
        exp = "2026-08-25" if expiry == "current_month" else "2026-09-29"
        rows = []
        strike, i = 20000.0, 0
        while strike <= 27000.0:
            tok = 60000 + i
            rows.append({
                "expiry": exp,
                "strike_price": strike,
                "underlying_spot_price": self.SPOT,
                "call_options": {"instrument_key": f"NSE_FO|{tok}"},
                "put_options": {"instrument_key": f"NSE_FO|{tok + 1}"},
            })
            strike += 50.0
            i += 1
        return {"status": "success", "data": rows}

    def _request_json(self, method: str, path: str, params=None):
        self.requests["contract"] += 1
        token = int(path.split("/")[3].split("|")[1])
        i = token - 60000
        side = "CE" if i % 2 == 0 else "PE"
        dates = self._dates(90)
        rows = []
        for k, d in enumerate(dates):
            oi = (k + 1) * 1000 + (token % 7)     # +1000/day -> cioi == 1000
            ltp = 40.0 + (k % 20) + (100.0 if side == "CE" else 0.0)
            rows.append([f"{d.isoformat()}T00:00:00+05:30",
                         ltp, ltp, ltp, ltp, 5000 + k, oi])
        return {"status": "success", "data": {"candles": rows[::-1]}}


class TestHistoryBuilder(unittest.TestCase):
    def _build(self, days: int = 40):
        d = tempfile.mkdtemp()
        fake = FakeUpstox(days)
        path = os.path.join(d, "history_chains.json")
        chains = build_chain_history(fake, "NIFTY", days=days,
                                     cache_path=path, force=True, delay=0)
        return fake, chains, path

    def test_reconstructs_per_day_chains(self):
        fake, chains, _ = self._build()
        self.assertTrue(chains)
        # every index trading day gets a chain
        self.assertEqual(len(chains), fake.n_days)
        dates = fake._dates(fake.n_days)
        self.assertEqual(sorted(chains), [d.isoformat() for d in dates])
        # spot comes from the index candle of that day
        first = dates[0].isoformat()
        ch = chains[first]
        self.assertAlmostEqual(ch.spot, fake.SPOT + 0.0)
        self.assertEqual(ch.expiry, "2026-08-25")
        self.assertEqual(ch.source, "upstox_history")

    def test_strikes_sorted_and_span_spot(self):
        _, chains, _ = self._build()
        ch: OptionChain = chains[sorted(chains)[10]]
        strikes = [s.strike for s in ch.strikes]
        self.assertEqual(strikes, sorted(strikes))
        self.assertLess(min(strikes), ch.spot)
        self.assertGreater(max(strikes), ch.spot)
        # only strikes within the pad range around the historical spot
        self.assertGreaterEqual(min(strikes), fake_pad_lo())
        self.assertLessEqual(max(strikes), fake_pad_hi())

    def test_oi_and_cioi_correct(self):
        fake, chains, _ = self._build()
        ch: OptionChain = chains[sorted(chains)[15]]
        mid = min(ch.strikes, key=lambda s: abs(s.strike - ch.spot))
        self.assertIsNotNone(mid.ce)
        self.assertIsNotNone(mid.pe)
        # OI / LTP exactly match the contract's candle for that date; the
        # contract series has 90 trading days ending the same day as the
        # 40-day index series, so index day 15 is contract day 90-40+15.
        k = (90 - fake.n_days) + 15
        i = int(round((mid.strike - 20000.0) / 50.0))
        token = 60000 + i
        self.assertEqual(mid.ce.oi, (k + 1) * 1000 + (token % 7))
        self.assertEqual(mid.ce.cioi, 1000.0)      # +1000/day by construction
        self.assertAlmostEqual(mid.ce.ltp, 40.0 + (k % 20) + 100.0)
        self.assertEqual(mid.pe.oi, (k + 1) * 1000 + ((token + 1) % 7))
        self.assertEqual(mid.pe.cioi, 1000.0)

    def test_cache_reuse_skips_network(self):
        fake, chains, path = self._build()
        contract_requests = fake.requests["contract"]
        self.assertGreater(contract_requests, 0)
        # second build reuses the cache -> no contract requests
        chains2 = build_chain_history(fake, "NIFTY", days=fake.n_days,
                                      cache_path=path, force=False, delay=0)
        self.assertEqual(fake.requests["contract"], contract_requests)
        self.assertEqual(len(chains2), len(chains))

    def test_too_few_index_candles(self):
        fake = FakeUpstox(3)
        with self.assertRaises(ValueError):
            build_chain_history(fake, "NIFTY", days=3, cache_path=None,
                                force=True, delay=0)


def fake_pad_lo() -> float:
    return FakeUpstox.SPOT - 600.0


def fake_pad_hi() -> float:
    return FakeUpstox.SPOT + 600.0 + 4.0


if __name__ == "__main__":
    unittest.main()
