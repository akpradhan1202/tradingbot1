"""Tests for the about-to-breakout scanner (core/breakout_scanner.py)."""
import unittest

from trading_bot.core.breakout_scanner import (
    bucket_label,
    price_bucket,
    scan_stocks,
    scan_symbol,
)
from trading_bot.core.models import Candle


def _candles(closes: list[float], vol: float = 100.0) -> list[Candle]:
    """Build daily candles (oldest first) from close prices."""
    out = []
    prev = closes[0]
    for i, c in enumerate(closes):
        hi = max(prev, c) * 1.001
        lo = min(prev, c) * 0.999
        out.append(Candle(date=f"2026-01-{i+1:02d}", open=prev, high=hi,
                          low=lo, close=c, volume=vol))
        prev = c
    return out


class BreakoutScannerTests(unittest.TestCase):
    def test_consolidating_near_high_is_watch(self):
        # Rises, then sits flat ~0.2% under the high: tight range, tiny
        # distance to resistance, squeezed volatility (last-10 vol is zero
        # while the 20-day window still includes the run-up).
        closes = ([100 + i for i in range(10)]
                  + [115, 117, 119, 119.5, 119.6] + [119.6] * 15)
        r = scan_symbol("WATCHCO", _candles(closes))
        self.assertEqual(r["class"], "BREAKOUT WATCH")
        self.assertGreaterEqual(r["score"], 65)
        self.assertLessEqual(r["dist_pct"], 1.0)
        self.assertLessEqual(r["range_pct"], 1.0)
        self.assertLess(r["squeeze"], 0.5)  # flat now vs rising before
        self.assertTrue(r["above_ema"])

    def test_far_from_both_levels_is_ranging(self):
        # Rises to 119.6, then oscillates wide and ends mid-range: far from
        # the high AND far from the lows -> neither a breakout nor a breakdown.
        closes = ([100 + i for i in range(10)]
                  + [115, 117, 119, 119.5, 119.6]
                  + [112, 118, 111, 117, 110, 116, 109, 115, 108, 114,
                     113, 117, 112, 116, 113])
        r = scan_symbol("RANGECO", _candles(closes))
        self.assertEqual(r["class"], "RANGING")
        self.assertLess(r["score"], 40)
        self.assertGreater(r["dist_up_pct"], 3.0)
        self.assertGreater(r["dist_down_pct"], 3.0)

    def test_broke_out_is_confirmed(self):
        # Long flat base, then a decisive close above the prior high.
        closes = [100] * 28 + [101, 103]
        r = scan_symbol("OUTCO", _candles(closes))
        self.assertEqual(r["class"], "BROKE OUT")
        self.assertEqual(r["score"], 100.0)
        self.assertEqual(r["direction"], "up")

    def test_breakdown_approaching_support_is_watch(self):
        # Rises to 130 then slides steadily down to ~105 and sits just above
        # its recent lows: about to break DOWN -> BREAKDOWN WATCH (down side).
        closes = (list(range(100, 131))
                  + [129, 126, 122, 118, 114, 110, 107, 105]
                  + [105.2] * 12 + [105.15])
        r = scan_symbol("DOWNCO", _candles(closes))
        self.assertEqual(r["class"], "BREAKDOWN WATCH")
        self.assertEqual(r["direction"], "down")
        self.assertGreaterEqual(r["score"], 65)
        self.assertLessEqual(r["dist_pct"], 1.0)     # to-break = distance to support
        self.assertGreaterEqual(r["scores"]["down"], r["scores"]["up"])
        self.assertTrue(r["below_ema"])

    def test_broke_down_is_confirmed(self):
        # Long flat base, then a decisive close below the prior low.
        closes = [100] * 28 + [99, 98.5]
        r = scan_symbol("OUTDN", _candles(closes))
        self.assertEqual(r["class"], "BROKE DOWN")
        self.assertEqual(r["score"], 100.0)
        self.assertEqual(r["direction"], "down")

    def test_intraday_breakdown_approaching_session_low_is_watch(self):
        # Day 2 drifts down then coils just above the session low -> intraday
        # BREAKDOWN WATCH: support is TODAY's low, not a 20-day level.
        day1 = [100 + i * 0.1 for i in range(40)]  # ends 103.9
        day2 = ([103.9, 103.85, 103.8, 103.75, 103.7, 103.65]
                + [103.64] * 30)
        r = scan_symbol("DOWNIN", self._min_candles({"2026-01-05": day1,
                                                      "2026-01-06": day2}))
        self.assertTrue(r["intraday"])
        self.assertEqual(r["class"], "BREAKDOWN WATCH")
        self.assertEqual(r["direction"], "down")
        self.assertLessEqual(r["dist_pct"], 0.15)

    def test_insufficient_data(self):
        r = scan_symbol("TINY", _candles([100, 101]))
        self.assertEqual(r["class"], "INSUFFICIENT DATA")

    def _min_candles(self, day_closes, start_price=100.0):
        """Build intraday (5-min) candles from {date: [closes]}."""
        out, prev = [], start_price
        for date_str, closes in day_closes.items():
            for i, c in enumerate(closes):
                minutes = 9 * 60 + 15 + i * 5
                hh, mm = minutes // 60, minutes % 60
                ts = f"{date_str}T{hh:02d}:{mm:02d}:00"
                hi = max(prev, c) * 1.0005
                lo = min(prev, c) * 0.9995
                out.append(Candle(date=ts, open=prev, high=hi, low=lo,
                                  close=c, volume=100.0))
                prev = c
        return out

    def test_intraday_consolidating_under_session_high_is_watch(self):
        # Day 2 (continuous with day 1) rises then coils flat ~0.05% under the
        # session high -> intraday breakout watch: resistance is TODAY's high,
        # not a 20-day level.
        day1 = [100 + i * 0.1 for i in range(40)]  # ends 103.9
        day2 = [103.9, 103.92, 103.95, 103.97, 103.99, 104.0] + [104.02] * 30
        r = scan_symbol("WATCHIN", self._min_candles({"2026-01-05": day1,
                                                      "2026-01-06": day2}))
        self.assertTrue(r["intraday"])
        self.assertEqual(r["session"], "2026-01-06")
        self.assertGreaterEqual(r["bars_today"], 6)
        self.assertEqual(r["class"], "BREAKOUT WATCH")
        self.assertLessEqual(r["dist_pct"], 0.15)
        self.assertLess(r["squeeze"], 0.5)

    def test_intraday_breakout_above_session_high(self):
        day1 = [100 + i * 0.1 for i in range(40)]  # ends 103.9
        day2 = [103.9, 104.0, 104.1, 104.2, 104.3, 104.4, 104.5, 104.9]
        r = scan_symbol("OUTIN", self._min_candles({"2026-01-05": day1,
                                                     "2026-01-06": day2}))
        self.assertEqual(r["class"], "BROKE OUT")
        self.assertLess(r["dist_pct"], 0.0)  # trading above today's high

    def test_intraday_early_session_is_not_scored(self):
        day1 = [100 + i * 0.1 for i in range(40)]  # ends 103.9
        day2 = [103.9, 103.92, 103.95]  # only 3 bars in
        r = scan_symbol("EARLY", self._min_candles({"2026-01-05": day1,
                                                     "2026-01-06": day2}))
        self.assertEqual(r["class"], "EARLY SESSION")

    def test_price_bucket_boundaries(self):
        # lower bound inclusive, upper exclusive; 2000+ is the top bucket
        self.assertEqual(price_bucket(0.05), "lt100")
        self.assertEqual(price_bucket(99.99), "lt100")
        self.assertEqual(price_bucket(100.0), "100_500")
        self.assertEqual(price_bucket(499.99), "100_500")
        self.assertEqual(price_bucket(500.0), "500_2000")
        self.assertEqual(price_bucket(1999.99), "500_2000")
        self.assertEqual(price_bucket(2000.0), "gt2000")
        self.assertEqual(price_bucket(50_000.0), "gt2000")
        self.assertEqual(bucket_label("100_500"), "₹100–500")

    def test_scan_stocks_attaches_price_bucket(self):
        watch = ([100 + i for i in range(10)]
                 + [115, 117, 119, 119.5, 119.6] + [119.6] * 15)
        ranging = ([100 + i for i in range(10)]
                   + [115, 117, 119, 119.5, 119.6]
                   + [112, 118, 111, 117, 110, 116, 109, 115, 108, 114,
                      113, 117, 112, 116, 113])

        def fetcher(sym):
            if sym == "NOBUCK":
                return []  # NO DATA -> no bucket
            return _candles(watch if sym == "WATCHCO" else ranging)

        out = scan_stocks(["WATCHCO", "RANGECO", "NOBUCK"], fetcher)
        by_sym = {r["symbol"]: r for r in out}
        # WATCHCO sits ~119.6 -> 100_500 bucket
        self.assertEqual(by_sym["WATCHCO"]["bucket"], "100_500")
        self.assertEqual(by_sym["WATCHCO"]["bucket_label"], "₹100–500")
        # RANGECO ends at 114 -> 100_500 bucket too
        self.assertEqual(by_sym["RANGECO"]["bucket"], "100_500")
        # NO DATA has no spot -> bucket None
        self.assertIsNone(by_sym["NOBUCK"]["bucket"])

    def test_scan_stocks_sorts_and_handles_failures(self):
        watch = ([100 + i for i in range(10)]
                 + [115, 117, 119, 119.5, 119.6] + [119.6] * 15)
        ranging = ([100 + i for i in range(10)]
                   + [115, 117, 119, 119.5, 119.6]
                   + [112, 118, 111, 117, 110, 116, 109, 115, 108, 114,
                      113, 117, 112, 116, 113])

        def fetcher(sym):
            if sym == "BAD":
                raise RuntimeError("network down")
            if sym == "EMPTY":
                return []
            return _candles(watch if sym == "WATCHCO" else ranging)

        out = scan_stocks(["RANGECO", "WATCHCO", "BAD", "EMPTY"], fetcher)
        classes = [r["class"] for r in out]
        # best setups first, errors last
        self.assertEqual(classes[:2], ["BREAKOUT WATCH", "RANGING"])
        self.assertIn("ERROR", classes[-2:])
        self.assertIn("NO DATA", classes[-2:])
        self.assertEqual(out[0]["symbol"], "WATCHCO")


if __name__ == "__main__":
    unittest.main()
