"""Tests for the strict buy-rules checklist (core/trade_rules.py) — no network."""

from __future__ import annotations

import unittest
from datetime import datetime

from trading_bot.core.models import AgentReport, Candle, OptionChain, OptionLeg, OptionStrike
from trading_bot.core.trade_rules import check_trade_rules


def _leg(strike: float, side: str, oi: float = 1000.0, cioi: float = -100.0,
         ltp: float = 150.0, volume: float = 1000.0) -> OptionLeg:
    return OptionLeg(strike=strike, side=side, oi=oi, cioi=cioi,
                     ltp=ltp, volume=volume, iv=0.2)


def _chain(spot: float = 24400.0, strikes=None, ce_cioi=-100.0,
           pe_cioi=-100.0, ce_ltp=150.0, pe_ltp=150.0,
           ce_vol=1000.0, pe_vol=1000.0) -> OptionChain:
    strikes = strikes or [24300.0, 24400.0, 24500.0]
    ss = []
    for k in strikes:
        ss.append(OptionStrike(
            strike=k,
            ce=_leg(k, "CE", cioi=ce_cioi, ltp=ce_ltp, volume=ce_vol),
            pe=_leg(k, "PE", cioi=pe_cioi, ltp=pe_ltp, volume=pe_vol),
        ))
    return OptionChain(symbol="NIFTY", spot=spot, timestamp=datetime.now(),
                       source="fixture", expiries=["20-Aug-2026"],
                       expiry="20-Aug-2026", strikes=ss)


def _reports(resistance: float = 24300.0, support: float = 24000.0) -> list:
    rep = AgentReport(agent="option_chain_analysis", score=0.6, confidence=0.9,
                      bias="bullish", summary="", data_ok=True,
                      details={"support_strike": support,
                               "resistance_strike": resistance})
    return [rep]


def _retest_candles(level: float = 24300.0, up: bool = True) -> list[Candle]:
    """12 candles; the last two are a breakout + a held/failed retest."""
    out = []
    base = level - 200 if up else level + 200
    for i in range(10):
        c = base
        out.append(Candle(f"d{i}", c - 20, c + 30, c - 40, c, volume=1000.0))
    if up:
        out.append(Candle("d10", 24350, 24400, 24310, 24380, volume=1200.0))  # broke above
        out.append(Candle("d11", 24320, 24360, 24290, 24360, volume=1100.0))  # retest low <= level, close above
    else:
        out.append(Candle("d10", 23950, 24000, 23900, 23920, volume=1200.0))  # broke below
        out.append(Candle("d11", 23920, 24010, 23890, 23910, volume=1100.0))  # tested level, rejected
    return out


class TestCeChecklist(unittest.TestCase):
    """CE BUY — all 3 core conditions must pass + retest bonus."""

    def setUp(self):
        # spot 24,400 above resistance 24,300; CE OI falling; premium up
        self.chain = _chain(spot=24400.0)
        self.prev = _chain(spot=24400.0, ce_ltp=140.0, ce_vol=800.0)
        self.reports = _reports(resistance=24300.0, support=24000.0)
        self.candles = _retest_candles(24300.0, up=True)

    def test_all_three_core_pass(self):
        r = check_trade_rules(self.chain, self.reports, "BUY CALL",
                              self.candles, self.prev)
        self.assertTrue(r["evaluated"])
        self.assertEqual(r["core_passed"], 3)  # all 3 core conditions
        self.assertTrue(r["ok"])               # no blocks, all core pass

    def test_core_conditions(self):
        r = check_trade_rules(self.chain, self.reports, "BUY CALL",
                              self.candles, self.prev)
        # Core 1: spot above resistance
        self.assertTrue(r["conditions"][0]["passed"])
        # Core 2: CE premium increasing
        self.assertTrue(r["conditions"][1]["passed"])
        self.assertIn("140.00", r["conditions"][1]["detail"])
        self.assertIn("150.00", r["conditions"][1]["detail"])
        # Core 3: CE OI decreasing
        self.assertTrue(r["conditions"][2]["passed"])

    def test_retest_bonus_condition(self):
        r = check_trade_rules(self.chain, self.reports, "BUY CALL",
                              self.candles, self.prev)
        # 4th condition is the retest bonus
        self.assertTrue(r["conditions"][3]["passed"])

    def test_without_retest_core_still_pass(self):
        # Without retest candles, core 3 still pass but retest is N/A
        no_retest = _chain(spot=24400.0)
        r = check_trade_rules(no_retest, self.reports, "BUY CALL",
                              [], self.prev)  # empty candles = no retest check
        self.assertEqual(r["core_passed"], 3)
        self.assertTrue(r["ok"])


class TestPeChecklist(unittest.TestCase):
    """PE BUY — all 3 core conditions must pass + retest bonus."""

    def setUp(self):
        # spot 23,900 below support 24,000; PE OI falling; premium up
        self.chain = _chain(spot=23900.0, strikes=[23800.0, 23900.0, 24000.0],
                            pe_cioi=-100.0, pe_ltp=150.0, pe_vol=1000.0)
        self.prev = _chain(spot=23900.0, strikes=[23800.0, 23900.0, 24000.0],
                           pe_ltp=140.0, pe_vol=800.0)
        self.reports = _reports(resistance=24400.0, support=24000.0)
        self.candles = _retest_candles(24000.0, up=False)

    def test_all_three_core_pass(self):
        r = check_trade_rules(self.chain, self.reports, "BUY PUT",
                              self.candles, self.prev)
        self.assertTrue(r["evaluated"])
        self.assertEqual(r["core_passed"], 3)
        self.assertTrue(r["ok"])

    def test_core_conditions(self):
        r = check_trade_rules(self.chain, self.reports, "BUY PUT",
                              self.candles, self.prev)
        self.assertTrue(r["conditions"][0]["passed"])  # spot below support
        self.assertTrue(r["conditions"][1]["passed"])  # PE premium up
        self.assertTrue(r["conditions"][2]["passed"])  # PE OI down

    def test_retest_bonus_condition(self):
        r = check_trade_rules(self.chain, self.reports, "BUY PUT",
                              self.candles, self.prev)
        self.assertTrue(r["conditions"][3]["passed"])


class TestNaWithoutPrev(unittest.TestCase):
    """Without prev_chain, premium/volume checks are N/A (counted as not passed)."""

    def test_premium_and_volume_na(self):
        r = check_trade_rules(_chain(spot=24400.0), _reports(), "BUY CALL",
                              _retest_candles(), None)
        na = [c for c in r["conditions"] if c["na"]]
        # Now: 3 core conditions, premium is N/A (1), OI passes, spot passes
        self.assertEqual(len(na), 1)  # only premium is N/A
        # Core passed count: spot + OI = 2 (premium N/A doesn't count as passed)
        self.assertEqual(r["core_passed"], 2)
        self.assertFalse(r["ok"])  # needs all 3 core


class TestBlocks(unittest.TestCase):
    """Hard blocks — any one blocks the trade regardless of core conditions."""

    def _r(self, **kw):
        chain = kw.pop("chain", _chain(spot=24400.0))
        reports = kw.pop("reports", _reports())
        candles = kw.pop("candles", _retest_candles())
        prev = kw.pop("prev", None)
        strike = kw.pop("strike", None)
        return check_trade_rules(chain, reports, "BUY CALL", candles, prev, strike)

    def test_middle_of_range_blocks(self):
        r = self._r(chain=_chain(spot=24200.0))  # inside 24000-24300
        self.assertTrue(any("middle of range" in b["rule"].lower() for b in r["blocks"]))
        self.assertFalse(r["ok"])

    def test_premium_exploded_blocks(self):
        prev = _chain(spot=24400.0, ce_ltp=100.0)   # 150 is +50%
        r = self._r(prev=prev)
        self.assertTrue(any("premium exploded" in b["rule"].lower() for b in r["blocks"]))
        self.assertFalse(r["ok"])

    def test_breakout_with_oi_increasing_blocks(self):
        chain = _chain(spot=24400.0, ce_cioi=500.0)  # OI building at the top
        r = self._r(chain=chain)
        self.assertTrue(any("oi increasing against you" in b["rule"].lower() for b in r["blocks"]))
        self.assertFalse(r["ok"])

    def test_far_otm_blocks(self):
        r = self._r(strike=24800.0)  # 4 x 50-pt intervals from spot 24,400
        self.assertTrue(any("very far otm" in b["rule"].lower() for b in r["blocks"]))
        self.assertFalse(r["ok"])

    def test_news_candle_blocks(self):
        candles = _retest_candles()
        last = candles[-1]
        candles[-1] = Candle(last.date, 24000, 24600, 23950, 24550, volume=20000.0)
        r = self._r(candles=candles)
        self.assertTrue(any("news candle" in b["rule"].lower() for b in r["blocks"]))
        self.assertFalse(r["ok"])

    def test_no_trade_not_evaluated(self):
        r = check_trade_rules(_chain(), _reports(), "NO TRADE", [], None)
        self.assertFalse(r["evaluated"])
        self.assertFalse(r["ok"])


if __name__ == "__main__":
    unittest.main()