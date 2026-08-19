"""Tests for the AI analysis block — no network, no LLM key required."""

from __future__ import annotations

import unittest

from trading_bot import config as cfg
from trading_bot.core.ai_analysis import (
    build_ai_analysis, format_oi_cr, narrate_analysis,
)
from trading_bot.core.models import MarketContext
from trading_bot.engine.signal_engine import format_signal
from trading_bot.tests.fixtures import FixtureProvider


def _ctx(scenario: str = "bullish") -> MarketContext:
    p = FixtureProvider(scenario=scenario)
    chain = p.fetch_option_chain("NIFTY")
    return MarketContext(symbol="NIFTY", spot=chain.spot, chain=chain,
                         candles=p.fetch_candles("NIFTY"))


def _analysis(scenario: str = "bullish") -> dict:
    return build_ai_analysis(_ctx(scenario), [])


class TestAnalysisStructure(unittest.TestCase):
    def test_headline(self):
        a = _analysis()
        self.assertIn("NIFTY", a["headline"])
        self.assertTrue(a["headline"])

    def test_seller_tables_sorted_and_marked(self):
        a = _analysis()
        self.assertTrue(a["ce_sellers"])
        self.assertTrue(a["pe_sellers"])
        for rows in (a["ce_sellers"], a["pe_sellers"]):
            ois = [r["oi"] for r in rows]
            self.assertEqual(ois, sorted(ois, reverse=True))
            self.assertTrue(rows[0]["is_major"])
            self.assertTrue(rows[0]["interpretation"])
            for r in rows:
                self.assertIn(r["strike"], (r["strike"],))

    def test_ce_rows_above_spot_pe_below(self):
        ctx = _ctx()
        a = build_ai_analysis(ctx, [])
        for r in a["ce_sellers"]:
            self.assertGreaterEqual(r["strike"], ctx.spot)
        for r in a["pe_sellers"]:
            self.assertLessEqual(r["strike"], ctx.spot)

    def test_resistance_strictly_above_spot(self):
        ctx = _ctx()
        a = build_ai_analysis(ctx, [])
        for lvl in a["levels"]["resistance"]:
            self.assertGreater(lvl["strike"], ctx.spot)
        self.assertEqual(a["levels"]["resistance"][0]["type"], "major")

    def test_support_at_or_below_spot(self):
        ctx = _ctx()
        a = build_ai_analysis(ctx, [])
        for lvl in a["levels"]["support"]:
            self.assertLessEqual(lvl["strike"], ctx.spot)
        self.assertEqual(a["levels"]["support"][0]["type"], "major")

    def test_seller_sl(self):
        a = _analysis()
        chain = FixtureProvider(scenario="bullish").fetch_option_chain("NIFTY")
        interval = chain.strike_interval()
        ce_sl = a["sl"]["ce_seller"]
        pe_sl = a["sl"]["pe_seller"]
        self.assertEqual(ce_sl["level"], ce_sl["wall"] + interval)
        self.assertEqual(pe_sl["level"], pe_sl["wall"] - interval)
        self.assertIn("stop-loss", ce_sl["reason"].lower())

    def test_price_levels_present(self):
        a = _analysis()
        self.assertIsNotNone(a["levels"]["price_high_10d"])
        self.assertIsNotNone(a["levels"]["price_low_10d"])

    def test_seller_sl_map_structure(self):
        ctx = _ctx()
        a = build_ai_analysis(ctx, [])
        m = a["seller_sl_map"]
        self.assertEqual(m["interval"], 50.0)
        ce, pe = m["ce_seller"], m["pe_seller"]
        self.assertIsNotNone(ce)
        self.assertIsNotNone(pe)
        # CE: main seller is the max CE OI strike above spot
        self.assertGreater(ce["strike"], ctx.spot)
        self.assertEqual(ce["sl_trigger"], ce["strike"] + 50)
        self.assertEqual(ce["hard_sl"], ce["strike"] + 100)
        self.assertEqual(ce["defense_low"], ce["strike"])
        self.assertEqual(ce["defense_high"], ce["strike"] + 50)
        # PE: main seller is the max PE OI strike at/below spot
        self.assertLessEqual(pe["strike"], ctx.spot)
        self.assertEqual(pe["sl_trigger"], pe["strike"] - 50)
        self.assertEqual(pe["hard_sl"], pe["strike"] - 100)

    def test_seller_sl_map_levels(self):
        a = _analysis()
        for e in (a["seller_sl_map"]["ce_seller"], a["seller_sl_map"]["pe_seller"]):
            self.assertEqual(len(e["levels"]), 4)
            tags = {lv["tag"] for lv in e["levels"]}
            self.assertIn("SL TRIGGER", tags)
            self.assertIn("HARD SL / short-covering zone", tags)
            self.assertIn("extreme danger", tags)
            # levels are spaced one interval apart
            levels = sorted(lv["level"] for lv in e["levels"])
            self.assertEqual(levels[1] - levels[0], 50)
            self.assertEqual(levels[2] - levels[1], 50)
            self.assertEqual(levels[3] - levels[2], 50)


class TestNearStrikes(unittest.TestCase):
    """The analysis carries a per-strike read for the 10 strikes just below
    and above the ATM strike, with OI, change, premium, PCR and a
    bull/bear/neutral sentiment tag."""

    def _rows(self, scenario: str = "bullish"):
        return _analysis(scenario)["near_strikes"]

    def test_window_is_ten_up_and_ten_down(self):
        rows = self._rows()
        ctx = _ctx()
        atm = [r for r in rows if r["atm"]]
        self.assertEqual(len(atm), 1)
        above = [r for r in rows if not r["atm"] and r["strike"] > ctx.spot]
        below = [r for r in rows if not r["atm"] and r["strike"] < ctx.spot]
        self.assertGreaterEqual(len(above), 10)
        self.assertGreaterEqual(len(below), 10)
        self.assertLessEqual(len(rows), 21)
        # sorted ascending around the ATM strike
        strikes = [r["strike"] for r in rows]
        self.assertEqual(strikes, sorted(strikes))
        self.assertLess(strikes[0], ctx.spot)
        self.assertGreater(strikes[-1], ctx.spot)

    def test_rows_carry_both_sides_and_read(self):
        for r in self._rows():
            self.assertIn("ce_oi", r)
            self.assertIn("pe_oi", r)
            self.assertIn("ce_cioi", r)
            self.assertIn("pe_cioi", r)
            self.assertIn("pcr", r)
            self.assertIn("read", r)
            self.assertTrue(r["read"])
            self.assertIn(r["sentiment"]["key"], ("bull", "bear", "neutral", "na"))

    def test_sentiment_follows_pe_share_convention(self):
        from trading_bot.core.models import OptionChain, OptionLeg, OptionStrike
        from datetime import datetime
        strikes = []
        for i, st in enumerate(range(23900, 24950, 50)):
            # PE OI dominates below the ATM (i<10 -> bearish), CE OI dominates
            # above it (i>10 -> bullish), balanced at the ATM (i==10).
            if i < 10:
                ce, pe = 1000.0, 5000.0
            elif i > 10:
                ce, pe = 5000.0, 1000.0
            else:
                ce, pe = 1000.0, 1000.0
            strikes.append(OptionStrike(
                strike=st,
                ce=OptionLeg(strike=st, side="CE", oi=ce),
                pe=OptionLeg(strike=st, side="PE", oi=pe),
            ))
        chain = OptionChain(symbol="NIFTY", spot=24400.0,
                            timestamp=datetime.now(), source="test",
                            expiries=["x"], expiry="x", strikes=strikes)
        ctx = MarketContext(symbol="NIFTY", spot=chain.spot, chain=chain,
                             candles=[])
        rows = build_ai_analysis(ctx, [])["near_strikes"]
        self.assertEqual(len(rows), 21)  # 10 up + ATM + 10 down
        for r in rows:
            # put-heavy below the ATM, call-heavy above it, balanced at it
            if r["strike"] < 24400:
                self.assertEqual(r["sentiment"]["key"], "bear")
            elif r["strike"] > 24400:
                self.assertEqual(r["sentiment"]["key"], "bull")
            else:
                self.assertEqual(r["atm"], True)
                self.assertEqual(r["sentiment"]["key"], "neutral")

    def test_empty_chain_returns_empty(self):
        from trading_bot.core.models import OptionChain
        from datetime import datetime
        chain = OptionChain(symbol="NIFTY", spot=24370.0,
                            timestamp=datetime.now(), source="test",
                            expiries=["x"], expiry="x", strikes=[])
        ctx = MarketContext(symbol="NIFTY", spot=chain.spot, chain=chain,
                             candles=[])
        self.assertEqual(build_ai_analysis(ctx, [])["near_strikes"], [])


class TestFormatting(unittest.TestCase):
    def test_crores(self):
        self.assertEqual(format_oi_cr(221_600_000), "22.16 Cr")

    def test_lakhs(self):
        self.assertEqual(format_oi_cr(840_000), "8.4 L")

    def test_small(self):
        self.assertEqual(format_oi_cr(12_345), "12,345")


class TestSeparateParagraphs(unittest.TestCase):
    """The AI analysis is split into an Option Chain paragraph and a Technical
    paragraph; the technical one is a trade read without indicator values.
    Both end with an explicit plain-English buy-suitability verdict."""

    def test_has_two_labelled_paragraphs(self):
        a = _analysis("bullish")
        self.assertTrue(a["chain_analysis"])
        self.assertTrue(a["technical_analysis"])
        self.assertIn("Is it suitable to buy?", a["chain_analysis"])
        self.assertIn("Is it suitable to buy?", a["technical_analysis"])
        self.assertNotEqual(a["chain_analysis"], a["technical_analysis"])
        self.assertIn(a["chain_analysis"], a["narrative"])
        self.assertIn(a["technical_analysis"], a["narrative"])

    def test_technical_paragraph_has_no_indicator_values(self):
        a = _analysis("bullish")
        t = a["technical_analysis"]
        for word in ("RSI", "MACD", "EMA20", "EMA50", "5d", "4.9%", "1.2%"):
            self.assertNotIn(word, t)
        self.assertIn("Is it suitable to buy?", t)

    def test_chain_paragraph_is_plain_english(self):
        a = _analysis("bullish")
        c = a["chain_analysis"]
        for word in ("OI chg", "net delta (writer view)", "gamma flip at", "theta burn"):
            self.assertNotIn(word, c)
        self.assertIn("sellers", c.lower())

    def _full(self, scenario):
        """Analysis with the real agent reports (needed for the verdict)."""
        p = FixtureProvider(scenario=scenario)
        chain = p.fetch_option_chain("NIFTY")
        ctx = MarketContext(symbol="NIFTY", spot=chain.spot, chain=chain,
                             candles=p.fetch_candles("NIFTY"))
        from trading_bot.agents import ALL_AGENTS
        reports = [cls().run(ctx) for cls in ALL_AGENTS]
        return build_ai_analysis(ctx, reports)

    def test_bullish_verdict_buy_calls(self):
        a = self._full("bullish")
        self.assertIn("Yes, buy CALLS", a["chain_analysis"])
        self.assertIn("Yes, buy CALLS", a["technical_analysis"])

    def test_bearish_verdict_no_calls(self):
        a = self._full("bearish")
        self.assertIn("No for CALLS", a["chain_analysis"])
        self.assertIn("No for CALLS", a["technical_analysis"])

    def test_neutral_technical_verdict_not_yet(self):
        # force a neutral stance -> the verdict must say "wait"
        p = FixtureProvider(scenario="range")
        chain = p.fetch_option_chain("NIFTY")
        ctx = MarketContext(symbol="NIFTY", spot=chain.spot, chain=chain,
                             candles=p.fetch_candles("NIFTY"))
        from trading_bot.agents.technical_analysis_agent import TechnicalAnalysisAgent
        rep = TechnicalAnalysisAgent().run(ctx)
        rep.score = 0.0
        rep.confidence = 0.9
        rep.data_ok = True
        a = build_ai_analysis(ctx, [rep])
        self.assertIn("Is it suitable to buy? Not yet", a["technical_analysis"])

    def test_split_llm_sections(self):
        from trading_bot.core.ai_analysis import _split_llm_sections
        c, t = _split_llm_sections("Option Chain Analysis: puts building under spot.\n"
                                   "Technical Analysis: bullish, buy strength.")
        self.assertEqual(c, "puts building under spot.")
        self.assertEqual(t, "bullish, buy strength.")
        self.assertEqual(_split_llm_sections("no headings here"), (None, None))


class TestNarrateFallback(unittest.TestCase):
    def test_no_key_keeps_deterministic(self):
        old = cfg.DEEPSEEK_API_KEY
        try:
            cfg.DEEPSEEK_API_KEY = ""
            a = _analysis()
            b = narrate_analysis(a, _ctx(), [])
            self.assertFalse(b.get("llm"))
            self.assertNotIn("llm_commentary", b)
            self.assertEqual(b["headline"], a["headline"])
        finally:
            cfg.DEEPSEEK_API_KEY = old


class TestSignalIntegration(unittest.TestCase):
    def test_signal_carries_ai_analysis(self):
        sig = FixtureProvider(scenario="bullish")
        from trading_bot.engine.signal_engine import SignalEngine
        signal = SignalEngine(provider=sig).run("NIFTY")
        self.assertIsNotNone(signal.ai_analysis)
        self.assertIn("headline", signal.ai_analysis)
        d = signal.to_dict()
        self.assertIn("ai_analysis", d)
        text = format_signal(signal, cfg.SYMBOLS["NIFTY"])
        self.assertIn("AI ANALYSIS", text)
        self.assertIn("MAJOR RESISTANCE", text)
        self.assertIn("SELLER SL", text)


class TestOiBarChart(unittest.TestCase):
    def _chain(self):
        from datetime import datetime
        from trading_bot.core.models import OptionChain, OptionLeg, OptionStrike
        strikes = []
        for i, st in enumerate(range(24250, 24550, 50)):
            ce = OptionLeg(strike=st, side="CE", oi=(i + 1) * 800.0)
            pe = OptionLeg(strike=st, side="PE", oi=(20 - i) * 1000.0)
            strikes.append(OptionStrike(strike=st, ce=ce, pe=pe))
        return OptionChain(symbol="NIFTY", spot=24370.0,
                           timestamp=datetime.now(), source="test",
                           expiries=["x"], expiry="x", strikes=strikes)

    def test_bar_lines_present(self):
        from trading_bot.engine.signal_engine import _oi_bar_lines
        lines = _oi_bar_lines(self._chain())
        self.assertTrue(lines)
        self.assertIn("OI (CE -> / <- PE)", lines[1])
        self.assertTrue(any("ATM" in ln for ln in lines))

    def test_empty_chain_returns_empty(self):
        from trading_bot.core.models import OptionChain
        from datetime import datetime
        from trading_bot.engine.signal_engine import _oi_bar_lines
        chain = OptionChain(symbol="NIFTY", spot=24370.0,
                            timestamp=datetime.now(), source="test",
                            expiries=["x"], expiry="x", strikes=[])
        self.assertEqual(_oi_bar_lines(chain), [])

    def test_format_signal_renders_chart_when_chain_passed(self):
        from trading_bot.core.models import Signal
        sig = Signal(symbol="NIFTY", direction="BUY CALL", score=0.4,
                     confidence=0.75, strike=24350.0, expiry="x",
                     spot=24370.0, data_source="upstox")
        text = format_signal(sig, chain=self._chain())
        self.assertIn("OI (CE -> / <- PE)", text)

    def test_format_signal_ok_without_chain(self):
        from trading_bot.core.models import Signal
        sig = Signal(symbol="NIFTY", direction="NO TRADE", score=0.0,
                     confidence=0.0, spot=24370.0, data_source="upstox")
        text = format_signal(sig)
        self.assertNotIn("BAR CHART", text)


if __name__ == "__main__":
    unittest.main()
