"""Tests for the DeepSeek layer — no live API calls (urlopen is mocked)."""

from __future__ import annotations

import json
import unittest
from unittest import mock

from trading_bot import config as cfg
from trading_bot.agents.llm_chain_analyzer import LlmOptionChainAnalyzer
from trading_bot.agents.option_chain_analyzer import OptionChainAnalyzer
from trading_bot.core.deepseek_client import (
    DeepSeekClient, build_chain_digest, parse_llm_verdict,
)
from trading_bot.core.models import MarketContext
from trading_bot.tests.fixtures import FixtureProvider

VERDICT = {
    "score": 0.65,
    "confidence": 0.8,
    "bias": "bullish",
    "summary": "Put wall under spot with cheap IV; decent upside room.",
    "flags": ["straddle build-up at ATM"],
}


class TestParseVerdict(unittest.TestCase):
    def test_clean_json(self):
        v = parse_llm_verdict(json.dumps(VERDICT))
        self.assertEqual(v["score"], 0.65)
        self.assertEqual(v["bias"], "bullish")
        self.assertEqual(v["flags"], ["straddle build-up at ATM"])

    def test_fenced_json(self):
        v = parse_llm_verdict("```json\n" + json.dumps(VERDICT) + "\n```")
        self.assertEqual(v["score"], 0.65)

    def test_prose_before_json(self):
        v = parse_llm_verdict("Here is my analysis:\n" + json.dumps(VERDICT))
        self.assertEqual(v["summary"], VERDICT["summary"])

    def test_missing_keys_default(self):
        v = parse_llm_verdict('{"score": "oops"}')
        self.assertEqual(v["score"], 0.0)          # invalid -> default
        self.assertEqual(v["bias"], "neutral")
        self.assertEqual(v["confidence"], 0.5)

    def test_score_clamped(self):
        v = parse_llm_verdict(json.dumps({**VERDICT, "score": 5.0}))
        self.assertEqual(v["score"], 1.0)
        v = parse_llm_verdict(json.dumps({**VERDICT, "score": -9.0}))
        self.assertEqual(v["score"], -1.0)

    def test_bad_bias_normalised(self):
        v = parse_llm_verdict(json.dumps({**VERDICT, "bias": "Super Bullish!"}))
        self.assertEqual(v["bias"], "neutral")


class TestDigest(unittest.TestCase):
    def test_contains_key_metrics(self):
        p = FixtureProvider(scenario="bullish")
        chain = p.fetch_option_chain("NIFTY")
        base = OptionChainAnalyzer().run(MarketContext(
            symbol="NIFTY", spot=chain.spot, chain=chain,
            candles=p.fetch_candles("NIFTY")))
        digest = build_chain_digest(chain, base.details)
        self.assertIn("NIFTY", digest)
        self.assertIn("PCR", digest)
        self.assertIn("max pain", digest)
        self.assertIn("Put wall", digest)
        self.assertIn("Top strikes", digest)


class TestClient(unittest.TestCase):
    def test_unavailable_without_key(self):
        c = DeepSeekClient(api_key="")
        self.assertFalse(c.available)
        with self.assertRaises(Exception):
            c.chat("s", "u")

    def test_chat_parses_response(self):
        class FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return json.dumps({
                    "choices": [{"message": {"content": json.dumps(VERDICT)}}]
                }).encode()

        c = DeepSeekClient(api_key="sk-test")
        with mock.patch("urllib.request.urlopen", return_value=FakeResp()) as m:
            verdict = c.analyze_chain("some digest")
        m.assert_called_once()
        self.assertEqual(verdict["score"], 0.65)


class TestLlmAgent(unittest.TestCase):
    def setUp(self):
        self._old_key = cfg.DEEPSEEK_API_KEY
        self.provider = FixtureProvider(scenario="bullish")

    def tearDown(self):
        cfg.DEEPSEEK_API_KEY = self._old_key

    def _ctx(self):
        chain = self.provider.fetch_option_chain("NIFTY")
        return MarketContext(symbol="NIFTY", spot=chain.spot, chain=chain,
                             candles=self.provider.fetch_candles("NIFTY"))

    def test_falls_back_without_key(self):
        cfg.DEEPSEEK_API_KEY = ""
        report = LlmOptionChainAnalyzer().run(self._ctx())
        self.assertTrue(report.data_ok)
        self.assertFalse(report.details.get("llm"))
        self.assertIn("no DEEPSEEK_API_KEY", report.details.get("llm_reason", ""))

    def test_falls_back_on_llm_error(self):
        cfg.DEEPSEEK_API_KEY = "sk-test"
        with mock.patch("urllib.request.urlopen", side_effect=RuntimeError("boom")):
            report = LlmOptionChainAnalyzer().run(self._ctx())
        self.assertTrue(report.data_ok)
        self.assertFalse(report.details.get("llm"))
        self.assertIn("boom", report.details.get("llm_reason", ""))

    def test_uses_llm_verdict(self):
        cfg.DEEPSEEK_API_KEY = "sk-test"

        class FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return json.dumps({
                    "choices": [{"message": {"content": json.dumps(VERDICT)}}]
                }).encode()

        with mock.patch("urllib.request.urlopen", return_value=FakeResp()):
            report = LlmOptionChainAnalyzer().run(self._ctx())
        self.assertTrue(report.details.get("llm"))
        self.assertEqual(report.score, 0.65)
        self.assertEqual(report.bias, "bullish")
        self.assertEqual(report.details["deterministic_score"],
                         OptionChainAnalyzer().run(self._ctx()).score)

    def test_engine_auto_enables_with_key(self):
        from trading_bot.engine.signal_engine import SignalEngine
        cfg.DEEPSEEK_API_KEY = "sk-test"
        engine = SignalEngine(provider=FixtureProvider("bullish"))
        self.assertTrue(engine.llm_enabled)
        cfg.DEEPSEEK_API_KEY = ""
        engine2 = SignalEngine(provider=FixtureProvider("bullish"))
        self.assertFalse(engine2.llm_enabled)


if __name__ == "__main__":
    unittest.main()
