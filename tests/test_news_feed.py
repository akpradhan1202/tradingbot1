"""Tests for the market-news scanner (core/news_feed.py)."""
import unittest
from datetime import datetime, timedelta, timezone

from trading_bot.core.news_feed import (NewsAgent, aggregate_stock_news,
                                        analyze_stock, score_headline)

TERMS = ["reliance", "industries"]


def _h(title, source="Economic Times", hours_ago=1.0):
    dt = datetime.now(timezone.utc) - timedelta(hours=hours_ago)
    date = dt.strftime("%a, %d %b %Y %H:%M:%S GMT")
    return {"title": title, "source": source, "date": date,
            "link": "https://example.com/x"}


class NewsFeedTests(unittest.TestCase):
    def test_positive_headline_scores_up(self):
        r = score_headline(
            "Reliance Industries shares surge 5% after record quarterly profit",
            "RELIANCE", TERMS)
        self.assertTrue(r["relevant"])
        self.assertEqual(r["score"], 1.0)
        self.assertEqual(r["sentiment"], "positive")

    def test_negative_headline_scores_down(self):
        r = score_headline(
            "Reliance Industries falls after SEBI probe, shares slump",
            "RELIANCE", TERMS)
        self.assertTrue(r["relevant"])
        self.assertEqual(r["score"], -1.0)
        self.assertEqual(r["sentiment"], "negative")
        self.assertEqual(r["catalyst"], "governance risk")

    def test_irrelevant_headline_is_skipped(self):
        r = score_headline("Monsoon rains hit Kerala coast", "RELIANCE", TERMS)
        self.assertFalse(r["relevant"])

    def test_catalyst_detection(self):
        r = score_headline("TCS bags Rs 10,000 crore order from UK bank",
                           "TCS", ["tata", "consultancy", "services"])
        self.assertEqual(r["catalyst"], "order/contract")
        r2 = score_headline("Infosys raises FY27 growth guidance",
                            "INFY", ["infosys"])
        self.assertEqual(r2["catalyst"], "guidance")

    def test_negation_flips_sentiment(self):
        r = score_headline("Reliance Industries shares do not fall, gain 2%",
                           "RELIANCE", TERMS)
        self.assertGreaterEqual(r["score"], 0.0)

    def test_aggregate_bullish(self):
        out = analyze_stock("RELIANCE", [
            _h("Reliance Industries shares surge on record profit"),
            _h("Reliance bags big order win, target raised"),
            _h("Reliance Industries gains after upgrade to buy"),
        ], TERMS)
        self.assertTrue(out["available"])
        self.assertEqual(out["bias"], "BULLISH")
        self.assertGreater(out["move_score"], 50)
        self.assertIn("order/contract", out["catalysts"])

    def test_aggregate_bearish(self):
        out = analyze_stock("INFY", [
            _h("Infosys shares slump after missing estimates"),
            _h("Infosys downgraded, target cut"),
            _h("Infosys warns of weak demand"),
        ], ["infosys"])
        self.assertEqual(out["bias"], "BEARISH")
        self.assertLess(out["sentiment"], 0)

    def test_no_relevant_news(self):
        out = analyze_stock("YESBANK", [
            _h("Monsoon rains hit Kerala coast"),
            _h("Cricket World Cup final preview"),
        ], ["yes", "bank"])
        self.assertFalse(out["available"])
        self.assertEqual(out["bias"], "NEUTRAL")
        self.assertEqual(out["count"], 0)

    def test_news_agent_caches_and_survives_errors(self):
        calls = {"n": 0}

        def fetcher(query, max_items):
            calls["n"] += 1
            return [_h("Yes Bank shares surge on fundraise approval")]

        agent = NewsAgent(ttl=600, fetcher=fetcher)
        a1 = agent.analyze("YESBANK")
        a2 = agent.analyze("YESBANK")
        self.assertEqual(calls["n"], 1)          # second call served from cache
        self.assertEqual(a1["bias"], a2["bias"])
        self.assertEqual(a1["bias"], "BULLISH")

        def bad_fetcher(query, max_items):
            raise ConnectionError("network down")

        agent2 = NewsAgent(ttl=600, fetcher=bad_fetcher)
        out = agent2.analyze("RELIANCE")
        self.assertFalse(out["available"])
        self.assertIn("unavailable", out["note"])


class AggregateNewsTests(unittest.TestCase):
    def test_combines_stocks_into_one_feed(self):
        stocks = [
            {"symbol": "RELIANCE", "bias": "BULLISH", "headlines": [
                _h("Reliance shares surge on record profit", "Hindustan Times"),
                _h("Reliance bags big order", "Mint"),
            ]},
            {"symbol": "INFY", "bias": "BEARISH", "headlines": [
                _h("Infosys shares slump after guidance cut", "Business Standard"),
            ]},
        ]
        agg = aggregate_stock_news(stocks)
        self.assertEqual(len(agg["feed"]), 3)
        self.assertEqual(agg["distinct_sources"], 3)
        self.assertIn("Hindustan Times", agg["source_list"])
        self.assertIn("Mint", agg["source_list"])
        self.assertIn("Business Standard", agg["source_list"])
        self.assertEqual(agg["total_headlines"], 3)
        # each story keeps the stock + its news bias
        by_sym = {h["symbol"] for h in agg["feed"]}
        self.assertEqual(by_sym, {"RELIANCE", "INFY"})
        infy = next(h for h in agg["feed"] if h["symbol"] == "INFY")
        self.assertEqual(infy["bias"], "BEARISH")

    def test_dedupes_duplicate_headlines(self):
        stocks = [
            {"symbol": "TCS", "bias": "NEUTRAL", "headlines": [
                _h("TCS wins big bank contract", "ET")]},
            {"symbol": "INFY", "bias": "NEUTRAL", "headlines": [
                _h("TCS wins big bank contract", "ET")]},
        ]
        agg = aggregate_stock_news(stocks)
        self.assertEqual(len(agg["feed"]), 1)
        self.assertEqual(agg["distinct_sources"], 1)

    def test_feed_sorted_newest_first(self):
        stocks = [{"symbol": "LT", "bias": "NEUTRAL", "headlines": [
            _h("LT old story", hours_ago=20.0),
            _h("LT breaking news", hours_ago=0.1),
        ]}]
        agg = aggregate_stock_news(stocks)
        self.assertEqual(agg["feed"][0]["title"], "LT breaking news")
        self.assertEqual(agg["feed"][1]["title"], "LT old story")

    def test_source_frequency_order(self):
        stocks = [{"symbol": "SBIN", "bias": "NEUTRAL", "headlines": [
            _h("SBIN a", "Mint"), _h("SBIN b", "Mint"),
            _h("SBIN c", "ET"),
        ]}]
        agg = aggregate_stock_news(stocks)
        self.assertEqual(agg["source_list"][0], "Mint")


if __name__ == "__main__":
    unittest.main()
