"""Tests for the major-event news agent (core/event_news.py)."""

from __future__ import annotations

import email.utils
import unittest
from datetime import datetime, timedelta, timezone

from trading_bot import config as cfg
from trading_bot.core.event_news import EventNewsAgent, build_report

IST = timezone(timedelta(hours=5, minutes=30))


def _rss_date(hours_ago: float = 2.0) -> str:
    dt = datetime.now(timezone.utc) - timedelta(hours=hours_ago)
    return email.utils.format_datetime(dt)


def _hl(title: str, source: str = "TestWire", hours_ago: float = 2.0) -> dict:
    return {"title": title, "source": source, "date": _rss_date(hours_ago),
            "link": "https://example.com/x"}


class FakeFetcher:
    """Query-keyed headline feed: contains -> headline list."""

    def __init__(self, headlines: list[dict], fail: bool = False) -> None:
        self._all = headlines
        self._fail = fail
        self.calls: list[str] = []

    def __call__(self, query: str, max_items: int = 10) -> list[dict]:
        self.calls.append(query)
        if self._fail:
            raise RuntimeError("network down")
        # each query sees headlines whose text contains any token of the query
        toks = [t for t in query.lower().split() if len(t) > 3]
        out = []
        for h in self._all:
            t = h["title"].lower()
            if any(tok in t for tok in toks):
                out.append(h)
        return out[:max_items]


class TestEventNews(unittest.TestCase):
    def test_detects_pm_speech_and_suggests_watchlist_stocks(self):
        feed = FakeFetcher([
            _hl("PM Modi announces Rs 1 lakh crore infrastructure package today"),
            _hl("Prime Minister speech: new national highway projects approved"),
            _hl("NIFTY falls as investors book profits"),
        ])
        rep = build_report(feed, 8, 48, 2.0, 3)
        self.assertTrue(rep["ok"])
        ids = [e["id"] for e in rep["events"]]
        self.assertIn("pm_speech", ids)
        ev = next(e for e in rep["events"] if e["id"] == "pm_speech")
        self.assertIn("PM / government announcement", ev["name"])
        self.assertIn("infrastructure package", ev["summary"])
        self.assertGreaterEqual(len(ev["headlines"]), 1)
        syms = [s["symbol"] for s in rep["suggested"]]
        self.assertIn("LT", syms)
        lt = next(s for s in rep["suggested"] if s["symbol"] == "LT")
        self.assertTrue(lt["in_watchlist"])  # LT is in the default STOCK_SYMBOLS
        # market tape is read too
        self.assertIn(rep["market"]["bias"], ("BULLISH", "BEARISH", "NEUTRAL"))
        self.assertIsNotNone(rep["market"]["headline"])

    def test_detects_rbi_rate_news(self):
        feed = FakeFetcher([
            _hl("RBI MPC cuts repo rate by 25 bps — banks rally"),
            _hl("RBI keeps policy stance accommodative"),
            _hl("Sensex gains on rate-cut hopes"),
        ])
        rep = build_report(feed, 8, 48, 2.0, 3)
        ids = [e["id"] for e in rep["events"]]
        self.assertIn("rbi_policy", ids)
        syms = [s["symbol"] for s in rep["suggested"]]
        self.assertIn("HDFCBANK", syms)
        self.assertIn("ICICIBANK", syms)

    def test_quiet_feed_no_events_but_market_read(self):
        feed = FakeFetcher([
            _hl("Mid-cap stocks see steady buying"),
            _hl("Markets open flat, trading rangebound"),
        ])
        rep = build_report(feed, 8, 48, 2.0, 3)
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["events"], [])
        self.assertEqual(rep["suggested"], [])
        self.assertIsNotNone(rep["note"])
        self.assertIn(rep["market"]["bias"], ("BULLISH", "BEARISH", "NEUTRAL"))

    def test_stale_headlines_do_not_trigger_event(self):
        feed = FakeFetcher([
            _hl("PM Modi announces new scheme", hours_ago=10 * 24),
            _hl("RBI repo rate cut last month", hours_ago=20 * 24),
        ])
        rep = build_report(feed, 8, 48, 2.0, 3)
        self.assertEqual(rep["events"], [])

    def test_fetch_failure_is_best_effort(self):
        agent = EventNewsAgent(ttl=0, fetcher=FakeFetcher([], fail=True))
        rep = agent.analyze()
        self.assertFalse(rep["ok"])
        self.assertIn("unavailable", rep["note"])
        self.assertEqual(rep["events"], [])
        self.assertEqual(rep["suggested"], [])

    def test_extra_stocks_flagged_not_in_watchlist(self):
        feed = FakeFetcher([
            _hl("PM Modi announces defence procurement boost today"),
        ])
        rep = build_report(feed, 8, 48, 2.0, 3)
        syms = [s["symbol"] for s in rep["suggested"]]
        self.assertIn("HAL", syms)
        hal = next(s for s in rep["suggested"] if s["symbol"] == "HAL")
        self.assertFalse(hal["in_watchlist"])  # HAL is not in the default list

    def test_agent_caches_report(self):
        feed = FakeFetcher([_hl("PM Modi speech: new policy today")])
        agent = EventNewsAgent(ttl=600, fetcher=feed)
        r1 = agent.analyze()
        r2 = agent.analyze()
        self.assertEqual(r1["events"], r2["events"])
        # second call served from cache -> fewer fetcher calls
        n1 = len(feed.calls)
        r3 = agent.analyze()
        self.assertEqual(len(feed.calls), n1)
        self.assertEqual(r3["events"], r1["events"])


if __name__ == "__main__":
    unittest.main()
