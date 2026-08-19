"""Tests for the global-markets agent (US/global tape -> NIFTY dashboard)."""

from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone

from trading_bot.core.global_markets import GlobalMarketsAgent, build_dashboard

IST = timezone(timedelta(hours=5, minutes=30))


def _quote(price, prev, week_ago=None, session="2026-08-14"):
    return {
        "symbol": "T",
        "name": "T",
        "price": price,
        "prev_close": prev,
        "week_ago": week_ago if week_ago is not None else prev,
        "day_chg_pct": (price / prev - 1.0) * 100 if prev else None,
        "week_chg_pct": (price / (week_ago or prev) - 1.0) * 100,
        "session": session,
    }


class FakeFetcher:
    """Maps a Yahoo symbol to a synthetic quote; unknown symbols raise."""

    def __init__(self, quotes: dict) -> None:
        self.quotes = quotes
        self.calls = []

    def __call__(self, symbol: str) -> dict:
        self.calls.append(symbol)
        if symbol not in self.quotes:
            raise ConnectionError(f"no feed for {symbol}")
        return self.quotes[symbol]


class GlobalMarketsTest(unittest.TestCase):
    def _base(self) -> dict:
        """A calm global tape: everything mildly positive."""
        return {
            "^GSPC": _quote(7800, 7760, 7700),    # +0.5% day, +1.3% week
            "^IXIC": _quote(26700, 26600, 26400),  # +0.4% day
            "INR=X": _quote(95.40, 95.40, 95.50),  # stable, below danger zone
            "BZ=F": _quote(84.0, 84.0, 84.0),      # stable, below $85
            "^TNX": _quote(4.50, 4.50, 4.50),      # mid-range yield
        }

    def test_full_dashboard_structure(self):
        f = FakeFetcher(self._base())
        out = build_dashboard(f, fetched_at="2026-08-16T10:00:00+05:30")
        self.assertTrue(out["ok"])
        self.assertEqual(len(out["rows"]), 5)  # the five global indicators only
        self.assertEqual([r["key"] for r in out["rows"]],
                         ["sp500", "nasdaq", "usd_inr", "brent", "us10y"])
        self.assertEqual(out["fetched_at"], "2026-08-16T10:00:00+05:30")
        # every row carries the classification fields the UI needs
        for r in out["rows"]:
            self.assertIn(r["bias"], ("🟢", "🟡", "🔴"))
            self.assertTrue(r["impact"])
            self.assertTrue(r["why"])
            # US rows always show which session the close belongs to (always
            # the previous day's session for US markets during IST hours)
            self.assertEqual(r["session"], "2026-08-14")
        # the note makes the 'previous day' relationship explicit
        self.assertIn("previous day's session", out["note"])

    def test_feed_failure_degrades_gracefully(self):
        q = self._base()
        del q["^TNX"]  # this feed dies
        f = FakeFetcher(q)
        out = build_dashboard(f)
        self.assertTrue(out["ok"])
        tnx = next(r for r in out["rows"] if r["key"] == "us10y")
        self.assertEqual(tnx["bias"], "🟡")
        self.assertIn("feed unavailable", tnx["impact"])
        self.assertIn("feeds down", out["note"])

    def test_bearish_tape_gives_cautious_verdict(self):
        # S&P down, USD/INR above the danger zone, crude elevated, yields high
        quotes = {
            "^GSPC": _quote(7700, 7780, 7850),     # -1.0% day, -1.9% week
            "^IXIC": _quote(26000, 26500, 27000),  # -1.9% day
            "INR=X": _quote(95.60, 95.40, 95.10),  # above 95.50 and rising
            "BZ=F": _quote(88.5, 86.0, 83.5),      # above $85, +6% week
            "^TNX": _quote(4.75, 4.70, 4.60),      # above 4.70
        }
        out = build_dashboard(FakeFetcher(quotes))
        self.assertEqual(out["verdict"]["bias"], "🔴")
        self.assertEqual(out["verdict"]["label"], "Cautious")
        # the verdict is a plain-English bottom line for NIFTY
        self.assertIn("Bottom line for NIFTY", out["verdict"]["summary"])
        by_key = {r["key"]: r["bias"] for r in out["rows"]}
        self.assertEqual(by_key["sp500"], "🔴")
        self.assertEqual(by_key["usd_inr"], "🔴")
        self.assertEqual(by_key["brent"], "🔴")
        self.assertEqual(by_key["us10y"], "🔴")
        self.assertNotIn("nifty", by_key)  # NIFTY row was removed
        # the crude->rupee->FII chain is LIVE here (rupee above the danger
        # zone AND rising), so the narrative says so explicitly
        chain = " ".join(out["chain"])
        self.assertIn("chain is LIVE", chain)
        self.assertIn("FII selling pressure", chain)

    def test_bullish_tape_gives_bullish_verdict(self):
        quotes = {
            "^GSPC": _quote(7900, 7800, 7700),     # +1.3% day
            "^IXIC": _quote(27500, 26700, 26000),  # +3.0% day
            "INR=X": _quote(95.20, 95.40, 95.60),  # rupee strengthening
            "BZ=F": _quote(82.0, 83.0, 85.0),      # crude falling
            "^TNX": _quote(4.25, 4.30, 4.40),      # yields supportive
        }
        out = build_dashboard(FakeFetcher(quotes))
        self.assertEqual(out["verdict"]["bias"], "🟢")
        chain = " ".join(out["chain"]).lower()
        self.assertIn("us futures", chain)      # positive opening-bias line
        self.assertIn("rupee is strengthening", chain)

    def test_chain_armed_not_fired_when_rupee_flat(self):
        # user's exact today-case: crude is up but the rupee has NOT moved —
        # the chain must not claim the rupee is already falling
        quotes = {
            "^GSPC": _quote(7800, 7760, 7700),
            "^IXIC": _quote(26700, 26600, 26400),
            "INR=X": _quote(95.42, 95.40, 95.50),  # flat, below 95.50
            "BZ=F": _quote(88.52, 87.0, 83.5),     # elevated crude
            "^TNX": _quote(4.50, 4.50, 4.50),
        }
        out = build_dashboard(FakeFetcher(quotes))
        chain = " ".join(out["chain"])
        self.assertIn("has NOT triggered yet", chain)
        self.assertNotIn("chain is LIVE", chain)
        # and the impact column must NOT claim the rupee is falling
        fx = next(r for r in out["rows"] if r["key"] == "usd_inr")
        self.assertIn("steady", fx["impact"])

    def test_us_equity_weekly_trend_nuance(self):
        # user's Monday case: S&P fell Friday but weekly trend is positive
        quotes = self._base()
        # -0.6% Friday, +1.1% week -> user's Monday case: fell but trend positive
        quotes["^GSPC"] = _quote(7785.76, 7832.6, 7700)
        out = build_dashboard(FakeFetcher(quotes))
        sp = next(r for r in out["rows"] if r["key"] == "sp500")
        self.assertEqual(sp["bias"], "🟡")
        self.assertIn("weekly trend is still positive", sp["impact"])

    def test_no_nifty_row(self):
        """The dashboard is the EXTERNAL tape only — NIFTY is everywhere else
        in the app, so a NIFTY row is never emitted."""
        out = build_dashboard(FakeFetcher(self._base()))
        self.assertEqual([r["key"] for r in out["rows"]], _KEYS)

    def test_agent_caches(self):
        f = FakeFetcher(self._base())
        agent = GlobalMarketsAgent(ttl=300, fetcher=f)
        a = agent.analyze()
        b = agent.analyze()
        self.assertEqual(a, b)
        self.assertEqual(len(f.calls), 5)  # fetched once, then cached


_KEYS = ["sp500", "nasdaq", "usd_inr", "brent", "us10y"]


if __name__ == "__main__":
    unittest.main()
