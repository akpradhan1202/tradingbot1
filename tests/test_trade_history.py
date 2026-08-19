"""Tests for the deduplicated trade-history summarizer."""

import unittest

from trading_bot.core.trade_history import summarize_trades


def _entry(ts, symbol="SENSEX", direction="BUY PUT", strike=77500.0,
           target=77400.0, stop=77900.0, spot=77507.0, confidence=0.635,
           outcome=None, direction_win=None, resolved_at=None, source="live"):
    return {"ts": ts, "symbol": symbol, "direction": direction,
            "strike": strike, "target": target, "stop": stop, "spot": spot,
            "confidence": confidence, "outcome": outcome,
            "direction_win": direction_win, "resolved_at": resolved_at,
            "expiry": "2026-08-20", "source": source}


class SummarizeTradesTest(unittest.TestCase):
    def test_collapses_repeated_identical_trades(self):
        # 6 refreshes of the same trade -> exactly ONE row, refreshes=6
        entries = [
            _entry("2026-08-17T10:52:43", outcome="win", direction_win=True,
                   resolved_at="2026-08-17T10:54:38"),
            _entry("2026-08-17T10:53:30", outcome="loss", direction_win=False,
                   resolved_at="2026-08-17T10:55:00"),
            _entry("2026-08-17T10:54:23"),
            _entry("2026-08-17T10:54:38"),
            _entry("2026-08-17T10:54:53"),
            _entry("2026-08-17T10:56:08"),
        ]
        rows = summarize_trades(entries)
        self.assertEqual(len(rows), 1)
        r = rows[0]
        self.assertEqual(r["refreshes"], 6)
        self.assertEqual(r["entered_at"], "2026-08-17T10:52:43")
        self.assertEqual(r["symbol"], "SENSEX")
        self.assertEqual(r["direction"], "BUY PUT")
        self.assertEqual(r["strike"], 77500.0)
        # latest resolved outcome wins
        self.assertEqual(r["outcome"], "loss")
        self.assertFalse(r["direction_win"])
        self.assertEqual(r["status"], "loss")

    def test_different_target_is_a_different_trade(self):
        entries = [
            _entry("2026-08-17T10:52:43", target=76500.0, stop=77900.0,
                   outcome="win", resolved_at="2026-08-17T10:54:00"),
            _entry("2026-08-17T10:53:30", target=77400.0, stop=77900.0),
        ]
        rows = summarize_trades(entries)
        self.assertEqual(len(rows), 2)
        targets = sorted(r["target"] for r in rows)
        self.assertEqual(targets, [76500.0, 77400.0])

    def test_open_trade_has_open_status(self):
        rows = summarize_trades([_entry("2026-08-17T10:56:30")])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["status"], "open")
        self.assertIsNone(rows[0]["outcome"])

    def test_newest_first_ordering(self):
        entries = [
            _entry("2026-08-16T10:00:00", symbol="NIFTY", strike=24400.0),
            _entry("2026-08-17T10:00:00", symbol="NIFTY", strike=24300.0),
            _entry("2026-08-15T10:00:00", symbol="NIFTY", strike=24500.0),
        ]
        rows = summarize_trades(entries)
        self.assertEqual([r["entered_at"] for r in rows],
                         ["2026-08-17T10:00:00", "2026-08-16T10:00:00",
                          "2026-08-15T10:00:00"])

    def test_max_rows_and_skips_non_trades(self):
        entries = [_entry(f"2026-08-17T10:{i:02d}:00", strike=77000.0 + i)
                   for i in range(70)]
        entries.append({"ts": "2026-08-17T10:59:00", "symbol": "NIFTY",
                        "direction": "NO TRADE", "strike": None})
        rows = summarize_trades(entries, max_rows=60)
        self.assertEqual(len(rows), 60)
        self.assertNotIn("NO TRADE", [r["direction"] for r in rows])

    def test_expired_status(self):
        rows = summarize_trades([_entry("2026-08-17T10:00:00", outcome="expired",
                                        resolved_at="2026-08-18T09:00:00")])
        self.assertEqual(rows[0]["status"], "expired")

    def test_live_and_training_trades_never_mix(self):
        live = _entry("2026-08-17T10:46:00", symbol="SENSEX")
        training = {"ts": "2026-08-16T15:00:00", "symbol": "NIFTY",
                    "direction": "BUY CALL", "score": 0.3, "confidence": 0.6,
                    "spot": 24400.0, "strike": 24400.0, "expiry": "2026-08-20",
                    "target": 24450.0, "stop": 24350.0, "agents": {},
                    "chain_used": True, "evaluated": True, "outcome": "win",
                    "direction_win": True, "resolved_at": "2026-08-16"}
        both = summarize_trades([live, training])
        self.assertEqual(len(both), 2)
        only_live = summarize_trades([live, training], source="live")
        self.assertEqual(len(only_live), 1)
        self.assertEqual(only_live[0]["symbol"], "SENSEX")
        self.assertEqual(only_live[0]["source"], "live")
        only_train = summarize_trades([live, training], source="backfill")
        self.assertEqual(len(only_train), 1)
        self.assertEqual(only_train[0]["symbol"], "NIFTY")
        self.assertEqual(only_train[0]["source"], "backfill")

    def test_explicit_source_wins_over_inference(self):
        # an explicit source marker overrides the T15:00:00 heuristic
        live_looking = _entry("2026-08-17T15:00:00", source="live")
        rows = summarize_trades([live_looking], source="live")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["source"], "live")


if __name__ == "__main__":
    unittest.main()
