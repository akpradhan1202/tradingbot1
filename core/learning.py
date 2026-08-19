"""Self-learning prediction journal.

The bot cannot retrain a remote LLM, but it *can* learn from its own track
record. Every directional signal is written to a JSON journal; on later runs
each entry is re-evaluated against the candles that followed it:

  * outcome  - did spot hit the plan's target before its stop? ("win"/"loss")
  * direction_win - did the market move the way the score pointed? (bool)

From the resolved history the journal produces two pieces of feedback that
the signal engine applies on the next signal:

  * learned_weights()      - re-weighted agent blend (agents that called the
                             direction right get more say, losers get less).
  * calibration(conf)      - the realized win rate for the 10%-confidence
                             bucket, so the engine can pull over-confident
                             scores down (and under-confident ones up).

The journal never makes a network call and is safe to disable (LEARNING_FILE
empty -> everything is a no-op). Standard library only; JSON file storage.
"""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime
from typing import Optional

from trading_bot import config as cfg


class PredictionJournal:
    def __init__(self, path: str | None = None) -> None:
        # None -> default file; "" -> explicitly disabled; else the given path
        self.path = cfg.LEARNING_FILE if path is None else path
        self._entries: list[dict] = []
        self._lock = threading.RLock()  # reentrant: stats() nests lock calls
        if self.path:
            self._load()

    # ------------------------------------------------------------- storage --
    def _load(self) -> None:
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self._entries = data if isinstance(data, list) else []
        except (OSError, ValueError):
            self._entries = []

    def _save(self) -> None:
        if not self.path:
            return
        try:
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self._entries, f, indent=1, default=str)
            os.replace(tmp, self.path)
        except OSError:
            pass  # learning is best-effort; never break the signal

    # ------------------------------------------------------------- record --
    def record(self, symbol: str, sig, ts: str | None = None) -> None:
        """Append a directional signal from a Signal-like object."""
        if sig.direction not in ("BUY CALL", "BUY PUT"):
            return
        plan = getattr(sig, "trade_plan", None) or {}
        self.record_prediction(
            symbol=symbol, direction=sig.direction, score=sig.score,
            confidence=sig.confidence, strike=sig.strike, spot=sig.spot,
            expiry=sig.expiry,
            target=(plan.get("levels") or {}).get("target_strike"),
            stop=(plan.get("levels") or {}).get("stop_strike"),
            agents={r.agent: r.score for r in sig.agents
                    if r.agent in cfg.AGENT_WEIGHTS},
            ts=ts)

    def record_prediction(self, symbol: str, direction: str, score: float,
                          confidence: float, strike=None, spot=None,
                          expiry=None, target=None, stop=None,
                          agents: dict | None = None,
                          ts: str | None = None) -> None:
        """Low-level record; the engine uses this so even confidence-withheld
        (would-be) trades are logged and can be learned from."""
        if not self.path or direction not in ("BUY CALL", "BUY PUT"):
            return
        entry = {
            "ts": ts or datetime.now().isoformat(timespec="seconds"),
            "symbol": symbol,
            "direction": direction,
            "score": score,
            "confidence": confidence,
            "spot": spot,
            "strike": strike,
            "expiry": expiry,
            "target": target,
            "stop": stop,
            "agents": agents or {},
            "evaluated": False,
            "outcome": None,          # "win" | "loss" | "expired"
            "direction_win": None,    # bool
            "resolved_at": None,
            "source": "live",        # "live" vs "backfill" (self-test training)
        }
        with self._lock:
            self._entries.append(entry)
            self._save()

    def entries(self) -> list[dict]:
        """A copy of every journal entry (newest first), for the trade history."""
        with self._lock:
            return list(reversed(self._entries))

    @staticmethod
    def source_of(e: dict) -> str:
        """Return "live" or "backfill" for a journal entry.

        Entries recorded by the engine are "live". The self-test walk-forward
        bulk-inserts "backfill" entries (marked ``source``, or inferred from
        their markers: a ``chain_used`` key or a synthetic T15:00:00
        timestamp)."""
        s = e.get("source")
        if s in ("live", "backfill"):
            return s
        ts = str(e.get("ts") or "")
        if "chain_used" in e or ts.endswith("T15:00:00"):
            return "backfill"
        return "live"

    def backfill(self, entries: list[dict]) -> int:
        """Bulk-insert already-resolved prediction entries (from the walk-
        forward self-test). They count immediately toward learned weights and
        confidence calibration. Re-running the self-test must not duplicate
        predictions, so entries matching an existing (ts, direction, strike)
        are skipped."""
        if not self.path or not entries:
            return 0
        added = 0
        with self._lock:
            existing = {(e.get("ts"), e.get("direction"), e.get("strike"))
                        for e in self._entries}
            for e in entries:
                key = (e.get("ts"), e.get("direction"), e.get("strike"))
                if key in existing:
                    continue
                e = dict(e)
                e.setdefault("source", "backfill")
                self._entries.append(e)
                existing.add(key)
                added += 1
            if added:
                self._save()
        return added

    # ----------------------------------------------------------- evaluate --
    def evaluate(self, candles: list) -> int:
        """Score every unevaluated entry against `candles` (which include the
        days after the entry was recorded). Returns how many were resolved."""
        if not candles:
            return 0
        dates = sorted({c.date for c in candles})
        latest = dates[-1] if dates else ""
        resolved = 0
        with self._lock:
            for e in self._entries:
                if e.get("evaluated"):
                    continue
                if not self._resolve(e, candles, dates, latest):
                    continue
                e["evaluated"] = True
                e["resolved_at"] = datetime.now().isoformat(timespec="seconds")
                resolved += 1
            if resolved:
                self._save()
        return resolved

    def _resolve(self, e: dict, candles: list, dates: list, latest: str) -> bool:
        entry_date = str(e.get("ts", ""))[:10]
        expiry = str(e.get("expiry") or "")
        # entry itself is still today's candle -> no future data yet
        if entry_date >= latest:
            return False
        future = [c for c in candles if c.date > entry_date]
        if not future:
            return False

        # 1) target / stop outcome (needs an active plan with levels)
        target, stop = e.get("target"), e.get("stop")
        outcome = None
        if target and stop:
            if e["direction"] == "BUY CALL":
                for c in future:
                    if c.high >= target:
                        outcome = "win"
                        break
                    if c.low <= stop:
                        outcome = "loss"
                        break
            else:
                for c in future:
                    if c.low <= target:
                        outcome = "win"
                        break
                    if c.high >= stop:
                        outcome = "loss"
                        break
        if outcome is None:
            # not hit yet: resolved only once the expiry has passed
            if expiry and expiry < latest:
                outcome = "expired"
            else:
                return False  # still open - wait for more data
        e["outcome"] = outcome

        # 2) directional outcome: which way the market went from entry spot
        spot = e.get("spot")
        if spot:
            move = future[-1].close - spot
            if abs(move) < 1e-9:
                e["direction_win"] = None
            else:
                e["direction_win"] = (move > 0) == (e["score"] > 0)
        return True

    # -------------------------------------------------------------- stats --
    def stats(self) -> dict:
        with self._lock:
            total = len(self._entries)
            resolved = [e for e in self._entries if e.get("evaluated")]
            outcomes = [e for e in resolved if e.get("outcome") in ("win", "loss")]
            wins = sum(1 for e in outcomes if e["outcome"] == "win")
            dir_ev = [e for e in resolved if e.get("direction_win") is not None]
            dir_wins = sum(1 for e in dir_ev if e["direction_win"])
            agent_rates: dict[str, dict] = {}
            for e in dir_ev:
                for agent, sc in (e.get("agents") or {}).items():
                    if abs(sc) < 0.1:
                        continue
                    d = agent_rates.setdefault(agent, {"n": 0, "wins": 0})
                    d["n"] += 1
                    if self._agent_right(e, sc):
                        d["wins"] += 1
            return {
                "enabled": bool(self.path),
                "total": total,
                "resolved": len(resolved),
                "outcome_win_rate": round(wins / len(outcomes), 3) if outcomes else None,
                "outcomes": {"win": wins, "loss": len(outcomes) - wins,
                             "expired": sum(1 for e in resolved
                                            if e.get("outcome") == "expired")},
                "direction_win_rate": round(dir_wins / len(dir_ev), 3) if dir_ev else None,
                "direction_evaluated": len(dir_ev),
                "by_direction": self._by_direction(),
                "agents": {a: {"n": d["n"], "wins": d["wins"],
                               "rate": round(d["wins"] / d["n"], 3)}
                           for a, d in agent_rates.items()},
                "weights_active": self.learned_weights() is not None,
                "calibration_active": self._calibration_samples() >= cfg.LEARNING_MIN_BIN_SAMPLES,
                "recent": [self._public(e) for e in
                           sorted(self._entries, key=lambda e: e.get("ts", ""),
                                  reverse=True)[:10]],
            }

    def _by_direction(self) -> dict:
        """Per-side (BUY CALL / BUY PUT) learning breakdown so both directions
        are trained, calibrated and visible independently."""
        out: dict[str, dict] = {}
        for d in ("BUY CALL", "BUY PUT"):
            ents = [e for e in self._entries if e.get("direction") == d]
            res = [e for e in ents if e.get("evaluated")]
            outs = [e for e in res if e.get("outcome") in ("win", "loss")]
            wins = sum(1 for e in outs if e["outcome"] == "win")
            dev = [e for e in res if e.get("direction_win") is not None]
            dwins = sum(1 for e in dev if e["direction_win"])
            out[d] = {
                "total": len(ents),
                "resolved": len(res),
                "outcomes": {"win": wins, "loss": len(outs) - wins,
                              "expired": sum(1 for e in res
                                             if e.get("outcome") == "expired")},
                "outcome_win_rate": round(wins / len(outs), 3) if outs else None,
                "direction_evaluated": len(dev),
                "direction_win_rate": round(dwins / len(dev), 3) if dev else None,
                "weights_active": self.learned_weights(d) is not None,
                "calibration_active": (self._calibration_samples(d)
                                        >= cfg.LEARNING_MIN_BIN_SAMPLES),
            }
        return out

    def _public(self, e: dict) -> dict:
        return {k: e.get(k) for k in
                ("ts", "symbol", "direction", "score", "confidence", "spot",
                 "strike", "target", "stop", "outcome", "direction_win")}

    # ------------------------------------------------------- learned model --
    def learned_weights(self, direction: str | None = None) -> Optional[dict]:
        """Re-weighted agent blend from directional outcomes, or None until
        enough entries are resolved.

        ``direction`` filters the track record to one side ("BUY CALL" /
        "BUY PUT"): calls and puts are different trades, so an agent that
        reads uptrends well should not be rewarded (or punished) for the
        other side's outcomes. None keeps the combined view (backward
        compatible). Per-direction blends need LEARNING_MIN_DIR_SAMPLES
        resolved entries; the combined blend needs LEARNING_MIN_SAMPLES."""
        with self._lock:
            ev = [e for e in self._entries
                  if e.get("direction_win") is not None
                  and (direction is None or e.get("direction") == direction)]
            min_n = (cfg.LEARNING_MIN_DIR_SAMPLES if direction is not None
                     else cfg.LEARNING_MIN_SAMPLES)
            if len(ev) < min_n:
                return None
            counts: dict[str, list[int]] = {}
            for e in ev:
                for agent, sc in (e.get("agents") or {}).items():
                    if abs(sc) < 0.1:
                        continue
                    c = counts.setdefault(agent, [0, 0])
                    c[1] += 1
                    if self._agent_right(e, sc):
                        c[0] += 1
            out: dict[str, float] = {}
            for agent, (w, n) in counts.items():
                rate = w / n
                base = cfg.AGENT_WEIGHTS.get(agent, 0.0)
                out[agent] = base * (0.5 + rate)  # 0.5x..1.5x of the default
            if not out:
                return None
            total = sum(out.values())
            return {k: round(v / total, 4) for k, v in out.items()} if total > 0 else None

    @staticmethod
    def _agent_right(e: dict, sc: float) -> bool:
        """Whether an agent score was right for an entry. The agent scores in
        a journal entry are directional (positive = bullish, negative =
        bearish), so for a BUY PUT the correct call is a NEGATIVE score
        (market down) and the sign test inverts vs BUY CALL. Scoring both
        sides with the call formula counted put outcomes backwards and made
        the learned blend effectively call-only."""
        if e.get("direction") == "BUY PUT":
            return (sc > 0) != bool(e.get("direction_win"))
        return (sc > 0) == bool(e.get("direction_win"))

    def _calibration_samples(self, direction: str | None = None) -> int:
        return sum(1 for e in self._entries
                   if e.get("outcome") in ("win", "loss")
                   and (direction is None or e.get("direction") == direction))

    def calibration(self, confidence: float,
                    direction: str | None = None) -> Optional[tuple[float, int]]:
        """(realized win rate, sample count) for the confidence bucket, or None
        until the bucket has LEARNING_MIN_BIN_SAMPLES resolved entries.

        ``direction`` scopes the bucket to one side so a call-heavy track
        record cannot distort put confidence (and vice versa)."""
        if not self.path:
            return None
        bucket = int(round(confidence * 10))
        bucket = min(max(bucket, 0), 9)
        with self._lock:
            entries = [e for e in self._entries
                       if e.get("outcome") in ("win", "loss")
                       and int(round((e.get("confidence") or 0.0) * 10)) == bucket
                       and (direction is None or e.get("direction") == direction)]
            if len(entries) < cfg.LEARNING_MIN_BIN_SAMPLES:
                return None
            wins = sum(1 for e in entries if e["outcome"] == "win")
            return wins / len(entries), len(entries)

    # -------------------------------------------------------------- memory --
    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


__all__ = ["PredictionJournal"]
