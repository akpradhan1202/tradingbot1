"""Thread-safe, TTL-based cache for fetched market data.

The API server runs a background poller every N seconds (default 300 = 5 min)
which refreshes live data; every /api/signal request then reuses the cached
chain + candles instead of hitting NSE/BSE each time. Data older than the TTL
is treated as absent so the next poll refreshes it.

Disk persistence: when constructed with a `path`, every successful `set()`
writes the snapshot to a JSON file and the constructor restores it, so the
last-known-good data survives server restarts and provider rate-limit windows
(the degraded fallback in /api/signal then has something to serve).
"""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime

from .models import Candle, OptionChain, OptionLeg, OptionStrike


class DataCache:
    def __init__(self, ttl: int = 300, path: str | None = None) -> None:
        self.ttl = ttl
        self.path = path
        self._data: dict[str, dict] = {}
        self._prev: dict[str, dict] = {}  # previous snapshot per symbol
        self._lock = threading.Lock()
        if path:
            self._load()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def get(self, symbol: str) -> dict | None:
        """Return {chain, candles, warnings} if fresh, else None."""
        with self._lock:
            entry = self._data.get(symbol.upper())
            if not entry:
                return None
            if time.time() - entry["ts"] >= self.ttl:
                return None  # stale -> caller should refresh
            return entry

    def peek(self, symbol: str) -> dict | None:
        """Return the last-known-good entry even when stale (or None if this
        symbol was never fetched). Used as a degraded-data fallback when the
        live provider is blocked or rate-limited — stale beats 'no data'."""
        with self._lock:
            entry = self._data.get(symbol.upper())
            return entry if entry else None

    def set(self, symbol: str, chain, candles: list, warnings: list) -> None:
        with self._lock:
            sym = symbol.upper()
            old = self._data.get(sym)
            if old is not None:
                self._prev[sym] = old  # keep the previous snapshot for change checks
            self._data[sym] = {
                "ts": time.time(),
                "chain": chain,
                "candles": candles,
                "warnings": list(warnings),
            }
        if self.path:
            self._save()

    def prev(self, symbol: str):
        """The chain of the snapshot before the current one (for premium /
        volume change checks), or None when no previous snapshot exists."""
        with self._lock:
            entry = self._prev.get(symbol.upper())
            return entry["chain"] if entry else None

    def info(self, symbol: str) -> dict | None:
        """Freshness info for a symbol (used by /api/status)."""
        with self._lock:
            entry = self._data.get(symbol.upper())
            if not entry:
                return None
            return {
                "cached": time.time() - entry["ts"] < self.ttl,
                "age_seconds": int(time.time() - entry["ts"]),
                "source": entry["chain"].source,
            }

    def clear(self) -> None:
        with self._lock:
            self._data.clear()
            self._prev.clear()
        if self.path:
            self._save()

    # ------------------------------------------------------------------
    # Disk persistence (last-known-good snapshots)
    # ------------------------------------------------------------------
    def _save(self) -> None:
        """Write the current snapshots (and the previous chain per symbol) to
        the JSON file. Best-effort: a failed write must never break a poll."""
        try:
            payload = {"ts": time.time(), "symbols": {}}
            for sym, entry in self._data.items():
                payload["symbols"][sym] = {
                    "ts": entry["ts"],
                    "chain": _chain_to_dict(entry["chain"]),
                    "candles": _candles_to_dict(entry["candles"]),
                    "warnings": entry["warnings"],
                    "prev_chain": (_chain_to_dict(self._prev[sym]["chain"])
                                   if sym in self._prev else None),
                }
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(payload, f)
            os.replace(tmp, self.path)
        except Exception:  # noqa: BLE001 — disk cache must never crash the poller
            pass

    def _load(self) -> None:
        """Restore snapshots written by a previous process. Freshness is
        decided by the caller on `peek`/`get`, so we keep whatever is on disk
        (even stale) — stale beats 'no data' during a rate-limit window."""
        if not self.path or not os.path.exists(self.path):
            return
        try:
            with open(self.path, encoding="utf-8") as f:
                payload = json.load(f)
            for sym, entry in (payload.get("symbols") or {}).items():
                chain = _chain_from_dict(entry.get("chain"))
                if chain is None:
                    continue
                self._data[sym] = {
                    "ts": float(entry.get("ts", 0.0)),
                    "chain": chain,
                    "candles": _candles_from_dict(entry.get("candles") or []),
                    "warnings": list(entry.get("warnings") or []),
                }
                if entry.get("prev_chain"):
                    prev = _chain_from_dict(entry["prev_chain"])
                    if prev is not None:
                        self._prev[sym] = {"chain": prev}
        except Exception:  # noqa: BLE001 — corrupt cache file must not block boot
            pass


# ---------------------------------------------------------------------------
# JSON (de)serialization for the disk cache
# ---------------------------------------------------------------------------
def _chain_to_dict(chain: OptionChain) -> dict | None:
    if chain is None:
        return None
    return {
        "symbol": chain.symbol,
        "spot": chain.spot,
        "timestamp": chain.timestamp.isoformat() if chain.timestamp else None,
        "source": chain.source,
        "expiries": list(chain.expiries),
        "expiry": chain.expiry,
        "underlying_name": chain.underlying_name,
        "strikes": [
            {
                "strike": s.strike,
                "ce": _leg_to_dict(s.ce),
                "pe": _leg_to_dict(s.pe),
            }
            for s in chain.strikes
        ],
    }


def _chain_from_dict(d: dict | None) -> OptionChain | None:
    if not d:
        return None
    try:
        strikes = []
        for s in d.get("strikes") or []:
            strikes.append(OptionStrike(
                strike=float(s["strike"]),
                ce=_leg_from_dict(s.get("ce")),
                pe=_leg_from_dict(s.get("pe")),
            ))
        ts = None
        if d.get("timestamp"):
            try:
                ts = datetime.fromisoformat(d["timestamp"])
            except ValueError:
                ts = None
        return OptionChain(
            symbol=d.get("symbol", "?"),
            spot=float(d.get("spot", 0.0)),
            timestamp=ts or datetime.now(),
            source=d.get("source", "disk"),
            expiries=list(d.get("expiries") or []),
            expiry=d.get("expiry", ""),
            strikes=strikes,
            underlying_name=d.get("underlying_name"),
        )
    except Exception:  # noqa: BLE001 — bad entry, skip it
        return None


def _leg_to_dict(leg: OptionLeg | None) -> dict | None:
    if leg is None:
        return None
    return {
        "strike": leg.strike,
        "side": leg.side,
        "oi": leg.oi,
        "cioi": leg.cioi,
        "volume": leg.volume,
        "ltp": leg.ltp,
        "iv": leg.iv,
        "bid": leg.bid,
        "ask": leg.ask,
    }


def _leg_from_dict(d: dict | None) -> OptionLeg | None:
    if not d:
        return None
    return OptionLeg(
        strike=float(d.get("strike", 0.0)),
        side=d.get("side", "CE"),
        oi=float(d.get("oi", 0.0)),
        cioi=float(d.get("cioi", 0.0)),
        volume=float(d.get("volume", 0.0)),
        ltp=float(d.get("ltp", 0.0)),
        iv=d.get("iv"),
        bid=d.get("bid"),
        ask=d.get("ask"),
    )


def _candles_to_dict(candles: list) -> list:
    return [
        {
            "date": c.date,
            "open": c.open,
            "high": c.high,
            "low": c.low,
            "close": c.close,
            "volume": c.volume,
        }
        for c in candles
    ]


def _candles_from_dict(items: list) -> list[Candle]:
    out = []
    for c in items or []:
        try:
            out.append(Candle(
                date=c.get("date", ""),
                open=float(c.get("open", 0.0)),
                high=float(c.get("high", 0.0)),
                low=float(c.get("low", 0.0)),
                close=float(c.get("close", 0.0)),
                volume=float(c.get("volume", 0.0)),
            ))
        except Exception:  # noqa: BLE001 — skip bad candle
            continue
    return out
