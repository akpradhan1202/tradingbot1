"""Historical option-chain reconstruction from Upstox daily candles.

Upstox daily candles for *option contracts* carry 7 fields —
[timestamp, open, high, low, close, volume, open_interest] — so for every
contract that is still listed (the current / next monthly expiry) we can
rebuild a real per-strike open-interest surface for every trading day the
contract traded. CIOI (change in OI) is derived day-over-day for the same
contract, exactly like the live chain's prev-OI.

Coverage is deliberately honest: only contracts still listed on Upstox are
reachable (their numeric instrument keys are not published historically), so
the reconstructed chain window is the listing period of the current monthly
expiry — roughly 2.5 months. NIFTY index candles cover the full requested
window for the candle / technical agents; the option-chain agents get real
per-strike OI wherever it exists.

The raw contract candles are cached to disk (HISTORY_CACHE_FILE), so only the
first build hits the network (~1-2 min, paced under the API rate limit);
re-runs within the same day are instant.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import threading
import time
from datetime import datetime, timedelta

from trading_bot.core.models import Candle, OptionChain, OptionLeg, OptionStrike
from trading_bot.core.upstox_client import UpstoxClient, parse_candles

HISTORY_CACHE_FILE = os.environ.get(
    "HISTORY_CACHE_FILE",
    os.path.join(os.path.expanduser("~"), ".option-signal-bot",
                 "history_chains.json"),
)
# Pause between option-contract candle requests (Upstox market-data rate limit).
REQUEST_DELAY = 0.35
# Maximum parallel workers for historical contract fetching.
MAX_HISTORY_WORKERS = int(os.environ.get("MAX_HISTORY_WORKERS", "4"))
# Strikes fetched on each side of the historical spot range.
STRIKE_PAD = 600.0


def default_cache_path() -> str:
    return HISTORY_CACHE_FILE


# ---------------------------------------------------------------------------
# Disk cache
# ---------------------------------------------------------------------------
def _load_cache(path: str | None) -> dict:
    if path and os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return {}
    return {}


def _save_cache(path: str | None, cache: dict) -> None:
    if not path:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cache, f)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Rate limiter for parallel API requests (token bucket)
# ---------------------------------------------------------------------------
class _RateLimiter:
    """Thread-safe token bucket rate limiter."""
    def __init__(self, rate_per_sec: float):
        self.rate = rate_per_sec
        self.tokens = 1.0
        self.last = time.monotonic()
        self.lock = threading.Lock()

    def acquire(self) -> None:
        with self.lock:
            now = time.monotonic()
            elapsed = now - self.last
            self.tokens = min(1.0, self.tokens + elapsed * self.rate)
            if self.tokens < 1.0:
                wait = (1.0 - self.tokens) / self.rate
                time.sleep(wait)
                self.tokens = 0.0
                self.last = time.monotonic()
            else:
                self.tokens -= 1.0
                self.last = now


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
def _index_candles(client: UpstoxClient, symbol: str, days: int) -> list[Candle]:
    rows = client.candles(symbol, days=days)
    parsed = parse_candles(rows, days=days)
    return [Candle(date=c["date"], open=c["open"], high=c["high"],
                   low=c["low"], close=c["close"], volume=c["volume"])
            for c in parsed]


def _live_contract_keys(client: UpstoxClient, symbol: str) -> dict:
    """{(expiry_date, strike, side): instrument_key} from the live chains."""
    out: dict[tuple[str, float, str], str] = {}
    for exp in ("current_month", "next_month"):
        try:
            chain = client.option_chain(symbol, exp)
        except Exception:  # noqa: BLE001 - one expiry failing is not fatal
            continue
        rows = chain.get("data") or []
        if not rows:
            continue
        expiry = rows[0].get("expiry") or ""
        if not expiry:
            continue
        for r in rows:
            try:
                strike = float(r["strike_price"])
            except (TypeError, ValueError, KeyError):
                continue
            for side, field in (("CE", "call_options"), ("PE", "put_options")):
                leg = r.get(field) or {}
                ik = leg.get("instrument_key")
                if ik:
                    out[(expiry, strike, side)] = ik
    return out


def _select_strikes(keys: dict, spot_lo: float, spot_hi: float,
                    pad: float) -> dict[str, list[tuple[float, str, str]]]:
    """Strikes within `pad` of the historical spot range, per expiry."""
    out: dict[str, list[tuple[float, str, str]]] = {}
    for (expiry, strike, side), ik in keys.items():
        if spot_lo - pad <= strike <= spot_hi + pad:
            out.setdefault(expiry, []).append((strike, side, ik))
    return out


def build_chain_history(client: UpstoxClient, symbol: str = "NIFTY",
                        days: int = 130, pad: float = STRIKE_PAD,
                        cache_path: str | None = None,
                        force: bool = False,
                        delay: float = REQUEST_DELAY) -> dict[str, OptionChain]:
    """Rebuild per-trading-day OptionChain objects from historical OI.

    Returns {ISO date: OptionChain} for every index-candle day that has a
    usable chain. Raises ValueError if the index candles can't be fetched.
    """
    cache_path = default_cache_path() if cache_path is None else cache_path
    cache = _load_cache(cache_path)

    candles = _index_candles(client, symbol, days)
    if len(candles) < 5:
        raise ValueError(f"not enough index candles ({len(candles)}) for {symbol}")

    spots = [c.close for c in candles]
    spot_lo, spot_hi = min(spots), max(spots)
    key = f"{symbol}|{spot_lo:.0f}-{spot_hi:.0f}|{pad:.0f}"
    today = datetime.now().date().isoformat()

    fresh = (cache.get("key") == key and str(cache.get("built_at", ""))[:10] == today)
    if not force and fresh:
        contracts = cache.get("contracts", {})
    else:
        contracts = {}
        cache = {"key": key, "built_at": datetime.now().isoformat(),
                 "symbol": symbol, "contracts": contracts}

    keys_by_expiry = _select_strikes(_live_contract_keys(client, symbol),
                                      spot_lo, spot_hi, pad)
    to_date = today
    from_date = (datetime.now().date() - timedelta(days=int(days * 1.7) + 10)).isoformat()

    # Collect all contracts that need fetching
    to_fetch = []
    for expiry in sorted(keys_by_expiry):
        for strike, side, ik in keys_by_expiry[expiry]:
            cid = f"{expiry}|{strike:.0f}|{side}"
            if cid not in contracts or not contracts[cid]:
                to_fetch.append((cid, ik))

    # Parallel fetch with rate limiting
    if to_fetch:
        rate = 1.0 / delay if delay > 0 else float('inf')
        limiter = _RateLimiter(rate)
        lock = threading.Lock()

        def fetch_one(cid: str, ik: str):
            limiter.acquire()
            rows = []
            try:
                data = client._request_json(
                    "GET", f"/v2/historical-candle/{ik}/day/{to_date}/{from_date}")
                rows = (data.get("data") or {}).get("candles") or []
            except Exception:  # noqa: BLE001
                rows = []
            norm = []
            for r in rows:
                if len(r) >= 7:
                    try:
                        norm.append([str(r[0])[:10]] + [float(x) for x in r[1:7]])
                    except (TypeError, ValueError):
                        continue
            norm.sort(key=lambda r: r[0])
            with lock:
                contracts[cid] = norm

        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_HISTORY_WORKERS) as ex:
            futures = [ex.submit(fetch_one, cid, ik) for cid, ik in to_fetch]
            for f in concurrent.futures.as_completed(futures):
                f.result()  # propagate exceptions

    _save_cache(cache_path, cache)
    return assemble_chains(cache, candles)


def assemble_chains(cache: dict, candles: list[Candle]) -> dict[str, OptionChain]:
    """Turn cached contract candles into per-day OptionChain objects.

    `cache` layout: {"symbol": str, "contracts": {f"{expiry}|{strike}|{side}":
    [[date, o, h, l, c, vol, oi], ...]}} (dates ascending). CIOI is the
    contract's own day-over-day OI change; the nearest listed expiry is used
    for each day (the same contract basis the live bot fetches by default).
    """
    contracts = cache.get("contracts", {})
    symbol = cache.get("symbol", "NIFTY")
    by_expiry: dict[str, dict[float, dict[str, list]]] = {}
    for cid, rows in contracts.items():
        try:
            expiry_s, strike_s, side = cid.split("|")
            strike = float(strike_s)
        except (ValueError, TypeError):
            continue
        if not rows or side not in ("CE", "PE"):
            continue
        by_expiry.setdefault(expiry_s, {}).setdefault(strike, {})[side] = rows

    if not by_expiry:
        return {}

    expiry = min(by_expiry)
    strikes_map = by_expiry[expiry]

    # contract_days[(strike, side)][date] = (oi, ltp, volume, prev_oi)
    contract_days: dict[tuple[float, str], dict[str, tuple[float, float, float, float]]] = {}
    for strike, sides in strikes_map.items():
        for side, rows in sides.items():
            dm: dict[str, tuple[float, float, float, float]] = {}
            prev = 0.0
            for r in rows:
                date = str(r[0])
                oi, close, vol = float(r[6]), float(r[4]), float(r[5])
                dm[date] = (oi, close, vol, prev)
                prev = oi
            contract_days[(strike, side)] = dm

    chains: dict[str, OptionChain] = {}
    for c in candles:
        strikes = []
        for strike in sorted(strikes_map):
            ce = contract_days.get((strike, "CE"), {}).get(c.date)
            pe = contract_days.get((strike, "PE"), {}).get(c.date)
            ce_leg = pe_leg = None
            if ce and ce[0] > 0:
                oi, close, vol, prev = ce
                ce_leg = OptionLeg(strike=strike, side="CE", oi=oi,
                                   cioi=oi - prev, volume=vol, ltp=close)
            if pe and pe[0] > 0:
                oi, close, vol, prev = pe
                pe_leg = OptionLeg(strike=strike, side="PE", oi=oi,
                                   cioi=oi - prev, volume=vol, ltp=close)
            if ce_leg or pe_leg:
                strikes.append(OptionStrike(strike=strike, ce=ce_leg, pe=pe_leg))
        if len(strikes) < 4:
            continue
        chains[c.date] = OptionChain(
            symbol=symbol, spot=c.close,
            timestamp=datetime.fromisoformat(c.date + "T15:00:00"),
            source="upstox_history", expiries=[expiry], expiry=expiry,
            strikes=strikes,
        )
    return chains


__all__ = ["build_chain_history", "assemble_chains", "default_cache_path"]
