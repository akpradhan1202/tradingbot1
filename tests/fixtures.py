"""Test-only market data fixtures (no runtime use).

The runtime bot now uses live providers exclusively (upstox / nse / bse) and
never fabricates data, so the old `core/demo_data.py` was removed. These
deterministic, seeded generators live here so the offline test suite can still
exercise the full agent pipeline without a network.

Scenarios:
  * \"bullish\"  -> uptrend + bullish engulfing + put-wall support      (BUY CALL)
  * \"bearish\"  -> downtrend + bearish engulfing + call-wall resistance (BUY PUT)
  * \"range\"    -> sideways chop, balanced OI                           (NO TRADE)
"""

from __future__ import annotations

import math
import random
import zlib
from datetime import datetime, timedelta

from trading_bot import config as cfg
from trading_bot.core.models import Candle, OptionChain, OptionLeg, OptionStrike

DEFAULT_SCENARIO = "bullish"
WEEKDAYS = [0, 1, 2, 3, 4]  # Mon-Fri


def fixture_candles(symbol: str, days: int = 120, scenario: str = DEFAULT_SCENARIO,
                    seed: int | None = None) -> list[Candle]:
    spot = _base_price(symbol)
    seed = seed if seed is not None else _stable_seed(symbol, scenario)
    vol = {"bullish": 0.0065, "bearish": 0.007, "range": 0.005}[scenario]
    drift = {"bullish": 0.0012, "bearish": -0.0014, "range": 0.0001}[scenario]
    candles = _candle_walk(seed, days, spot * (1 - drift * days * 0.7), drift, vol)
    if scenario == "range":
        # detrend the whole series -> a truly horizontal range (neutral TA)
        first, last_c = candles[0].close, candles[-1].close
        for i, c in enumerate(candles):
            frac = i / max(1, len(candles) - 1)
            remove = (last_c - first) * frac
            c.open -= remove
            c.high -= remove
            c.low -= remove
            c.close -= remove
    if scenario == "bullish":
        candles = _apply_pattern(candles, "bullish_engulf")
    elif scenario == "bearish":
        candles = _apply_pattern(candles, "bearish_engulf")
    else:
        candles = _apply_pattern(candles, "doji")
    # rescale so the series ends exactly at the spot used by the option chain
    final = candles[-1].close
    if final > 0:
        k = spot / final
        for c in candles:
            c.open *= k
            c.high *= k
            c.low *= k
            c.close *= k
    return candles


def fixture_chain(symbol: str, scenario: str = DEFAULT_SCENARIO,
                  spot: float | None = None, seed: int | None = None) -> OptionChain:
    spot = spot or _base_price(symbol)
    seed = seed if seed is not None else _stable_seed(symbol, scenario, "chain")
    rng = random.Random(seed)
    interval = float(cfg.SYMBOLS[symbol]["strike_interval"])
    n_strikes = 61
    center = round(spot / interval) * interval
    strikes: list[OptionStrike] = []
    atm_iv = {"bullish": 0.135, "bearish": 0.155, "range": 0.14}[scenario]

    # Wall placement (in intervals away from ATM):
    #   bullish: put wall AT spot (support), call wall far above
    #   bearish: call wall AT spot (resistance), put wall far below
    #   range:   balanced walls close on both sides
    if scenario == "bullish":
        pe_wall_k, ce_wall_k = 0, 5
        pe_strength, ce_strength = 1.0, 0.55
    elif scenario == "bearish":
        pe_wall_k, ce_wall_k = -5, 0
        pe_strength, ce_strength = 0.55, 1.0
    else:
        pe_wall_k, ce_wall_k = -2, 2
        pe_strength, ce_strength = 0.8, 0.8

    total_oi_base = {"NIFTY": 90_000_000, "BANKNIFTY": 45_000_000,
                     "SENSEX": 12_000_000, "FINNIFTY": 30_000_000,
                     "MIDCPNIFTY": 20_000_000, "NIFTYNXT50": 10_000_000}.get(symbol, 25_000_000)

    for i in range(n_strikes):
        k = center + (i - n_strikes // 2) * interval
        st = OptionStrike(strike=k)
        dist = abs(k - spot)

        def _leg_oi(wall_k: float, strength: float, jitter: float) -> float:
            w = max(0.05, 1.0 - abs((k - spot) / interval - wall_k) / 18.0)
            base = total_oi_base * w * strength
            return base * (1 + rng.gauss(0, jitter))

        def _leg_cioi(wall_k: float, strength: float) -> float:
            d = abs((k - spot) / interval - wall_k)
            return strength * total_oi_base * 0.02 * max(0.0, 1.0 - d / 8.0) * rng.uniform(0.7, 1.2)

        def _iv() -> float:
            return atm_iv * (1 + (dist / spot) * 8)

        ce_oi = _leg_oi(ce_wall_k, ce_strength, 0.15)
        pe_oi = _leg_oi(pe_wall_k, pe_strength, 0.15)
        st.ce = OptionLeg(strike=k, side="CE", oi=ce_oi, cioi=_leg_cioi(ce_wall_k, ce_strength),
                          volume=ce_oi * rng.uniform(0.02, 0.05), ltp=_approx_ltp(k, spot, interval, side="CE"),
                          iv=_iv())
        st.pe = OptionLeg(strike=k, side="PE", oi=pe_oi, cioi=_leg_cioi(pe_wall_k, pe_strength),
                          volume=pe_oi * rng.uniform(0.02, 0.05), ltp=_approx_ltp(k, spot, interval, side="PE"),
                          iv=_iv())
        strikes.append(st)

    expiries = _next_expiries(4)
    return OptionChain(
        symbol=symbol, spot=spot, timestamp=datetime.now(), source="fixture",
        expiries=expiries, expiry=expiries[0], strikes=strikes,
        underlying_name=cfg.SYMBOLS[symbol]["chart_name"],
    )


class FixtureProvider:
    """Minimal provider implementing the engine's fetch contract from fixtures."""

    def __init__(self, scenario: str = "bullish") -> None:
        self.scenario = scenario

    def fetch_option_chain(self, symbol: str):
        return fixture_chain(symbol, scenario=self.scenario)

    def fetch_candles(self, symbol: str, days: int = 120):
        return fixture_candles(symbol, days=days, scenario=self.scenario)


# ---------------------------------------------------------------------------
# Internal helpers (ported from the removed demo_data module)
# ---------------------------------------------------------------------------
def _trading_dates(n: int, end: datetime | None = None) -> list[str]:
    end = end or datetime.now()
    dates: list[str] = []
    d = end
    while len(dates) < n:
        if d.weekday() in WEEKDAYS:
            dates.append(d.strftime("%Y-%m-%d"))
        d -= timedelta(days=1)
    return list(reversed(dates))


def _candle_walk(seed: int, n: int, start: float, drift: float, vol: float) -> list[Candle]:
    rng = random.Random(seed)
    dates = _trading_dates(n)
    out: list[Candle] = []
    price = start
    for i, date in enumerate(dates):
        d = drift * (0.4 + 0.6 * min(1.0, i / max(1, n - 1)))
        o = price * (1 + rng.gauss(0, vol * 0.3))
        c = o * (1 + d + rng.gauss(0, vol))
        hi = max(o, c) * (1 + abs(rng.gauss(0, vol * 0.5)))
        lo = min(o, c) * (1 - abs(rng.gauss(0, vol * 0.5)))
        v = max(0.0, rng.gauss(1.0, 0.25))
        out.append(Candle(date=date, open=o, high=hi, low=lo, close=c, volume=v))
        price = c
    return out


def _apply_pattern(candles: list[Candle], pattern: str) -> list[Candle]:
    n = len(candles)
    if n < 6:
        return candles
    anchor = candles[-6].close or 1.0

    if pattern == "bullish_engulf":
        closes = [anchor * f for f in (1.001, 1.002, 1.003, 1.004, 1.005, 1.006, 1.005, 1.018)]
        _set_run(candles, closes, final_doji=False)
    elif pattern == "bearish_engulf":
        closes = [anchor * f for f in (0.999, 0.998, 0.997, 0.996, 0.995, 0.994, 0.995, 0.982)]
        _set_run(candles, closes, final_doji=False)
    elif pattern == "doji":
        flat = [1.001 if i % 2 == 0 else 0.999 for i in range(25)] + [1.000]
        closes = [anchor * f for f in flat]
        _set_run(candles, closes, final_doji=True)
    return candles


def _set_run(candles: list[Candle], closes: list[float], final_doji: bool) -> None:
    run = candles[-len(closes):]
    run[0].open = closes[0]
    run[0].close = closes[0]
    run[0].high = run[0].open * 1.0015
    run[0].low = run[0].open * 0.9985
    for i in range(1, len(closes) - 1):
        c = run[i]
        c.open = run[i - 1].close
        c.close = closes[i]
        c.high = max(c.open, c.close) * 1.0015
        c.low = min(c.open, c.close) * 0.9985
    last, prev = run[-1], run[-2]
    if final_doji:
        level = closes[-1]
        last.open = level * 1.0001
        last.close = level * 0.9999
        last.high = level * 1.002
        last.low = level * 0.998
    else:
        direction = 1.0 if closes[-1] > closes[-2] else -1.0
        last.open = prev.close * (0.9995 if direction > 0 else 1.0005)
        last.close = last.open + direction * abs(closes[-1] - prev.close)
        last.high = max(last.open, last.close) * 1.003
        last.low = min(last.open, last.close) * 0.997
        last.volume = last.volume * 1.6


def _stable_seed(*parts) -> int:
    return zlib.crc32(":".join(parts).encode())


def _base_price(symbol: str) -> float:
    return {"NIFTY": 24_450.0, "BANKNIFTY": 57_500.0, "SENSEX": 80_150.0,
            "FINNIFTY": 25_900.0, "MIDCPNIFTY": 13_700.0, "NIFTYNXT50": 81_500.0}.get(symbol, 20_000.0)


def _approx_ltp(strike: float, spot: float, interval: float, side: str) -> float:
    intrinsic = abs(spot - strike) if (side == "CE" and strike < spot) or (side == "PE" and strike > spot) else 0.0
    return round(intrinsic + interval * 0.6 * math.exp(-abs(spot - strike) / (interval * 3)), 2)


def _next_expiries(n: int) -> list[str]:
    out: list[str] = []
    d = datetime.now().date()
    while len(out) < n:
        if d.weekday() == 3:  # Thursday
            out.append(d.strftime("%d-%b-%Y"))
        d += timedelta(days=1)
    return out
