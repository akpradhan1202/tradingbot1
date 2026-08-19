"""Breakout scanner for the Stocks market tab.

Finds symbols that are ABOUT to break out (not ones that already have): a
tight consolidation near resistance, a volatility squeeze, and ideally rising
volume into the breakout zone. INTRADAY by default — on 5-minute bars the
resistance is TODAY'S session high, so the target is an intraday move (the
bot is an intraday tool). Daily bars fall back to the prior N-day high.
Pure stdlib — no pandas/numpy — matching the rest of the bot.

Usage
-----
    from trading_bot.core.breakout_scanner import scan_stocks
    results = scan_stocks(["RELIANCE", "TCS"], fetcher, cfg)
    # fetcher(symbol) -> list[Candle] (oldest first) or None

The scanner is deliberately simple and transparent: every score component is
exposed in the result dict so the UI (and the user) can see why a stock was
flagged.
"""
from __future__ import annotations

import math

from trading_bot import config as cfg


def _ema(values: list[float], span: int) -> list[float]:
    """Exponential moving average (span = 2/(n+1) alpha). Returns same length."""
    if not values:
        return []
    alpha = 2.0 / (span + 1.0)
    out = [values[0]]
    for v in values[1:]:
        out.append(alpha * v + (1.0 - alpha) * out[-1])
    return out


def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


def _returns(closes: list[float]) -> list[float]:
    return [closes[i] / closes[i - 1] - 1.0 for i in range(1, len(closes))]


def _std(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def _is_intraday(candles) -> bool:
    """Several bars share the same date => 5-min (or similar) bars, not daily."""
    days = {c.date[:10] for c in candles}
    return len(days) < len(candles) and len(days) >= 2


def scan_symbol(symbol: str, candles, settings=None) -> dict:
    """Score one symbol for an ABOUT-TO-BREAKOUT setup, oldest-first candles.

    Intraday (5-min) bars -> resistance is TODAY'S session high, consolidation
    is the last hour, and targets are intraday moves. Daily bars -> resistance
    is the prior N-day high (swing setup). Auto-detected from the data.
    """
    s = settings or cfg
    n = len(candles)
    closes = [c.close for c in candles]
    highs = [c.high for c in candles]
    lows = [c.low for c in candles]
    vols = [c.volume for c in candles]
    spot = closes[-1]

    if spot <= 0 or n < 2:
        return {"symbol": symbol, "class": "INSUFFICIENT DATA", "score": 0.0,
                "days": n, "note": "not enough candles to score"}

    intraday = _is_intraday(candles)
    base: dict = {"symbol": symbol, "intraday": intraday}
    if intraday:
        session = candles[-1].date[:10]
        today = [c for c in candles if c.date[:10] == session]
        base["session"] = session
        base["bars_today"] = len(today)
        if len(today) < s.BREAKOUT_INTRADAY_MIN_BARS:
            base.update({"class": "EARLY SESSION", "score": 0.0, "days": n,
                         "note": f"only {len(today)} bars so far today - need "
                                 f"{s.BREAKOUT_INTRADAY_MIN_BARS} before scanning"})
            return base
        # resistance = today's high BEFORE the current bar (the current bar's
        # high always contains its close, so a breakout must clear prior highs)
        prior_highs = [c.high for c in today[:-1]]
        resistance = max(prior_highs) if prior_highs else today[-1].high
        # support = today's low BEFORE the current bar (mirror for a breakdown)
        prior_lows = [c.low for c in today[:-1]]
        support = min(prior_lows) if prior_lows else today[-1].low
        win = min(s.BREAKOUT_INTRADAY_WINDOW_BARS, n - 1)
        window = closes[-win:]
        max_range = s.BREAKOUT_INTRADAY_MAX_RANGE_PCT
        proximity = s.BREAKOUT_INTRADAY_PROXIMITY_PCT
        vol_win = min(60, n - 1)          # intraday "long" window ≈ 5 hours
        touch_tol = 0.0005                # 0.05% below the session high
        broke_tol = 1.0005
        scope = "session"
    else:
        if n < s.BREAKOUT_MIN_DAYS:
            return {"symbol": symbol, "class": "INSUFFICIENT DATA", "score": 0.0,
                    "days": n, "note": f"need >= {s.BREAKOUT_MIN_DAYS} daily candles, got {n}"}
        look = min(s.BREAKOUT_LOOKBACK_DAYS, n)
        win = min(s.BREAKOUT_WINDOW_DAYS, n - 1)
        window = closes[-win:]
        # resistance = highest high BEFORE today (a breakout clears the prior ceiling)
        prior = highs[-look:-1] or highs
        resistance = max(prior)
        # support = lowest low BEFORE today (mirror for a breakdown)
        prior_l = lows[-look:-1] or lows
        support = min(prior_l)
        max_range = s.BREAKOUT_MAX_RANGE_PCT
        proximity = s.BREAKOUT_PROXIMITY_PCT
        vol_win = max(20, win)
        touch_tol = 0.997                # 0.3% below the N-day high
        broke_tol = 1.001
        scope = f"{min(look, n)}-day"

    range_pct = (max(window) - min(window)) / spot * 100.0
    dist_pct = (resistance - spot) / spot * 100.0   # up: +ve = below resistance
    dist_down = (spot - support) / spot * 100.0      # down: +ve = above support
    vol_long = _std(_returns(closes[-vol_win:]))
    vol_short = _std(_returns(closes[-win:]))
    squeeze = (vol_short / vol_long) if vol_long > 0 else 1.0
    recent_avg = sum(vols[-5:]) / min(5, len(vols))
    prior_avg = sum(vols[-20:-5]) / max(1, len(vols[-20:-5]))
    volume_trend = (recent_avg / prior_avg) if prior_avg > 0 else 1.0
    ema20 = _ema(closes, 20)[-1]
    above_ema = spot >= ema20
    below_ema = spot <= ema20
    touched = any(h >= resistance * touch_tol for h in highs[-3:])
    touched_down = any(l <= support * (2.0 - touch_tol) for l in lows[-3:])

    # Score BOTH sides (breakout above resistance / breakdown below support):
    # proximity dominates, consolidation + squeeze confirm, volume and trend
    # tilt it. The stronger, nearer setup becomes the card's direction.
    tightness = 25.0 * _clamp(1.0 - range_pct / max_range)
    squeeze_pts = 15.0 * _clamp(1.0 - squeeze)      # squeeze < 1 => contracting
    volume_pts = 10.0 * _clamp(volume_trend / 1.5)
    score_up = (40.0 * _clamp(1.0 - dist_pct / (2.0 * proximity))
                + tightness + squeeze_pts + volume_pts + (10.0 if above_ema else 0.0))
    score_down = (40.0 * _clamp(1.0 - dist_down / (2.0 * proximity))
                  + tightness + squeeze_pts + volume_pts + (10.0 if below_ema else 0.0))

    if spot > resistance * broke_tol:
        direction, cls, score = "up", "BROKE OUT", 100.0
        note = (f"trading {dist_pct:+.2f}% above the {scope} high "
                f"{resistance:,.0f} — breakout in progress")
    elif spot * broke_tol < support:
        direction, cls, score = "down", "BROKE DOWN", 100.0
        note = (f"trading {dist_down:+.2f}% below the {scope} low "
                f"{support:,.0f} — breakdown in progress")
    else:
        direction = "up" if score_up >= score_down else "down"
        score = score_up if direction == "up" else score_down
        if score >= s.BREAKOUT_WATCH_SCORE:
            cls = "BREAKOUT WATCH" if direction == "up" else "BREAKDOWN WATCH"
        elif score >= s.BREAKOUT_MIN_SCORE:
            cls = "APPROACHING"
        else:
            cls = "RANGING"
        bits = []
        if direction == "up":
            if dist_pct <= proximity:
                bits.append(f"only {dist_pct:.2f}% below the {scope} high")
            else:
                bits.append(f"{dist_pct:.2f}% below the {scope} high")
            if touched:
                bits.append("testing resistance")
            if above_ema:
                bits.append("above EMA20")
        else:
            if dist_down <= proximity:
                bits.append(f"only {dist_down:.2f}% above the {scope} low")
            else:
                bits.append(f"{dist_down:.2f}% above the {scope} low")
            if touched_down:
                bits.append("testing support")
            if below_ema:
                bits.append("below EMA20")
        if range_pct <= max_range:
            bits.append(f"tight {range_pct:.1f}% range")
        else:
            bits.append(f"wide {range_pct:.1f}% range")
        if squeeze < 0.85:
            bits.append("volatility squeeze")
        if volume_trend >= 1.2:
            bits.append(f"volume {volume_trend:.1f}x")
        note = ", ".join(bits) if bits else "no clear setup"

    return {
        **base,
        "spot": round(spot, 2),
        "direction": direction,
        "resistance": round(resistance, 2),
        "support": round(support, 2),
        "dist_pct": round(dist_pct if direction == "up" else dist_down, 2),
        "dist_up_pct": round(dist_pct, 2),
        "dist_down_pct": round(dist_down, 2),
        "range_pct": round(range_pct, 2),
        "squeeze": round(squeeze, 2),
        "volume_trend": round(volume_trend, 2),
        "above_ema": above_ema,
        "below_ema": below_ema,
        "touched": touched,
        "scores": {"up": round(score_up, 1), "down": round(score_down, 1)},
        "score": round(score, 1),
        "class": cls,
        "days": n,
        "note": note,
    }


# Price-range buckets for the Stocks tab (4 sub-tabs by spot price).
PRICE_BUCKETS = [
    ("lt100", "₹<100", 0.0, 100.0),
    ("100_500", "₹100–500", 100.0, 500.0),
    ("500_2000", "₹500–2000", 500.0, 2000.0),
    ("gt2000", "₹>2000", 2000.0, float("inf")),
]


def price_bucket(spot: float) -> str:
    """Which price-range tab a stock belongs to (lower-bound inclusive)."""
    for key, _label, lo, hi in PRICE_BUCKETS:
        if lo <= spot < hi:
            return key
    return "gt2000"


def bucket_label(key: str) -> str:
    for k, label, _lo, _hi in PRICE_BUCKETS:
        if k == key:
            return label
    return key


def scan_stocks(stocks: list[str], fetcher, settings=None) -> list[dict]:
    """Scan every symbol; `fetcher(symbol)` returns candles (oldest first) or
    None. Best-effort per symbol — a failed fetch yields an error entry, never
    a crash. Sorted by score (best first), errors at the end."""
    out: list[dict] = []
    for sym in stocks:
        try:
            candles = fetcher(sym)
            if not candles:
                out.append({"symbol": sym, "class": "NO DATA", "bucket": None,
                            "score": 0.0, "days": 0, "note": "no candles returned"})
                continue
            r = scan_symbol(sym, candles, settings)
            spot = r.get("spot")
            if spot is not None:
                b = price_bucket(spot)
                r["bucket"] = b
                r["bucket_label"] = bucket_label(b)
            else:
                r["bucket"] = None
            out.append(r)
        except Exception as e:  # noqa: BLE001 — one stock must not break the scan
            out.append({"symbol": sym, "class": "ERROR", "bucket": None,
                        "score": 0.0, "days": 0,
                        "note": f"{type(e).__name__}: {str(e)[:120]}"})
    ok = [r for r in out if r["class"] not in ("NO DATA", "ERROR")]
    bad = [r for r in out if r["class"] in ("NO DATA", "ERROR")]
    ok.sort(key=lambda r: r["score"], reverse=True)
    return ok + bad
