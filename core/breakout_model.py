"""Breakout model — the user's full breakout checklist, learned from outcomes.

Implements the complete rule set:

1.  Meaningful resistance  — nearest prior 20/50/200-day (or all-time) high,
    preferring the closest significant level above spot; counts how many times
    it has been tested.
2.  Volume mandatory      — last day's volume vs the 20-day average (>=1.5x).
3.  Close above resistance — a wick through resistance is NOT a breakout; the
    candle must CLOSE above it (body strength is reported).
4.  Momentum confirmation — RSI / MACD / price-vs-EMA structure (>=2 of 3).
5.  Breakout -> retest -> bounce — the favorite setup; resistance becoming
    support.
6.  Structural stop-loss   — below the retest low (or below resistance when no
    retest yet), not an arbitrary 5-10%.
7.  Measured-move target  — T1 = resistance + height/2, T2 = resistance +
    height (the consolidation box's height projected above the breakout
    level), each capped by the next prior high inside the measured range.
    R:R is measured against T2 and must still be >= 1:2.
8.  Avoid extended breakouts — big gap / price far from resistance without a
    retest is flagged, not bought.
9.  Delivery %            — strong delivery makes the move more convincing.
10. Relative strength     — stock 5-day return vs the index (NIFTY).

FAKE-breakout flags are collected (close below resistance, sub-average volume,
huge upper wick, RSI extremely overextended, next-day fallback below the
breakout level, breakout into major resistance, news-spike-like gap).

LEARNING: every tradeable signal (close above resistance, not an extended
setup) is recorded and later resolved against the next `OUTCOME_DAYS` candles
(target reached before stop => win; stop hit first => loss). The model keeps
per-grade (A+ / Good / Watch / Avoid) win/loss tallies, persisted to
`BREAKOUT_MODEL_FILE`, and reports the realized success rate of each grade.

Pure stdlib, matching the rest of the bot.
"""
from __future__ import annotations

import json
import math
import os
from datetime import datetime, timedelta, timezone

from trading_bot import config as cfg

IST = timezone(timedelta(hours=5, minutes=30))


# ---------------------------------------------------------------------------
# Small indicator helpers (stdlib, same style as core/indicators.py)
# ---------------------------------------------------------------------------
def _ema(values: list[float], span: int) -> list[float]:
    if not values:
        return []
    alpha = 2.0 / (span + 1.0)
    out = [values[0]]
    for v in values[1:]:
        out.append(alpha * v + (1.0 - alpha) * out[-1])
    return out


def _rsi(closes: list[float], period: int = 14) -> float:
    """Wilder's RSI on the last close. Returns None when there is not enough
    data to be meaningful."""
    if len(closes) < period + 2:
        return None
    gains, losses = [], []
    for i in range(1, len(closes)):
        ch = closes[i] - closes[i - 1]
        gains.append(max(ch, 0.0))
        losses.append(max(-ch, 0.0))
    avg_g = sum(gains[-period:]) / period
    avg_l = sum(losses[-period:]) / period
    # Wilder smoothing over the tail
    for i in range(len(gains) - period, len(gains)):
        avg_g = (avg_g * (period - 1) + gains[i]) / period
        avg_l = (avg_l * (period - 1) + losses[i]) / period
    if avg_l == 0:
        return 100.0
    rs = avg_g / avg_l
    return 100.0 - 100.0 / (1.0 + rs)


def _macd_hist_rising(closes: list[float]) -> bool:
    if len(closes) < 35:
        return False
    fast = _ema(closes, 12)[-1]
    slow = _ema(closes, 26)[-1]
    hist_now = fast - slow
    fast_p = _ema(closes, 12)[-2]
    slow_p = _ema(closes, 26)[-2]
    return hist_now > (fast_p - slow_p)


def _macd_hist_falling(closes: list[float]) -> bool:
    """MACD histogram falling — momentum confirmation for a breakdown."""
    if len(closes) < 35:
        return False
    fast = _ema(closes, 12)[-1]
    slow = _ema(closes, 26)[-1]
    hist_now = fast - slow
    fast_p = _ema(closes, 12)[-2]
    slow_p = _ema(closes, 26)[-2]
    return hist_now < (fast_p - slow_p)


def _returns(closes: list[float], k: int) -> float:
    if len(closes) <= k or closes[-1 - k] <= 0:
        return 0.0
    return (closes[-1] - closes[-1 - k]) / closes[-1 - k]


def _grade(score: float) -> str:
    if score >= 12:
        return "A+"
    if score >= 9:
        return "Good"
    if score >= 6:
        return "Watch"
    return "Avoid"


def _measured_targets(level: float, height: float,
                      prior_levels: list[float],
                      direction: str = "up") -> tuple[float, float, float | None]:
    """Measured-move targets from the consolidation box (user's formula).

    Box = support..resistance, height = resistance - support.

    * up (breakout):  a close above `level` (resistance) projects the box
      height: T1 = level + height/2, T2 = level + height. Any prior high
      inside the measured range caps the target (the next major resistance).
    * down (breakdown): a close below `level` (support) projects it downward:
      T1 = level - height/2, T2 = level - height, capped by the nearest
      prior low inside the range (the next major support).

    Returns (t1, t2, block_level)."""
    if direction == "down":
        t1_raw = level - height / 2.0
        t2_raw = level - height
        blocks1 = [l for l in prior_levels if t1_raw <= l < level]
        blocks2 = [l for l in prior_levels if t2_raw <= l < level]
        t1 = max(blocks1) if blocks1 else t1_raw
        t2 = max(blocks2) if blocks2 else t2_raw
        return t1, t2, (max(blocks2) if blocks2 else None)
    t1_raw = level + height / 2.0
    t2_raw = level + height
    blocks1 = [h for h in prior_levels if level < h <= t1_raw]
    blocks2 = [h for h in prior_levels if level < h <= t2_raw]
    t1 = min(blocks1) if blocks1 else t1_raw
    t2 = min(blocks2) if blocks2 else t2_raw
    return t1, t2, (min(blocks2) if blocks2 else None)


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------
class BreakoutModel:
    """Per-symbol breakout analysis + outcome learning (persisted)."""

    def __init__(self, path: str = "") -> None:
        self.path = path
        self.state: dict = {"bands": {}, "open": {}}
        if path:
            self.load()

    # ------------------------------------------------------------ state --
    def load(self) -> None:
        try:
            if os.path.exists(self.path):
                with open(self.path, "r", encoding="utf-8") as f:
                    self.state = json.load(f)
        except Exception:  # noqa: BLE001 — corrupt file resets the model
            self.state = {"bands": {}, "open": {}}

    def save(self) -> None:
        if not self.path:
            return
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path, "w", encoding="utf-8") as f:
                json.dump(self.state, f)
        except Exception:  # noqa: BLE001 — persistence must never break a scan
            pass

    def _band_prob(self, band: str) -> float | None:
        b = self.state["bands"].get(band)
        if not b or b["n"] == 0:
            return None
        return round((b["wins"] + 0.5) / (b["n"] + 1.0), 3)

    def stats(self) -> dict:
        bands = {}
        for name, b in sorted(self.state["bands"].items()):
            rate = (b["wins"] / b["n"]) if b["n"] else None
            bands[name] = {"n": b["n"], "wins": b["wins"], "rate": rate}
        resolved = sum(b["n"] for b in bands.values())
        return {
            "enabled": True,
            "bands": bands,
            "resolved": resolved,
            "open_signals": len(self.state.get("open", {})),
            "trained_at": datetime.now(IST).isoformat(timespec="seconds"),
        }

    # --------------------------------------------------------- resolving --
    def _resolve_open(self, symbol: str, candles: list) -> None:
        """Resolve any open tradeable signal for `symbol` against the candles
        that followed it (rule: target reached before stop => win)."""
        open_rec = self.state["open"].get(symbol)
        if not open_rec:
            return
        closes = [c.close for c in candles]
        days = sorted({c.date[:10] for c in candles})
        start = open_rec.get("date", "")
        if start not in days:
            return
        i0 = days.index(start)
        down = open_rec.get("direction") == "down"
        sl = open_rec.get("sl") or -1e18
        tgt = open_rec.get("target") or 1e18
        win = None
        for day in days[i0 + 1: i0 + 1 + cfg.BREAKOUT_MODEL_OUTCOME_DAYS]:
            row = [c for c in candles if c.date[:10] == day]
            if not row:
                continue
            lo = min(c.low for c in row)
            hi = max(c.high for c in row)
            if down:
                # stop above is hit first (hi >= sl) -> loss; target below
                # reached first (lo <= target) -> win
                if hi >= sl:
                    win = False
                    break
                if lo <= tgt:
                    win = True
                    break
            else:
                if lo <= sl:
                    win = False          # stop hit first
                    break
                if hi >= tgt:
                    win = True           # target reached first
                    break
        if win is None:              # window elapsed without target/stop
            last_close = closes[-1]
            lvl = open_rec.get("level") or open_rec.get("resistance") or last_close
            win = (last_close <= lvl) if down else (last_close >= lvl)
        band = open_rec.get("band")
        if band:
            b = self.state["bands"].setdefault(band, {"n": 0, "wins": 0})
            b["n"] += 1
            if win:
                b["wins"] += 1
        del self.state["open"][symbol]
        self.save()

    # ---------------------------------------------------------- analysis --
    def analyze(self, symbol: str, candles, index_candles=None,
                delivery_pct: float | None = None,
                direction: str = "up") -> dict:
        """Score `symbol` against the full checklist. `direction="up"` scores
        a BREAKOUT above resistance; `"down"` mirrors EVERY rule for a
        BREAKDOWN below support (close below, volume, momentum, retest, SL
        above the retest high, measured-move targets projected downward,
        fake-breakdown flags, outcome learning per direction). `candles` are
        daily bars, oldest first. Returns the checklist breakdown, grade,
        structural entry/SL/target, fake-setup flags and the learned success
        probability for the grade."""
        s = cfg
        down = direction == "down"
        base = {"symbol": symbol, "ok": False}
        if not candles or len(candles) < 30:
            base.update({"grade": "Avoid", "score": 0, "note": "not enough daily candles"})
            return base

        # sorted, deduped by day (use the last bar per date)
        by_day: dict[str, list] = {}
        for c in candles:
            by_day.setdefault(c.date[:10], []).append(c)
        candles = [day[-1] for day in by_day.values()]

        self._resolve_open(symbol, candles)

        closes = [c.close for c in candles]
        highs = [c.high for c in candles]
        lows = [c.low for c in candles]
        opens = [c.open for c in candles]
        vols = [c.volume for c in candles]
        spot = closes[-1]
        n = len(candles)

        # ---- 1. meaningful level (resistance above / support below) ----
        def _level(look: int) -> float:
            """Highest high (up) / lowest low (down) over the last `look` days,
            excluding today and the most recent `cut` days (the just-occurred
            move/retest), plus any trailing days that already closed beyond
            the level — so it reflects the PRE-move swing level."""
            end = max(1, n - 1 - s.BREAKOUT_MODEL_RESISTANCE_CUT)
            while end > 0:
                win = (highs[max(0, end - look):end] if not down
                       else lows[max(0, end - look):end])
                if not win:
                    return highs[end - 1] if not down else lows[end - 1]
                level = max(win) if not down else min(win)
                k = 0
                if not down:
                    while end - 1 - k >= 0 and closes[end - 1 - k] > level:
                        k += 1
                else:
                    while end - 1 - k >= 0 and closes[end - 1 - k] < level:
                        k += 1
                if k <= 2:
                    return level
                if k >= end:
                    return level
                end -= k
            return highs[0] if not down else lows[0]

        prior_levels = {k: _level(k) for k in (20, 50, 200) if n > k}
        level_label = "resistance" if not down else "support"
        if not down:
            above = {k: h for k, h in prior_levels.items() if h > spot}
            if above:
                frame = min(above, key=lambda k: (above[k] - spot) / spot)
                level = above[frame]
            else:
                # at/above all prior highs (fresh ATH): spot is the new ceiling
                frame = max(prior_levels, key=lambda k: prior_levels[k]) if prior_levels else 20
                level = prior_levels.get(frame, spot)
            broke_20 = spot > prior_levels.get(20, spot)
        else:
            below = {k: l for k, l in prior_levels.items() if l < spot}
            if below:
                frame = min(below, key=lambda k: (spot - below[k]) / spot)
                level = below[frame]
            else:
                # at/below all prior lows (fresh ATL): spot is the new floor
                frame = min(prior_levels, key=lambda k: prior_levels[k]) if prior_levels else 20
                level = prior_levels.get(frame, spot)
            broke_20 = spot < prior_levels.get(20, spot)
        tests = sum(1 for i in range(n - 1)
                    if abs(closes[i] - level) <= level * 0.0075
                    or abs((highs[i] if not down else lows[i]) - level) <= level * 0.0025)
        broke_major = broke_20 or (frame in (50, 200) and
                                   ((spot > level) if not down else (spot < level)))

        # ---- 2. volume vs 20-day average ----
        avg20 = sum(vols[-21:-1]) / max(1, len(vols[-21:-1]))
        vol_ratio = (vols[-1] / avg20) if avg20 > 0 else 1.0

        # ---- 3. close beyond the level + candle quality ----
        close_ok = (spot > level) if not down else (spot < level)
        rng = max(highs[-1] - lows[-1], 1e-9)
        body = (closes[-1] - opens[-1]) / rng
        wick_ratio = ((highs[-1] - max(opens[-1], closes[-1])) if not down
                      else (min(opens[-1], closes[-1]) - lows[-1])) / rng
        strong_body = abs(body) >= 0.5

        # ---- 4. momentum (>=2 of 3) ----
        rsi = _rsi(closes)
        macd_ok = _macd_hist_rising(closes) if not down else _macd_hist_falling(closes)
        ema20 = _ema(closes, 20)[-1]
        ema50 = _ema(closes, 50)[-1]
        trend_ok = (spot > ema20 > ema50) if not down else (spot < ema20 < ema50)
        if not down:
            rsi_ok = rsi is not None and 50 <= rsi <= 78
        else:
            rsi_ok = rsi is not None and 22 <= rsi <= 50
        mom = [rsi_ok, macd_ok, trend_ok]
        momentum_ok = sum(1 for m in mom if m) >= 2

        # ---- 5. move -> retest -> continuation ----
        # Find the most recent CLOSE-beyond cross (rule 3: wicks don't count),
        # then look for a pullback that tests the level and resumes.
        retest_ok, retest_level, fell_back = False, None, False
        cross = None
        for i in range(1, n):
            if not down:
                if closes[i - 1] <= level < closes[i]:
                    cross = i
            elif closes[i - 1] >= level > closes[i]:
                cross = i
        if cross is not None and cross < n - 1:
            if not down:
                lows_after = lows[cross + 1:]
                closes_after = closes[cross + 1:]
                j = next((j for j, lo in enumerate(lows_after)
                          if lo <= level * (1.0 + s.BREAKOUT_MODEL_RETEST_TOL)), None)
                if j is not None:
                    bounced = any(c >= level for c in closes_after[j:])
                    if bounced:
                        retest_ok = True
                        retest_level = min(lows_after[j:])
                    else:
                        fell_back = True
            else:
                highs_after = highs[cross + 1:]
                closes_after = closes[cross + 1:]
                j = next((j for j, hi in enumerate(highs_after)
                          if hi >= level * (1.0 - s.BREAKOUT_MODEL_RETEST_TOL)), None)
                if j is not None:
                    resumed = any(c <= level for c in closes_after[j:])
                    if resumed:
                        retest_ok = True
                        retest_level = max(highs_after[j:])
                    else:
                        fell_back = True

        # ---- 6/7. structural entry / SL / MEASURED-MOVE target ----
        # SL below the retest low (up) / ABOVE the retest high (down). Target
        # = measured move: the consolidation box's height projected beyond the
        # broken level (T1 = +height/2, T2 = +height; mirrored downward), each
        # capped by the next prior level in the measured range. R:R is then
        # measured against T2 - the trade must still pay >= 1:2 (rule 7).
        entry, sl, target, target_1, target_2 = spot, None, None, None, None
        rr = None
        box_level = range_height = target_block_level = None
        target_blocked = False
        if close_ok:
            if not down:
                sl = (retest_level * 0.99) if (retest_ok and retest_level) \
                    else level * 0.985         # below the breakout structure
                risk = entry - sl
            else:
                sl = (retest_level * 1.01) if (retest_ok and retest_level) \
                    else level * 1.015        # above the breakdown structure
                risk = sl - entry
            if risk > 0:
                # box = lowest low (up) / highest high (down) of the recent
                # pre-move base (same exclusion as the level window)
                end = max(1, n - 1 - s.BREAKOUT_MODEL_RESISTANCE_CUT)
                window = (lows if not down else highs)[
                    max(0, end - s.BREAKOUT_MODEL_MEASURED_LOOKBACK):end]
                box_level = (min(window) if not down else max(window)) if window else None
                if box_level is not None and \
                        ((level > box_level) if not down else (box_level > level)):
                    range_height = (level - box_level) if not down else (box_level - level)
                    target_1, target_2, target_block_level = _measured_targets(
                        level, range_height,
                        highs[:end] if not down else lows[:end], direction)
                    target_blocked = target_block_level is not None
                    target = target_2
                else:
                    # no clean box -> fall back to the old R:R-based target
                    target = (entry + s.BREAKOUT_MODEL_RR * risk if not down
                              else entry - s.BREAKOUT_MODEL_RR * risk)
                rr = ((target - entry) / risk) if not down else ((entry - target) / risk)
        rr_ok = rr is not None and rr >= s.BREAKOUT_MODEL_RR

        # ---- 8. extended move ----
        gap = (opens[-1] - closes[-2]) / closes[-2] if n >= 2 else 0.0
        if not down:
            extended = (gap > 0.03 or (close_ok and not retest_ok
                                       and spot > level * 1.05))
        else:
            extended = (gap < -0.03 or (close_ok and not retest_ok
                                        and spot < level * 0.95))

        # ---- 9. delivery / 10. relative strength ----
        delivery_ok = delivery_pct is not None and delivery_pct >= s.BREAKOUT_MODEL_DELIVERY_PCT
        rs_edge = None
        if index_candles and len(index_candles) > 6:
            idx_closes = [c.close for c in index_candles]
            rs_edge = round((_returns(closes, 5) - _returns(idx_closes, 5)) * 100.0, 2)
        rs_ok = rs_edge is not None and rs_edge >= s.BREAKOUT_MODEL_RS_EDGE * 100.0
        market_ok = False
        if index_candles and len(index_candles) > 50:
            ic = [c.close for c in index_candles]
            # up: index uptrend; down: index downtrend is the supportive tape
            market_ok = (_ema(ic, 20)[-1] > _ema(ic, 50)[-1]) if not down \
                else (_ema(ic, 20)[-1] < _ema(ic, 50)[-1])

        # ---- checklist score (user's table; sector not available -> max 14) ----
        items = {
            f"Breaks major {level_label}": 2 if broke_major else 0,
            f"Close {'above' if not down else 'below'} {level_label}": 2 if close_ok else 0,
            "Volume >= 1.5x avg": 2 if vol_ratio >= s.BREAKOUT_MODEL_VOL_MULT else 0,
            "Successful retest": 2 if retest_ok else 0,
            "Strong relative strength": 2 if rs_ok else 0,
            "Strong delivery": 1 if delivery_ok else 0,
            "Market trend supportive": 1 if market_ok else 0,
            "Risk/reward >= 1:2": 2 if rr_ok else 0,
        }
        score = sum(items.values())
        grade = _grade(score)
        # Rule 4 gate: Price + Volume + Momentum = high-quality setup. A
        # close-beyond without momentum confirmation is capped at Watch.
        if close_ok and not momentum_ok and grade in ("A+", "Good"):
            grade = "Watch"
        prob = self._band_prob(f"{direction}:{grade}")

        # ---- fake-setup flags (mirrored for breakdown) ----
        flags = []
        if not close_ok:
            flags.append(("price crossed but did NOT close above resistance" if not down
                          else "price crossed but did NOT close below support"))
        if vol_ratio < 1.0:
            flags.append(f"volume below average ({vol_ratio:.2f}x)")
        if wick_ratio > 0.5:
            flags.append("huge upper wick" if not down
                         else "huge lower wick — sellers rejected the drop")
        if rsi is not None and not momentum_ok:
            if (not down and rsi > 78) or (down and rsi < 22):
                flags.append(f"RSI extremely overextended ({rsi:.0f}) — momentum not confirmed")
        if fell_back:
            flags.append("next day fell back below the breakout level" if not down
                         else "bounced back above support and held — breakdown failed")
        if frame == 200:
            near = ((level - spot) / spot if not down else (spot - level) / spot)
            if 0 < near < 0.01:
                flags.append(("breakout running into major (200d) resistance" if not down
                              else "breakdown running into major (200d) support"))
        if extended:
            flags.append(f"extended: gap {gap * 100:.1f}% — wait for a retest")
        if close_ok and rr is not None and not rr_ok:
            if not down:
                if target <= entry:
                    flags.append(f"measured-move target {target:,.0f} already at/below "
                                 f"entry {entry:,.0f} — the box move is exhausted")
                else:
                    flags.append(f"measured-move target {target:,.0f} pays only "
                                 f"1:{rr:.1f} — below the 1:2 bar")
            else:
                if target >= entry:
                    flags.append(f"measured-move target {target:,.0f} already at/above "
                                 f"entry {entry:,.0f} — the box move is exhausted")
                else:
                    flags.append(f"measured-move target {target:,.0f} pays only "
                                 f"1:{rr:.1f} — below the 1:2 bar")

        side_word = "breakout" if not down else "breakdown"
        beyond = ((spot / level - 1.0) if not down else (1.0 - spot / level)) * 100.0
        note = ""
        if close_ok and retest_ok:
            note = (f"{grade} {side_word}: closed {beyond:+.1f}% beyond {level_label} "
                    f"{level:,.0f}, retested and held — "
                    + ("buy dips near " if not down else "sell rips near ")
                    + f"{entry:,.0f}, SL {sl:,.0f}, "
                    + (f"T1 {target_1:,.0f} · T2 {target:,.0f}"
                       if target_1 else f"target {target:,.0f}"))
        elif close_ok:
            note = (f"{grade} {side_word}: closed {beyond:+.1f}% beyond "
                    f"{frame}d {level_label} {level:,.0f} on {vol_ratio:.1f}x volume"
                    + (" — wait for the retest before entry" if extended else ""))
        elif (level > spot) if not down else (spot > level):
            dist = ((level - spot) if not down else (spot - level)) / spot * 100.0
            note = (f"{dist:.1f}% {'below' if not down else 'above'} "
                    f"{frame}d {level_label} "
                    f"{level:,.0f} ({tests}x tested) — not a {side_word} yet")

        # A tradeable signal (close beyond, not extended) is recorded so the
        # model can learn from what actually happened next, per direction.
        if close_ok and not extended and sl and target:
            self.state["open"][symbol] = {
                "date": candles[-1].date[:10],
                "level": level, "direction": direction,
                "sl": sl, "target": target,
                "band": f"{direction}:{grade}", "score": score,
            }
            self.save()

        return {
            **base, "ok": True,
            "spot": round(spot, 2),
            "direction": direction,
            "level_label": level_label,
            "resistance": round(level, 2) if not down else
                          (round(box_level, 2) if box_level is not None else None),
            "support": round(box_level, 2) if (box_level is not None and not down) else
                       (round(level, 2) if down else None),
            "resistance_frame": f"{frame}d" if frame < 200 else "ATH",
            "times_tested": tests,
            "broke_major": broke_major,
            "close_above": close_ok if not down else False,
            "close_below": close_ok if down else False,
            "strong_body": strong_body,
            "body": round(body, 2),
            "vol_ratio": round(vol_ratio, 2),
            "rsi": round(rsi, 1) if rsi is not None else None,
            "macd_rising": macd_ok if not down else (not macd_ok),
            "trend_up": trend_ok if not down else (not trend_ok),
            "momentum_ok": momentum_ok,
            "retest": retest_ok,
            "retest_low": round(retest_level, 2) if (retest_level is not None and not down) else None,
            "retest_high": round(retest_level, 2) if (retest_level is not None and down) else None,
            "entry": round(entry, 2),
            "sl": round(sl, 2) if sl else None,
            "target": round(target, 2) if target else None,
            "target_1": round(target_1, 2) if target_1 else None,
            "target_2": round(target_2, 2) if target_2 else None,
            "range_height": round(range_height, 2) if range_height is not None else None,
            "target_blocked": target_blocked,
            "target_block_level": (round(target_block_level, 2)
                                    if target_block_level is not None else None),
            "rr": rr,
            "rr_ok": rr_ok,
            "extended": extended,
            "gap_pct": round(gap * 100.0, 2),
            "delivery_pct": delivery_pct,
            "delivery_ok": delivery_ok,
            "rs_edge": rs_edge,
            "rs_ok": rs_ok,
            "market_ok": market_ok,
            "score": score,
            "max_score": s.BREAKOUT_MODEL_MAX_SCORE,
            "items": items,
            "grade": grade,
            "learned_prob": prob,
            "flags": flags,
            "note": note,
        }
