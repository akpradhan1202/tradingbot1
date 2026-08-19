"""Multi-timeframe forecast for stocks — next 15 min / 30 min / 1 hr / 1 day / 2 days.

Every stock card answers *"how far does this stock move next?"* across the
horizons that matter for an intraday-plus-swing bot:

* **15 min / 30 min / 1 hr** — one weighted ridge model per horizon, fit on the
  stock's ~6 months of **5-minute** candles (3 / 6 / 12 bars ahead).
* **1 day / 2 days** — the same machinery on **daily** candles.

Each horizon predicts the CUMULATIVE h-bar return close[i+h]/close[i] - 1, so
every horizon has its own honest model instead of a naive "next bar x h".
Longer horizons are then blended with the compounded shorter-horizon view
(30m ~ 2x15m, 1h ~ 2x30m, 2d ~ 2x1d) so the row of chips stays internally
consistent instead of 1h ever reading smaller than 30m. A time-of-day feature
is included for intraday bars (the market's first/last hour behave
differently). Pure stdlib (no numpy/pandas), matching the rest of the bot.
Output per horizon: direction (UP / DOWN / FLAT), expected points, confidence
and the predicted close; moves under ~15% of the stock's own ATR (scaled by
sqrt(h)) are honestly reported as FLAT. Confidence is calibrated - in-sample
accuracy is penalized when the own model disagrees with the compounded view
and when the realized track record is thin, and it never exceeds
STOCK_FORECAST_MAX_CONFIDENCE, so a 5-minute call never claims 90%+.

It also LEARNS from outcomes, like the live learner: every forecast is
recorded per (symbol, horizon) and RESOLVED once the series advances past
base + h bars. The realized move is compared to the prediction, the predicted
magnitude is rescaled toward the realized ratio (overshoot/undershoot), and
each horizon reports its realized win rate and mean absolute error.
"""
from __future__ import annotations

import json
import math
import os
import threading
from datetime import datetime, timedelta, timezone

from trading_bot import config as cfg
from trading_bot.core.indicators import atr, ema_series, rsi

IST = timezone(timedelta(hours=5, minutes=30))

_MAX_TRACK = 300   # forecasts kept per (symbol, horizon)

# display order used by the UI
HORIZON_ORDER = ["15min", "30min", "1hr", "1day", "2day"]


def _is_intraday(candles) -> bool:
    """Several bars share a date => 5-minute (or similar) bars, not daily."""
    days = {str(c.date)[:10] for c in candles}
    return len(days) < len(candles) and len(days) >= 2


# ---------------------------------------------------------------------------
# Tiny stdlib linear-algebra helpers (mirror live_learner's approach)
# ---------------------------------------------------------------------------
def _solve_linear(A: list[list[float]], b: list[float]) -> list[float]:
    """Solve A x = b by Gaussian elimination with partial pivoting."""
    n = len(A)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-12:
            continue
        M[col], M[piv] = M[piv], M[col]
        for r in range(col + 1, n):
            f = M[r][col] / M[col][col]
            for c in range(col, n + 1):
                M[r][c] -= f * M[col][c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        s = M[r][n] - sum(M[r][c] * x[c] for c in range(r + 1, n))
        x[r] = s / M[r][r] if abs(M[r][r]) > 1e-12 else 0.0
    return x


def _ridge(X: list[list[float]], y: list[float], lam: float = 0.5,
           w: list[float] | None = None) -> list[float]:
    """Weighted ridge regression via normal equations: w = (X'WX + lam I)^-1 X'Wy."""
    d = len(X[0])
    n = len(X)
    if w is None:
        w = [1.0] * n
    XtX = [[0.0] * d for _ in range(d)]
    Xty = [0.0] * d
    for row, yi, wi in zip(X, y, w):
        for a in range(d):
            Xty[a] += wi * row[a] * yi
            XtX[a][a] += wi * row[a] * row[a]
            for b in range(a + 1, d):
                v = wi * row[a] * row[b]
                XtX[a][b] += v
                XtX[b][a] += v
    for a in range(d):
        XtX[a][a] += lam
    return _solve_linear(XtX, Xty)


def _standardize(xs: list[list[float]]) -> tuple[list[float], list[float]]:
    d = len(xs[0])
    means = [0.0] * d
    for row in xs:
        for j in range(d):
            means[j] += row[j]
    means = [m / len(xs) for m in means]
    stds = [0.0] * d
    for row in xs:
        for j in range(d):
            stds[j] += (row[j] - means[j]) ** 2
    stds = [math.sqrt(v / max(1, len(xs) - 1)) for v in stds]
    stds = [s if s > 1e-9 else 1.0 for s in stds]
    return means, stds


def _recency_weights(n: int, half_life_days: float) -> list[float]:
    """Exponentially decayed weights: the most recent bar/day is weight 1.0."""
    lam = math.log(2.0) / max(1.0, half_life_days)
    return [math.exp(-lam * (n - 1 - i)) for i in range(n)]


def _confidence(hit: float, agree: bool | None, win_rate: float | None,
                n_resolved: int) -> float:
    """Calibrated confidence for one horizon's forecast.

    Starts from the recency-weighted in-sample directional accuracy and then
    walks it back toward 50% whenever there is reason to doubt:

    * the horizon's own model disagrees with the compounded shorter-horizon
      view (agree=False) - the edge is nearly wiped out;
    * the realized track record is thin (n_resolved small) or contradicts the
      in-sample optimism (realized win rate < hit);
    * there is no resolved outcome yet at all - the bot must EARN confidence
      as its forecasts are resolved against real candles.

    Never exceeds STOCK_FORECAST_MAX_CONFIDENCE."""
    c = hit
    if agree is False:
        c = 0.5 + (c - 0.5) * 0.35
    elif agree is None:
        c = 0.5 + (c - 0.5) * 0.8
    if n_resolved >= 5 and win_rate is not None:
        c = 0.6 * c + 0.4 * (0.5 + (win_rate - 0.5) * 0.6)
    elif n_resolved > 0:
        c = 0.5 + (c - 0.5) * 0.8
    else:
        c = 0.5 + (c - 0.5) * 0.5
    return round(max(0.5, min(cfg.STOCK_FORECAST_MAX_CONFIDENCE, c)), 3)


# ---------------------------------------------------------------------------
# Features + training rows (works for 5-min bars and daily bars alike)
# ---------------------------------------------------------------------------
def _time_of_day(date_str: str) -> float:
    """Minutes since the 9:15 open / 375, in [0, 1]; 0.5 for daily bars.

    Intraday bars carry a time ("2026-01-01T09:20:00" or with a space); daily
    bars are date-only. A constant 0.5 for daily bars standardizes to 0 and is
    inert, so one feature vector works for both timeframes."""
    ds = str(date_str)
    if len(ds) < 16 or ds[10] not in "T ":
        return 0.5
    t = ds[11:16]
    if ":" not in t:
        return 0.5
    try:
        hh, mm = int(t[:2]), int(t[3:5])
        minutes = hh * 60 + mm
        return max(0.0, min(1.0, (minutes - 555) / 375.0))
    except ValueError:
        return 0.5


def _feats(closes: list[float], opens: list[float], highs: list[float],
           lows: list[float], vols: list[float], atr_s: list,
           e20: list, e50: list, rsi_s: list, i: int,
           tod: float = 0.5) -> list[float]:
    """Feature vector for bar i (same construction used while training).

    Beyond the price-momentum block there are SETUP features so the model
    learns the same structure the breakout scanner scores from real data: a
    tight coil near a level with contracting volatility and rising volume
    tends to resolve up, and a close above the prior 20-bar high (fresh
    breakout) has its own follow-through statistics."""
    a = atr_s[i]
    if a is None or not math.isfinite(a) or a <= 1e-9:
        a = 1.0
    e50v = e50[i]
    if e50v is None or not math.isfinite(e50v):
        e50v = e50[49] if len(e50) > 49 and e50[49] is not None else closes[i]
    r = rsi_s[i] if rsi_s[i] is not None else 50.0
    vm = 0.0
    if i > 0:
        window = vols[max(0, i - 10):i]
        vm = sum(window) / len(window)
    # ---- setup / breakout-context features ----
    win12 = closes[max(0, i - 11):i + 1]
    coil = (max(win12) - min(win12)) / a            # tightness of last 12 closes
    mom12 = closes[i] / closes[i - 12] - 1.0 if i >= 12 else 0.0
    # squeeze: short-window return vol vs the longer window
    rets = [closes[k] / closes[k - 1] - 1.0 for k in range(max(1, i - 59), i + 1)]
    long_vol = (math.sqrt(sum((x - sum(rets) / len(rets)) ** 2
                              for x in rets) / max(1, len(rets) - 1))
                if len(rets) >= 3 else 0.0)
    short_vol = (math.sqrt(sum((x - sum(rets[-12:]) / len(rets[-12:])) ** 2
                               for x in rets[-12:]) / max(1, len(rets[-12:]) - 1))
                 if len(rets) >= 12 else long_vol)
    squeeze = (short_vol / long_vol) if long_vol > 1e-12 else 1.0
    # volume trend: recent 5 bars vs the 15 before them
    vol_trend = 1.0
    if i >= 20:
        recent_v = sum(vols[i - 4:i + 1]) / 5.0
        prior_v = sum(vols[i - 19:i - 4]) / 15.0
        vol_trend = recent_v / prior_v if prior_v > 0 else 1.0
    # breakout context: how far the close sits above the prior 20-bar high
    prior_hi = max(highs[max(0, i - 20):i]) if i >= 1 else highs[i]
    ctx = (closes[i] - prior_hi) / a
    return [
        closes[i] / closes[i - 1] - 1.0,
        closes[i] / closes[i - 2] - 1.0,
        closes[i] / closes[i - 5] - 1.0,
        closes[i] / closes[i - 20] - 1.0 if i >= 20 else 0.0,
        (closes[i] - e20[i]) / a,
        (e20[i] - e50v) / a,
        r / 50.0 - 1.0,
        (closes[i] - opens[i]) / a,
        (highs[i] - lows[i]) / a,
        (vols[i] / vm - 1.0) if vm > 1e-9 else 0.0,
        mom12,          # 12-bar momentum
        coil,           # coil tightness (setup)
        squeeze,        # volatility squeeze (setup)
        vol_trend,      # volume building (setup)
        ctx,            # above/below the prior 20-bar high (breakout context)
        tod,            # time of day; constant for daily bars -> inert
    ]


def _rows(candles, h: int) -> tuple[list[tuple[list[float], float]], dict]:
    """[(features_i, cumulative h-bar return_i)] plus the precomputed series."""
    closes = [float(c.close) for c in candles]
    opens = [float(c.open) for c in candles]
    highs = [float(c.high) for c in candles]
    lows = [float(c.low) for c in candles]
    vols = [float(c.volume) for c in candles]
    tods = [_time_of_day(c.date) for c in candles]
    s = {"closes": closes, "opens": opens, "highs": highs, "lows": lows,
         "vols": vols,
         "atr": atr(highs, lows, closes, 14),
         "e20": ema_series(closes, 20), "e50": ema_series(closes, 50),
         "rsi": rsi(closes, 14)}
    out = []
    for i in range(cfg.STOCK_FORECAST_WARMUP, len(closes) - h):
        out.append((_feats(closes, opens, highs, lows, vols,
                           s["atr"], s["e20"], s["e50"], s["rsi"], i,
                           tods[i]),
                    closes[i + h] / closes[i] - 1.0))
    return out, s


# ---------------------------------------------------------------------------
# The forecaster
# ---------------------------------------------------------------------------
class StockForecaster:
    """Per-(symbol, horizon) multi-timeframe forecaster with a learning loop."""

    def __init__(self, path: str | None = None) -> None:
        self.path = path or cfg.STOCK_FORECAST_FILE
        self._lock = threading.Lock()
        self.state: dict = {"history": {}}   # key -> [forecast entries]
        self._fit_cache: dict = {}            # (sym,label,last_date,n) -> fitted
        self._load()

    # ------------------------------------------------------------ persistence
    def _load(self) -> None:
        if not self.path or not os.path.exists(self.path):
            return
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                self.state = json.load(f)
        except (OSError, ValueError):
            self.state = {"history": {}}

    def _save(self) -> None:
        if not self.path:
            return
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.state, f)
            os.replace(tmp, self.path)
        except OSError:
            pass

    @staticmethod
    def _key(symbol: str, label: str) -> str:
        return f"{symbol.upper()}|{label}"

    # -------------------------------------------------------------- learning
    def _resolve(self, symbol: str, candles) -> None:
        """Resolve recorded forecasts whose horizon has now played out.

        Called before building new forecasts, so freshly resolved outcomes
        immediately inform the magnitude scale of the next prediction."""
        dates = [str(c.date) for c in candles]
        closes = [float(c.close) for c in candles]
        idx = {d: i for i, d in enumerate(dates)}
        changed = False
        for label, h in self._horizons_for(candles).items():
            key = self._key(symbol, label)
            entries = self.state["history"].get(key, [])
            for e in entries:
                if e.get("resolved"):
                    continue
                bi = idx.get(e.get("base_date"))
                if bi is None or bi + h >= len(closes):
                    continue
                realized_ret = closes[bi + h] / closes[bi] - 1.0
                realized = realized_ret * float(e.get("base_close") or 0.0)
                # resolution tolerance mirrors the forecast: ~15% of a bar's
                # typical range (approximated as 1% of the base close), scaled
                # by the horizon's bar count
                flat_tol = (cfg.STOCK_FORECAST_FLAT_ATR_FRAC * 0.01
                            * math.sqrt(h) * float(e.get("base_close") or 0.0))
                pred = float(e.get("points") or 0.0)
                if e.get("direction") == "FLAT":
                    win = abs(realized) <= flat_tol
                else:
                    win = (realized > 0) == (pred > 0) and abs(realized) > 0
                e["resolved"] = True
                e["realized"] = round(realized, 2)
                e["win"] = bool(win)
                changed = True
            self.state["history"][key] = entries
        if changed:
            self._save()

    def _horizons_for(self, candles) -> dict:
        if _is_intraday(candles):
            return dict(cfg.STOCK_FORECAST_INTRADAY_HORIZONS)
        return dict(cfg.STOCK_FORECAST_DAILY_HORIZONS)

    def _magnitude_scale(self, key: str) -> tuple[float, int]:
        entries = [e for e in self.state["history"].get(key, [])
                   if e.get("resolved") and e.get("realized") is not None]
        if not entries:
            return 1.0, 0
        pred_mag = sum(abs(float(e.get("points") or 0.0)) for e in entries)
        real_mag = sum(abs(float(e.get("realized") or 0.0)) for e in entries)
        if pred_mag <= 0:
            return 1.0, len(entries)
        ratio = real_mag / pred_mag
        alpha = min(0.8, len(entries) / 50.0)
        scale = 1.0 + alpha * (ratio - 1.0)
        return max(0.5, min(2.0, scale)), len(entries)

    def _track_stats(self, key: str) -> dict:
        entries = [e for e in self.state["history"].get(key, [])
                   if e.get("resolved")]
        wins = sum(1 for e in entries if e["win"])
        errs = [abs(float(e.get("points") or 0.0) - float(e.get("realized") or 0.0))
                for e in entries if e.get("realized") is not None]
        return {
            "resolved": len(entries),
            "wins": wins,
            "win_rate": round(wins / len(entries), 3) if entries else None,
            "mean_abs_error": round(sum(errs) / len(errs), 2) if errs else None,
        }

    # ------------------------------------------------------------ forecasting
    def forecast(self, symbol: str, candles) -> dict:
        """Forecast every horizon for this symbol on the given candle series.

        Auto-detects the timeframe: 5-minute bars -> 15m/30m/1h horizons,
        daily bars -> 1d/2d horizons. Returns {horizons: {label: {...}}}."""
        with self._lock:
            candles = list(candles)
            if len(candles) < 2:
                return {"symbol": symbol.upper(), "available": False,
                        "reason": "no candles"}
            timeframe = "intraday" if _is_intraday(candles) else "daily"
            last_close = float(candles[-1].close)
            last_date = str(candles[-1].date)
            self._resolve(symbol, candles)
            # Fit the base horizon first (15min / 1day), then chain the longer
            # horizons off it: each one blends its own model with the compounded
            # shorter-horizon view, so the chips stay consistent (30m ~ 2x15m,
            # 1h ~ 2x30m, 2d ~ 2x1d) and disagreements lower confidence.
            horizons: dict = {}
            anchor_r = None
            for label, h in self._horizons_for(candles).items():
                res = self._fit_horizon(symbol, candles, label, h,
                                        anchor_r=anchor_r)
                horizons[label] = res
                # anchor = this horizon's ADJUSTED return (raw, before the
                # FLAT gate) so a sub-noise horizon still chains the view
                # forward - otherwise a FLAT 30m would orphan the 1h model
                # and let its own fit run wild, breaking the consistency
                anchor_r = res.get("_r")
            return {
                "symbol": symbol.upper(), "timeframe": timeframe,
                "available": any(x.get("available") for x in horizons.values()),
                "spot": round(last_close, 2),
                "last_candle": last_date,
                "trained_at": datetime.now(IST).isoformat(timespec="seconds"),
                "horizons": horizons,
            }

    def _fit_horizon(self, symbol: str, candles, label: str, h: int,
                     anchor_r: float | None = None) -> dict:
        # cache the heavy ridge fit per (symbol, horizon, last bar, length):
        # within a data-poll cycle the candles are identical, so repeat scans
        # reuse the fit and only re-run the (cheap) blend/confidence/learning
        ckey = (symbol.upper(), label, str(candles[-1].date), len(candles))
        cached = self._fit_cache.get(ckey)
        if cached is None:
            rows, s = _rows(candles, h)
            closes = s["closes"]
            last_close = closes[-1]
            if len(rows) < cfg.STOCK_FORECAST_MIN_SAMPLES:
                return {"label": label, "bars": h, "available": False,
                        "reason": (f"need >= {cfg.STOCK_FORECAST_MIN_SAMPLES} "
                                   f"training rows for {label}, have {len(rows)}")}
            xs = [r[0] for r in rows]
            ys = [r[1] for r in rows]
            means, stds = _standardize(xs)
            X = [[1.0] + [(f[j] - means[j]) / stds[j] for j in range(len(f))]
                 for f in xs]
            w = _recency_weights(len(X), cfg.STOCK_FORECAST_RECENCY_HALF_LIFE_DAYS)
            beta = _ridge(X, ys, lam=0.5, w=w)

            feats = _feats(closes, s["opens"], s["highs"], s["lows"], s["vols"],
                           s["atr"], s["e20"], s["e50"], s["rsi"],
                           len(closes) - 1,
                           tod=_time_of_day(candles[-1].date))
            x = [1.0] + [max(-cfg.STOCK_FORECAST_MAX_FEATURE_Z,
                             min(cfg.STOCK_FORECAST_MAX_FEATURE_Z,
                                 (feats[j] - means[j]) / stds[j]))
                         for j in range(len(feats))]
            # raw model call as a RETURN (blend + FLAT gate run per call below)
            r_own = sum(beta[j] * x[j] for j in range(len(beta)))
            # recency-weighted in-sample directional accuracy (honest start
            # for the confidence, later walked back by agreement + track record)
            n = len(X)
            tot_w, hit_w, up_w = 0.0, 0.0, 0.0
            for i in range(n):
                z = sum(beta[j] * X[i][j] for j in range(len(beta)))
                tot_w += w[i]
                if ys[i] > 0:
                    up_w += w[i]
                if abs(ys[i]) > 1e-12 and (z > 0) == (ys[i] > 0):
                    hit_w += w[i]
            hit = round(hit_w / tot_w, 4) if tot_w > 0 else 0.5
            prob_up = round(up_w / tot_w, 4) if tot_w > 0 else 0.5
            # sub-noise moves are FLAT: tolerance = frac of this stock's own ATR,
            # scaled up by sqrt(h) because a longer horizon spans more noise
            noise = s["atr"][-1]
            if noise is None or not math.isfinite(noise) or noise <= 1e-9:
                noise = last_close * 0.01
            flat_tol = cfg.STOCK_FORECAST_FLAT_ATR_FRAC * noise * math.sqrt(h)
            cached = (s, means, stds, beta, len(rows), r_own, hit, prob_up,
                      flat_tol)
            self._fit_cache[ckey] = cached
            if len(self._fit_cache) > 400:  # bound memory
                self._fit_cache.clear()
        s, means, stds, beta, samples, r_own, hit, prob_up, flat_tol = cached
        closes = s["closes"]
        last_close = closes[-1]

        # Compounding consistency: this horizon's own model blended with the
        # compounded shorter-horizon view (anchor_r = previous horizon's
        # adjusted return). A zero/absent anchor has nothing to compound, so
        # the own model stands alone; a sub-noise (FLAT) but nonzero anchor
        # still chains the view forward.
        r, agree = r_own, None
        if anchor_r is not None and abs(anchor_r) > 1e-9:
            r_comp = (1.0 + anchor_r) ** 2 - 1.0
            wgt = cfg.STOCK_FORECAST_BLEND_WEIGHT
            r = wgt * r_own + (1.0 - wgt) * r_comp
            own_dir = "UP" if r_own > 0 else ("DOWN" if r_own < 0 else "FLAT")
            comp_dir = "UP" if r_comp > 0 else ("DOWN" if r_comp < 0 else "FLAT")
            if own_dir != "FLAT" and comp_dir != "FLAT":
                agree = own_dir == comp_dir

        pts = r * last_close
        if abs(pts) <= flat_tol:
            direction, pts_out = "FLAT", 0.0
        else:
            direction, pts_out = ("UP" if pts > 0 else "DOWN"), pts

        key = self._key(symbol, label)
        scale, resolved_n = self._magnitude_scale(key)
        why = None
        if scale != 1.0:
            pts_out *= scale
            why = ("bot was overshooting the actual move"
                   if scale < 1.0 else "bot was undershooting the actual move")
        track = self._track_stats(key)
        conf = _confidence(hit, agree, track.get("win_rate"),
                           track.get("resolved") or 0)

        # record once per base bar
        hist = self.state["history"].setdefault(key, [])
        if not hist or hist[-1].get("base_date") != str(candles[-1].date) \
                or hist[-1].get("resolved"):
            hist.append({
                "base_date": str(candles[-1].date), "base_close": round(last_close, 2),
                "direction": direction, "points": round(pts_out, 1),
                "resolved": False, "win": None, "realized": None,
            })
            self.state["history"][key] = hist[-_MAX_TRACK:]
        self._save()

        note = None
        if scale != 1.0:
            note = (f"learned scale {scale:.2f}x from {resolved_n} resolved "
                    f"{label} forecasts — {why}")
        return {
            "label": label, "bars": h, "available": True,
            "direction": direction, "points": round(pts_out, 1),
            "confidence": conf, "prob_up": prob_up,
            "predicted_close": round(last_close + pts_out, 2),
            "samples": samples, "magnitude_scale": round(scale, 3),
            "track": track, "note": note,
            # raw adjusted return (pre-FLAT-gate) used to chain the next
            # longer horizon; harmless to expose
            "_r": round(r, 8),
        }

    def stats(self) -> dict:
        """Public view for diagnostics — per (symbol, horizon) track records."""
        with self._lock:
            out = {}
            for key in sorted(self.state.get("history", {})):
                out[key] = self._track_stats(key)
            return out


__all__ = ["StockForecaster", "HORIZON_ORDER"]
