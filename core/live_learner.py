"""Live self-learning candle forecaster.

On EVERY refresh the server feeds the freshest candles to :class:`LiveLearner`,
which:

  * merges them into its persisted per-(symbol, interval) history,
  * resolves any earlier forecast against the just-arrived candle (was the
    direction right? how many points off was it?) -> a self-tracked win rate,
  * re-fits two tiny models on the accumulated history — a ridge regression
    for the expected next-candle move in points, and a logistic regression
    for the probability the next candle closes up,
  * predicts the next candle: direction (UP / DOWN / FLAT), expected points
    move, confidence and predicted close.

The models are deliberately small and standard-library only (closed-form
normal equations + Newton-Raphson for the logistic fit) so a refit on a few
hundred candles takes milliseconds and can run on every auto-refresh without
slowing the signal down. State (history + model weights + track record) is
persisted to a JSON file so learning accumulates across server restarts.

Honest by design: with fewer than LIVE_LEARNER_MIN_SAMPLES rows the forecast
is withheld with a reason (never a fabricated number), and when the model's
own track record shows it is calling directions worse than chance, the
predicted move is calibrated down (shrink) and the UI says so.

Nothing here ever makes a network call.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from datetime import datetime, timedelta, timezone

# Indian market time (UTC+5:30) — all prediction timestamps are emitted with
# this offset so the UI can show the time of prediction in IST regardless of
# where the server runs.
IST = timezone(timedelta(hours=5, minutes=30))

from trading_bot import config as cfg
from trading_bot.core.indicators import atr, ema_series, rsi

# How far a candle may move for a FLAT forecast to count as a hit (points).
_FLAT_TOL_BASE = 2.0
_FLAT_TOL_REL = 0.0001  # extra tolerance as a fraction of the base close

_FEATURE_NAMES = [
    "ret1", "ret2", "ret5", "ema_dist", "ema_slope", "rsi_norm",
    "body", "range", "upper_wick", "vol_ratio", "time_of_day",
]

_WARMUP = 20  # rows before EMA20/ATR14/RSI14 are all valid


def _time_of_day(date: str) -> float:
    """Fraction of the NSE session (09:15-15:30) for an intraday ISO date;
    0.5 for daily candles (no time component)."""
    if "T" not in date:
        return 0.5
    try:
        hh, mm = int(date[11:13]), int(date[14:16])
        minutes = hh * 60 + mm - 9 * 60 - 15  # minutes since 09:15
        return max(0.0, min(1.0, minutes / 375.0))
    except (ValueError, IndexError):
        return 0.5


def _series(candles) -> dict:
    """Precompute the indicator series shared by every feature row."""
    n = len(candles)
    closes = [float(c.close) for c in candles]
    opens = [float(c.open) for c in candles]
    highs = [float(c.high) for c in candles]
    lows = [float(c.low) for c in candles]
    vols = [float(c.volume) for c in candles]
    return {
        "n": n, "closes": closes, "opens": opens, "highs": highs,
        "lows": lows, "vols": vols,
        "atr14": atr(highs, lows, closes, 14),
        "e20": ema_series(closes, 20),
        "rsi14": rsi(closes, 14),
        "dates": [str(c.date) for c in candles],
    }


def _feats_at(s: dict, i: int) -> list[float]:
    """Feature vector for candle i from a precomputed _series dict."""
    closes, opens, highs, lows, vols = (s["closes"], s["opens"], s["highs"],
                                        s["lows"], s["vols"])
    a = s["atr14"][i]
    if a is None or not math.isfinite(a) or a <= 1e-9:
        a = 1.0
    ema5 = s["e20"][i - 5]
    if ema5 is None or math.isnan(ema5):  # EMA20 still warming up
        ema5 = s["e20"][19]
    vm = 0.0
    if i > 0:
        window = vols[max(0, i - 10):i]
        vm = sum(window) / len(window)
    return [
        closes[i] / closes[i - 1] - 1.0,
        closes[i] / closes[i - 2] - 1.0,
        closes[i] / closes[i - 5] - 1.0,
        (closes[i] - s["e20"][i]) / a,
        (s["e20"][i] - ema5) / a,
        s["rsi14"][i] / 50.0 - 1.0,
        (closes[i] - opens[i]) / a,
        (highs[i] - lows[i]) / a,
        (highs[i] - max(opens[i], closes[i])) / a,
        (vols[i] / vm - 1.0) if vm > 1e-9 else 0.0,
        _time_of_day(s["dates"][i]),
    ]


def _feature_rows(candles) -> list[tuple[list[float], float]]:
    """[(features_i, next_candle_return_i)] for every i with enough warm-up,
    where next_candle_return = close[i+1]/close[i] - 1. Candles are assumed
    chronological (oldest first) and to expose .date/.open/.high/.low/.close/.volume."""
    s = _series(candles)
    if s["n"] < _WARMUP + 2:
        return []
    rows: list[tuple[list[float], float]] = []
    for i in range(_WARMUP, s["n"] - 1):
        rows.append((_feats_at(s, i),
                     s["closes"][i + 1] / s["closes"][i] - 1.0))
    return rows


def _features_at(candles, i: int) -> list[float]:
    """Feature vector for candle i (same construction as _feature_rows)."""
    if i < _WARMUP:
        return [0.0] * len(_FEATURE_NAMES)
    return _feats_at(_series(candles[:i + 1]), i)


# ---------------------------------------------------------------------------
# Tiny linear-algebra / model helpers (no numpy — stdlib only)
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
    """(Weighted) ridge regression via normal equations:
    w = (X'WX + lam I)^-1 X'Wy. `w` are per-sample weights (recency)."""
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


def _logistic(X: list[list[float]], y: list[int], lam: float = 0.5,
              iters: int = 25, w: list[float] | None = None,
              tol: float = 1e-5) -> list[float]:
    """(Weighted) logistic regression by Newton-Raphson (IRLS) with ridge
    penalty and early stopping once the step size converges."""
    d = len(X[0])
    n = len(X)
    if w is None:
        w = [1.0] * n
    coef = [0.0] * d

    def _sigmoid(z: float) -> float:
        return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))

    for _ in range(iters):
        ps = [_sigmoid(sum(coef[j] * row[j] for j in range(d))) for row in X]
        grad = [sum(w[i] * (ps[i] - y[i]) * X[i][j] for i in range(n))
                + lam * coef[j] for j in range(d)]
        H = [[0.0] * d for _ in range(d)]
        for i in range(n):
            wgt = w[i] * ps[i] * (1.0 - ps[i])
            xi = X[i]
            for a in range(d):
                xa = xi[a]
                Ha = H[a]
                for b in range(a, d):
                    Ha[b] += wgt * xa * xi[b]
        for a in range(d):
            for b in range(a + 1, d):
                H[b][a] = H[a][b]
            H[a][a] += lam
        delta = _solve_linear(H, [-g for g in grad])
        coef = [coef[j] + delta[j] for j in range(d)]
        if max(abs(v) for v in delta) < tol:
            break
    return coef


# ---------------------------------------------------------------------------
# Recency weighting + probability calibration
# ---------------------------------------------------------------------------
def _bars_per_day(interval: str) -> int:
    """Approx bars per NSE trading day for an interval (375 min/day)."""
    m = interval.replace("minute", "")
    if m.isdigit():
        minutes = int(m)
        if minutes > 0:
            return max(1, round(375.0 / minutes))
    return 1  # daily (and unknown) intervals


def _recency_weights(n: int, half_life_days: float, interval: str) -> list[float]:
    """Exponential decay so a sample `half_life_days` trading days old counts
    half as much as today's. half_life_days <= 0 -> uniform weights."""
    if half_life_days <= 0 or n <= 1:
        return [1.0] * n
    half_life_bars = half_life_days * _bars_per_day(interval)
    k = math.log(2.0) / half_life_bars
    return [math.exp(-k * (n - 1 - i)) for i in range(n)]


_CAL_BINS = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0)]


def _calibrate(probs: list[float], labels: list[int]) -> list[list]:
    """[[lo, hi, realized up-rate, n]] per probability bin with >= 20 samples.
    Learned from the training data itself, so the reported probability is
    pulled toward the realized frequency of up-candles in that bin."""
    out: list[list] = []
    for lo, hi in _CAL_BINS:
        idx = [i for i, p in enumerate(probs)
               if lo <= p < hi or (hi == 1.0 and p >= hi)]
        n = len(idx)
        if n >= 20:
            out.append([lo, hi, round(sum(labels[i] for i in idx) / n, 4), n])
    return out


def _apply_calibration(p: float, table: list[list]) -> float:
    if not table:
        return p
    for lo, hi, rate, _n in table:
        if lo <= p < hi or (hi == 1.0 and p >= hi):
            return 0.7 * p + 0.3 * rate
    return p


def _standardize(xs: list[list[float]]) -> tuple[list[float], list[float]]:
    d = len(xs[0]) if xs else 0
    means = [0.0] * d
    for x in xs:
        for j in range(d):
            means[j] += x[j]
    n = max(1, len(xs))
    means = [m / n for m in means]
    var = [0.0] * d
    for x in xs:
        for j in range(d):
            var[j] += (x[j] - means[j]) ** 2
    stds = [math.sqrt(v / n) for v in var]
    stds = [s if s > 1e-9 else 1.0 for s in stds]
    return means, stds


# ---------------------------------------------------------------------------
# The learner
# ---------------------------------------------------------------------------
class LiveLearner:
    """Per-(symbol, interval) online forecaster with a self-tracked record.

    Usage (server side, once per refresh):

        learner = LiveLearner()          # loads persisted state
        fc = learner.update(symbol, candles, "5minute")
        # fc is the next-candle forecast dict (or a withheld dict)

    ``candles`` must be chronological (oldest first) Candle-like objects.
    """

    def __init__(self, path: str | None = None) -> None:
        self.path = cfg.LIVE_LEARNER_FILE if path is None else path
        self._models: dict[str, dict] = {}   # key -> trained model + metadata
        self._history: dict[str, list] = {}  # key -> [[date, o, h, l, c, v], ...]
        self._track: dict[str, list[dict]] = {}  # key -> forecast track record
        self._lock = threading.RLock()
        if self.path:
            self._load()

    # ------------------------------------------------------------ keys/io --
    @staticmethod
    def _key(symbol: str, interval: str) -> str:
        return f"{symbol.upper()}|{interval}"

    def _load(self) -> None:
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self._models = data.get("models", {})
            self._history = data.get("history", {})
            self._track = data.get("track", {})
        except (OSError, ValueError):
            self._models, self._history, self._track = {}, {}, {}

    def _save(self) -> None:
        if not self.path:
            return
        try:
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"models": self._models, "history": self._history,
                           "track": self._track}, f, indent=1, default=str)
            os.replace(tmp, self.path)
        except OSError:
            pass  # learning is best-effort; never break the signal

    # -------------------------------------------------------------- update --
    @staticmethod
    def _as_candles(hist: list) -> list:
        """Merged rows [date, o, h, l, c, v] -> Candle objects for the feature
        builders (which are attribute-based)."""
        from trading_bot.core.models import Candle
        return [Candle(date=str(r[0]), open=float(r[1]), high=float(r[2]),
                       low=float(r[3]), close=float(r[4]),
                       volume=float(r[5])) for r in hist]

    def update(self, symbol: str, candles: list, interval: str) -> dict:
        """Merge fresh candles, resolve past forecasts, refit, predict the
        next candle. Returns the forecast dict (see ``_forecast``)."""
        key = self._key(symbol, interval)
        with self._lock:
            hist = self._history.get(key, [])
            merged = self._merge(hist, candles)
            self._history[key] = merged[-cfg.LIVE_LEARNER_MAX_HISTORY:]
            self._resolve(key, merged)
            # Efficiency: with a 6-month history a refit costs real time, so
            # skip it when nothing changed — same bar AND the live bar hasn't
            # moved — and serve the cached forecast instead.
            model = self._models.get(key)
            if model is not None and merged:
                lf = model.get("last_forecast") or {}
                last_date = str(merged[-1][0])
                last_close = float(merged[-1][4])
                if lf.get("base_date") == last_date and lf.get("base_close"):
                    moved = abs(last_close - float(lf["base_close"])) / max(
                        1e-9, abs(float(lf["base_close"])))
                    if moved < 0.0001:
                        return self._forecast(symbol, key, interval, model,
                                              self._track.get(key, []))
            return self._fit_and_predict(symbol, key, interval, merged)

    @staticmethod
    def _date_of(c) -> str:
        """The date string of a Candle object or a merged [date, ...] row."""
        d = getattr(c, "date", None)
        if d is not None:
            return str(d)
        try:
            return str(c[0])
        except (TypeError, IndexError):
            return ""

    def _merge(self, old: list, new: list) -> list:
        """Dedupe by date (newer candle wins), keep chronological order."""
        by_date = {self._date_of(c): list(c) for c in old}
        for c in new:
            d = self._date_of(c)
            by_date[d] = [d, float(c.open), float(c.high), float(c.low),
                          float(c.close), float(c.volume)]
        return [by_date[d] for d in sorted(by_date)]

    def _resolve(self, key: str, hist: list) -> None:
        """Mark earlier forecasts resolved against the FIRST candle strictly
        after the forecast's base candle, and record whether the direction and
        magnitude were right. This keeps the track record honest: a 5-minute
        forecast is scored against the actual next 5-minute bar, not against
        wherever the market happens to be now."""
        if not hist:
            return
        pending = [e for e in self._track.get(key, []) if not e.get("resolved")]
        if not pending:
            return
        closes_by_date = {str(r[0]): float(r[4]) for r in hist}
        dates = sorted(closes_by_date)
        for e in pending:
            base = e.get("base_date", "")
            nxt = next((d for d in dates if d > base), None)
            if nxt is None:
                continue  # next candle not here yet - keep waiting
            move = closes_by_date[nxt] - float(e["base_close"])
            e["realized"] = round(move, 2)
            flat_tol = float(e.get("flat_tol") or _FLAT_TOL_BASE)
            direction = e["direction"]
            e["win"] = bool(
                (direction == "UP" and move > 0.0)
                or (direction == "DOWN" and move < 0.0)
                or (direction == "FLAT" and abs(move) <= flat_tol))
            e["resolved"] = True
            e["resolved_at"] = datetime.now().isoformat(timespec="seconds")

    # ------------------------------------------------------- fit + predict --
    def _fit_and_predict(self, symbol: str, key: str, interval: str,
                         hist: list) -> dict:
        candles = self._as_candles(hist)
        rows = _feature_rows(candles)
        last_close = float(hist[-1][4])
        last_date = str(hist[-1][0])
        base = self._base_forecast(symbol, key, interval, hist)
        if len(rows) < cfg.LIVE_LEARNER_MIN_SAMPLES:
            return {**base, "available": False,
                    "reason": (f"need at least {cfg.LIVE_LEARNER_MIN_SAMPLES} "
                               f"candles to train (have {len(hist)})")}

        xs = [r[0] for r in rows]
        ys = [r[1] for r in rows]
        means, stds = _standardize(xs)
        X = [[1.0] + [(f[j] - means[j]) / stds[j] for j in range(len(f))]
             for f in xs]
        # Recency-weighted fits: recent bars matter more, but every bar in the
        # window still trains the model.
        wts = _recency_weights(len(X), cfg.LIVE_LEARNER_RECENCY_HALF_LIFE_DAYS,
                               interval)
        wlin = _ridge(X, ys, lam=0.5, w=wts)
        # The logistic (direction-probability) fit is capped so refits on
        # multi-month histories stay fast; the ridge uses everything.
        cap = cfg.LIVE_LEARNER_LOGISTIC_MAX_ROWS
        Xl, yl, wl = X[-cap:], [1 if y > 0.0 else 0 for y in ys][-cap:], wts[-cap:]
        wlog = _logistic(Xl, yl, lam=0.5, w=wl)

        feats = _features_at(candles, len(candles) - 1)
        x = [1.0] + [(feats[j] - means[j]) / stds[j]
                     for j in range(len(feats))]
        y_hat = sum(wlin[j] * x[j] for j in range(len(wlin)))
        z = sum(wlog[j] * x[j] for j in range(len(wlog)))
        p_up = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))

        # Probability calibration from the training data itself: pull the
        # reported probability toward the realized up-rate of its bin.
        probs_l = [1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, zz))))
                   for zz in (sum(wlog[j] * row[j] for j in range(len(wlog)))
                              for row in Xl)]
        calib = _calibrate(list(probs_l), yl)
        p_up = _apply_calibration(p_up, calib)

        # expected points move (signed), FLAT when it's sub-tick tiny
        flat_tol = max(_FLAT_TOL_BASE, last_close * _FLAT_TOL_REL)
        pts = y_hat * last_close
        if abs(pts) <= flat_tol:
            direction, pts_out = "FLAT", 0.0
        else:
            direction = "UP" if pts > 0 else "DOWN"
            pts_out = pts
        confidence = max(p_up, 1.0 - p_up)

        # Learn from the MAGNITUDE of past prediction errors: if the model
        # systematically overshoots or undershoots the actual move, rescale the
        # forecast toward the realized ratio (|actual move| / |predicted move|),
        # blended in more strongly as more forecasts resolve.
        tr = self._track.get(key, [])
        resolved = [e for e in tr if e.get("resolved")]
        wins = sum(1 for e in resolved if e["win"])
        win_rate = wins / len(resolved) if resolved else None
        magnitude_scale = 1.0
        ratio = 1.0
        if resolved:
            pred_mag = sum(abs(float(e.get("points") or 0.0)) for e in resolved)
            real_mag = sum(abs(float(e.get("realized") or 0.0)) for e in resolved)
            if pred_mag > 0:
                ratio = real_mag / pred_mag
                alpha = min(0.8, len(resolved) / 50.0)
                magnitude_scale = 1.0 + alpha * (ratio - 1.0)
                magnitude_scale = max(0.5, min(2.0, magnitude_scale))
        if abs(magnitude_scale - 1.0) > 0.05:
            pts_out *= magnitude_scale
            if ratio < 1.0:
                why = "bot was overshooting the actual move"
            else:
                why = "bot was undershooting the actual move"
            magnitude_note = (
                f"learned scale {magnitude_scale:.2f}x from {len(resolved)} "
                f"resolved forecasts — {why}")
        else:
            magnitude_note = None

        # self-calibration: a track record worse than chance shrinks the call
        calibrated = False
        note = magnitude_note
        if resolved and win_rate is not None and win_rate < 0.45 \
                and len(resolved) >= 15:
            pts_out *= 0.7
            confidence = 0.5 + (confidence - 0.5) * 0.7
            calibrated = True
            shrink_note = (f"calibrated down: recent accuracy {win_rate*100:.0f}% "
                           f"({wins}/{len(resolved)}) is below chance")
            note = (note + " · " if note else "") + shrink_note

        model = {
            "symbol": symbol.upper(), "interval": interval,
            "samples": len(rows), "means": means, "stds": stds,
            "wlin": wlin, "wlog": wlog, "calib": calib,
            "history": {"start": str(hist[0][0]), "end": last_date},
            "recency_half_life_days": cfg.LIVE_LEARNER_RECENCY_HALF_LIFE_DAYS,
            "trained_at": datetime.now(IST).isoformat(timespec="seconds"),
            "last_forecast": {
                "base_date": last_date, "base_close": last_close,
                "direction": direction, "points": round(pts_out, 1),
                "prob_up": round(p_up, 4), "confidence": round(confidence, 4),
                "calibrated": calibrated, "note": note,
                "magnitude_scale": round(magnitude_scale, 3),
            },
        }
        self._models[key] = model

        # record the forecast once per base candle (not every refresh tick)
        if not tr or tr[-1].get("base_date") != last_date \
                or tr[-1].get("resolved"):
            tr.append({
                "ts": datetime.now().isoformat(timespec="seconds"),
                "base_date": last_date, "base_close": last_close,
                "direction": direction, "points": round(pts_out, 1),
                "prob_up": round(p_up, 4), "flat_tol": round(flat_tol, 2),
                "resolved": False, "win": None, "realized": None,
            })
            self._track[key] = tr[-cfg.LIVE_LEARNER_MAX_TRACK:]
        self._save()
        return self._forecast(symbol, key, interval, model, tr)

    def _base_forecast(self, symbol: str, key: str, interval: str,
                       hist: list) -> dict:
        return {
            "symbol": symbol.upper(), "interval": interval,
            "interval_label": _interval_label(interval),
            "available": False, "direction": "FLAT", "points": 0,
            "spot": round(float(hist[-1][4]), 2) if hist else None,
            "last_candle": str(hist[-1][0]) if hist else None,
            "samples": 0, "trained_at": None, "prob_up": None,
            "confidence": None, "predicted_close": None,
            "track": None, "calibrated": False, "note": None,
            "reason": "no data",
        }

    def _forecast(self, symbol: str, key: str, interval: str,
                  model: dict, track: list) -> dict:
        lf = model["last_forecast"]
        resolved = [e for e in track if e.get("resolved")]
        wins = sum(1 for e in resolved if e["win"])
        errs = [abs(e["points"] - e["realized"]) for e in resolved
                if e.get("realized") is not None]
        base_close = lf["base_close"]
        pts = lf["points"]
        if lf["direction"] == "DOWN":
            pts = -abs(pts)
        elif lf["direction"] == "FLAT":
            pts = 0.0
        return {
            "symbol": symbol.upper(), "interval": interval,
            "interval_label": _interval_label(interval),
            "available": True,
            "direction": lf["direction"],
            "points": round(pts, 1),
            "spot": round(base_close, 2),
            "last_candle": lf["base_date"],
            "predicted_close": round(base_close + pts, 2),
            "prob_up": lf["prob_up"],
            "confidence": lf["confidence"],
            "samples": model["samples"],
            "trained_at": model["trained_at"],
            "history": dict(model.get("history") or {}),
            "calibrated": lf["calibrated"],
            "note": lf["note"],
            "magnitude_scale": lf.get("magnitude_scale", 1.0),
            "track": {
                "resolved": len(resolved), "wins": wins,
                "win_rate": round(wins / len(resolved), 3) if resolved else None,
                "mean_abs_error": round(sum(errs) / len(errs), 2) if errs else None,
                "by_direction": _by_direction(resolved),
            },
        }

    # -------------------------------------------------------------- stats --
    def stats(self) -> dict:
        """Public view for /api/learning — what the live model has learned."""
        with self._lock:
            models = {}
            track = {}
            for key in sorted(set(self._models) | set(self._track)):
                m = self._models.get(key)
                models[key] = {
                    "symbol": m["symbol"], "interval": m["interval"],
                    "samples": m["samples"], "trained_at": m["trained_at"],
                    "history": m.get("history"),
                    "last_forecast": m.get("last_forecast"),
                } if m else None
                tr = self._track.get(key, [])
                resolved = [e for e in tr if e.get("resolved")]
                wins = sum(1 for e in resolved if e["win"])
                errs = [abs(e["points"] - e["realized"]) for e in resolved
                        if e.get("realized") is not None]
                track[key] = {
                    "total": len(tr), "resolved": len(resolved),
                    "wins": wins,
                    "win_rate": round(wins / len(resolved), 3) if resolved else None,
                    "mean_abs_error": round(sum(errs) / len(errs), 2) if errs else None,
                    "by_direction": _by_direction(resolved),
                    "recent": [{"base_date": e["base_date"],
                                "direction": e["direction"],
                                "points": e["points"],
                                "realized": e.get("realized"),
                                "win": e.get("win"),
                                "resolved": e.get("resolved")}
                               for e in tr[-10:]],
                }
            return {
                "enabled": bool(self.path),
                "path": self.path or "",
                "models": models,
                "track": track,
            }

    def __len__(self) -> int:
        with self._lock:
            return len(self._history)


def _interval_label(interval: str) -> str:
    if interval == "1day":
        return "1 day"
    m = interval.replace("minute", "")
    if m.isdigit():
        return f"{m} min"
    return interval


def _by_direction(resolved: list[dict]) -> dict:
    """Track-record win rates split by forecast direction (UP / DOWN / FLAT),
    so the model's accuracy on down-moves is visible and learned separately
    from its up-moves — the bot trains both sides of the market."""
    out: dict[str, dict] = {}
    for d in ("UP", "DOWN", "FLAT"):
        rs = [e for e in resolved if e.get("direction") == d]
        if not rs:
            continue
        wins = sum(1 for e in rs if e.get("win"))
        out[d] = {"resolved": len(rs), "wins": wins,
                  "win_rate": round(wins / len(rs), 3)}
    return out


__all__ = ["LiveLearner", "_FEATURE_NAMES"]
