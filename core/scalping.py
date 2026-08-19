"""Quick-scalping plan builder — the "⚡ Quick scalp" section of AI Analysis.

A scalp is a fast, small-objective trade: enter at the current spot, take a
fixed ~50-point move (scaled proportionally for higher-priced indices like
SENSEX), and get out within roughly half an hour. Unlike the option trade
plan (which trades OI walls and premium), this is a pure spot trade on the
5-minute timeframe.

Direction comes from two independent votes:

  * the 5-minute live-learner forecast (UP / DOWN / FLAT with confidence)
  * the short-term trend: spot vs EMA20

The 5-min model dominates when it is confident (>= SCALP_MIN_CONFIDENCE);
otherwise the EMA20 trend is used alone. With no vote at all the plan says
NO TRADE and instead hands back the *reference* levels for both directions,
so the section stays useful while the market is flat.

The stop is structural (EMA20 or the nearest support/resistance wall) but is
clamped to [0.4x, 0.6x] of the target so the scalp keeps a sane risk/reward
(roughly 1:1.7 .. 1:2.5) — a razor-thin "structure" stop below a noisy
5-min bar is a guaranteed scratch.

Pure standard library, deterministic — no LLM involved.
"""

from __future__ import annotations

from trading_bot import config as cfg


def build_scalping_plan(spot: float, forecast: dict | None,
                        levels: dict | None, resistance: list | None,
                        support: list | None, symbol: str,
                        interval: float = 50.0) -> dict:
    """Build the quick-scalp plan dict.

    ``forecast`` is the live learner's next-candle dict (may be None).
    ``levels`` carries ema20/ema50 and 10-day high/low.
    ``resistance`` / ``support`` are OI-wall level dicts with ``strike``.
    """
    spot = float(spot)
    levels = levels or {}
    ema20 = levels.get("ema20")
    ema50 = levels.get("ema50")
    ema20 = float(ema20) if ema20 is not None else None
    ema50 = float(ema50) if ema50 is not None else None

    res_strikes = sorted({float(l["strike"]) for l in (resistance or [])
                          if l and l.get("strike") is not None})
    sup_strikes = sorted({float(l["strike"]) for l in (support or [])
                          if l and l.get("strike") is not None})
    near_res = min([s for s in res_strikes if s > spot], default=None)
    near_sup = max([s for s in sup_strikes if s < spot], default=None)

    # Target: SCALP_TARGET_POINTS scaled by spot (SENSEX ~78k gets ~3x the
    # NIFTY points for the same percentage move), rounded to the strike grid
    # so the number stays familiar.
    raw = cfg.SCALP_TARGET_POINTS * spot / cfg.SCALP_SPOT_BASE
    target_points = round(raw / interval) * interval if interval else raw
    if target_points <= 0:
        target_points = cfg.SCALP_TARGET_POINTS

    direction, conf, votes = _direction(spot, ema20, ema50, forecast)
    fc = _forecast_summary(forecast)

    if direction == "NO TRADE":
        return _no_trade(spot, symbol, target_points, ema20, ema50,
                         near_res, near_sup, votes, fc)

    up = direction == "BUY"
    stop_dist, stop_basis = _stop_distance(
        spot, ema20, ema50, near_res, near_sup, target_points, up)
    stop = round(spot - stop_dist, 2) if up else round(spot + stop_dist, 2)
    target = round(spot + target_points, 2) if up else round(spot - target_points, 2)
    rr = round(target_points / stop_dist, 2) if stop_dist > 0 else None

    plan = {
        "symbol": symbol,
        "spot": spot,
        "target_points": round(target_points, 1),
        "direction": direction,
        "entry": round(spot, 2),
        "target": target,
        "stop": stop,
        "stop_points": round(stop_dist, 1),
        "stop_basis": stop_basis,
        "risk_reward": f"1:{rr}" if rr else None,
        "confidence": round(conf, 3),
        "timeframe": "quick scalp · 15-30 min",
        "exit_rule": "Exit on the first 5-min close against you or after "
                     f"{cfg.INTRADAY_TIME_EXIT_CANDLES} candles (~30 min) — "
                     "this is a spot trade, not an options hold.",
        "reason": _reason(direction, spot, target, stop, stop_dist,
                          target_points, votes, fc),
        "forecast": fc,
        "alt": _opposite(spot, symbol, target_points, ema20, ema50,
                         near_res, near_sup, up, votes, fc),
    }
    return plan


# ---------------------------------------------------------------------------
# Direction vote
# ---------------------------------------------------------------------------
def _direction(spot: float, ema20: float | None, ema50: float | None,
               forecast: dict | None) -> tuple[str, float, list[str]]:
    votes: list[str] = []
    fc_vote = 0.0
    fc_conf = 0.0
    if forecast and forecast.get("available"):
        fc_conf = float(forecast.get("confidence") or 0.0)
        if forecast.get("direction") == "UP":
            fc_vote = 1.0
            votes.append(f"5-min model leans UP ({fc_conf * 100:.0f}% conf)")
        elif forecast.get("direction") == "DOWN":
            fc_vote = -1.0
            votes.append(f"5-min model leans DOWN ({fc_conf * 100:.0f}% conf)")
        else:
            votes.append("5-min model is FLAT (no move expected)")

    tech_vote = 0.0
    if ema20 is not None:
        if spot > ema20:
            tech_vote = 1.0
            votes.append(f"spot above EMA20 ({ema20:.0f})")
        elif spot < ema20:
            tech_vote = -1.0
            votes.append(f"spot below EMA20 ({ema20:.0f})")
        else:
            votes.append(f"spot sitting on EMA20 ({ema20:.0f})")

    if fc_vote != 0.0 and fc_conf >= cfg.SCALP_MIN_CONFIDENCE:
        score = 0.7 * fc_vote + 0.3 * tech_vote
        conf = min(0.9, max(fc_conf, 0.5 + 0.5 * abs(score)))
    elif tech_vote != 0.0:
        score = tech_vote
        conf = cfg.SCALP_MIN_CONFIDENCE
    else:
        score, conf = 0.0, 0.0

    if score >= cfg.SCALP_DIRECTION_THRESHOLD:
        return "BUY", conf, votes
    if score <= -cfg.SCALP_DIRECTION_THRESHOLD:
        return "SELL", conf, votes
    return "NO TRADE", conf, votes


# ---------------------------------------------------------------------------
# Stop placement
# ---------------------------------------------------------------------------
def _stop_distance(spot: float, ema20: float | None, ema50: float | None,
                   near_res: float | None, near_sup: float | None,
                   target_points: float, up: bool) -> tuple[float, str]:
    """Structural stop distance, clamped to [0.4x, 0.6x] of the target."""
    lo = target_points * cfg.SCALP_STOP_MIN_MULT
    hi = target_points * cfg.SCALP_STOP_MAX_MULT
    structural = None
    basis = None
    if up:
        # long scalp: exit below the trend line or the nearest support wall
        candidates = [(ema20, "EMA20"), (ema50, "EMA50"), (near_sup, "support wall")]
        for lvl, name in candidates:
            if lvl is not None and lvl < spot:
                structural = spot - lvl
                basis = name
                break
    else:
        candidates = [(ema20, "EMA20"), (ema50, "EMA50"), (near_res, "resistance wall")]
        for lvl, name in candidates:
            if lvl is not None and lvl > spot:
                structural = lvl - spot
                basis = name
                break
    if structural is None:
        dist = target_points * 0.5
        basis = "half-target hard stop"
    else:
        dist = min(max(structural, lo), hi)
        if dist == lo:
            basis += " (tightened buffer)"
        elif dist == hi:
            basis += " (capped risk)"
    return round(dist, 2), basis


# ---------------------------------------------------------------------------
# Text builders
# ---------------------------------------------------------------------------
def _forecast_summary(forecast: dict | None) -> dict | None:
    if not forecast or not forecast.get("available"):
        return None
    return {
        "direction": forecast.get("direction"),
        "points": forecast.get("points"),
        "prob_up": forecast.get("prob_up"),
        "confidence": forecast.get("confidence"),
        "predicted_close": forecast.get("predicted_close"),
    }


def _reason(direction: str, spot: float, target: float, stop: float,
            stop_dist: float, target_points: float, votes: list[str],
            fc: dict | None) -> str:
    up = direction == "BUY"
    arrow = "up" if up else "down"
    sign = "+" if up else "-"
    text = (f"Scalp {direction}: enter at spot {spot:,.1f}, ride {arrow} to "
            f"{target:,.1f} ({sign}{target_points:.0f} pts), stop at "
            f"{stop:,.1f} ({stop_dist:.0f} pts). ")
    if votes:
        text += " ".join(votes) + ". "
    if fc and fc.get("direction") == "FLAT":
        text += ("The 5-min model itself is flat — this is the technical "
                 "trend trade; treat it as lower confidence.")
    else:
        text += "Get out on a 5-min close against you — no holding for more than ~30 min."
    return text


def _opposite(spot: float, symbol: str, target_points: float,
              ema20: float | None, ema50: float | None,
              near_res: float | None, near_sup: float | None,
              up: bool, votes: list[str], fc: dict | None) -> dict:
    """The mirror scalp (BUY plan carries the SELL reference, and vice versa)."""
    opp_up = not up
    stop_dist, basis = _stop_distance(spot, ema20, ema50, near_res, near_sup,
                                      target_points, opp_up)
    stop = round(spot - stop_dist, 2) if opp_up else round(spot + stop_dist, 2)
    target = round(spot + target_points, 2) if opp_up else round(spot - target_points, 2)
    trig = ("spot reclaims above EMA20" if opp_up
            else "spot breaks below EMA20")
    return {
        "direction": "BUY" if opp_up else "SELL",
        "entry": round(spot, 2),
        "target": target,
        "stop": stop,
        "stop_points": round(stop_dist, 1),
        "stop_basis": basis,
        "label": (f"{'BUY' if opp_up else 'SELL'} reference — enter {spot:,.1f}, "
                  f"target {target:,.1f} (±{target_points:.0f} pts), stop {stop:,.1f} "
                  f"({stop_dist:.0f} pts) — take it only if {trig}."),
    }


def _no_trade(spot: float, symbol: str, target_points: float,
              ema20: float | None, ema50: float | None,
              near_res: float | None, near_sup: float | None,
              votes: list[str], fc: dict | None) -> dict:
    refs = []
    if near_res is not None:
        refs.append(f"a 5-min close above {near_res:,.0f} sets up a long scalp "
                    f"toward {near_res + target_points:,.0f}")
    if near_sup is not None:
        refs.append(f"a 5-min close below {near_sup:,.0f} sets up a short scalp "
                    f"toward {near_sup - target_points:,.0f}")
    reason = "No scalp edge right now — "
    reason += " ".join(votes) if votes else "no signal either way (flat tape)"
    reason += ". " + (" ".join(refs) if refs else
                      "Wait for a directional 5-min close before scalping.")
    return {
        "symbol": symbol,
        "spot": round(spot, 2),
        "target_points": round(target_points, 1),
        "direction": "NO TRADE",
        "entry": round(spot, 2),
        "target": None,
        "stop": None,
        "stop_points": None,
        "stop_basis": None,
        "risk_reward": None,
        "confidence": 0.0,
        "timeframe": "quick scalp · 15-30 min",
        "exit_rule": "Exit on the first 5-min close against you or after "
                     f"{cfg.INTRADAY_TIME_EXIT_CANDLES} candles (~30 min).",
        "reason": reason,
        "forecast": fc,
        "alt": None,
    }
