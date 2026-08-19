"""Trade rules checklist — strict option-buying rules.

Rule 1 — Never buy only on price crossing (breakout is not enough).
For a CE BUY, ALL THREE must align (sellers covering):
    1. Spot moving UP (spot > resistance / broke above)
    2. CE Premium increasing (vs previous snapshot)
    3. CE OI decreasing (writers covering)

For a PE BUY, ALL THREE must align (sellers covering):
    1. Spot moving DOWN (spot < support / broke below)
    2. PE Premium increasing (vs previous snapshot)
    3. PE OI decreasing (writers covering)

Entry timing (Rule 2): Breakout → small pullback → rejection of key level →
premium starts rising again. This is the "retest & confirm" pattern.

Hard blocks (any one blocks the trade):
    1. Spot in the middle of the range (no breakout either side)
    2. Premium already exploded 30%+ vs previous snapshot
    3. Breakout but OI increasing against you (unconfirmed)
    4. Very far OTM (>3 strike intervals from spot)
    5. Major event/news candle without confirmation

Deterministic, standard library only. Premium/volume checks need `prev_chain`.
"""

from __future__ import annotations

from trading_bot import config as cfg
from trading_bot.core.models import Candle, OptionChain, OptionLeg


def check_trade_rules(chain: OptionChain, reports: list, direction: str,
                      candles: list[Candle] | None = None,
                      prev_chain: OptionChain | None = None,
                      strike: float | None = None) -> dict:
    """Evaluate the strict buy rules for the proposed direction.
    Returns evaluated=False for NO TRADE / unknown direction."""
    if direction not in ("BUY CALL", "BUY PUT"):
        return {"direction": direction, "evaluated": False, "passed": 0,
                "required": 3, "ok": False, "conditions": [], "blocks": []}

    candles = candles or []
    by_name = {r.agent: r for r in reports}
    chain_rep = by_name.get("option_chain_analysis")
    support = (chain_rep.details.get("support_strike")
               if chain_rep and chain_rep.data_ok else None)
    resistance = (chain_rep.details.get("resistance_strike")
                  if chain_rep and chain_rep.data_ok else None)

    interval = chain.strike_interval() or 50.0
    spot = chain.spot
    side = "CE" if direction == "BUY CALL" else "PE"
    strike = strike or _round_to_interval(spot, interval)
    leg = _leg_at(chain, strike, side)
    prev_leg = _leg_at(prev_chain, strike, side) if prev_chain else None

    # ---- THREE CORE CONDITIONS (ALL must pass) ----
    if direction == "BUY CALL":
        # 1. Spot broke above resistance / moving up
        spot_up = resistance is not None and spot > resistance
        # 2. CE premium increasing
        prem_up = _premium_up(leg, prev_leg)
        # 3. CE OI decreasing
        oi_down = leg is not None and leg.cioi < 0

        conditions = [
            _cond("Spot broke above resistance / moving UP",
                  spot_up,
                  _wall_detail("above", spot, resistance)),
            _cond("CE Premium increasing vs previous snapshot",
                  prem_up,
                  _premium_detail(leg, prev_leg, "CE")),
            _cond("CE OI decreasing (writers covering)",
                  oi_down,
                  _oi_detail(leg, "CE")),
        ]
    else:
        # PE BUY
        # 1. Spot broke below support / moving down
        spot_down = support is not None and spot < support
        # 2. PE premium increasing
        prem_up = _premium_up(leg, prev_leg)
        # 3. PE OI decreasing
        oi_down = leg is not None and leg.cioi < 0

        conditions = [
            _cond("Spot broke below support / moving DOWN",
                  spot_down,
                  _wall_detail("below", spot, support)),
            _cond("PE Premium increasing vs previous snapshot",
                  prem_up,
                  _premium_detail(leg, prev_leg, "PE")),
            _cond("PE OI decreasing (writers covering)",
                  oi_down,
                  _oi_detail(leg, "PE")),
        ]

    # ---- ENTRY TIMING: Retest & Confirm (bonus condition, not required but signals better entry) ----
    if direction == "BUY CALL" and resistance is not None:
        retest_ok = _retest_ok(candles, resistance, up=True)
        conditions.append(_cond("Resistance retest held (pullback rejected, premium rising again)",
                                retest_ok,
                                _retest_detail(candles, resistance, up=True)))
    elif direction == "BUY PUT" and support is not None:
        retest_ok = _retest_ok(candles, support, up=False)
        conditions.append(_cond("Support retest failed (pullback rejected, premium rising again)",
                                retest_ok,
                                _retest_detail(candles, support, up=False)))

    # ---- HARD BLOCKS ----
    blocks = _no_buy_blocks(chain, reports, direction, strike, leg, prev_leg,
                            candles, support, resistance)

    passed = sum(1 for c in conditions if c["passed"])
    # Core 3 conditions are mandatory; retest is bonus
    core_passed = sum(1 for c in conditions[:3] if c["passed"])
    blocked = [b for b in blocks if b["blocked"]]

    # OK only if ALL 3 core conditions pass AND no hard blocks
    ok = (core_passed == 3) and not blocked

    return {
        "direction": direction,
        "evaluated": True,
        "strike": strike,
        "side": side,
        "required": 3,
        "passed": passed,
        "core_passed": core_passed,
        "ok": ok,
        "conditions": conditions,
        "blocks": blocks,
    }


# ---------------------------------------------------------------------------
# Condition helpers
# ---------------------------------------------------------------------------
def _cond(rule: str, passed: bool | None, detail: str) -> dict:
    """passed=None means N/A (previous snapshot missing)."""
    return {"rule": rule, "passed": bool(passed), "na": passed is None,
            "detail": detail}


def _premium_up(leg: OptionLeg | None, prev_leg: OptionLeg | None):
    """Premium increasing vs previous snapshot (>1%). N/A without prev."""
    if leg is None or prev_leg is None or not prev_leg.ltp:
        return None
    return leg.ltp > prev_leg.ltp * 1.01


def _retest_ok(candles: list[Candle], level: float | None, up: bool):
    """Retest & confirm pattern:
    Breakout → pullback to level → rejection (close back in breakout direction).

    up=True (CE): broke above resistance, dipped to test it, closed above.
    up=False (PE): broke below support, rose to test it, closed below.
    """
    if level is None or len(candles) < 6:
        return None
    recent = candles[-6:]
    last = candles[-1]
    if up:
        # Broke above, then dipped to level, now closing above = retest held
        broke_out = any(c.close > level for c in recent)
        dipped = any(c.low <= level for c in recent)
        holding = last.close > level
        return bool(broke_out and dipped and holding)
    else:
        # Broke below, then rose to level, now closing below = retest failed
        broke_down = any(c.close < level for c in recent)
        rose = any(c.high >= level for c in recent)
        holding = last.close < level
        return bool(broke_down and rose and holding)


def _news_candle(candles: list[Candle]) -> bool:
    """Last candle is a 2.5x range / 4x volume outlier with no confirmation."""
    if len(candles) < 12:
        return False
    last = candles[-1]
    prev = candles[-11:-1]
    avg_range = sum(c.high - c.low for c in prev) / len(prev)
    avg_vol = sum(c.volume for c in prev) / len(prev)
    if avg_range <= 0:
        return False
    if last.high - last.low > 2.5 * avg_range:
        return True
    if avg_vol > 0 and last.volume > 4 * avg_vol:
        return True
    return False


def _no_buy_blocks(chain, reports, direction, strike, leg, prev_leg,
                   candles, support, resistance) -> list[dict]:
    """Hard blocks — any one blocks the trade."""
    spot = chain.spot
    interval = chain.strike_interval() or 50.0
    side = "CE" if direction == "BUY CALL" else "PE"
    blocks = []

    # 1. Spot in middle of range (no breakout either side)
    if support is not None and resistance is not None and support < spot < resistance:
        blocks.append(_block(
            "Spot in middle of range (no breakout)",
            f"spot {spot:,.0f} inside {support:,.0f}-{resistance:,.0f} — no breakout"))

    # 2. Premium exploded 30%+ vs previous snapshot
    if leg and prev_leg and prev_leg.ltp > 0:
        chg = (leg.ltp - prev_leg.ltp) / prev_leg.ltp
        if chg >= 0.30:
            blocks.append(_block(
                "Premium exploded 30%+",
                f"{side} premium +{chg*100:.0f}% ({prev_leg.ltp:,.2f}→{leg.ltp:,.2f})"))

    # 3. Breakout but OI increasing against you (unconfirmed)
    if direction == "BUY CALL" and resistance is not None and spot > resistance:
        if leg and leg.cioi > 0:
            blocks.append(_block(
                "Breakout but OI increasing against you",
                f"spot {spot:,.0f} > resistance {resistance:,.0f} yet CE OI +{leg.cioi:,.0f}"))
    if direction == "BUY PUT" and support is not None and spot < support:
        if leg and leg.cioi > 0:
            blocks.append(_block(
                "Breakout but OI increasing against you",
                f"spot {spot:,.0f} < support {support:,.0f} yet PE OI +{leg.cioi:,.0f}"))

    # 4. Very far OTM (>3 intervals)
    dist = abs(spot - strike) / interval if interval else 0.0
    if dist > 3.0:
        blocks.append(_block(
            "Very far OTM",
            f"{direction} strike {strike:,.0f} is {dist:.0f} intervals from spot {spot:,.0f}"))

    # 5. Major event/news candle without confirmation
    if _news_candle(candles):
        last = candles[-1]
        blocks.append(_block(
            "News candle without confirmation",
            f"last candle {last.date} range {last.high-last.low:,.0f} vol {last.volume:,.0f}"))

    return blocks


# ---------------------------------------------------------------------------
# Detail strings
# ---------------------------------------------------------------------------
def _wall_detail(rel: str, spot: float, level) -> str:
    if level is None:
        return f"spot {spot:,.0f} - no wall detected"
    pos = "above" if spot > level else ("below" if spot < level else "at")
    return f"spot {spot:,.0f} vs {rel} wall {level:,.0f} (currently {pos})"


def _oi_detail(leg, side: str) -> str:
    if leg is None:
        return f"no {side} leg data at strike"
    if leg.cioi < 0:
        return f"{side} OI fell {leg.cioi:,.0f} (writers covering)"
    return f"{side} OI rose {leg.cioi:+,.0f} (writers adding)"


def _premium_detail(leg, prev_leg, side: str) -> str:
    if leg is None or prev_leg is None or not prev_leg.ltp:
        return "N/A - needs previous snapshot (enable server polling)"
    chg = (leg.ltp - prev_leg.ltp) / prev_leg.ltp
    return f"{side} premium {prev_leg.ltp:,.2f} -> {leg.ltp:,.2f} ({chg:+.1%})"


def _retest_detail(candles, level, up) -> str:
    if level is None or len(candles) < 6:
        return "not enough candle data"
    last = candles[-1]
    if up:
        return f"last close {last.close:,.0f} vs wall {level:,.0f} (low {last.low:,.0f})"
    return f"last close {last.close:,.0f} vs floor {level:,.0f} (high {last.high:,.0f})"


def _block(rule: str, detail: str) -> dict:
    return {"rule": rule, "blocked": True, "detail": detail}


# ---------------------------------------------------------------------------
# Small chain helpers
# ---------------------------------------------------------------------------
def _leg_at(chain: OptionChain | None, strike: float, side: str):
    if chain is None:
        return None
    for st in chain.strikes:
        if abs(st.strike - strike) < 1e-6:
            return st.ce if side == "CE" else st.pe
    return None


def _round_to_interval(spot: float, interval: float) -> float:
    return round(spot / interval) * interval if interval else spot


__all__ = ["check_trade_rules"]