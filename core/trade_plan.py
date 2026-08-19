"""Trade plan builder — turns a directional signal into an actionable trade.

For a BUY CALL / BUY PUT the plan carries:

  * entry strike (ATM) + live premium (with bid/ask)
  * stop loss: a *structural* level (the option-seller stop-loss zone — the
    put-wall break for calls, the call-wall break for puts) plus a hard
    *premium* stop (default 35% premium loss)  * target: the next OI wall in the direction of the trade — purely
    data-driven, no minimum point floor (falls back to one strike step only
    when no wall exists in that direction)
    * estimated premium at target / at stop — the option is re-priced with
    Black-76 at those spots, so delta/gamma are baked into the numbers
  * the leg's greeks (delta / gamma / theta / vega), ATM IV and theta burn
  * seller positioning: OI walls, net writer flow and the seller SL map
  * the decision confidence: composite score + confidence + which of the
    four sub-signals (technical / option chain / price action / momentum)
    agree

Pure standard library. Deterministic — no LLM involved.
"""

from __future__ import annotations

from datetime import datetime

from trading_bot import config as cfg
from trading_bot.core.ai_analysis import format_oi_cr
from trading_bot.core.greeks import chain_greeks, days_to_expiry, leg_greeks
from trading_bot.core.models import OptionChain


def build_trade_plan(chain: OptionChain, reports: list, direction: str,
                     strike: float | None, score: float, confidence: float,
                     sub_signals: dict | None = None,
                     withheld_reason: str | None = None,
                     rules: dict | None = None) -> dict:
    """Build the trade plan dict. For NO TRADE it returns an inactive plan
    with the reason, so callers/UI always get a well-formed object."""
    spot = chain.spot
    interval = chain.strike_interval() or 50.0
    atm = strike if strike else round(spot / interval) * interval

    if direction not in ("BUY CALL", "BUY PUT"):
        reason = withheld_reason or (
            "Composite score is not directional - no edge either way.")
        by_name = {r.agent: r for r in reports}
        candle_rep = by_name.get("candle_pattern")
        tech_rep = by_name.get("technical_analysis")
        candle_analysis = None
        if candle_rep is not None:
            candle_analysis = {
                "score": float(candle_rep.score or 0.0),
                "direction": candle_rep.bias or "neutral",
                "summary": candle_rep.summary or "",
            }
        technical_analysis = None
        if tech_rep is not None:
            technical_analysis = {
                "score": float(tech_rep.score or 0.0),
                "direction": tech_rep.bias or "neutral",
                "summary": tech_rep.summary or "",
            }
        return {
            "active": False,
            "direction": direction,
            "symbol": chain.symbol,
            "spot": spot,
            "expiry": chain.expiry,
            "reason": reason,
            "analysis": ["No trade plan while the signal is NO TRADE. "
                         "The plan activates only on a directional signal."],
            "rules": _rules_summary(rules),
            "candle_analysis": candle_analysis,
            "technical_analysis": technical_analysis,
        }

    side = "CE" if direction == "BUY CALL" else "PE"
    by_name = {r.agent: r for r in reports}
    chain_rep = by_name.get("option_chain_analysis")
    seller_rep = by_name.get("option_seller_position")
    candle_rep = by_name.get("candle_pattern")
    tech_rep = by_name.get("technical_analysis")
    sl_map = _seller_sl_map(chain)

    # --- the leg -----------------------------------------------------------
    leg = _leg_at(chain, atm, side)
    entry_price = float(leg.ltp) if leg and leg.ltp else _repriced(chain, atm, spot, side)
    iv = leg.iv if leg and leg.iv else None
    days = days_to_expiry(chain.expiry)

    # --- levels -------------------------------------------------------------
    sup = (chain_rep.details.get("support_strike") if chain_rep else None) or 0.0
    res = (chain_rep.details.get("resistance_strike") if chain_rep else None) or 0.0

    # Data-driven target: the next OI wall in the trade's direction, at its
    # exact distance — no minimum point floor. When the reported wall sits
    # within one strike step of spot (the market pinned right on a wall), step
    # to the NEXT wall from the real chain so the trade keeps room. Only when
    # no wall exists at all does it fall back to one strike step.
    if direction == "BUY CALL":
        tgt = res if res and res > spot + interval else _next_wall(chain, "CE", spot, interval)
        target_points = (tgt - spot) if tgt else interval
        target_spot = spot + target_points
        pe_sl = (sl_map.get("pe_seller") or {}).get("sl_trigger")
        stop_spot = pe_sl if pe_sl else max(sup - interval, 0.0)
        stop_points = max(spot - stop_spot, 0.0)
        stop_label = "below put-wall support"
        target_label = "next call wall"
    else:
        tgt = sup if sup and 0 < sup < spot - interval else _next_wall(chain, "PE", spot, interval)
        target_points = (spot - tgt) if tgt else interval
        target_spot = spot - target_points
        ce_sl = (sl_map.get("ce_seller") or {}).get("sl_trigger")
        stop_spot = ce_sl if ce_sl else (res + interval)
        stop_points = max(stop_spot - spot, 0.0)
        stop_label = "above call-wall resistance"
        target_label = "next put wall"

    # --- Time-based exit: if expiry is <= TIME_EXIT_DAYS away, tighten targets/stops ---
    # Avoid holding to expiry where theta decay accelerates and OI walls dissolve
    if days <= cfg.TIME_EXIT_DAYS:
        target_points = target_points * cfg.TIME_EXIT_TARGET_MULT
        stop_points = max(0, stop_points * cfg.TIME_EXIT_STOP_MULT)
        target_spot = spot + target_points if direction == "BUY CALL" else spot - target_points
        stop_spot = spot - stop_points if direction == "BUY CALL" else spot + stop_points
        target_label += " (time-adjusted)"
        stop_label += " (time-adjusted)"

    # --- reprice the option at target / stop (delta+gamma via Black-76) -----
    # The model prices the leg with Black-76; we anchor its projections to the
    # actual traded entry premium so a quoted LTP that deviates from fair value
    # (stale print, wide spread) never produces a stop above the entry.
    model_entry = _repriced(chain, atm, spot, side, iv=iv, days=days)
    scale = (entry_price / model_entry) if model_entry > 0 else 1.0
    target_premium = _repriced(chain, atm, target_spot, side, iv=iv, days=days) * scale
    prem_at_stop = _repriced(chain, atm, stop_spot, side, iv=iv, days=days) * scale
    hard_stop_prem = round(entry_price * (1.0 - cfg.PREMIUM_STOP_LOSS_PCT), 2)
    effective_stop = round(max(prem_at_stop, hard_stop_prem), 2)
    risk = round(entry_price - effective_stop, 2)
    reward = round(target_premium - entry_price, 2)
    rr = (round(reward / risk, 2) if risk > 0 else None)

    # --- 5-strike ladder: ATM-2 .. ATM+2, each with its own buy price, ---
    # target and stop (same target/stop spot levels, re-priced per strike).
    strikes = _strike_ladder(chain, side, atm, interval, iv, days, spot,
                             target_spot, target_points, stop_spot, stop_points)

    # --- greeks + sellers ----------------------------------------------------
    greeks_all = chain_greeks(chain)
    leg_g = ((greeks_all.get("by_strike") or {}).get(atm, {}) or {}).get(side.lower())
    seller = _seller_block(seller_rep, chain_rep, sl_map)
    agreement, conf_text = _agreement(sub_signals or {}, direction, score, confidence)

    warnings: list[str] = []
    if seller.get("rangebound"):
        warnings.append("Straddle build-up - sellers expect a range; momentum trades riskier")
    atm_iv = greeks_all.get("atm_iv")
    if atm_iv is not None and atm_iv >= cfg.HIGH_IV_THRESHOLD:
        warnings.append(f"ATM IV {atm_iv*100:.0f}% - premium is expensive for buyers")
    theta = (leg_g or {}).get("theta") or 0.0
    if theta:
        warnings.append(f"Theta burns ~{abs(theta):.1f} pts/day per contract on this leg")

    analysis = _bullets(direction, side, atm, entry_price, target_spot, stop_spot,
                        target_points, stop_points, target_premium, effective_stop,
                        leg_g, greeks_all, seller, agreement, conf_text)

    return {
        "active": True,
        "direction": direction,
        "symbol": chain.symbol,
        "spot": spot,
        "expiry": chain.expiry,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "strike": atm,
        "side": side,
        "premium": {
            "entry": round(entry_price, 2),
            "bid": round(leg.bid, 2) if leg and leg.bid else None,
            "ask": round(leg.ask, 2) if leg and leg.ask else None,
            "stop": effective_stop,
            "target": round(target_premium, 2),
            "risk": risk,
            "reward": reward,
        },
        "levels": {
            "target_strike": round(target_spot / interval) * interval,
            "target_points": round(target_points, 1),
            "target_label": target_label,
            "stop_strike": round(stop_spot / interval) * interval,
            "stop_points": round(stop_points, 1),
            "stop_label": stop_label,
            "risk_reward": f"1:{rr:.1f}" if rr else None,
        },
        "strikes": strikes,
        "greeks": {
            "delta": leg_g and leg_g.get("delta"),
            "gamma": leg_g and leg_g.get("gamma"),
            "theta": leg_g and leg_g.get("theta"),
            "vega": leg_g and leg_g.get("vega"),
            "atm_iv": atm_iv,
            "theta_per_contract": greeks_all.get("theta_per_contract"),
            "net_delta_lots": greeks_all.get("net_delta_lots"),
            "net_gamma": greeks_all.get("net_gamma"),
            "gamma_flip_strike": greeks_all.get("gamma_flip_strike"),
        },
        "seller": seller,
        "confidence": {
            "score": round(confidence, 3),
            "composite": round(score, 3),
            "agreement": agreement,
            "summary": conf_text,
        },
        "analysis": analysis,
        "warnings": warnings,
        "rules": _rules_summary(rules),
        "candle_analysis": {
            "score": round(candle_rep.score, 3) if candle_rep else 0.0,
            "bias": candle_rep.bias if candle_rep else "neutral",
            "summary": candle_rep.summary if candle_rep else "—",
        } if candle_rep else None,
        "technical_analysis": {
            "score": round(tech_rep.score, 3) if tech_rep else 0.0,
            "bias": tech_rep.bias if tech_rep else "neutral",
            "summary": tech_rep.summary if tech_rep else "—",
        } if tech_rep else None,
    }


def _rules_summary(rules: dict | None) -> dict:
    """Compact rules block embedded in the plan: verdict + the failing pieces."""
    if not rules or not rules.get("evaluated"):
        return {"ok": False, "passed": 0, "required": 3, "conditions": [], "blocks": []}
    return {
        "ok": rules["ok"],
        "passed": rules["passed"],
        "required": rules["required"],
        "direction": rules["direction"],
        "conditions": rules["conditions"],
        "blocks": [b for b in rules["blocks"] if b["blocked"]],
    }


# ---------------------------------------------------------------------------
def _strike_ladder(chain: OptionChain, side: str, atm: float, interval: float,
                   iv: float | None, days: float, spot: float,
                   target_spot: float, target_points: float,
                   stop_spot: float, stop_points: float) -> list[dict]:
    """Five strikes around the ATM (ATM-2 .. ATM+2), each with its own buy
    price (live LTP or Black-76), target and stop re-priced per strike.
    The spot target/stop levels are the same for every strike; only the
    option premium at those levels differs (delta/gamma via Black-76)."""
    rows: list[dict] = []
    for i in (-2, -1, 0, 1, 2):
        k = atm + i * interval
        leg = _leg_at(chain, k, side)
        entry = float(leg.ltp) if leg and leg.ltp else _repriced(chain, k, spot, side, iv=iv, days=days)
        model_entry = _repriced(chain, k, spot, side, iv=iv, days=days)
        scale = (entry / model_entry) if model_entry > 0 else 1.0
        tgt_prem = _repriced(chain, k, target_spot, side, iv=iv, days=days) * scale
        stp_prem = _repriced(chain, k, stop_spot, side, iv=iv, days=days) * scale
        hard_stop = round(entry * (1.0 - cfg.PREMIUM_STOP_LOSS_PCT), 2)
        eff_stop = round(max(stp_prem, hard_stop), 2)
        risk = round(entry - eff_stop, 2)
        reward = round(tgt_prem - entry, 2)
        rows.append({
            "strike": k,
            "atm": k == atm,
            "buy_price": round(entry, 2),
            "bid": round(leg.bid, 2) if leg and leg.bid else None,
            "ask": round(leg.ask, 2) if leg and leg.ask else None,
            "target_strike": round(target_spot / interval) * interval,
            "target_points": round(target_points, 1),
            "target_premium": round(tgt_prem, 2),
            "stop_strike": round(stop_spot / interval) * interval,
            "stop_points": round(stop_points, 1),
            "stop_premium": eff_stop,
            "risk": risk,
            "reward": reward,
            "rr": round(reward / risk, 2) if risk > 0 else None,
        })
    return rows


# ---------------------------------------------------------------------------
def _next_wall(chain: OptionChain, side: str, spot: float,
               interval: float) -> float | None:
    """The NEAREST wall on `side` strictly one strike step beyond spot.

    Used when the primary wall sits essentially at spot (a pin): the target
    steps to the nearest next wall (with OI) so the trade keeps room,
    without imposing an arbitrary point floor and without leaping to the
    biggest OI wall across the whole chain."""
    legs = [l for l in chain.legs(side) if l.oi > 0]
    if side == "PE":
        cands = [l for l in legs if l.strike < spot - interval]
        if not cands:
            return None
        return max(cands, key=lambda l: l.strike).strike
    cands = [l for l in legs if l.strike > spot + interval]
    if not cands:
        return None
    return min(cands, key=lambda l: l.strike).strike


def _leg_at(chain: OptionChain, strike: float, side: str):
    for st in chain.strikes:
        if abs(st.strike - strike) < 1e-6:
            return st.ce if side == "CE" else st.pe
    return None


def _repriced(chain, strike: float, spot: float, side: str,
              iv: float | None = None, days: float | None = None) -> float:
    """Black-76 price of the leg at a different spot (target/stop)."""
    iv = iv or (chain_greeks(chain).get("atm_iv") or 0.20)
    days = days if days is not None else days_to_expiry(chain.expiry)
    return leg_greeks(spot, strike, days, iv, side)["price"]


def _seller_sl_map(chain: OptionChain) -> dict:
    try:
        from trading_bot.core.ai_analysis import build_seller_sl_map
        return build_seller_sl_map(chain)
    except Exception:  # noqa: BLE001 — never block the plan
        return {}


def _seller_block(seller_rep, chain_rep, sl_map: dict) -> dict:
    d = (seller_rep.details if seller_rep and seller_rep.data_ok else {})
    c = (chain_rep.details if chain_rep and chain_rep.data_ok else {})
    net = d.get("net_cioi") or 0
    flow = ("PUT writers adding" if net > 0
            else "CE writers adding" if net < 0 else "balanced")
    out = {
        "net_flow": net,
        "flow_direction": flow,
        "ce_wall": d.get("ce_writer_wall") or c.get("resistance_strike"),
        "pe_wall": d.get("pe_writer_wall") or c.get("support_strike"),
        "ce_wall_oi": c.get("resistance_oi"),
        "pe_wall_oi": c.get("support_oi"),
        "rangebound": bool(d.get("rangebound")),
        "pcr": c.get("pcr_oi"),
        "max_pain": c.get("max_pain"),
    }
    for key, side in (("ce_seller", "CE"), ("pe_seller", "PE")):
        e = sl_map.get(key) or {}
        out[f"{side.lower()}_defense"] = e.get("defense_low")
        out[f"{side.lower()}_sl_trigger"] = e.get("sl_trigger")
        out[f"{side.lower()}_hard_sl"] = e.get("hard_sl")
        out[f"{side.lower()}_wall_oi"] = e.get("oi")
    return out


def _agreement(sub_signals: dict, direction: str, score: float,
               confidence: float) -> tuple[list[str], str]:
    aligned = []
    for key, label in (("technical", "Technical"), ("option_chain", "Option Chain"),
                       ("price_action", "Price Action"), ("momentum", "Momentum")):
        sub = sub_signals.get(key)
        if sub and sub.get("direction") == direction:
            aligned.append(label)
    if not aligned:
        text = (f"Composite {score:+.3f} ({direction}) at {confidence*100:.0f}% confidence - "
                "the weighted vote is directional though no single sub-signal agrees.")
    else:
        text = (f"{direction} at {confidence*100:.0f}% confidence - supported by "
                + ", ".join(aligned) + ".")
    return aligned, text


def _bullets(direction, side, strike, entry_price, target_spot, stop_spot,
             target_points, stop_points, target_premium, effective_stop,
             leg_g, greeks_all, seller, agreement, conf_text) -> list[str]:
    b = [f"Decision: {direction} at {strike:,.0f} ({side}) - entry premium ~{entry_price:,.0f}.",
         conf_text]
    if agreement:
        b.append("Sub-signal agreement: " + ", ".join(agreement) + ".")
    b.append(f"Target: {target_spot:,.0f} ({target_points:.0f} pts) - "
             f"option est. {target_premium:,.0f} at target.")
    b.append(f"Stop: {stop_spot:,.0f} ({stop_points:.0f} pts) - structural invalidation; "
             f"premium stop {effective_stop:,.0f} (max {cfg.PREMIUM_STOP_LOSS_PCT*100:.0f}% loss).")
    if leg_g:
        b.append(f"Leg greeks: delta {leg_g.get('delta')}, gamma {leg_g.get('gamma')}, "
                 f"theta {leg_g.get('theta'):+.1f}/day, vega {leg_g.get('vega'):.1f}.")
    gd = greeks_all
    # gamma flip is None when no strike carries OI > 0 legs (e.g. a chain
    # snapshot right after close) — never crash the plan on it.
    flip = gd.get("gamma_flip_strike")
    flip_txt = f"{flip:,.0f}" if flip is not None else "n/a"
    b.append(f"Chain greeks: net delta {format_oi_cr(abs(gd['net_delta_lots']))} "
             f"{'long' if gd['net_delta_lots'] >= 0 else 'short'} (writer view), "
             f"gamma flip {flip_txt}.")
    if seller.get("pe_wall") and seller.get("ce_wall"):
        b.append(f"Sellers: put wall {seller['pe_wall']:,.0f} / call wall {seller['ce_wall']:,.0f}; "
                 f"flow: {seller['flow_direction']}.")
    if seller.get("pe_sl_trigger") or seller.get("ce_sl_trigger"):
        b.append(f"Seller SL map: puts defend {seller.get('pe_defense') or '-'} "
                 f"(trigger {seller.get('pe_sl_trigger') or '-'}), calls defend "
                 f"{seller.get('ce_defense') or '-'} (trigger {seller.get('ce_sl_trigger') or '-'}).")
    return b
