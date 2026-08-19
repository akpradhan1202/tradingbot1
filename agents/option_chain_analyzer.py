"""Agent 3 — "Analyse option chain data".

Reads the option chain and produces a directional view from four classic
indicators:

  * Put-Call Ratio (PCR)   — contrarian: heavy put OI (PCR >> 1) usually means
    crowded downside protection -> bullish for spot; the mirror for calls.
  * Max Pain                — the strike where option buyers lose the most;
    price tends to get pulled towards it by expiry.
  * OI walls                — the biggest put wall (support) and call wall
    (resistance); proximity of spot to each wall sets the bias.
  * IV level                — very high IV means premium is expensive for
    option *buyers*; this dampens confidence rather than the score.
  * Greeks (Delta/Gamma)    — net delta exposure (who holds directional
    pressure), dealer gamma sign (pinning vs squeeze risk) and the gamma
    flip level (where moves accelerate).
"""

from __future__ import annotations

import math

from .base import Agent
from trading_bot import config as cfg
from trading_bot.core.greeks import chain_greeks, greeks_regime
from trading_bot.core.indicators import clamp, squash
from trading_bot.core.models import AgentReport, MarketContext, OptionChain

_WEIGHTS = cfg.CHAIN_WEIGHTS  # pcr / max_pain / oi_walls


class OptionChainAnalyzer(Agent):
    name = "option_chain_analysis"

    def run(self, ctx: MarketContext) -> AgentReport:
        chain: OptionChain = ctx.chain
        spot = chain.spot

        ce_oi, pe_oi = chain.total_oi("CE"), chain.total_oi("PE")
        ce_cioi, pe_cioi = chain.total_cioi("CE"), chain.total_cioi("PE")
        pcr = pe_oi / ce_oi if ce_oi > 0 else 0.0
        pcr_cioi = pe_cioi / ce_cioi if ce_cioi > 0 else 0.0

        # 1. PCR (contrarian)
        pcr_score = clamp(squash(pcr - 1.0, 0.35))
        #    e.g. PCR 1.4 -> +0.75 bullish; PCR 0.6 -> -0.75 bearish

        # 2. Max pain
        mp = _max_pain(chain)
        mp_diff = (spot - mp) / spot if mp else 0.0
        mp_score = clamp(-squash(mp_diff, 0.01))  # spot above max pain -> bearish pull

        # 3. OI walls (support / resistance)
        sup_strike, sup_oi = _max_oi_strike(chain, "PE")
        res_strike, res_oi = _max_oi_strike(chain, "CE")
        dist_sup = (spot - sup_strike) / spot if sup_strike else 0.0   # +ve: support below
        dist_res = (res_strike - spot) / spot if res_strike else 0.0   # +ve: resistance above
        walls_score = clamp(squash((dist_res - dist_sup) * 100, 0.6))

        # 3b. Greeks (delta / gamma) — dealer hedging pressure
        g = chain_greeks(chain)
        greeks_score, greek_flags = _greeks_score(g, spot)

        score = clamp(
            _WEIGHTS["pcr"] * pcr_score
            + _WEIGHTS["max_pain"] * mp_score
            + _WEIGHTS["oi_walls"] * walls_score
            + _WEIGHTS.get("greeks", 0.0) * greeks_score
        )

        # 4. IV — for option BUYERS high IV is a cost, not a bias
        atm_iv = _atm_iv(chain)
        risk_flags: list[str] = []
        confidence = clamp(0.6 + 0.25 * min(1.0, abs(spot - mp) / spot * 100))
        if atm_iv is not None:
            if atm_iv >= cfg.VERY_HIGH_IV_THRESHOLD:
                confidence *= 0.6
                risk_flags.append(f"VERY HIGH IV {atm_iv*100:.0f}% - premium expensive")
            elif atm_iv >= cfg.HIGH_IV_THRESHOLD:
                confidence *= 0.85
                risk_flags.append(f"HIGH IV {atm_iv*100:.0f}% - premium costly for buyers")

        bias = "bullish" if score > 0.15 else ("bearish" if score < -0.15 else "neutral")
        flip_txt = f"gamma flip {g['gamma_flip_strike']:,.0f}" if g.get("gamma_flip_strike") else "no gamma flip"
        summary = (
            f"PCR {pcr:.2f} ({'puts heavy' if pcr > 1 else 'calls heavy'}), "
            f"max pain {mp:,.0f} ({'above' if mp > spot else 'below'} spot), "
            f"put wall {sup_strike:,.0f} / call wall {res_strike:,.0f}; "
            f"net delta {g['net_delta_lots']:+,} lots, {flip_txt}"
        )
        risk_flags.extend(greek_flags)
        details = {
            "pcr_oi": round(pcr, 3),
            "pcr_cioi": round(pcr_cioi, 3),
            "pcr_score": round(pcr_score, 3),
            "max_pain": mp,
            "spot_vs_maxpain_pct": round(mp_diff * 100, 3),
            "max_pain_score": round(mp_score, 3),
            "support_strike": sup_strike,
            "support_oi": round(sup_oi),
            "resistance_strike": res_strike,
            "resistance_oi": round(res_oi),
            "walls_score": round(walls_score, 3),
            "atm_iv": round(atm_iv, 4) if atm_iv else None,
            "risk_flags": risk_flags,
            "greeks": {
                "net_delta_lots": g["net_delta_lots"],
                "net_gamma": g["net_gamma"],
                "gamma_flip_strike": g["gamma_flip_strike"],
                "theta_per_day": g["theta_per_day"],
                "theta_per_contract": g["theta_per_contract"],
                "atm_call_delta": (g["atm_call"] or {}).get("delta"),
                "atm_put_delta": (g["atm_put"] or {}).get("delta"),
            },
            "top_strikes": _top_strikes(chain, 8),
        }
        return AgentReport(agent=self.name, score=round(score, 3), confidence=round(confidence, 3),
                           bias=bias, summary=summary, details=details, data_ok=True)


# ---------------------------------------------------------------------------
def _greeks_score(g: dict, spot: float) -> tuple[float, list[str]]:
    """Turn chain greeks into a directional score + caution flags (writer view).

    * Net delta exposure (lots): put writers are long delta (support) ->
      positive = bullish floor; call writers are short delta (cap) ->
      negative = bearish ceiling. Mirrors the OI-wall logic.
    * Gamma balance: call-gamma dominance (positive) means call walls above
      pin upside (mild bearish); put-gamma dominance (negative) cushions
      downside (mild bullish).
    * ATM delta skew: call delta well above 0.5 signals bullish skew.
    """
    flags: list[str] = []
    net_d = g.get("net_delta_lots", 0.0) or 0.0
    flip = g.get("gamma_flip_strike")
    net_g = g.get("net_gamma", 0.0) or 0.0

    score = squash(net_d / 200000.0, 1.0)          # e.g. +250k lots -> ~+0.9
    if net_d > 0:
        flags.append(f"NET LONG DELTA {net_d:+,} lots - put writing dominates (support)")
    elif net_d < 0:
        flags.append(f"NET SHORT DELTA {net_d:+,} lots - call writing dominates (cap)")

    if net_g > 0:
        score -= 0.08        # call-gamma dominant: upside pinned near the walls
        flags.append("CALL GAMMA DOMINANT - upside may pin")
    elif net_g < 0:
        score += 0.08        # put-gamma dominant: downside cushioned
        flags.append("PUT GAMMA DOMINANT - downside cushioned")

    if flip is not None:
        flags.append(f"GAMMA FLIP {flip:,.0f}" + (" (above spot)" if spot < flip else " (below spot)"))

    ac = g.get("atm_call") or {}
    ad = ac.get("delta")
    if ad is not None:
        if ad > 0.55:
            score += 0.10
            flags.append(f"BULLISH DELTA SKEW - ATM call delta {ad:.2f}")
        elif ad < 0.45:
            score -= 0.10
            flags.append(f"BEARISH DELTA SKEW - ATM call delta {ad:.2f}")

    return clamp(score), flags


# ---------------------------------------------------------------------------
def _max_pain(chain: OptionChain) -> float:
    """Strike where the sum of intrinsic payouts to option buyers is smallest.

    For candidate expiry-price S, every call with strike K < S pays (S-K) and
    every put with strike K > S pays (K-S). The max-pain strike is the S with
    the smallest total payout."""
    best_strike, best_payout = 0.0, math.inf
    ce = {leg.strike: leg.oi for leg in chain.legs("CE")}
    pe = {leg.strike: leg.oi for leg in chain.legs("PE")}
    for st in chain.strikes:
        s = st.strike
        payout = 0.0
        for k, oi in ce.items():
            if s > k:
                payout += oi * (s - k)
        for k, oi in pe.items():
            if k > s:
                payout += oi * (k - s)
        if payout < best_payout:
            best_payout, best_strike = payout, s
    return best_strike


def _max_oi_strike(chain: OptionChain, side: str) -> tuple[float, float]:
    best_strike, best_oi = 0.0, -1.0
    for leg in chain.legs(side):
        if leg.oi > best_oi:
            best_oi, best_strike = leg.oi, leg.strike
    return best_strike, max(best_oi, 0.0)


def _atm_iv(chain: OptionChain) -> float | None:
    if not chain.strikes:
        return None
    nearest = min(chain.strikes, key=lambda s: abs(s.strike - chain.spot))
    ivs = [leg.iv for leg in (nearest.ce, nearest.pe) if leg and leg.iv]
    if not ivs:
        ivs = [leg.iv for leg in chain.legs("CE") + chain.legs("PE") if leg.iv]
    return sum(ivs) / len(ivs) if ivs else None


def _top_strikes(chain: OptionChain, n: int = 8) -> list[dict]:
    """Top `n` strikes by combined CE+PE OI, with OI/CIOI/IV per side."""
    rows = []
    for st in chain.strikes:
        ce_oi = st.ce.oi if st.ce else 0.0
        pe_oi = st.pe.oi if st.pe else 0.0
        if ce_oi + pe_oi <= 0:
            continue
        iv = None
        for leg in (st.ce, st.pe):
            if leg and leg.iv:
                iv = leg.iv
                break
        rows.append({
            "strike": st.strike,
            "ce_oi": ce_oi, "ce_cioi": st.ce.cioi if st.ce else 0.0,
            "pe_oi": pe_oi, "pe_cioi": st.pe.cioi if st.pe else 0.0,
            "iv": iv if iv is not None else 0.0,
        })
    rows.sort(key=lambda r: r["ce_oi"] + r["pe_oi"], reverse=True)
    return rows[:n]
