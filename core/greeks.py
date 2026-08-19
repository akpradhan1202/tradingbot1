"""Option Greeks (Black-76) computed from the chain's implied volatilities.

The NSE/BSE chain payloads do not carry Greeks, so we derive them from
Black-76 (futures-style pricing) using each leg's implied volatility, the
spot, the strike and the time to expiry. On top of the per-leg values we
aggregate the chain into the numbers that matter for direction:

  * net delta exposure  - writer-held signed delta * OI (in lots): put
    sellers are long delta (support) so they count positive, call sellers
    short delta (cap) so they count negative. > 0 = net long delta book.
  * net gamma balance   - call gamma minus put gamma exposure; which side's
    gamma dominates (call walls above pin upside, put walls below cushion
    downside).
  * gamma flip strike   - the strike with the largest |gamma * OI|; the pin /
    acceleration pivot where the dominant gamma side switches.
  * theta burn          - total premium decay per day (in index points * lots).
  * vega sensitivity    - how much the book's value moves per 1% IV change.

Only the standard library is used (math.erf for the normal CDF).
"""

from __future__ import annotations

import math
from datetime import datetime

RISK_FREE_RATE = 0.065     # proxy for Indian risk-free rate (fraction)
FALLBACK_DAYS_TO_EXPIRY = 7.0


# ---------------------------------------------------------------------------
# Normal distribution helpers
# ---------------------------------------------------------------------------
def normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def normal_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def days_to_expiry(expiry: str | None, now: datetime | None = None) -> float:
    """Calendar days until `expiry` (formats: '20-Aug-2026' or ISO)."""
    if not expiry:
        return FALLBACK_DAYS_TO_EXPIRY
    now = now or datetime.now()
    parsed = None
    for fmt in ("%d-%b-%Y", "%Y-%m-%d", "%d-%m-%Y"):
        try:
            parsed = datetime.strptime(expiry.strip(), fmt)
            break
        except ValueError:
            continue
    if parsed is None:
        return FALLBACK_DAYS_TO_EXPIRY
    days = (parsed - now).total_seconds() / 86400.0
    return max(days, 0.01)


# ---------------------------------------------------------------------------
# Per-leg Greeks
# ---------------------------------------------------------------------------
def leg_greeks(spot: float, strike: float, days: float, iv: float,
               side: str, r: float = RISK_FREE_RATE) -> dict:
    """Black-76 greeks for one option leg. `side` is 'CE' or 'PE'.

    Returns price/delta/gamma/theta/vega. Theta is per calendar day; vega is
    per 1.0 (100%) IV change (divide by 100 for a 1-point IV move).
    Degenerate inputs (no time, no IV) collapse to intrinsic values.
    """
    t = max(days, 1e-9) / 365.0
    out = {"delta": 0.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0, "price": 0.0}

    # ---- no time / no vol: intrinsic only --------------------------------
    if t <= 1e-9 or iv is None or iv <= 0.0:
        intrinsic = max(spot - strike, 0.0) if side == "CE" else max(strike - spot, 0.0)
        out["price"] = intrinsic
        out["delta"] = (1.0 if intrinsic > 0 else 0.0) if side == "CE" \
            else (-1.0 if intrinsic > 0 else 0.0)
        out["gamma"] = 0.0
        out["theta"] = 0.0
        out["vega"] = 0.0
        return out

    sqrt_t = math.sqrt(t)
    d1 = (math.log(spot / strike) + (r + 0.5 * iv * iv) * t) / (iv * sqrt_t)
    d2 = d1 - iv * sqrt_t
    pdf_d1 = normal_pdf(d1)
    disc = math.exp(-r * t)

    if side == "CE":
        out["price"] = spot * disc * normal_cdf(d1) - strike * disc * normal_cdf(d2)
        out["delta"] = disc * normal_cdf(d1)
    else:
        out["price"] = strike * disc * normal_cdf(-d2) - spot * disc * normal_cdf(-d1)
        out["delta"] = -disc * normal_cdf(-d1)

    out["gamma"] = disc * pdf_d1 / (spot * iv * sqrt_t)
    out["vega"] = disc * spot * pdf_d1 * sqrt_t
    # theta per calendar day: -[S N'(d1) sigma / (2 sqrt(t)) +/- r K e^{-rt} N(...)] / 365
    if side == "CE":
        theta_yr = -(spot * disc * pdf_d1 * iv) / (2.0 * sqrt_t) \
            - r * strike * disc * normal_cdf(d2)
    else:
        theta_yr = -(spot * disc * pdf_d1 * iv) / (2.0 * sqrt_t) \
            + r * strike * disc * normal_cdf(-d2)
    out["theta"] = theta_yr / 365.0
    return out


# ---------------------------------------------------------------------------
# Chain-level aggregation
# ---------------------------------------------------------------------------
def chain_greeks(chain) -> dict:
    """Aggregate greeks across an OptionChain.

    Returns a dict with per-strike greeks plus chain totals. When a leg is
    missing IV it falls back to the chain ATM IV so the profile stays
    continuous.
    """
    spot = chain.spot
    days = days_to_expiry(chain.expiry)
    atm_iv = _atm_iv(chain)

    net_delta = 0.0      # writer-held: put sellers long delta, call sellers short
    net_gamma = 0.0      # balance: call gamma minus put gamma (call-gamma dominance > 0)
    theta_day = 0.0      # total decay per day (negative)
    vega_total = 0.0     # per 1.0 IV change
    total_oi = 0.0

    by_strike: dict[float, dict] = {}
    for st in chain.strikes:
        row: dict = {"strike": st.strike, "ce": None, "pe": None}
        for side, leg in (("ce", st.ce), ("pe", st.pe)):
            if leg is None or leg.oi <= 0:
                continue
            iv = leg.iv if leg.iv else atm_iv
            g = leg_greeks(spot, leg.strike, days, iv if iv else 0.20, "CE" if side == "ce" else "PE")
            # writer view: a put writer is long delta (+), a call writer short (-)
            signed = abs(g["delta"]) if side == "pe" else -g["delta"]
            gamm = g["gamma"] if side == "ce" else -g["gamma"]   # call gamma minus put gamma
            row[side] = {
                "delta": round(g["delta"], 3),
                "gamma": round(g["gamma"], 5),
                "theta": round(g["theta"], 4),
                "vega": round(g["vega"], 4),
                "premium": round(g["price"], 2),
            }
            net_delta += signed * leg.oi
            net_gamma += gamm * leg.oi
            theta_day += g["theta"] * leg.oi
            vega_total += g["vega"] * leg.oi
            total_oi += leg.oi
        by_strike[st.strike] = row

    # gamma flip = strike with the largest |gamma * OI| (peak gamma)
    flip_strike, flip_mag = None, 0.0
    for st in chain.strikes:
        mag = 0.0
        for side in ("ce", "pe"):
            g = by_strike.get(st.strike, {}).get(side)
            leg = st.ce if side == "ce" else st.pe
            if g and leg and leg.oi > 0:
                mag += abs(g["gamma"]) * leg.oi
        if mag > flip_mag:
            flip_mag, flip_strike = mag, st.strike

    atm = min(chain.strikes, key=lambda s: abs(s.strike - spot)) if chain.strikes else None
    atm_greeks = by_strike.get(atm.strike, {}) if atm else {}

    return {
        "net_delta_lots": round(net_delta),
        "net_gamma": round(net_gamma, 2),
        "gamma_flip_strike": flip_strike,
        "theta_per_day": round(theta_day),
        "theta_per_contract": round(theta_day / total_oi, 3) if total_oi > 0 else 0.0,
        "total_oi": round(total_oi),
        "vega_total": round(vega_total, 2),
        "atm_iv": round(atm_iv, 4) if atm_iv else None,
        "atm_call": atm_greeks.get("ce"),
        "atm_put": atm_greeks.get("pe"),
        "by_strike": by_strike,
    }


def _atm_iv(chain) -> float | None:
    if not chain.strikes:
        return None
    nearest = min(chain.strikes, key=lambda s: abs(s.strike - chain.spot))
    ivs = [leg.iv for leg in (nearest.ce, nearest.pe) if leg and leg.iv]
    if not ivs:
        ivs = [leg.iv for leg in chain.legs("CE") + chain.legs("PE") if leg.iv]
    return sum(ivs) / len(ivs) if ivs else None


# ---------------------------------------------------------------------------
def greeks_regime(g: dict) -> str:
    """One-line human read of the chain-level greeks (writer view)."""
    if not g or g.get("gamma_flip_strike") is None:
        return "Greeks unavailable."
    flip = g["gamma_flip_strike"]
    net_g = g.get("net_gamma", 0.0)
    net_d = g.get("net_delta_lots", 0.0)
    if net_g > 0:
        regime = ("call-gamma dominant - upside tends to pin near the walls") if net_g > 1e3 else "mildly call-gamma dominant"
    else:
        regime = ("put-gamma dominant - downside cushioned by put walls") if net_g < -1e3 else "mildly put-gamma dominant"
    lean = "net long delta (put writers support)" if net_d > 0 else ("net short delta (call writers cap)" if net_d < 0 else "delta-neutral")
    return (f"Greeks: {lean} ({net_d:+,} lots); {regime}; gamma flip at "
            f"{flip:,.0f}.")
