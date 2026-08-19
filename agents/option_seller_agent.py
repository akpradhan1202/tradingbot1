"""Agent 5 — "Analyse option seller position".

Tracks where option *sellers* are building positions, using change-in-open-
interest (CIOI) as the proxy. In index options, a jump in OI at a strike is
dominated by new writing (sellers) — retail and funds are net option buyers,
so OI growth is treated as selling pressure:

  * net flow   = PE CIOI - CE CIOI  -> positive means put writers are adding
                (downside floor -> bullish), negative means call writers are
                adding (upside cap -> bearish)
  * writer walls: the strike with the largest positive CE CIOI caps upside;
                the strike with the largest positive PE CIOI floors downside.
  * straddle build-up: both sides writing heavily at nearby strikes = sellers
                expect range-bound trade -> dampens any directional buy.
"""

from __future__ import annotations

from .base import Agent
from trading_bot.core.indicators import clamp, squash
from trading_bot.core.models import AgentReport, MarketContext, OptionChain

_WALL_BAND = 0.006  # 0.6% — how close spot must be to a writer wall to "feel" it


class OptionSellerAgent(Agent):
    name = "option_seller_position"

    def run(self, ctx: MarketContext) -> AgentReport:
        chain: OptionChain = ctx.chain
        spot = chain.spot

        ce_cioi = chain.total_cioi("CE")
        pe_cioi = chain.total_cioi("PE")
        total_oi = chain.total_oi("CE") + chain.total_oi("PE")
        total_cioi_abs = abs(ce_cioi) + abs(pe_cioi)

        if total_oi <= 0 or total_cioi_abs <= 0:
            return AgentReport(
                agent=self.name, score=0.0, confidence=0.1, bias="neutral",
                summary="No change-in-OI data - seller positioning unknown",
                data_ok=False,
            )

        # 1. Net writing flow (positive = put writers, bullish)
        net = pe_cioi - ce_cioi
        net_ratio = net / total_oi
        flow_score = clamp(squash(net_ratio, 0.004))

        # 2. Writer walls
        ce_wall = _max_cioi_strike(chain, "CE")   # upside cap
        pe_wall = _max_cioi_strike(chain, "PE")   # downside floor
        walls_score = 0.0
        if ce_wall and pe_wall:
            below_res = (ce_wall - spot) / spot            # >0: spot below the cap
            above_sup = (spot - pe_wall) / spot            # >0: spot above the floor
            if 0 <= below_res <= _WALL_BAND:
                walls_score -= 0.6                          # pinned under a fresh call wall
            elif below_res > _WALL_BAND:
                walls_score += 0.3                          # upside room
            if 0 <= above_sup <= _WALL_BAND:
                walls_score += 0.6                          # fresh put wall just below
            elif above_sup > _WALL_BAND:
                walls_score -= 0.3                          # floor far below: weak support

        # 3. Straddle build-up (both sides writing near the same strike)
        straddles = _straddle_buildup(chain, total_cioi_abs)
        straddle_score = clamp(-0.4 * min(1.0, len(straddles) / 3.0))
        rangebound = len(straddles) >= 2

        score = clamp(0.6 * flow_score + 0.3 * walls_score + 0.1 * straddle_score)

        activity = total_cioi_abs / total_oi
        confidence = clamp(0.45 + 0.35 * min(1.0, activity * 40) + 0.2 * min(1.0, abs(flow_score)))
        if rangebound:
            confidence *= 0.8

        bias = "bullish" if score > 0.15 else ("bearish" if score < -0.15 else "neutral")
        summary = (
            f"net flow {'PUT' if net >= 0 else 'CE'} writing {abs(net_ratio)*100:.2f}% of OI"
            + (f", straddle build-up @ {', '.join(f'{s:,.0f}' for s in straddles)}" if straddles else "")
        )
        details = {
            "ce_cioi": round(ce_cioi),
            "pe_cioi": round(pe_cioi),
            "net_cioi": round(net),
            "net_ratio_pct": round(net_ratio * 100, 3),
            "flow_score": round(flow_score, 3),
            "ce_writer_wall": ce_wall,
            "pe_writer_wall": pe_wall,
            "walls_score": round(walls_score, 3),
            "straddle_strikes": straddles,
            "rangebound": rangebound,
            "oi_activity_pct": round(activity * 100, 2),
        }
        return AgentReport(agent=self.name, score=round(score, 3), confidence=round(confidence, 3),
                           bias=bias, summary=summary, details=details, data_ok=True)


# ---------------------------------------------------------------------------
def _max_cioi_strike(chain: OptionChain, side: str) -> float | None:
    best, best_val = None, -1.0
    for leg in chain.legs(side):
        if leg.cioi > best_val:
            best, best_val = leg.strike, leg.cioi
    return best


def _straddle_buildup(chain: OptionChain, total_cioi_abs: float) -> list[float]:
    """Strikes where BOTH CE and PE saw meaningful new writing."""
    if total_cioi_abs <= 0:
        return []
    thr = total_cioi_abs * 0.05  # >=5% of all flow on each side
    out: list[float] = []
    for st in chain.strikes:
        if st.ce and st.pe and st.ce.cioi >= thr and st.pe.cioi >= thr:
            out.append(st.strike)
    return out
