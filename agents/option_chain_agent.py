"""Agent 1 — "Get Option chain Data".

The actual HTTP fetch happens in the data provider (see engine/signal_engine.py
and core/nse_client.py); this agent owns the fetched chain inside the context,
validates it and summarises the market state for the report.

It carries no directional weight: it is the data-quality gate. If this agent
reports data_ok=False the engine will not emit a tradable signal.
"""

from __future__ import annotations

from .base import Agent
from trading_bot.core.models import AgentReport, MarketContext, OptionChain


class OptionChainAgent(Agent):
    name = "option_chain_data"

    def run(self, ctx: MarketContext) -> AgentReport:
        chain: OptionChain = ctx.chain
        problems: list[str] = []

        if not chain.strikes:
            problems.append("empty chain (no strikes)")
        if chain.spot <= 0:
            problems.append("spot price missing")
        ce_legs = chain.legs("CE")
        pe_legs = chain.legs("PE")
        if not ce_legs or not pe_legs:
            problems.append("chain missing CE or PE legs")
        if not chain.expiry:
            problems.append("no expiry date")

        # strikes must span both sides of spot
        strikes = [s.strike for s in chain.strikes]
        if strikes and not (min(strikes) < chain.spot < max(strikes)):
            problems.append("strikes do not span the spot price")

        data_ok = not problems
        if not data_ok:
            return AgentReport(
                agent=self.name, score=0.0, confidence=0.2, bias="neutral",
                summary="Option chain data invalid: " + "; ".join(problems),
                details={"problems": problems}, data_ok=False,
            )

        ce_oi, pe_oi = chain.total_oi("CE"), chain.total_oi("PE")
        pcr = (pe_oi / ce_oi) if ce_oi > 0 else 0.0
        atm_iv = _atm_iv(chain)

        details = {
            "source": chain.source,
            "expiry": chain.expiry,
            "expiries": chain.expiries[:3],
            "num_strikes": len(chain.strikes),
            "strike_interval": chain.strike_interval(),
            "total_oi_ce": round(ce_oi),
            "total_oi_pe": round(pe_oi),
            "pcr_oi": round(pcr, 3),
            "atm_iv": round(atm_iv, 4) if atm_iv else None,
        }
        summary = (
            f"{len(chain.strikes)} strikes @ {chain.strike_interval():g} interval, "
            f"exp {chain.expiry}, PCR {pcr:.2f}, ATM IV {atm_iv*100:.1f}%" if atm_iv else
            f"{len(chain.strikes)} strikes, exp {chain.expiry}, PCR {pcr:.2f}"
        )
        return AgentReport(
            agent=self.name, score=0.0, confidence=1.0, bias="neutral",
            summary=summary, details=details, data_ok=True,
        )


def _atm_iv(chain: OptionChain) -> float | None:
    """Average of the CE/PE implied volatilities at the strike nearest spot."""
    if not chain.strikes:
        return None
    nearest = min(chain.strikes, key=lambda s: abs(s.strike - chain.spot))
    ivs = [leg.iv for leg in (nearest.ce, nearest.pe) if leg and leg.iv]
    if not ivs:
        # fall back to the median IV of all legs
        ivs = [leg.iv for leg in chain.legs("CE") + chain.legs("PE") if leg.iv]
    return sum(ivs) / len(ivs) if ivs else None
