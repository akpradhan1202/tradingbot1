"""Agent 3 (LLM-enhanced) — DeepSeek-powered option chain analysis.

Extends OptionChainAnalyzer: the deterministic metrics (PCR, max pain, OI
walls, IV) are still computed exactly as before, then a compact digest of the
chain + metrics is sent to DeepSeek, which returns a structured verdict
(score, confidence, bias, summary, flags) used in the weighted vote.

The deterministic path is the safety net: if no DEEPSEEK_API_KEY is set, the
call fails, or the verdict is unusable, the agent returns the rule-based
report unchanged, so the engine never depends on the LLM being up.
"""

from __future__ import annotations

from .option_chain_analyzer import OptionChainAnalyzer
from trading_bot.core.deepseek_client import DeepSeekClient, build_chain_digest
from trading_bot.core.models import AgentReport, MarketContext


class LlmOptionChainAnalyzer(OptionChainAnalyzer):
    name = "option_chain_analysis"

    def run(self, ctx: MarketContext) -> AgentReport:
        base = super().run(ctx)  # deterministic rule-based report
        client = DeepSeekClient()

        if not client.available:
            base.details["llm"] = False
            base.details["llm_reason"] = "no DEEPSEEK_API_KEY configured"
            return base

        try:
            digest = build_chain_digest(ctx.chain, base.details)
            verdict = client.analyze_chain(digest)
        except Exception as e:  # noqa: BLE001 — never break the pipeline
            base.details["llm"] = False
            base.details["llm_reason"] = f"{type(e).__name__}: {str(e)[:160]}"
            return base

        if not verdict.get("summary"):  # unusable verdict -> keep rule-based
            base.details["llm"] = False
            base.details["llm_reason"] = "empty LLM verdict"
            return base

        report = AgentReport(
            agent=self.name,
            score=round(float(verdict["score"]), 3),
            confidence=round(float(verdict["confidence"]), 3),
            bias=verdict["bias"],
            summary=verdict["summary"],
            details={
                **base.details,
                "llm": True,
                "llm_model": client.model,
                "llm_flags": verdict.get("flags", []),
                "deterministic_score": base.score,
            },
            data_ok=base.data_ok,
        )
        return report
