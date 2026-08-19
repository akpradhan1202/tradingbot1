"""Base class for analysis agents.

Every agent reads the assembled MarketContext (option chain + candles + spot)
and returns an AgentReport:

    score      -> directional bias in [-1, +1]  (+1 = strongly bullish)
    confidence -> 0..1  (how much to trust this agent's read)
    bias       -> "bullish" | "bearish" | "neutral"
    summary    -> one-line human-readable takeaway
    details    -> structured numbers for the report
    data_ok    -> False when the agent couldn't do its job
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from trading_bot.core.models import AgentReport, MarketContext


class Agent(ABC):
    name: str = "base"
    weight: float = 0.0  # assigned by the signal engine via config

    @abstractmethod
    def run(self, ctx: MarketContext) -> AgentReport:
        raise NotImplementedError
