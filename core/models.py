"""Core data models shared by all agents and the signal engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional


# ---------------------------------------------------------------------------
# Market data
# ---------------------------------------------------------------------------
@dataclass
class Candle:
    date: str          # ISO date, e.g. "2026-08-14"
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0


@dataclass
class OptionLeg:
    strike: float
    side: str                       # "CE" or "PE"
    oi: float = 0.0                 # open interest
    cioi: float = 0.0               # change in open interest
    volume: float = 0.0
    ltp: float = 0.0
    iv: Optional[float] = None      # implied volatility (fraction, e.g. 0.13)
    bid: Optional[float] = None
    ask: Optional[float] = None


@dataclass
class OptionStrike:
    strike: float
    ce: Optional[OptionLeg] = None
    pe: Optional[OptionLeg] = None


@dataclass
class OptionChain:
    symbol: str
    spot: float
    timestamp: datetime
    source: str                     # "nse" | "bse" | "upstox"
    expiries: list[str]             # expiry dates, nearest first
    expiry: str                     # the expiry this chain is built for
    strikes: list[OptionStrike] = field(default_factory=list)
    underlying_name: Optional[str] = None

    # -- helpers -----------------------------------------------------------
    def legs(self, side: str) -> list[OptionLeg]:
        return [s.ce if side == "CE" else s.pe for s in self.strikes
                if (s.ce if side == "CE" else s.pe) is not None]

    def total_oi(self, side: str) -> float:
        return sum(leg.oi for leg in self.legs(side))

    def total_cioi(self, side: str) -> float:
        return sum(leg.cioi for leg in self.legs(side))

    def strike_interval(self) -> float:
        """Most common gap between consecutive strikes."""
        diffs: dict[float, int] = {}
        for a, b in zip(self.strikes, self.strikes[1:]):
            d = round(b.strike - a.strike, 2)
            if d > 0:
                diffs[d] = diffs.get(d, 0) + 1
        return max(diffs, key=diffs.get) if diffs else 0.0


# ---------------------------------------------------------------------------
# Agent & signal output
# ---------------------------------------------------------------------------
@dataclass
class AgentReport:
    agent: str                      # short name, e.g. "technical_analysis"
    score: float                    # directional score in [-1, +1]
    confidence: float               # 0..1
    bias: str                       # "bullish" | "bearish" | "neutral"
    summary: str                    # one-line human summary
    details: dict = field(default_factory=dict)
    data_ok: bool = True            # False -> this agent couldn't run properly
    weight: float = 0.0


@dataclass
class MarketContext:
    """Everything the agents read. Assembled by the signal engine."""
    symbol: str
    spot: float
    chain: OptionChain
    candles: list[Candle]
    data_source: str = "nse"        # "nse" | "bse" | "upstox" (or a custom provider's source)
    # 5-minute candles (oldest first) for the intraday-momentum agent. None
    # when the provider can't serve intraday bars — that agent then drops out
    # of the vote instead of breaking the signal.
    intraday: Optional[list[Candle]] = None


@dataclass
class Signal:
    symbol: str
    direction: str                  # "BUY CALL" | "BUY PUT" | "NO TRADE"
    score: float                    # composite directional score [-1, +1]
    confidence: float               # 0..1
    strike: Optional[float] = None  # suggested strike for the BUY
    expiry: Optional[str] = None    # suggested expiry
    spot: Optional[float] = None
    rationale: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    risk_flags: list[str] = field(default_factory=list)
    agents: list[AgentReport] = field(default_factory=list)
    data_source: str = "nse"
    ai_analysis: Optional[dict] = None
    # Set when a directional BUY was suggested by the score but withheld
    # because confidence fell below the minimum (MIN_SIGNAL_CONFIDENCE).
    withheld_reason: Optional[str] = None
    # Per-type signals: {"technical": {...}, "option_chain": {...},
    # "price_action": {...}}. Each is {"type", "label", "direction", "score",
    # "confidence", "summary", "withheld_reason"} with the same direction/gate
    # semantics as the composite.
    signals: dict = field(default_factory=dict)
    # Live trade plan built from the directional signal (entry / stop loss /
    # target / greeks / seller map). None when no signal was produced.
    trade_plan: Optional[dict] = None
    # Buy-rule checklist (see core/trade_rules.py): CE/PE 3-of-5 conditions
    # plus the five hard no-buy blocks, evaluated for the would-be direction.
    trade_rules: Optional[dict] = None
    generated_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "direction": self.direction,
            "score": round(self.score, 3),
            "confidence": round(self.confidence, 3),
            "strike": self.strike,
            "expiry": self.expiry,
            "spot": self.spot,
            "rationale": self.rationale,
            "warnings": self.warnings,
            "risk_flags": self.risk_flags,
            "data_source": self.data_source,
            "generated_at": self.generated_at,
            "ai_analysis": self.ai_analysis,
            "withheld_reason": self.withheld_reason,
            "signals": self.signals,
            "trade_plan": self.trade_plan,
            "trade_rules": self.trade_rules,
            "agents": [
                {
                    "agent": a.agent,
                    "score": round(a.score, 3),
                    "confidence": round(a.confidence, 3),
                    "bias": a.bias,
                    "summary": a.summary,
                    "details": a.details,
                    "data_ok": a.data_ok,
                }
                for a in self.agents
            ],
        }
