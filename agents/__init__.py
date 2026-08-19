"""Analysis agents. Each agent reads the MarketContext and returns an
AgentReport with a directional score in [-1, +1]."""

from .base import Agent
from .option_chain_agent import OptionChainAgent
from .candle_pattern_agent import CandlePatternAgent
from .option_chain_analyzer import OptionChainAnalyzer
from .technical_analysis_agent import TechnicalAnalysisAgent
from .option_seller_agent import OptionSellerAgent
from .intraday_momentum_agent import IntradayMomentumAgent
from .llm_chain_analyzer import LlmOptionChainAnalyzer

ALL_AGENTS = [
    OptionChainAgent,
    CandlePatternAgent,
    OptionChainAnalyzer,
    TechnicalAnalysisAgent,
    OptionSellerAgent,
    IntradayMomentumAgent,
]

__all__ = [
    "Agent",
    "OptionChainAgent",
    "CandlePatternAgent",
    "OptionChainAnalyzer",
    "TechnicalAnalysisAgent",
    "OptionSellerAgent",
    "IntradayMomentumAgent",
    "LlmOptionChainAnalyzer",
    "ALL_AGENTS",
]
