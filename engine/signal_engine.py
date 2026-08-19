"""Signal engine — orchestrates the six agents into one actionable signal.

Pipeline:

    provider (nse | bse | upstox) -> MarketContext -> agents -> weighted vote
                                                          -> Signal

The engine is deliberately data-source agnostic: swap in any provider that
implements fetch_option_chain() / fetch_candles() and pass it to run(). Live
providers fetch real market data only — the bot never falls back to simulated
candles or chains; a failed fetch fails the signal with a clear error.
"""

from __future__ import annotations

import statistics
from datetime import datetime

from trading_bot import config as cfg
from trading_bot.agents import ALL_AGENTS
from trading_bot.core.ai_analysis import build_ai_analysis, format_oi_cr, narrate_analysis
from trading_bot.core.models import AgentReport, MarketContext, OptionChain, Signal
from trading_bot.core.trade_plan import build_trade_plan
from trading_bot.core.trade_rules import check_trade_rules

try:
    from trading_bot.core.nse_client import DataFetchError, NseClient
    from trading_bot.core.bse_client import BseClient
    from trading_bot.core.upstox_client import UpstoxClient, parse_candles, parse_option_chain
except ImportError:  # pragma: no cover — script-mode fallback
    DataFetchError = RuntimeError  # type: ignore
    NseClient = None  # type: ignore
    BseClient = None  # type: ignore
    UpstoxClient = None  # type: ignore
    parse_candles = None  # type: ignore
    parse_option_chain = None  # type: ignore

# ---------------------------------------------------------------------------
# Providers
# ---------------------------------------------------------------------------
def _upstox_leg(leg: dict | None, side: str, strike: float):
    """Build an OptionLeg from the parsed Upstox leg dict (None-safe)."""
    from trading_bot.core.models import OptionLeg
    if not leg:
        return None
    return OptionLeg(
        strike=float(strike),
        side=side,
        oi=float(leg.get("oi") or 0.0),
        cioi=float(leg.get("oi") or 0.0) - float(leg.get("prev_oi") or 0.0),
        volume=float(leg.get("volume") or 0.0),
        ltp=float(leg.get("ltp") or 0.0),
        iv=leg.get("iv"),
        bid=leg.get("bid"),
        ask=leg.get("ask"),
    )


def _candle_from_row(r: dict):
    from trading_bot.core.models import Candle
    return Candle(date=str(r["date"]), open=float(r["open"]), high=float(r["high"]),
                  low=float(r["low"]), close=float(r["close"]), volume=float(r["volume"]))


class LiveProvider:
    """Live NSE/BSE data. A failed fetch raises DataFetchError — the signal is
    then reported as failed rather than fabricated. Optional TTL caching lets
    the server poll every few minutes and reuse fresh data across requests
    instead of hammering NSE/BSE."""

    label = "live"

    def __init__(self, force: str | None = None, cache=None, cache_ttl: int | None = None,
                 refresh: bool = False) -> None:
        self.force = force  # "nse" | "bse" | None (auto by symbol)
        self.cache = cache
        self.refresh = refresh  # True -> bypass the TTL cache (explicit refresh)
        if cache is not None and cache_ttl is not None:
            cache.ttl = cache_ttl

    def _nse(self) -> NseClient:
        return NseClient()

    def _bse(self) -> BseClient:
        return BseClient()

    def fetch_market(self, symbol: str) -> tuple[OptionChain, list, list[str]]:
        """(chain, candles, warnings) — served from cache when fresh, unless
        this provider was created with refresh=True (explicit refresh still
        writes the fresh data into the cache for everyone else)."""
        if self.cache is not None and not self.refresh:
            entry = self.cache.get(symbol)
            if entry:
                return entry["chain"], entry["candles"], list(entry["warnings"])
        chain, warnings = self._fetch_chain(symbol)
        candles, warn2 = self._fetch_candles(symbol)
        warnings.extend(warn2)
        if self.cache is not None:
            self.cache.set(symbol, chain, candles, warnings)
        return chain, candles, warnings

    def fetch_option_chain(self, symbol: str) -> tuple[OptionChain, list[str]]:
        chain, _, warnings = self.fetch_market(symbol)
        return chain, warnings

    def fetch_candles(self, symbol: str, days: int = 120) -> tuple[list, list[str]]:
        _, candles, warnings = self.fetch_market(symbol)
        return candles, warnings

    def fetch_intraday(self, symbol: str):
        """5-minute candles for the intraday-momentum agent, oldest first, or
        None when this provider can't serve intraday bars. Subclasses that
        can (Upstox) override this."""
        return None

    def _fetch_chain(self, symbol: str) -> tuple[OptionChain, list[str]]:
        exchange = cfg.SYMBOLS[symbol]["exchange"]
        want_bse = (self.force == "bse") or (exchange == "BSE" and self.force != "nse")
        try:
            if want_bse:
                chain = self._bse().fetch_option_chain()
            else:
                chain = self._nse().fetch_option_chain(symbol)
            return chain, []
        except DataFetchError as e:
            raise DataFetchError(
                f"Live {exchange} data unavailable for {symbol}: {str(e)[:160]}") from e

    def _fetch_candles(self, symbol: str, days: int = 120) -> tuple[list, list[str]]:
        exchange = cfg.SYMBOLS[symbol]["exchange"]
        want_bse = (self.force == "bse") or (exchange == "BSE" and self.force != "nse")
        try:
            if want_bse:
                candles = self._bse().fetch_candles(days)
            else:
                candles = self._nse().fetch_candles(symbol, days)
            # Normalise to chronological order (oldest first) — some feeds
            # return candles newest-first, and every consumer (agents,
            # self-test walk-forward) assumes candles[-1] is the latest bar.
            candles.sort(key=lambda c: c.date)
            return candles, []
        except DataFetchError as e:
            raise DataFetchError(
                f"Live candle data unavailable for {symbol}: {str(e)[:160]}") from e


class UpstoxProvider(LiveProvider):
    """Live Upstox broker data (option chain + index candles). Reuses the TTL
    cache and the live-data path of `LiveProvider`. No fallback: without a
    token (or on any API failure) it raises so the caller knows data is not
    live, instead of silently substituting simulated data."""

    label = "upstox"

    def __init__(self, cache=None, cache_ttl: int | None = None,
                 refresh: bool = False) -> None:
        super().__init__(cache=cache, cache_ttl=cache_ttl, refresh=refresh)
        self._client = UpstoxClient() if UpstoxClient is not None else None

    @property
    def available(self) -> bool:
        return bool(self._client and self._client.available)

    def _fetch_chain(self, symbol: str) -> tuple[OptionChain, list[str]]:
        if not self.available:
            raise DataFetchError(
                "Upstox token not configured - set UPSTOX_ACCESS_TOKEN "
                "(see README 'Upstox data')")
        try:
            payload = self._client.option_chain(symbol, expiry="current_week")
            parsed = parse_option_chain(payload, symbol)
            if not parsed["rows"] or parsed["spot"] <= 0:
                raise DataFetchError("Upstox chain empty")
            return self._chain_from_rows(symbol, parsed), []
        except Exception as e:  # noqa: BLE001
            raise DataFetchError(f"Upstox chain unavailable for {symbol}: {str(e)[:160]}") from e

    def fetch_intraday(self, symbol: str):
        """~30 days of 5-minute Upstox candles (oldest first) with today's
        live quote bar appended, or None when unavailable/failed — the
        momentum agent then drops out of the vote cleanly."""
        try:
            rows = self._client.candles(symbol, days=cfg.LIVE_LEARNER_HISTORY_DAYS,
                                        interval=cfg.LIVE_LEARNER_INTERVAL)
            parsed = parse_candles(rows, days=cfg.LIVE_LEARNER_MAX_HISTORY)
            candles = [_candle_from_row(r) for r in parsed]
            candles.sort(key=lambda c: c.date)  # oldest first (agent contract)
            from trading_bot.core.models import Candle
            from trading_bot.core.upstox_client import append_live_day_candle
            candles, _live = append_live_day_candle(
                candles, symbol, make=lambda d: Candle(**d), client=self._client)
            return candles if len(candles) >= cfg.INTRADAY_MIN_BARS else None
        except Exception:  # noqa: BLE001 — best-effort intraday read
            return None

    def _fetch_candles(self, symbol: str, days: int = 120) -> tuple[list, list[str]]:
        if not self.available:
            raise DataFetchError("Upstox token not configured")
        try:
            rows = self._client.candles(symbol, days=days)
            candles = parse_candles(rows, days)
            if len(candles) < 10:
                raise DataFetchError(f"only {len(candles)} candles returned")
            candles = [_candle_from_row(r) for r in candles]
            warnings: list[str] = []
            # Upstox intraday history lags a full day, so during the session
            # the last real bar is yesterday's. Append today's live OHLC from
            # the market-quote endpoint so the candle/technical agents see the
            # current session's move instead of analyzing stale bars.
            from trading_bot.core.models import Candle
            from trading_bot.core.upstox_client import append_live_day_candle
            candles, live = append_live_day_candle(
                candles, symbol, make=lambda d: Candle(**d),
                client=self._client)
            if live:
                warnings.append(
                    "today's bar built from the live quote (Upstox history "
                    f"lags a day): O {live['open']:,.1f} H {live['high']:,.1f} "
                    f"L {live['low']:,.1f} C {live['close']:,.1f}")
            return candles, warnings
        except Exception as e:  # noqa: BLE001
            raise DataFetchError(f"Upstox candles unavailable for {symbol}: {str(e)[:160]}") from e

    @staticmethod
    def _chain_from_rows(symbol: str, parsed: dict) -> OptionChain:
        from datetime import datetime
        from trading_bot.core.models import OptionLeg, OptionStrike
        strikes = []
        for row in parsed["rows"]:
            strikes.append(OptionStrike(
                strike=row["strike"],
                ce=_upstox_leg(row["ce"], "CE", row["strike"]),
                pe=_upstox_leg(row["pe"], "PE", row["strike"]),
            ))
        expiry = parsed["expiry"] or datetime.now().strftime("%Y-%m-%d")
        return OptionChain(
            symbol=symbol, spot=parsed["spot"], timestamp=datetime.now(),
            source="upstox", expiries=[expiry], expiry=expiry,
            strikes=strikes, underlying_name=cfg.SYMBOLS[symbol]["chart_name"],
        )


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------
class SignalEngine:
    def __init__(self, provider=None, provider_flag: str = "auto",
                 llm: str | bool = "auto",
                 require_confidence: bool = True,
                 journal=None) -> None:
        # Optional self-learning journal (core/learning.py). When set, the
        # engine re-weights agents and calibrates confidence from resolved
        # past predictions; when None (default) behavior is fully static.
        self.journal = journal
        if provider is not None:
            self.provider = provider
        elif provider_flag == "upstox":
            self.provider = UpstoxProvider()
        else:
            force = None if provider_flag == "auto" else provider_flag
            self.provider = LiveProvider(force=force)

        # DeepSeek LLM enhancement for the option-chain agent.
        # auto -> on when DEEPSEEK_API_KEY is set; True forces it on.
        if llm is True or llm is False:
            self.llm_enabled = llm
        else:
            self.llm_enabled = bool(cfg.DEEPSEEK_API_KEY)

        # Confidence gate: directional BUY signals below the minimum
        # confidence are downgraded to NO TRADE. Disable for backtests.
        self.require_confidence = require_confidence

    def _agent_classes(self):
        from trading_bot.agents.llm_chain_analyzer import LlmOptionChainAnalyzer
        from trading_bot.agents.option_chain_analyzer import OptionChainAnalyzer
        classes = list(ALL_AGENTS)
        if self.llm_enabled:
            classes = [LlmOptionChainAnalyzer if c is OptionChainAnalyzer else c for c in classes]
        return classes

    # ------------------------------------------------------------- public --
    def run(self, symbol: str, prev_chain: OptionChain | None = None,
            intraday=None) -> Signal:
        """Generate the signal. `prev_chain` (optional) is the previous market
        snapshot, used by the trade-rules checklist to detect premium / volume
        moves (see core/trade_rules.py). `intraday` (optional) is the list of
        5-minute candles for the intraday-momentum agent; when not supplied
        the provider's `fetch_intraday` is tried (Upstox), and when neither is
        available that agent simply drops out of the vote."""
        symbol = symbol.upper()
        if symbol not in cfg.SYMBOLS:
            return Signal(symbol=symbol, direction="NO TRADE", score=0.0, confidence=0.0,
                          rationale=[f"Unsupported symbol {symbol}; choose from {', '.join(cfg.SYMBOLS)}"],
                          data_source="none")

        warnings: list[str] = []
        classes = self._agent_classes()

        if isinstance(self.provider, LiveProvider):
            chain, candles, w = self.provider.fetch_market(symbol)
            warnings.extend(w)
        else:  # custom provider implementing the fetch_option_chain/fetch_candles contract
            chain = self.provider.fetch_option_chain(symbol)
            candles = self.provider.fetch_candles(symbol)

        # Intraday 5-minute candles feed the momentum agent. Prefer the
        # caller-supplied list (the server's TTL cache), fall back to the
        # provider (CLI), never let a fetch failure break the signal.
        if not intraday and hasattr(self.provider, "fetch_intraday"):
            try:
                intraday = self.provider.fetch_intraday(symbol)
            except Exception:  # noqa: BLE001 — momentum read is best-effort
                intraday = None

        # Self-learning: score yesterday's predictions against today's candles
        # before building the new signal, so the fresh signal uses what was
        # learned (learned weights + calibrated confidence).
        if self.journal is not None:
            self.journal.evaluate(candles)

        ctx = MarketContext(symbol=symbol, spot=chain.spot, chain=chain,
                            candles=candles, intraday=intraday,
                            data_source=chain.source)
        reports = [cls().run(ctx) for cls in classes]
        return self._combine(ctx, reports, warnings, prev_chain)

    # ------------------------------------------------------------ combine --
    def _combine(self, ctx: MarketContext, reports: list[AgentReport],
                 warnings: list[str],
                 prev_chain: OptionChain | None = None) -> Signal:
        by_name = {r.agent: r for r in reports}
        gate = by_name.get("option_chain_data")
        if not gate or not gate.data_ok:
            return Signal(
                symbol=ctx.symbol, direction="NO TRADE", score=0.0, confidence=0.0,
                rationale=[gate.summary if gate else "Option chain data unavailable"],
                warnings=warnings, agents=reports, data_source=ctx.data_source,
            )

        # Weighted vote over agents that ran successfully (using the learned
        # blend when the journal has enough resolved predictions). The first
        # pass uses the combined blend to pick the direction; the second pass
        # below re-weights with the direction-specific learned blend.
        weights = self._agent_weights()
        scored = [
            (r, weights.get(r.agent, 0.0))
            for r in reports if r.data_ok and r.agent in weights
        ]
        dropped = [r.agent for r in reports
                   if not r.data_ok and r.agent in cfg.AGENT_WEIGHTS]
        if dropped:
            warnings.append("agents skipped (insufficient data): " + ", ".join(dropped))
        if not scored:
            return Signal(symbol=ctx.symbol, direction="NO TRADE", score=0.0, confidence=0.0,
                          rationale=["No agent could produce a signal"], warnings=warnings,
                          agents=reports, data_source=ctx.data_source)

        wsum = sum(w for _, w in scored)
        score = sum(r.score * w for r, w in scored) / wsum

        # Direction (before the confidence gate)
        direction = self._direction(score)

        # Direction-specific learned blend: calls and puts are different
        # trades, so once the journal has enough resolved entries PER SIDE the
        # vote is re-weighted with that side's own learned agent mix (an agent
        # that reads uptrends well should not be propped up by the other
        # side's outcomes). The final score re-derives the direction.
        if direction in ("BUY CALL", "BUY PUT"):
            dir_weights = self._agent_weights(direction)
            scored2 = [
                (r, dir_weights.get(r.agent, 0.0))
                for r in reports if r.data_ok and r.agent in dir_weights
            ]
            wsum2 = sum(w for _, w in scored2)
            if scored2 and wsum2 > 0:
                score = sum(r.score * w for r, w in scored2) / wsum2
                direction = self._direction(score)
        chain = ctx.chain
        strike, expiry = self._trade_params(chain, direction)
        # The trade-rules checklist is evaluated for this would-be direction,
        # so it is visible even when the confidence gate withholds the trade.
        rules = check_trade_rules(chain, reports, direction, ctx.candles,
                                  prev_chain, strike)

        chain_rep = by_name.get("option_chain_analysis")
        seller_rep = by_name.get("option_seller_position")
        if seller_rep and seller_rep.details.get("rangebound"):
            warnings.append("Straddle build-up - sellers expect a range; directional buys riskier")

        # Per-type signals first: composite confidence is the edge-weighted blend
        # of the four sub-signal confidences, so every number in the report uses
        # the SAME formula (see _confidence) and cannot contradict each other.
        sub_signals = self._sub_signals(reports)
        if chain_rep:
            risk = chain_rep.details.get("risk_flags", [])
            oc = sub_signals.get("option_chain")
            for flag in risk:
                if "IV" in flag:
                    if oc:
                        oc["confidence"] = round(
                            oc["confidence"] * (0.85 if "VERY" in flag else 0.95), 3)
                    warnings.append(flag)

        conf_weights = {k: abs(v["score"]) for k, v in sub_signals.items()}
        cwsum = sum(conf_weights.values())
        if cwsum > 0:
            confidence = min(cfg.LIVE_MAX_CONFIDENCE,
                             sum(sub_signals[k]["confidence"] * conf_weights[k]
                                 for k in sub_signals) / cwsum)
        else:
            confidence = 0.0
        confidence = round(confidence, 3)

        # Confidence calibration: pull the number toward the realized win rate
        # of this confidence bucket, scoped to the emitted direction so a
        # call-heavy track record cannot distort put confidence (and vice
        # versa). Bayesian shrink, more with more samples.
        if self.journal is not None:
            cal = self.journal.calibration(confidence, direction)
            if cal is not None:
                rate, n = cal
                alpha = min(cfg.CALIBRATION_MAX_ALPHA, n / cfg.CALIBRATION_SHRINK_N)
                confidence = round((1 - alpha) * confidence + alpha * rate, 3)

        # Confidence gate: no BUY CALL / BUY PUT below the data-driven floor
        # (MIN_SIGNAL_CONFIDENCE) — direction still needs the score threshold.
        withheld = None
        if (self.require_confidence and direction in ("BUY CALL", "BUY PUT")
                and confidence < cfg.MIN_SIGNAL_CONFIDENCE):
            withheld = (
                f"{direction} suggested by score {score:+.3f} but confidence is only "
                f"{confidence*100:.0f}% (< {cfg.MIN_SIGNAL_CONFIDENCE*100:.0f}% minimum) - "
                f"signal withheld, no trade"
            )
            direction = "NO TRADE"
            warnings.append(withheld)

        # The emitted signal carries a strike only for an actual BUY (the rules
        # checklist above already captured the would-be strike).
        strike, expiry = self._trade_params(chain, direction)
        rationale = self._rationale(reports, score, direction, strike)
        if withheld:
            rationale.append("  " + withheld)

        analysis = narrate_analysis(build_ai_analysis(ctx, reports), ctx, reports)

        trade_plan = build_trade_plan(
            chain, reports, direction, strike, score, confidence,
            sub_signals=sub_signals, withheld_reason=withheld, rules=rules,
        )

        # Self-learning: record the prediction (even when withheld - the
        # would-be trade is a real prediction to learn from).
        if self.journal is not None and rules.get("evaluated"):
            self._record_learning(ctx, reports, rules, trade_plan, score, confidence)

        return Signal(
            symbol=ctx.symbol, direction=direction, score=score, confidence=confidence,
            strike=strike, expiry=expiry, spot=chain.spot, rationale=rationale,
            warnings=warnings, agents=reports, data_source=ctx.data_source,
            ai_analysis=analysis, withheld_reason=withheld,
            signals=sub_signals, trade_plan=trade_plan, trade_rules=rules,
        )

    def _record_learning(self, ctx, reports, rules, trade_plan, score, confidence) -> None:
        """Log the would-be trade into the journal. When the confidence gate
        withheld it, rebuild the plan with the pre-gate direction so the entry
        still carries a target/stop to score against."""
        direction = rules["direction"]
        if direction not in ("BUY CALL", "BUY PUT"):
            return
        plan = trade_plan if trade_plan.get("active") else build_trade_plan(
            ctx.chain, reports, direction, rules["strike"], score, confidence,
            rules=rules)
        levels = plan.get("levels") or {}
        self.journal.record_prediction(
            symbol=ctx.symbol, direction=direction, score=score,
            confidence=confidence, strike=rules["strike"], spot=ctx.chain.spot,
            expiry=ctx.chain.expiry, target=levels.get("target_strike"),
            stop=levels.get("stop_strike"),
            agents={r.agent: r.score for r in reports
                    if r.agent in cfg.AGENT_WEIGHTS})

    def _agent_weights(self, direction: str | None = None) -> dict:
        """Static AGENT_WEIGHTS, blended toward the journal's learned blend
        once enough predictions have been resolved. ``direction`` ("BUY CALL"
        / "BUY PUT") scopes the blend to that side's own track record; None
        uses the combined record (direction selection pass)."""
        if self.journal is None:
            return cfg.AGENT_WEIGHTS
        learned = self.journal.learned_weights(direction)
        if not learned:
            return cfg.AGENT_WEIGHTS
        blend = cfg.LEARNING_WEIGHT_BLEND
        out = {}
        for agent, w in cfg.AGENT_WEIGHTS.items():
            lw = learned.get(agent)
            # agents without learned data keep their full default weight
            out[agent] = w * (1 - blend) + (lw * blend if lw is not None else w * blend)
        total = sum(out.values())
        if total <= 0:
            return cfg.AGENT_WEIGHTS
        return {k: v / total for k, v in out.items()}

    # ------------------------------------------------ per-type sub-signals --
    # The composite vote is broken out into three separately-actionable reads:
    #   * technical     - classic indicators (EMA / RSI / MACD / Bollinger / momentum)
    #   * option_chain  - max pain / OI walls / greeks + seller flow (chain structure)
    #   * price_action  - candlestick patterns on the recent sessions (engulfing,
    #                     hammers, stars, marubozu, ...) with trend context
    # Each has its own score, direction and confidence; directional BUYs are
    # held to the same MIN_SIGNAL_CONFIDENCE gate as the composite.
    _SUB_GROUPS = {
        "technical": ("Technical", {"technical_analysis": 1.0}),
        "option_chain": ("Option Chain", {"option_chain_analysis": 0.5, "option_seller_position": 0.5}),
        "price_action": ("Price Action", {"candle_pattern": 1.0}),
        "momentum": ("Momentum", {"intraday_momentum": 1.0}),
    }

    def _sub_signals(self, reports: list[AgentReport]) -> dict:
        out: dict = {}
        by_name = {r.agent: r for r in reports}
        for key, (label, weights) in self._SUB_GROUPS.items():
            out[key] = self._sub_signal(key, label, weights, reports, by_name)
        return out

    def _sub_signal(self, key: str, label: str, weights: dict,
                    reports: list[AgentReport], by_name: dict) -> dict:
        scored = [r for r in reports if r.data_ok and r.agent in weights]
        if not scored:
            return {"type": key, "label": label, "direction": "NO TRADE",
                    "score": 0.0, "confidence": 0.0,
                    "summary": "No data for this signal type", "withheld_reason": None}
        wsum = sum(weights[r.agent] for r in scored)
        score = sum(r.score * weights[r.agent] for r in scored) / wsum
        scores = [r.score for r in scored]
        agreement = 1.0 - (statistics.pstdev(scores) if len(scores) > 1 else 0.0)
        conf = round(self._confidence(score, [r.confidence for r in scored], agreement), 3)
        direction = self._direction(score)

        withheld = None
        if self.require_confidence and direction in ("BUY CALL", "BUY PUT") \
                and conf < cfg.MIN_SIGNAL_CONFIDENCE:
            withheld = (f"{direction} by {label.lower()} score {score:+.3f} but confidence "
                        f"{conf*100:.0f}% < {cfg.MIN_SIGNAL_CONFIDENCE*100:.0f}% - withheld")
            direction = "NO TRADE"

        parts = []
        for name in ("candle_pattern", "technical_analysis", "option_chain_analysis",
                     "option_seller_position"):
            r = by_name.get(name)
            if r and r.data_ok and name in weights:
                parts.append(f"{r.agent.replace('_', ' ')} {r.score:+.2f}")
        return {"type": key, "label": label, "direction": direction,
                "score": round(score, 3), "confidence": conf,
                "summary": "; ".join(parts) or scored[0].summary,
                "withheld_reason": withheld}

    @staticmethod
    def _confidence(score: float, agent_confs: list[float],
                    agreement: float) -> float:
        """The ONE confidence formula used by the composite and every
        sub-signal, so the numbers always mean the same thing:

            confidence = score strength x agreement x agents' own confidence

        * strength    - CONFIDENCE_BASE_STRENGTH + |score| * CONFIDENCE_SCORE_MULTIPLIER:
                        a weak score can never reach high confidence on its own.
        * agreement   - CONFIDENCE_BASE_AGREEMENT + CONFIDENCE_AGREEMENT_WEIGHT *
                        (1 - stdev of contributing scores):
                        contradictory votes pull confidence down.
        * agent conf  - the weighted mean of the contributing agents' own
                        self-assessed confidences (the number each agent
                        reports in AGENT VOTES).

        Capped at LIVE_MAX_CONFIDENCE.
        """
        strength = cfg.CONFIDENCE_BASE_STRENGTH + abs(score) * cfg.CONFIDENCE_SCORE_MULTIPLIER
        ag_factor = cfg.CONFIDENCE_BASE_AGREEMENT + cfg.CONFIDENCE_AGREEMENT_WEIGHT * max(0.0, min(1.0, agreement))
        blend = (sum(agent_confs) / len(agent_confs)) if agent_confs else 1.0
        return min(cfg.LIVE_MAX_CONFIDENCE, strength * ag_factor * blend)

    @staticmethod
    def _direction(score: float) -> str:
        if score >= cfg.BUY_CALL_THRESHOLD:
            return "BUY CALL"
        if score <= cfg.BUY_PUT_THRESHOLD:
            return "BUY PUT"
        return "NO TRADE"

    # ------------------------------------------------------------- helpers --
    @staticmethod
    def _trade_params(chain: OptionChain, direction: str) -> tuple[float | None, str | None]:
        interval = chain.strike_interval() or 50.0
        atm = round(chain.spot / interval) * interval
        return (atm if direction in ("BUY CALL", "BUY PUT") else None), chain.expiry

    @staticmethod
    def _rationale(reports: list[AgentReport], score: float, direction: str,
                   strike: float | None) -> list[str]:
        lines = [f"Composite score {score:+.3f} -> {direction}"]
        for r in reports:
            if r.agent in cfg.AGENT_WEIGHTS:
                lines.append(f"  {r.agent.replace('_', ' ')} ({r.score:+.2f}): {r.summary}")
        if strike:
            lines.append(f"Suggested strike: {strike:,.0f} (ATM)")
        return lines


# ---------------------------------------------------------------------------
# Console rendering
# ---------------------------------------------------------------------------
def _oi_bar_lines(chain: OptionChain, width: int = 72) -> list[str]:
    """ASCII OI bar chart for a chain: horizontal bars, CE grows right, PE
    grows left, strikes labelled, ATM marked. Returns [] when there is nothing
    to draw."""
    bars = [s for s in chain.strikes if (s.ce and s.ce.oi > 0) or (s.pe and s.pe.oi > 0)]
    if not bars:
        return []

    interval = chain.strike_interval() or 50.0
    spot = chain.spot or 0.0
    atm = round(spot / interval) * interval if spot else (bars[len(bars) // 2].strike)

    # cap the chart to a +/-3 window around ATM so the console stays compact
    idx = min(range(len(bars)), key=lambda i: abs(bars[i].strike - atm))
    lo, hi = max(0, idx - 3), min(len(bars), idx + 4)
    window = bars[lo:hi]

    max_oi = max(
        max((s.ce.oi if s.ce else 0.0), (s.pe.oi if s.pe else 0.0))
        for s in window) or 1.0
    # each bar cell is a fixed width in characters (in contracts), scaled so
    # the largest OI in the window fills about 12 cells per side
    cells = 12
    unit = max(1.0, max_oi / cells)

    lines: list[str] = []
    lines.append("-" * width)
    lines.append(f"  OI (CE -> / <- PE)   scale: 1 cell = {unit:,.0f} contracts")
    lines.append("-" * width)
    for s in window:
        ce = (s.ce.oi if s.ce else 0.0) / unit
        pe = (s.pe.oi if s.pe else 0.0) / unit
        ce_cells = min(cells, int(round(ce)))
        pe_cells = min(cells, int(round(pe)))
        ce_bar = "#" * ce_cells
        pe_bar = "#" * pe_cells
        mark = " <ATM" if s.strike == atm else ""
        lines.append(f"  {pe_bar:>{cells}} | {ce_bar:<{cells}} "
                     f"{s.strike:>7,.0f}{mark}")
    lines.append("-" * width)
    return lines


def format_signal(sig: Signal, symbol_meta: dict | None = None,
                  chain: OptionChain | None = None) -> str:
    width = 72
    lines: list[str] = []
    lines.append("=" * width)
    lines.append(f"  {sig.symbol} - OPTION BUY SIGNAL  |  {sig.generated_at}")
    lines.append("=" * width)
    meta = symbol_meta or {}
    if meta.get("exchange"):
        lines.append(f"  Exchange: {meta['exchange']}   Data: {sig.data_source.upper()}")
    lines.append(f"  Spot: {sig.spot:,.2f}   Expiry: {sig.expiry}")
    lines.append("-" * width)
    lines.append(f"  DIRECTION : {sig.direction}")
    lines.append(f"  SCORE     : {sig.score:+.3f}   CONFIDENCE: {sig.confidence*100:.0f}%")
    if sig.strike:
        lines.append(f"  STRIKE    : {sig.strike:,.0f} (ATM)")
    if sig.withheld_reason:
        lines.append(f"  NOTE      : {sig.withheld_reason}")

    if chain and chain.strikes:
        lines.extend(_oi_bar_lines(chain, width))

    if sig.signals:
        lines.append("-" * width)
        lines.append("  SIGNALS BY TYPE")
        for key, label in (("technical", "Technical"), ("option_chain", "Option Chain"),
                           ("price_action", "Price Action"), ("momentum", "Momentum")):
            sub = sig.signals.get(key)
            if not sub:
                continue
            dir_txt = f"{sub['direction']:<9}"
            withheld_txt = f"  [withheld: {sub['withheld_reason']}]" if sub.get("withheld_reason") else ""
            lines.append(f"   {label:<13} {dir_txt} score {sub['score']:+.3f}  conf {sub['confidence']*100:>3.0f}%"
                         + withheld_txt)
            if sub.get("summary"):
                lines.append(f"      {sub['summary']}")

    if sig.trade_rules and sig.trade_rules.get("evaluated"):
        lines.append("-" * width)
        lines.extend(_format_trade_rules(sig.trade_rules, width))

    if sig.trade_plan:
        lines.append("-" * width)
        lines.extend(_format_trade_plan(sig.trade_plan, width))

    if sig.ai_analysis:
        lines.append("-" * width)
        lines.append("  AI ANALYSIS")
        a = sig.ai_analysis
        lines.append(f"   {a.get('headline', '')}")
        if a.get("llm_commentary"):
            lines.append(f"   [DeepSeek] {a['llm_commentary']}")
        elif a.get("chain_analysis") or a.get("technical_analysis"):
            if a.get("chain_analysis"):
                lines.append("   OPTION CHAIN ANALYSIS")
                lines.append(f"    {a['chain_analysis']}")
            if a.get("technical_analysis"):
                lines.append("   TECHNICAL ANALYSIS")
                lines.append(f"    {a['technical_analysis']}")
        elif a.get("narrative"):
            lines.append(f"   {a['narrative']}")
        for label, rows in (("CE writers (call sellers)", a.get("ce_sellers", [])),
                            ("PE writers (put sellers)", a.get("pe_sellers", []))):
            if not rows:
                continue
            lines.append(f"   {label}:")
            lines.append(f"    {'Strike':>10} {'OI':>10} {'Chg':>8} {'Premium':>9}  Interpretation")
            for r in rows:
                marker = ">>" if r.get("is_major") else "  "
                lines.append(
                    f"    {r['strike']:>10,.0f} {format_oi_cr(r['oi']):>10} "
                    f"{r['oi_change_pct']:>+7.1f}% {r['premium']:>8.2f}  {marker} {r['interpretation']}"
                )
        lv = a.get("levels", {})
        res = lv.get("resistance", [])
        sup = lv.get("support", [])
        res_txt = ", ".join(f"{l['strike']:,.0f}" for l in res) or "none"
        sup_txt = ", ".join(f"{l['strike']:,.0f}" for l in sup) or "none"
        lines.append(f"   MAJOR RESISTANCE: {res_txt}   |   MAJOR SUPPORT: {sup_txt}")
        if lv.get("price_high_10d"):
            base = f"   Price: 10d high {lv['price_high_10d']:,.0f} / 10d low {lv['price_low_10d']:,.0f}"
            if lv.get("ema20"):
                base += f" / EMA20 {lv['ema20']:,.0f}"
            if lv.get("ema50"):
                base += f" / EMA50 {lv['ema50']:,.0f}"
            lines.append(base)
        sl = a.get("sl", {})
        if sl.get("ce_seller"):
            lines.append(f"   SELLER SL (CE): above {sl['ce_seller']['level']:,.0f}"
                         f" - break of major call wall {sl['ce_seller']['wall']:,.0f} traps call sellers")
        if sl.get("pe_seller"):
            lines.append(f"   SELLER SL (PE): below {sl['pe_seller']['level']:,.0f}"
                         f" - break of major put wall {sl['pe_seller']['wall']:,.0f} traps put sellers")

        smap = a.get("seller_sl_map") or {}
        entries = [e for e in (smap.get("ce_seller"), smap.get("pe_seller")) if e]
        if entries:
            lines.append(f"   SELLER SL MAP:")
            lines.append(f"    {'Side':<10} {'Main Seller':>12} {'Strongest':>14} {'Defense':>15} {'SL Trigger':>12} {'Hard SL':>10}")
            for e in entries:
                lines.append(
                    f"    {e['side'] + ' seller':<10} {e['strike']:>10,.0f} "
                    f"{format_oi_cr(e['oi']):>9} {e['oi_change_pct']:>+5.1f}% "
                    f"{e['defense_low']:>7,.0f}-{e['defense_high']:,.0f} "
                    f"{e['sl_trigger']:>9,.0f} {e['hard_sl']:>8,.0f}"
                )
                flow = f"      {e['side']} flow: {e['strike']:,.0f} -> " \
                       f"{e['sl_trigger']:,.0f} (SL trigger) -> {e['hard_sl']:,.0f} (hard SL)"
                lines.append(flow)
                for lv in e["levels"]:
                    lines.append(f"        {lv['level']:>10,.0f}  {lv['tag']}")

    lines.append("-" * width)
    lines.append("  AGENT VOTES")
    for r in sig.agents:
        mark = "OK " if r.data_ok else "!! "
        lines.append(f"   {mark}{r.agent:<24} {r.score:+.3f}  {r.bias:<8} conf {r.confidence:.2f}")
        lines.append(f"      {r.summary}")
    lines.append("-" * width)
    lines.append("  RATIONALE")
    lines.extend(f"   {l}" for l in sig.rationale)
    if sig.warnings:
        lines.append("-" * width)
        lines.append("  WARNINGS")
        lines.extend(f"   ! {w}" for w in dict.fromkeys(sig.warnings))
    lines.append("=" * width)
    lines.append("  Educational tool only - not investment advice.")
    lines.append("  Options can expire worthless. Trade at your own risk.")
    return "\n".join(lines)


def _format_trade_rules(r: dict, width: int = 72) -> list[str]:
    lines = [f"  BUY RULES ({r['passed']}/{r['required']} met)  {r['direction']}"]
    for c in r.get("conditions", []):
        mark = "OK " if c["passed"] else ("N/A" if c.get("na") else "NO ")
        lines.append(f"   [{mark}] {c['rule']}")
        lines.append(f"        {c.get('detail', '')}")
    for b in r.get("blocks", []):
        if b["blocked"]:
            lines.append(f"   ! BLOCKED: {b['rule']}")
            lines.append(f"        {b.get('detail', '')}")
    if r["passed"] >= r["required"] and not [b for b in r.get("blocks", []) if b["blocked"]]:
        lines.append("   RULES: OK - buy criteria met.")
    else:
        lines.append("   RULES: NOT MET - do not buy until the checklist clears.")
    return lines


def _format_trade_plan(p: dict, width: int = 72) -> list[str]:
    lines = ["  LIVE TRADE PLAN"]
    if not p.get("active"):
        lines.append(f"   Inactive - {p.get('reason', 'no directional edge')}")
        for a in p.get("analysis", []):
            lines.append(f"   {a}")
        return lines

    lines.append(f"   {p['direction']}  {p['symbol']} {p['strike']:,.0f} {p['side']}   "
                 f"spot {p['spot']:,.2f}   expiry {p['expiry']}")
    prem = p["premium"]
    lines.append(f"   ENTRY {prem['entry']:,.2f}   (bid {prem.get('bid') or '-'} / ask {prem.get('ask') or '-'})")
    lv = p["levels"]
    lines.append(f"   TARGET {lv['target_strike']:,.0f}  ({lv['target_points']:.0f} pts, {lv['target_label']})  "
                 f"premium est. {prem['target']:,.2f}")
    lines.append(f"   STOP   {lv['stop_strike']:,.0f}  ({lv['stop_points']:.0f} pts, {lv['stop_label']})  "
                 f"premium stop {prem['stop']:,.2f}   risk {prem['risk']:,.2f} / reward {prem['reward']:,.2f}"
                 + (f"   R:R {lv['risk_reward']}" if lv.get("risk_reward") else ""))
    g = p["greeks"]
    if g.get("delta") is not None:
        lines.append(f"   GREEKS delta {g['delta']}  gamma {g['gamma']}  theta {g['theta']:+.1f}/d  "
                     f"vega {g['vega']:.1f}   ATM IV {g['atm_iv']*100:.0f}%")
        if g.get("net_delta_lots") is not None:
            flip = g.get("gamma_flip_strike")
            flip_txt = f"{flip:,.0f}" if flip is not None else "n/a"
            lines.append(f"   CHAIN net delta {format_oi_cr(abs(g['net_delta_lots']))} "
                         f"{'long' if g['net_delta_lots'] >= 0 else 'short'} (writer view), "
                         f"gamma flip {flip_txt}")
    s = p["seller"]
    if s.get("pe_wall") or s.get("ce_wall"):
        lines.append(f"   SELLERS put wall {s.get('pe_wall') or '-'} / call wall {s.get('ce_wall') or '-'}   "
                     f"flow: {s['flow_direction']}")
    if s.get("pe_sl_trigger") or s.get("ce_sl_trigger"):
        lines.append(f"   SELLER SL puts defend {s.get('pe_defense') or '-'} (trigger {s.get('pe_sl_trigger') or '-'}), "
                     f"calls defend {s.get('ce_defense') or '-'} (trigger {s.get('ce_sl_trigger') or '-'})")
    for a in p.get("analysis", []):
        lines.append(f"   • {a}")
    for w in p.get("warnings", []):
        lines.append(f"   ! {w}")
    c = p.get("confidence", {})
    lines.append(f"   DECISION confidence {c.get('score')} (composite {c.get('composite')})  {c.get('summary', '')}")
    return lines


# ---------------------------------------------------------------------------
def make_engine(provider_flag: str = "auto", provider=None) -> SignalEngine:
    return SignalEngine(provider=provider, provider_flag=provider_flag)


__all__ = ["SignalEngine", "LiveProvider", "format_signal", "make_engine"]
