"""Walk-forward self-test — the bot tests itself on past data and learns.

The bot replays recent sessions exactly as they would have run each day:

    for each day T (from min_history onward):
        build the read from candles up to T      (no lookahead)
        run the FULL signal engine (agents + weighted vote + confidence gate + trade rules + trade plan)
        if directional BUY emitted (not withheld): use trade plan's target/stop
        walk the candles after T: target hit first = win, stop first = loss

Two modes:
  * full ensemble (default when `chains` is given): runs all 5 agents with full
    composite weight. Historical per-strike OI chains come from `core/history.py`.
  * candle-only (when `chains` is None / a day has no chain): runs the two
    candle-based agents (~50% of composite weight).

Every resolved prediction is written into the learning journal via
`journal.backfill()`, so the learned agent weights and the confidence
calibration activate immediately instead of waiting days for live signals.

The backtest always scores with the *static* AGENT_WEIGHTS: applying weights
learned from the backtest itself would be in-sample lookahead. Learned weights
apply to live signals only.

    python trading_bot/main.py --provider upstox --self-test
"""

from __future__ import annotations

from trading_bot import config as cfg
from trading_bot.core.models import Candle, MarketContext


def atr(candles: list[Candle], n: int = 14) -> float | None:
    """Average True Range over the last n candles (None if too few)."""
    if len(candles) < n + 1:
        return None
    trs = []
    for c, prev in zip(candles[-n:], candles[-n - 1:-1]):
        trs.append(max(c.high - c.low,
                       abs(c.high - prev.close), abs(c.low - prev.close)))
    return sum(trs) / n


def run_self_test(candles: list[Candle], symbol: str, journal=None,
                  min_history: int = 60,
                  chains: dict | None = None,
                  mode: str = "full") -> dict:
    """Walk-forward over `candles`, backfilling resolved predictions into the
    journal. Returns a report dict (never raises).

    mode="full"  -> full signal engine with confidence gate + trade rules + trade plan
    mode="legacy" -> simple ATR-based targets/stops (for backward compat with tests)
    """
    if len(candles) < min_history + 5:
        return {"ok": False,
                "reason": f"need at least {min_history + 5} candles, got {len(candles)}"}

    from trading_bot.agents.candle_pattern_agent import CandlePatternAgent
    from trading_bot.agents.option_chain_agent import OptionChainAgent
    from trading_bot.agents.option_chain_analyzer import OptionChainAnalyzer
    from trading_bot.agents.option_seller_agent import OptionSellerAgent
    from trading_bot.agents.technical_analysis_agent import TechnicalAnalysisAgent
    from trading_bot.engine.signal_engine import SignalEngine, LiveProvider

    interval = cfg.SYMBOLS.get(symbol, {}).get("strike_interval", 50.0)
    threshold = cfg.BUY_CALL_THRESHOLD
    weights = cfg.AGENT_WEIGHTS

    entries = []
    report = {"predictions": 0, "wins": 0, "losses": 0, "expired": 0,
              "skipped": 0, "chain_skipped": 0, "chain_days": 0,
              "chain_predictions": 0, "trades": [],
              "withheld_confidence": 0, "withheld_rules": 0, "withheld_no_edge": 0}

    use_legacy = (mode == "legacy")

    _ENSEMBLE = (CandlePatternAgent(), TechnicalAnalysisAgent(),
                 OptionChainAgent(), OptionChainAnalyzer(),
                 OptionSellerAgent())
    _CANDLE_ONLY = (CandlePatternAgent(), TechnicalAnalysisAgent())

    for t in range(min_history, len(candles) - 1):
        past = candles[:t + 1]      # data the bot would have had that day
        future = candles[t + 1:]    # what happened after
        spot = past[-1].close
        chain = (chains or {}).get(past[-1].date) if chains else None

        ctx = MarketContext(symbol=symbol, spot=spot, chain=chain, candles=past)
        reports: dict[str, object] = {}
        for agent in (_ENSEMBLE if chain is not None else _CANDLE_ONLY):
            rep = agent.run(ctx)
            reports[rep.agent] = rep

        if chain is not None:
            gate = reports.get("option_chain_data")
            seller = reports.get("option_seller_position")
            if (not gate or not getattr(gate, "data_ok", False)
                    or not seller or not getattr(seller, "data_ok", False)):
                report["chain_skipped"] += 1
                continue
            report["chain_days"] += 1
            chain_used = True
        else:
            cp = reports.get("candle_pattern")
            ta = reports.get("technical_analysis")
            if not (cp and getattr(cp, "data_ok", False)
                    and ta and getattr(ta, "data_ok", False)):
                report["skipped"] += 1
                continue
            chain_used = False

        agents = {name: rep for name, rep in reports.items()
                  if name in cfg.AGENT_WEIGHTS and getattr(rep, "data_ok", False)}
        if len(agents) < 2:
            report["skipped"] += 1
            continue

        if use_legacy:
            # Legacy mode: simple ATR-based targets/stops (backward compat)
            wsum = sum(weights[a] for a in agents)
            score = sum(rep.score * weights[a] for a, rep in agents.items()) / wsum
            if abs(score) < threshold:
                report["skipped"] += 1
                continue
            direction = "BUY CALL" if score >= threshold else "BUY PUT"

            spread = max(rep.score for rep in agents.values()) - min(rep.score for rep in agents.values())
            agreement = max(0.0, 1.0 - spread / 2.0)
            confidence = round(SignalEngine._confidence(
                score, [rep.confidence for rep in agents.values()], agreement), 3)

            a = atr(past)
            if not a:
                report["skipped"] += 1
                continue
            if direction == "BUY CALL":
                target, stop = spot + 1.5 * a, spot - 1.0 * a
            else:
                target, stop = spot - 1.5 * a, spot + 1.0 * a
            strike = round(spot / interval) * interval
            expiry = None
            entry_prem = 0.0
        else:
            # Full mode: full signal engine (confidence gate + trade rules + trade plan)
            class HistoricalProvider:
                def __init__(self, chain, candles):
                    self._chain = chain
                    self._candles = candles

                def fetch_option_chain(self, symbol):
                    if self._chain:
                        return self._chain
                    from trading_bot.core.models import OptionChain
                    from datetime import datetime
                    return OptionChain(symbol=symbol, spot=self._candles[-1].close,
                                       timestamp=datetime.now(), source="historical",
                                       expiries=[], expiry="", strikes=[],
                                       underlying_name=symbol)

                def fetch_candles(self, symbol, days=120):
                    return self._candles

            provider = HistoricalProvider(chain, past) if chain else HistoricalProvider(None, past)
            engine = SignalEngine(provider=provider, require_confidence=True, journal=None)
            sig = engine.run(symbol, prev_chain=None)

            if sig.direction == "NO TRADE":
                if sig.withheld_reason:
                    if "confidence" in sig.withheld_reason.lower():
                        report["withheld_confidence"] += 1
                    elif "rules" in sig.withheld_reason.lower() or "checklist" in sig.withheld_reason.lower():
                        report["withheld_rules"] += 1
                    else:
                        report["withheld_no_edge"] += 1
                else:
                    report["withheld_no_edge"] += 1
                continue

            plan = sig.trade_plan
            if not plan or not plan.get("active"):
                report["withheld_no_edge"] += 1
                continue

            levels = plan.get("levels", {})
            target = levels.get("target_strike")
            stop = levels.get("stop_strike")
            expiry = plan.get("expiry")
            if not target or not stop:
                report["skipped"] += 1
                continue

            direction = sig.direction
            score = sig.score
            confidence = sig.confidence
            strike = sig.strike
            entry_prem = plan.get("premium", {}).get("entry", 0) if plan else 0

        # Walk forward to check outcome
        outcome = None
        expiry_idx = None  # index in future where trade expires
        for i, c in enumerate(future):
            if direction == "BUY CALL":
                if c.high >= target:
                    outcome = "win"
                    break
                if c.low <= stop:
                    outcome = "loss"
                    break
            else:
                if c.low <= target:
                    outcome = "win"
                    break
                if c.high >= stop:
                    outcome = "loss"
                    break
        if outcome is None:
            outcome = "expired"
            expiry_idx = len(future) - 1

        # For expired trades, evaluate P&L at expiry using intrinsic value
        if outcome == "expired" and expiry_idx is not None:
            expiry_spot = future[expiry_idx].close
            from trading_bot.core.greeks import leg_greeks
            days_left = 0.001  # near zero
            iv = 0.20  # fallback
            leg_g = leg_greeks(expiry_spot, strike, days_left, iv,
                               "CE" if direction == "BUY CALL" else "PE")
            intrinsic = leg_g["price"]
            if intrinsic > entry_prem:
                outcome = "win"
            else:
                outcome = "loss"

        move = future[-1].close - spot
        dir_win = None if abs(move) < 1e-9 else (move > 0) == (score > 0)

        entries.append({
            "ts": past[-1].date + "T15:00:00",
            "symbol": symbol,
            "direction": direction,
            "score": round(score, 3),
            "confidence": confidence,
            "spot": round(spot, 2),
            "strike": strike,
            "expiry": expiry,
            "target": round(target, 1),
            "stop": round(stop, 1),
            "agents": {name: round(rep.score, 3) for name, rep in agents.items()},
            "chain_used": chain_used,
            "evaluated": True,
            "outcome": outcome,
            "direction_win": dir_win,
            "resolved_at": past[-1].date,
        })
        report["predictions"] += 1
        if chain_used:
            report["chain_predictions"] += 1
        report["trades"].append(entries[-1])
        report[{"win": "wins", "loss": "losses", "expired": "expired"}[outcome]] += 1

    backfilled = 0
    if journal is not None:
        backfilled = journal.backfill(entries)

    decided = report["wins"] + report["losses"]
    dir_decided = [e for e in entries if e.get("direction_win") is not None]
    dir_wins = sum(1 for e in dir_decided if e["direction_win"])

    return {
        "ok": True,
        "symbol": symbol,
        "candles": len(candles),
        "min_history": min_history,
        "predictions": report["predictions"],
        "wins": report["wins"],
        "losses": report["losses"],
        "expired": report["expired"],
        "skipped": report["skipped"],
        "chain_days": report["chain_days"],
        "chain_predictions": report["chain_predictions"],
        "chain_skipped": report["chain_skipped"],
        "withheld_confidence": report["withheld_confidence"],
        "withheld_rules": report["withheld_rules"],
        "withheld_no_edge": report["withheld_no_edge"],
        "win_rate": round(report["wins"] / decided, 3) if decided else None,
        "direction_win_rate": round(dir_wins / len(dir_decided), 3) if dir_decided else None,
        "trades": report["trades"],
        "backfilled": backfilled,
        "weights_active": bool(journal and journal.learned_weights()),
        "calibration_active": bool(journal and journal._calibration_samples()
                                   >= cfg.LEARNING_MIN_BIN_SAMPLES),
    }


def run_intraday_self_test(candles: list[Candle], symbol: str, journal=None,
                           min_history: int = 3,
                           entry_candle: int | None = None,
                           target_points: float | None = None,
                           stop_points: float | None = None,
                           min_confidence: float | None = None) -> dict:
    """Intraday walk-forward with same-day entry/exit on intraday candles.

    `candles` are intraday bars (e.g. 15-minute) with full timestamps. Each
    trading day is replayed independently: the signal is computed at the end
    of the entry window (`entry_candle` bars after the open, default
    cfg.INTRADAY_MAX_ENTRY_CANDLE), then the *same day's* remaining bars are
    walked to decide the outcome:

      * target hit first  -> win
      * stop hit first    -> loss
      * day closes / time-exit before either -> "expired" (evaluated by the
        underlying move against the entry, i.e. the premium at close).

    Targets/stops come from cfg.INTRADAY_TARGET_POINTS / STOP_POINTS (index
    points off entry) unless overridden. No historical intraday OI chains
    exist, so this runs the two candle-based agents (candle_pattern +
    technical_analysis) with the confidence gate.

    Every resolved prediction is backfilled into the learning journal just
    like the daily backtest.
    """
    from trading_bot.agents.candle_pattern_agent import CandlePatternAgent
    from trading_bot.agents.technical_analysis_agent import TechnicalAnalysisAgent
    from trading_bot.engine.signal_engine import SignalEngine

    entry_candle = entry_candle or cfg.INTRADAY_MAX_ENTRY_CANDLE
    target_pts = target_points if target_points is not None else cfg.INTRADAY_TARGET_POINTS
    stop_pts = stop_points if stop_points is not None else cfg.INTRADAY_STOP_POINTS
    max_hold = cfg.INTRADAY_MAX_HOLD_CANDLES
    time_exit = cfg.INTRADAY_TIME_EXIT_CANDLES
    conf_gate = min_confidence if min_confidence is not None else cfg.MIN_SIGNAL_CONFIDENCE
    threshold = cfg.BUY_CALL_THRESHOLD
    weights = cfg.AGENT_WEIGHTS

    # group candles by trading day (date part of the ISO timestamp)
    days: dict[str, list[Candle]] = {}
    order: list[str] = []
    for c in candles:
        d = c.date[:10]
        if d not in days:
            days[d] = []
            order.append(d)
        days[d].append(c)

    entries = []
    report = {"predictions": 0, "wins": 0, "losses": 0, "expired": 0,
              "skipped": 0, "chain_skipped": 0, "chain_days": 0,
              "chain_predictions": 0, "trades": [],
              "withheld_confidence": 0, "withheld_rules": 0, "withheld_no_edge": 0}

    _CANDLE_ONLY = (CandlePatternAgent(), TechnicalAnalysisAgent())

    def _is_intraday(c: Candle) -> bool:
        return len(c.date) > 10 and "T" in c.date

    # If any candle lacks a time component (daily data mixed in), refuse.
    for c in candles:
        if not _is_intraday(c):
            return {"ok": False,
                    "reason": "run_intraday_self_test requires intraday candles "
                              "(full ISO timestamps), got e.g. " + c.date}

    # flat list for slicing the "past" (everything up to a point)
    flat = list(candles)

    for di, day in enumerate(order):
        if di < min_history:
            continue
        dc = days[day]
        if len(dc) <= entry_candle + 1:
            report["skipped"] += 1
            continue

        # signal generated at the END of the entry window (no lookahead)
        # past = all candles before this day + this day's entry-window bars
        day_start = sum(len(days[o]) for o in order[:di])
        upto = day_start + entry_candle          # exclusive end of entry window
        past = flat[:upto]
        if len(past) < 10:
            report["skipped"] += 1
            continue

        spot = past[-1].close
        ctx = MarketContext(symbol=symbol, spot=spot, chain=None, candles=past)
        agents = {}
        for agent in _CANDLE_ONLY:
            rep = agent.run(ctx)
            if getattr(rep, "data_ok", False):
                agents[rep.agent] = rep
        if len(agents) < 2:
            report["skipped"] += 1
            continue

        wsum = sum(weights[a] for a in agents)
        score = sum(rep.score * weights[a] for a, rep in agents.items()) / wsum
        spread = max(rep.score for rep in agents.values()) - min(rep.score for rep in agents.values())
        agreement = max(0.0, 1.0 - spread / 2.0)
        confidence = round(SignalEngine._confidence(
            score, [rep.confidence for rep in agents.values()], agreement), 3)

        if abs(score) < threshold:
            report["withheld_no_edge"] += 1
            continue
        if confidence < conf_gate:
            report["withheld_confidence"] += 1
            continue

        direction = "BUY CALL" if score >= threshold else "BUY PUT"
        if direction == "BUY CALL":
            target, stop = spot + target_pts, spot - stop_pts
        else:
            target, stop = spot - target_pts, spot + stop_pts

        # walk the SAME day's remaining bars
        future = dc[entry_candle:entry_candle + max_hold]
        outcome = None
        exit_idx = len(future) - 1
        for i, c in enumerate(future):
            if i >= time_exit:          # time exit before the day closes
                exit_idx = i
                outcome = "expired"
                break
            if direction == "BUY CALL":
                if c.high >= target:
                    outcome = "win"
                    break
                if c.low <= stop:
                    outcome = "loss"
                    break
            else:
                if c.low <= target:
                    outcome = "win"
                    break
                if c.high >= stop:
                    outcome = "loss"
                    break
        if outcome is None:
            outcome = "expired"

        # expired / time-exited: grade by the underlying move at the exit bar.
        # A win requires the move to have covered at least 40% of the target
        # distance in our favour (real option premium + costs move that far),
        # so a flat or marginal day is counted as a loss.
        if outcome == "expired":
            exit_c = future[exit_idx]
            move = exit_c.close - spot
            need = target_pts * 0.40
            if direction == "BUY CALL":
                outcome = "win" if move >= need else "loss"
            else:
                outcome = "win" if move <= -need else "loss"
            dir_win = True if (direction == "BUY CALL") == (move > 0) else False
        else:
            move = future[-1].close - spot
            dir_win = None if abs(move) < 1e-9 else (move > 0) == (score > 0)

        interval = cfg.SYMBOLS.get(symbol, {}).get("strike_interval", 50.0)
        strike = round(spot / interval) * interval
        entries.append({
            "ts": past[-1].date + "T15:00:00",
            "symbol": symbol,
            "direction": direction,
            "score": round(score, 3),
            "confidence": confidence,
            "spot": round(spot, 2),
            "strike": strike,
            "expiry": day,
            "target": round(target, 1),
            "stop": round(stop, 1),
            "agents": {name: round(rep.score, 3) for name, rep in agents.items()},
            "chain_used": False,
            "evaluated": True,
            "outcome": outcome,
            "direction_win": dir_win,
            "resolved_at": day,
        })
        report["predictions"] += 1
        report["trades"].append(entries[-1])
        report[{"win": "wins", "loss": "losses", "expired": "expired"}[outcome]] += 1

    backfilled = 0
    if journal is not None:
        backfilled = journal.backfill(entries)

    decided = report["wins"] + report["losses"]
    dir_decided = [e for e in entries if e.get("direction_win") is not None]
    dir_wins = sum(1 for e in dir_decided if e["direction_win"])

    return {
        "ok": True,
        "symbol": symbol,
        "candles": len(candles),
        "days": len(order),
        "min_history": min_history,
        "entry_candle": entry_candle,
        "predictions": report["predictions"],
        "wins": report["wins"],
        "losses": report["losses"],
        "expired": report["expired"],
        "skipped": report["skipped"],
        "withheld_confidence": report["withheld_confidence"],
        "withheld_rules": report["withheld_rules"],
        "withheld_no_edge": report["withheld_no_edge"],
        "win_rate": round(report["wins"] / decided, 3) if decided else None,
        "direction_win_rate": round(dir_wins / len(dir_decided), 3) if dir_decided else None,
        "trades": report["trades"],
        "backfilled": backfilled,
        "weights_active": bool(journal and journal.learned_weights()),
        "calibration_active": bool(journal and journal._calibration_samples()
                                   >= cfg.LEARNING_MIN_BIN_SAMPLES),
    }


def scan_intraday(candles: list[Candle], symbol: str,
                  target_points: float | None = None,
                  stop_points: float | None = None,
                  min_confidence: float | None = None) -> dict:
    """Evaluate the CURRENT live intraday snapshot and return a trade
    recommendation with entry / target / stop and the agent analysis.

    Runs the two candle-based agents (candle_pattern + technical_analysis) on
    the most recent intraday candles (e.g. 5/15-minute bars), applies the
    composite threshold + confidence gate, and — if a directional signal
    passes — builds an intraday trade plan (same-day target/stop off entry in
    index points). Returns a dict shaped for the CLI/API:

        {ok, symbol, spot, time, direction, score, confidence, strike,
         entry, target, stop, risk_points, analysis: [{agent, bias, summary}],
         withheld_reason?}

    No chain is required, so it works on intraday candles alone (there are no
    historical intraday OI chains). Raises nothing: returns {"ok": False,
    "reason": ...} on bad input.
    """
    from trading_bot.agents.candle_pattern_agent import CandlePatternAgent
    from trading_bot.agents.technical_analysis_agent import TechnicalAnalysisAgent
    from trading_bot.engine.signal_engine import SignalEngine

    if not candles:
        return {"ok": False, "reason": "no candles provided"}
    for c in candles:
        if len(c.date) <= 10 or "T" not in c.date:
            return {"ok": False,
                    "reason": "scan_intraday requires intraday candles "
                              "(full ISO timestamps), got " + c.date}

    target_pts = target_points if target_points is not None else cfg.INTRADAY_TARGET_POINTS
    stop_pts = stop_points if stop_points is not None else cfg.INTRADAY_STOP_POINTS
    conf_gate = min_confidence if min_confidence is not None else cfg.MIN_SIGNAL_CONFIDENCE
    threshold = cfg.BUY_CALL_THRESHOLD
    weights = cfg.AGENT_WEIGHTS

    spot = candles[-1].close
    ctx = MarketContext(symbol=symbol, spot=spot, chain=None, candles=candles)
    agents = {}
    analysis = []
    for agent in (CandlePatternAgent(), TechnicalAnalysisAgent()):
        rep = agent.run(ctx)
        if getattr(rep, "data_ok", False):
            agents[rep.agent] = rep
            analysis.append({"agent": rep.agent, "bias": rep.bias,
                             "score": round(rep.score, 3),
                             "summary": rep.summary})
    if len(agents) < 2:
        return {"ok": False, "reason": "insufficient candle data for analysis"}

    wsum = sum(weights[a] for a in agents)
    score = sum(rep.score * weights[a] for a, rep in agents.items()) / wsum
    spread = max(rep.score for rep in agents.values()) - min(rep.score for rep in agents.values())
    agreement = max(0.0, 1.0 - spread / 2.0)
    confidence = round(SignalEngine._confidence(
        score, [rep.confidence for rep in agents.values()], agreement), 3)

    interval = cfg.SYMBOLS.get(symbol, {}).get("strike_interval", 50.0)
    strike = round(spot / interval) * interval

    out = {
        "ok": True,
        "symbol": symbol,
        "spot": round(spot, 2),
        "time": candles[-1].date,
        "score": round(score, 3),
        "confidence": confidence,
        "strike": strike,
        "target_points": target_pts,
        "stop_points": stop_pts,
        "analysis": analysis,
    }

    if abs(score) < threshold:
        out["direction"] = "NO TRADE"
        out["withheld_reason"] = "score below threshold (no edge)"
        return out
    if confidence < conf_gate:
        out["direction"] = "NO TRADE"
        out["withheld_reason"] = f"confidence {confidence:.0%} below gate {conf_gate:.0%}"
        return out

    direction = "BUY CALL" if score >= threshold else "BUY PUT"
    if direction == "BUY CALL":
        entry, target, stop = spot, spot + target_pts, spot - stop_pts
    else:
        entry, target, stop = spot, spot - target_pts, spot + stop_pts

    out.update({
        "direction": direction,
        "entry": round(entry, 2),
        "target": round(target, 2),
        "stop": round(stop, 2),
        "risk_points": stop_pts,
    })
    return out


__all__ = ["run_self_test", "run_intraday_self_test", "scan_intraday", "atr"]