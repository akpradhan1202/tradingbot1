"""AI-style market analysis block.

Turns the option chain + agent reports into the kind of digestible analysis a
trader expects:

  * headline + narrative (OI positioning, technical pattern) — plain-text
    template when no LLM is configured, DeepSeek commentary when available
  * seller position tables (CE writers above spot, PE writers below spot):
    strike, OI, OI change %, premium, interpretation
  * major resistance / support (OI walls + price levels from candles)
  * stop-loss levels for option sellers (and for the generated trade)

The deterministic content always exists; the LLM only *narrates* it.
"""

from __future__ import annotations

import math

from .deepseek_client import DeepSeekClient
from .greeks import chain_greeks, greeks_regime
from .models import MarketContext, OptionChain, OptionStrike

try:
    import config as cfg  # type: ignore  (script mode)
except ImportError:
    from .. import config as cfg  # type: ignore


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def build_ai_analysis(ctx: MarketContext, reports: list) -> dict:
    """Deterministic analysis block. Optionally enhanced by `narrate_analysis`."""
    chain = ctx.chain
    by_name = {r.agent: r for r in reports}

    ce_rows = _seller_rows(chain, "CE")
    pe_rows = _seller_rows(chain, "PE")

    resistance = _resistance_levels(chain)
    support = _support_levels(chain)
    candle_levels = _price_levels(ctx)

    sl = _seller_sl(chain, resistance, support)
    greeks = chain_greeks(chain)
    chain_paragraph = _chain_paragraph(ctx, by_name, ce_rows, pe_rows, resistance, support)
    technical_paragraph = _technical_paragraph(ctx, by_name)
    analysis = {
        "spot": chain.spot,
        "headline": _headline(ctx, resistance, support),
        # Two labelled paragraphs: chain positioning and the technical trade read.
        "chain_analysis": chain_paragraph,
        "technical_analysis": technical_paragraph,
        "narrative": " ".join(p for p in (chain_paragraph, technical_paragraph) if p),
        "llm": False,
        "ce_sellers": ce_rows,
        "pe_sellers": pe_rows,
        # Per-strike read for the 10 strikes just below / above the ATM strike.
        "near_strikes": _near_strikes(chain, n=10),
        "levels": {
            "resistance": resistance,
            "support": support,
            "price_high_10d": candle_levels["high"],
            "price_low_10d": candle_levels["low"],
            "ema20": candle_levels["ema20"],
            "ema50": candle_levels["ema50"],
        },
        "sl": sl,
        "seller_sl_map": build_seller_sl_map(chain),
        "greeks": {
            "net_delta_lots": greeks["net_delta_lots"],
            "net_gamma": greeks["net_gamma"],
            "gamma_flip_strike": greeks["gamma_flip_strike"],
            "theta_per_day": greeks["theta_per_day"],
            "theta_per_contract": greeks["theta_per_contract"],
            "vega_total": greeks["vega_total"],
            "atm_iv": greeks["atm_iv"],
            "atm_call": greeks["atm_call"],
            "atm_put": greeks["atm_put"],
        },
    }
    return analysis


# ---------------------------------------------------------------------------
# Seller SL map (both sides)
# ---------------------------------------------------------------------------
def build_seller_sl_map(chain) -> dict:
    """Constructs the seller stop-loss map from the chain's biggest OI walls.

    For each side it identifies the main seller strike (largest OI), the
    defense zone, the likely SL trigger (one strike interval toward the spot
    side) and the hard SL zone (two intervals), plus a ladder of danger
    levels. Returns a dict with "ce_seller" / "pe_seller" entries.
    """
    interval = chain.strike_interval() or 50.0
    spot = chain.spot
    out = {"interval": interval, "spot": spot, "ce_seller": None, "pe_seller": None}

    def _map(side: str) -> dict | None:
        legs = [leg for leg in chain.legs(side)
                if leg.oi > 0 and (leg.strike >= spot if side == "CE" else leg.strike <= spot)]
        if not legs:
            return None
        leg = max(legs, key=lambda l: l.oi)
        prev_oi = leg.oi - leg.cioi
        chg = (leg.cioi / prev_oi * 100) if prev_oi > 0 else 0.0
        strike = leg.strike
        label = "CE" if side == "CE" else "PE"
        if side == "CE":
            levels = [
                {"level": strike + 3 * interval, "tag": "extreme danger", "icon": "extreme"},
                {"level": strike + 2 * interval, "tag": "HARD SL / short-covering zone", "icon": "hard"},
                {"level": strike + 1 * interval, "tag": "SL TRIGGER", "icon": "trigger"},
                {"level": strike, "tag": f"Major {label} seller position", "icon": "major"},
            ]
            return {
                "side": label, "strike": strike,
                "oi": leg.oi, "oi_change_pct": round(chg, 1), "premium": round(leg.ltp, 2),
                "defense_low": strike, "defense_high": strike + interval,
                "sl_trigger": strike + interval, "hard_sl": strike + 2 * interval,
                "levels": levels,
            }
        levels = [
            {"level": strike - 3 * interval, "tag": "extreme danger", "icon": "extreme"},
            {"level": strike - 2 * interval, "tag": "HARD SL / short-covering zone", "icon": "hard"},
            {"level": strike - 1 * interval, "tag": "SL TRIGGER", "icon": "trigger"},
            {"level": strike, "tag": f"Major {label} seller position", "icon": "major"},
        ]
        return {
            "side": label, "strike": strike,
            "oi": leg.oi, "oi_change_pct": round(chg, 1), "premium": round(leg.ltp, 2),
            "defense_low": strike - interval, "defense_high": strike,
            "sl_trigger": strike - interval, "hard_sl": strike - 2 * interval,
            "levels": levels,
        }

    out["ce_seller"] = _map("CE")
    out["pe_seller"] = _map("PE")
    return out


def narrate_analysis(analysis: dict, ctx: MarketContext, reports: list) -> dict:
    """Ask DeepSeek for a short natural-language commentary. Falls back to the
    deterministic narrative on any failure (never raises)."""
    client = DeepSeekClient()
    if not client.available:
        return analysis
    try:
        digest = _llm_digest(analysis, ctx)
        system = (
            "You are a senior Indian index-options analyst writing a concise "
            "pre-trade briefing. Reply with EXACTLY two labelled paragraphs, "
            "each heading on its own line:\n"
            "\"Option Chain Analysis:\" then 2-3 plain-English sentences on "
            "who is selling where (CE/PE OI build-up), PCR, max pain and "
            "greeks, and the key level that invalidates the seller positions. "
            "End with one sentence starting 'Is it suitable to buy?' answering "
            "Yes/No/Not yet in a few words with the reason.\n"
            "\"Technical Analysis:\" then 2-3 sentences giving the OVERALL "
            "trade read from price action and technicals - the stance "
            "(bullish/bearish/neutral) and what to do, WITHOUT quoting any "
            "indicator values (no RSI / MACD / EMA / momentum numbers). "
            "End with one sentence starting 'Is it suitable to buy?' answering "
            "Yes/No/Not yet in a few words with the reason.\n"
            "Plain English only, no indicator jargon. No markdown, no "
            "disclaimers, no tables."
        )
        text = client.chat(system, digest).strip()
        if text:
            analysis["llm"] = True
            analysis["llm_model"] = client.model
            analysis["llm_commentary"] = text[:600]
            chain_txt, tech_txt = _split_llm_sections(text)
            if chain_txt:
                analysis["chain_analysis"] = chain_txt
            if tech_txt:
                analysis["technical_analysis"] = tech_txt
    except Exception:  # noqa: BLE001 — keep the deterministic analysis
        pass
    return analysis


def _split_llm_sections(text: str) -> tuple[str | None, str | None]:
    """Pull the two labelled paragraphs out of DeepSeek's reply. Returns
    (chain, technical) or (None, None) when the headings are missing."""
    import re
    m1 = re.search(r"Option\s+Chain\s+Analysis\s*:?", text)
    m2 = re.search(r"Technical\s+Analysis\s*:?", text)
    if not (m1 and m2):
        return None, None
    chain = text[m1.end():m2.start()].strip(" :\n")
    tech = text[m2.end():].strip(" :\n")
    return (chain or None), (tech or None)


# ---------------------------------------------------------------------------
# Near-the-money strikes (10 up / 10 down)
# ---------------------------------------------------------------------------
def _near_strikes(chain: OptionChain, n: int = 10) -> list[dict]:
    """Per-strike read for the `n` strikes just below and above the strike
    nearest to spot. Each row carries both sides' OI / change / premium, the
    strike PCR, a bull/bear/neutral sentiment tag (same convention as the
    chain tab: put-heavy OI -> bearish, call-heavy -> bullish) and a one-line
    read. Returns [] for an empty chain."""
    ordered = sorted(chain.strikes, key=lambda s: s.strike)
    if not ordered:
        return []
    atm = min(ordered, key=lambda s: abs(s.strike - chain.spot))
    idx = ordered.index(atm)
    window = ordered[max(0, idx - n): idx + n + 1]
    rows = []
    for s in window:
        ce, pe = s.ce, s.pe
        ce_oi = ce.oi if ce else 0.0
        pe_oi = pe.oi if pe else 0.0
        ce_cioi = ce.cioi if ce else 0.0
        pe_cioi = pe.cioi if pe else 0.0
        total = ce_oi + pe_oi
        if total <= 0:
            sent = {"key": "na", "label": "—"}
        else:
            pe_share = pe_oi / total
            if pe_share > 0.55:
                sent = {"key": "bear", "label": "Bearish"}
            elif pe_share < 0.45:
                sent = {"key": "bull", "label": "Bullish"}
            else:
                sent = {"key": "neutral", "label": "Neutral"}
        rows.append({
            "strike": s.strike,
            "atm": s.strike == atm.strike,
            "ce_oi": ce_oi, "ce_cioi": ce_cioi,
            "pe_oi": pe_oi, "pe_cioi": pe_cioi,
            "ce_ltp": round(ce.ltp, 2) if ce and ce.ltp else None,
            "pe_ltp": round(pe.ltp, 2) if pe and pe.ltp else None,
            "pcr": round(pe_oi / ce_oi, 3) if ce_oi > 0 else None,
            "sentiment": sent,
            "read": _strike_read(s, pe_share if total > 0 else None),
        })
    return rows


def _strike_read(s: OptionStrike, pe_share: float | None) -> str:
    """One-line interpretation for a single strike, mirroring the seller-table
    language: heavy OI build-up / dominant side / steady."""
    ce, pe = s.ce, s.pe
    ce_oi = ce.oi if ce else 0.0
    pe_oi = pe.oi if pe else 0.0
    ce_chg = (ce.cioi / (ce_oi - ce.cioi) * 100) if ce and ce_oi - ce.cioi > 0 else 0.0
    pe_chg = (pe.cioi / (pe_oi - pe.cioi) * 100) if pe and pe_oi - pe.cioi > 0 else 0.0
    if ce_oi <= 0 and pe_oi <= 0:
        return "No OI at this strike"
    if pe_share is not None and pe_share > 0.55:
        return ("Heavy put writing / support" if pe_chg >= 15 else
                "Put writing / support" if pe_chg >= 5 else "Put OI dominant")
    if pe_share is not None and pe_share < 0.45:
        return ("Heavy call writing / resistance" if ce_chg >= 15 else
                "Call writing / resistance" if ce_chg >= 5 else "Call OI dominant")
    return "Balanced CE/PE OI"


# ---------------------------------------------------------------------------
# Seller tables
# ---------------------------------------------------------------------------
def _seller_rows(chain: OptionChain, side: str, limit: int = 6) -> list[dict]:
    """Top strikes by OI for option writers. CE rows: strikes >= spot (call
    sellers cap upside). PE rows: strikes <= spot (put sellers floor downside)."""
    spot = chain.spot
    legs = []
    for leg in chain.legs(side):
        if side == "CE" and leg.strike < spot:
            continue
        if side == "PE" and leg.strike > spot:
            continue
        if leg.oi <= 0:
            continue
        prev_oi = leg.oi - leg.cioi
        chg = (leg.cioi / prev_oi * 100) if prev_oi > 0 else 0.0
        legs.append({
            "strike": leg.strike,
            "oi": leg.oi,
            "oi_change_pct": chg,
            "premium": leg.ltp,
            "side": side,
        })
    legs.sort(key=lambda r: r["oi"], reverse=True)
    if not legs:
        return []
    top = legs[:limit]
    max_oi = top[0]["oi"]
    rows = []
    for r in top:
        is_major = r["oi"] >= max_oi * 0.98
        rows.append({
            "strike": r["strike"],
            "oi": r["oi"],
            "oi_change_pct": round(r["oi_change_pct"], 1),
            "premium": round(r["premium"], 2),
            "is_major": is_major,
            "interpretation": _interpret(r, side, is_major),
        })
    return rows


def _interpret(r: dict, side: str, is_major: bool) -> str:
    if is_major:
        return ("Major call seller / resistance" if side == "CE"
                else "Major put seller / support")
    if r["oi_change_pct"] >= 15:
        return "Heavy call writing" if side == "CE" else "Heavy put writing"
    if r["oi_change_pct"] >= 5:
        return "Call writing" if side == "CE" else "Put writing"
    return "OI steady" if side == "CE" else "Put OI steady"


# ---------------------------------------------------------------------------
# Levels
# ---------------------------------------------------------------------------
def _resistance_levels(chain: OptionChain, n: int = 3) -> list[dict]:
    ce = [leg for leg in chain.legs("CE") if leg.strike > chain.spot and leg.oi > 0]
    ce.sort(key=lambda l: l.oi, reverse=True)
    out = []
    for i, leg in enumerate(ce[:n]):
        out.append({"strike": leg.strike, "oi": leg.oi,
                    "type": "major" if i == 0 else "secondary", "source": "OI"})
    return out


def _support_levels(chain: OptionChain, n: int = 3) -> list[dict]:
    pe = [leg for leg in chain.legs("PE") if leg.strike <= chain.spot and leg.oi > 0]
    pe.sort(key=lambda l: l.oi, reverse=True)
    out = []
    for i, leg in enumerate(pe[:n]):
        out.append({"strike": leg.strike, "oi": leg.oi,
                    "type": "major" if i == 0 else "secondary", "source": "OI"})
    return out


def _price_levels(ctx: MarketContext) -> dict:
    candles = ctx.candles
    levels = {"high": None, "low": None, "ema20": None, "ema50": None}
    if not candles:
        return levels
    window = candles[-10:]
    levels["high"] = round(max(c.high for c in window), 2)
    levels["low"] = round(min(c.low for c in window), 2)
    closes = [c.close for c in candles]
    from .indicators import ema_series
    e20 = ema_series(closes, 20)
    e50 = ema_series(closes, 50)
    levels["ema20"] = round(e20[-1], 2) if len(e20) and e20[-1] == e20[-1] else None
    levels["ema50"] = round(e50[-1], 2) if len(e50) and e50[-1] == e50[-1] else None
    return levels


# ---------------------------------------------------------------------------
# Stop-loss for sellers
# ---------------------------------------------------------------------------
def _seller_sl(chain: OptionChain, resistance: list, support: list) -> dict:
    interval = chain.strike_interval() or 50.0
    spot = chain.spot
    out = {
        "interval": interval,
        "ce_seller": None,
        "pe_seller": None,
    }
    if resistance:
        wall = resistance[0]["strike"]
        out["ce_seller"] = {
            "level": round(wall + interval, 2),
            "wall": wall,
            "reason": (f"Call sellers' stop-loss: if spot closes above the major "
                       f"call wall {wall:,.0f} (+{interval:g} buffer), short calls are trapped"),
        }
    if support:
        wall = support[0]["strike"]
        out["pe_seller"] = {
            "level": round(wall - interval, 2),
            "wall": wall,
            "reason": (f"Put sellers' stop-loss: if spot closes below the major "
                       f"put wall {wall:,.0f} (-{interval:g} buffer), short puts are trapped"),
        }
    return out


# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------
def _headline(ctx: MarketContext, resistance: list, support: list) -> str:
    spot = ctx.spot
    hi = resistance[0]["strike"] if resistance else None
    lo = support[0]["strike"] if support else None
    if lo and hi:
        if spot - lo < hi - spot:
            return (f"{ctx.symbol} is currently defended around {lo:,.0f}-{hi:,.0f} "
                    f"(spot {spot:,.0f}, nearer the {lo:,.0f} put wall).")
        return (f"{ctx.symbol} is capped by call writing at {hi:,.0f} and supported "
                f"by put writing at {lo:,.0f} (spot {spot:,.0f}).")
    if hi:
        return f"{ctx.symbol} faces heavy call writing at {hi:,.0f} (spot {spot:,.0f})."
    if lo:
        return f"{ctx.symbol} has put support at {lo:,.0f} (spot {spot:,.0f})."
    return f"{ctx.symbol} shows no dominant OI wall near spot {spot:,.0f}."


def _chain_paragraph(ctx, by_name, ce_rows, pe_rows, resistance, support) -> str:
    """Option Chain Analysis - plain English: who is selling where, what the
    OI structure says about direction, and an explicit 'is it suitable to
    buy?' verdict. No indicator jargon - the numbers stay in the tables."""
    spot = ctx.spot
    ce_rep = by_name.get("option_chain_analysis")
    pcr = ce_rep.details.get("pcr_oi") if ce_rep else None

    ce_wall = ce_rows[0]["strike"] if ce_rows else None
    pe_wall = pe_rows[0]["strike"] if pe_rows else None

    sentences = []
    if ce_wall and pe_wall:
        sentences.append(
            f"Call sellers have stacked up at {ce_wall:,.0f} and put sellers at "
            f"{pe_wall:,.0f}, so the market is expected to stay inside this "
            f"range (spot {spot:,.0f}).")
    elif ce_wall:
        sentences.append(f"Call sellers are defending {ce_wall:,.0f} - that is the ceiling (spot {spot:,.0f}).")
    elif pe_wall:
        sentences.append(f"Put sellers are supporting {pe_wall:,.0f} - that is the floor (spot {spot:,.0f}).")

    if pcr is not None:
        if pcr > 1.1:
            lean = ("more puts than calls are open, which usually means the crowd is "
                    "bearish and the contrarian edge is to buy dips")
        elif pcr < 0.9:
            lean = ("more calls than puts are open, which usually means the crowd is "
                    "chasing calls and the pullback risk is higher")
        else:
            lean = "calls and puts are balanced"
        sentences.append(f"The put-call ratio is {pcr:.2f} - {lean}.")

    gd = ce_rep.details.get("greeks") if ce_rep else None
    if gd and gd.get("net_delta_lots") is not None:
        nd = gd["net_delta_lots"]
        if nd > 1e5:
            n_txt = "net long - they expect the market to hold or rise"
        elif nd < -1e5:
            n_txt = "net short - they expect the market to stall or fall"
        else:
            n_txt = "roughly balanced"
        sentences.append(f"Overall, option sellers are positioned {n_txt}.")

    sl = _seller_sl(ctx.chain, resistance, support)
    danger = []
    ce_sl = sl.get("ce_seller") or {}
    pe_sl = sl.get("pe_seller") or {}
    if ce_sl.get("level"):
        danger.append(f"above {ce_sl['level']:,.0f} traps call sellers")
    if pe_sl.get("level"):
        danger.append(f"below {pe_sl['level']:,.0f} traps put sellers")
    if danger:
        sentences.append("Watch the danger levels: " + "; ".join(danger)
                         + ". A break of either forces those sellers to cover "
                         "and can add fuel to the move.")

    sentences.append("Is it suitable to buy? " + _chain_buy_verdict(by_name, ce_wall, pe_wall, spot))
    return " ".join(sentences) if sentences else f"No significant OI structure near spot {spot:,.0f}."


def _chain_buy_verdict(by_name: dict, ce_wall, pe_wall, spot: float) -> str:
    """The plain-English buy verdict for the option-chain read, driven by the
    option-chain agent's directional score (max pain + walls + greeks + PCR)."""
    agent = by_name.get("option_chain_analysis")
    score = agent.score if agent and agent.data_ok else 0.0
    if score >= cfg.BUY_CALL_THRESHOLD:
        return ("Yes, buy CALLS - the option-chain structure is bullish. "
                + (f"The trade stays valid while spot holds above the {pe_wall:,.0f} put wall."
                   if pe_wall else ""))
    if score <= cfg.BUY_PUT_THRESHOLD:
        return ("No for CALLS - the chain reads bearish, so PUTS are the edge instead. "
                + (f"They stay valid while spot remains below the {ce_wall:,.0f} call wall."
                   if ce_wall else ""))
    if pe_wall and ce_wall:
        return (f"Not yet - the chain is balanced, so wait for a close above {ce_wall:,.0f} "
                f"to buy calls or below {pe_wall:,.0f} to buy puts.")
    return "Not yet - wait for a clearer direction from the OI structure."


def _technical_paragraph(ctx, by_name) -> str:
    """Technical Analysis — the OVERALL trade read from price action and
    technicals. Deliberately no indicator values (no RSI/MACD/EMA numbers);
    the verdict is qualitative and ends in an actionable stance. Falls back to
    a candle-derived read when the agent reports are absent."""
    feat = _ta_features(ctx, by_name)
    if feat is None:
        return "Technical read: insufficient candle data for a technical assessment."

    s = feat["score"]
    if s > 0.55:
        stance = "strongly bullish"
    elif s > 0.15:
        stance = "bullish"
    elif s > -0.15:
        stance = "neutral"
    elif s > -0.55:
        stance = "bearish"
    else:
        stance = "strongly bearish"

    bits = []
    ts = feat["trend_score"]
    if ts > 0.3:
        bits.append("the index is in an uptrend")
    elif ts < -0.3:
        bits.append("the index is in a downtrend")
    else:
        bits.append("the index is in no clear trend")

    above = feat["above_emas"]
    if above is True:
        bits.append("price is trading above its key moving averages")
    elif above is False:
        bits.append("price is trading below its key moving averages")
    elif above is None:
        bits.append("price is chopping around its moving averages")

    if feat["rsi_stretch"]:
        bits.append(f"momentum is stretched ({feat['rsi_stretch']})")
    elif feat["momentum"] is not None:
        m = feat["momentum"]
        if abs(m) < 0.2:
            bits.append("short-term momentum is flat")
        elif m > 0:
            bits.append("short-term momentum is positive")
        else:
            bits.append("short-term momentum is negative")

    if feat["squeeze"]:
        bits.append("volatility is compressed - a breakout setup is forming")
    if feat["patterns"]:
        bits.append("recent candles show: " + ", ".join(feat["patterns"]))

    lead = ". ".join(b[0].upper() + b[1:] for b in bits if b) + "."

    chain_rep = by_name.get("option_chain_analysis")
    sup = chain_rep.details.get("support_strike") if chain_rep and chain_rep.data_ok else None
    res = chain_rep.details.get("resistance_strike") if chain_rep and chain_rep.data_ok else None
    if stance in ("strongly bullish", "bullish"):
        line = ("Is it suitable to buy? Yes, buy CALLS - the trend supports buyers. "
                + (f"The trade stays valid while spot holds above the {sup:,.0f} put wall." if sup else ""))
    elif stance in ("strongly bearish", "bearish"):
        line = ("Is it suitable to buy? No for CALLS - the trend favours sellers, "
                "so PUTS (or standing aside) are the safer read. "
                + (f"Put trades stay valid while spot stays below the {res:,.0f} call wall." if res else ""))
    else:
        line = ("Is it suitable to buy? Not yet - there is no clear trend, so wait for a "
                "breakout or a break of the key OI walls before acting.")
    return lead + " " + line


def _ta_features(ctx, by_name) -> dict | None:
    """Normalise the TA read into qualitative features (no numeric indicator
    values in the output). Uses the technical-analysis agent when available,
    otherwise derives the same features straight from the candles."""
    spot = ctx.spot
    ta = by_name.get("technical_analysis")
    if ta and ta.data_ok:
        det = ta.details
        rsi = det.get("rsi")
        rsi_stretch = None
        if rsi is not None:
            rsi_stretch = "overbought" if rsi > 70 else ("oversold" if rsi < 30 else None)
        e20, e50 = det.get("ema20"), det.get("ema50")
        above = None
        if e20 is not None and e50 is not None:
            above = spot > e20 > e50
            if not above and not (spot < e20 < e50):
                above = None
        sq = det.get("bollinger_squeeze_rank")
        cp = by_name.get("candle_pattern")
        pats = []
        if cp and cp.data_ok and cp.details.get("detections"):
            pats = [d["pattern"] for d in cp.details["detections"][-2:]]
        return {
            "score": ta.score,
            "trend_score": det.get("trend_score", 0.0) or 0.0,
            "above_emas": above,
            "rsi_stretch": rsi_stretch,
            "momentum": det.get("momentum_5d_pct"),
            "squeeze": sq is not None and sq < 0.2,
            "patterns": pats,
        }

    candles = ctx.candles
    if len(candles) < 30:
        return None
    from .indicators import ema_series, linreg_slope
    closes = [c.close for c in candles]
    slope = linreg_slope(closes[-10:], window=10)
    e20 = ema_series(closes, 20)[-1]
    e50 = ema_series(closes, 50)[-1]
    above = None
    if e20 == e20 and e50 == e50:
        above = spot > e20 > e50
        if not above and not (spot < e20 < e50):
            above = None
    # fallback stance: trend direction from the last 10 sessions
    score = 0.8 if slope > 0.0008 else (-0.8 if slope < -0.0008 else 0.0)
    return {
        "score": score,
        "trend_score": score,
        "above_emas": above,
        "rsi_stretch": None,
        "momentum": None,
        "squeeze": False,
        "patterns": [],
    }


def _llm_digest(analysis: dict, ctx: MarketContext) -> str:
    lines = [f"Symbol {ctx.symbol} spot {ctx.spot:,.2f} expiry {ctx.chain.expiry}",
             f"Resistance: {[(l['strike'], round(l['oi'])) for l in analysis['levels']['resistance']]}",
             f"Support: {[(l['strike'], round(l['oi'])) for l in analysis['levels']['support']]}",
             "CE sellers (strike, OI, chg%, premium): " +
             str([(r["strike"], round(r["oi"]), r["oi_change_pct"], r["premium"]) for r in analysis["ce_sellers"]]),
             "PE sellers: " +
             str([(r["strike"], round(r["oi"]), r["oi_change_pct"], r["premium"]) for r in analysis["pe_sellers"]]),
             "Seller SL: " + str(analysis["sl"]),
             "Price levels: " + str(analysis["levels"].get("price_high_10d")) + "/" +
             str(analysis["levels"].get("price_low_10d")) + " EMA20 " +
             str(analysis["levels"].get("ema20")),
             "Greeks: " + str({k: v for k, v in analysis.get("greeks", {}).items()
                                if k not in ("atm_call", "atm_put")}),
             "Near-the-money (10 up/down from ATM): " +
             _near_strikes_digest(analysis.get("near_strikes") or [])]
    return "\n".join(lines)


def _near_strikes_digest(rows: list[dict]) -> str:
    """Compact summary of the near-the-money window for the LLM digest:
    bull/bear/neutral counts plus the biggest OI strikes on each side."""
    if not rows:
        return "no data"
    counts: dict[str, int] = {}
    ce_max = pe_max = (None, 0.0)
    for r in rows:
        k = r["sentiment"]["key"]
        counts[k] = counts.get(k, 0) + 1
        if r["ce_oi"] > ce_max[1]:
            ce_max = (r["strike"], r["ce_oi"])
        if r["pe_oi"] > pe_max[1]:
            pe_max = (r["strike"], r["pe_oi"])
    return (f"bull {counts.get('bull', 0)} / bear {counts.get('bear', 0)} / "
            f"neutral {counts.get('neutral', 0)} strikes; max CE OI "
            f"{ce_max[0]:,.0f} ({ce_max[1]:,.0f}), max PE OI {pe_max[0]:,.0f} "
            f"({pe_max[1]:,.0f})")


# ---------------------------------------------------------------------------
def format_oi_cr(v: float) -> str:
    """Indian units: 22.16 Cr / 8.4 L / plain."""
    if v >= 1e7:
        return f"{v / 1e7:.2f} Cr"
    if v >= 1e5:
        return f"{v / 1e5:.1f} L"
    return f"{v:,.0f}"
