#!/usr/bin/env python3
"""Tiny HTTP API + static file server for the Option Signal Bot.

Serves the React test UI (trading_bot/ui/index.html) at / and exposes JSON
endpoints for generating signals. Pure Python standard library — no Flask, no
Node, no build step.

    python trading_bot/server.py            # http://localhost:8000
    python trading_bot/server.py --port 9000 --no-ui

Endpoints:
    GET  /api/meta       -> symbols, agent weights, thresholds, providers
    POST /api/signal     -> {symbol, provider} -> Signal JSON
    POST /api/ui         -> {market} heartbeat from the UI; gates the
                            background stock API fetches on the Stocks tab
    GET  /api/health     -> detailed health check (cache, feed, tokens, learning)
    GET  /               -> the React UI (if ui/index.html exists)
"""

from __future__ import annotations

import argparse
import email.utils
import json
import logging
import os
import random
import sys
import threading
import time
import traceback
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

# Make `python trading_bot/server.py` work without installing the package.
if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trading_bot import config as cfg
from trading_bot.core.breakout_model import BreakoutModel
from trading_bot.core.breakout_scanner import scan_stocks
from trading_bot.core.news_feed import NewsAgent, aggregate_stock_news
from trading_bot.core.stock_forecast import StockForecaster
from trading_bot.core.data_cache import DataCache
from trading_bot.core.event_news import EventNewsAgent
from trading_bot.core.global_markets import GlobalMarketsAgent
from trading_bot.core.greeks import chain_greeks
from trading_bot.core.learning import PredictionJournal
from trading_bot.core.live_learner import LiveLearner
from trading_bot.core.models import Candle
from trading_bot.core.upstox_client import UpstoxClient, parse_candles
from trading_bot.core.upstox_feed import FeedStore, UpstoxFeed, decode_feed_response
from trading_bot.engine.signal_engine import LiveProvider, SignalEngine, UpstoxProvider


# ---------------------------------------------------------------------------
# Structured logging
# ---------------------------------------------------------------------------
def _setup_logging() -> logging.Logger:
    logger = logging.getLogger("option_signal_bot")
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler(sys.stderr)
    fmt = logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S"
    )
    handler.setFormatter(fmt)
    logger.addHandler(handler)
    return logger


LOG = _setup_logging()


def _log_json(event: str, **kwargs) -> None:
    """Emit a structured JSON log line."""
    payload = {"ts": datetime.utcnow().isoformat() + "Z", "event": event, **kwargs}
    LOG.info(json.dumps(payload, separators=(",", ":")))


def _max_pain(chain) -> float:
    """Strike where total buyer payout is smallest (same logic as the analyzer)."""
    import math
    best_strike, best_payout = 0.0, math.inf
    ce = {leg.strike: leg.oi for leg in chain.legs("CE")}
    pe = {leg.strike: leg.oi for leg in chain.legs("PE")}
    for st in chain.strikes:
        s = st.strike
        payout = 0.0
        for k, oi in ce.items():
            if s > k:
                payout += oi * (s - k)
        for k, oi in pe.items():
            if k > s:
                payout += oi * (k - s)
        if payout < best_payout:
            best_payout, best_strike = payout, s
    return best_strike

UI_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ui", "index.html")

# TTL caches for the live learner's training candles: the 5-minute Upstox
# fetch (and the 6-month daily fallback) are shared across the 2s auto-refresh
# ticks so we don't hammer the API every few seconds — a fresh 5-min bar only
# appears every 5 minutes anyway.
_TRAIN_TTL = 45
_train_lock = threading.Lock()
_intra_cache: dict[str, tuple[float, list]] = {}
_daily_cache: dict[str, tuple[float, list]] = {}


def _cached_fetch(cache: dict, key: str, fetcher) -> list | None:
    """TTL-cached fetch: reuse the cached candle list while fresh, else call
    `fetcher()` (which returns None or a list) and store the result."""
    now = time.time()
    with _train_lock:
        hit = cache.get(key)
        if hit and now - hit[0] < _TRAIN_TTL:
            return hit[1]
    try:
        candles = fetcher()
        if not candles:
            return None
        with _train_lock:
            cache[key] = (now, candles)
        return candles
    except Exception as e:  # noqa: BLE001 — learner is best-effort
        LOG.warning("training candles %s: %s", key, e)
        return None


def _candle_list(parsed: list) -> list[Candle]:
    return [Candle(date=c["date"], open=c["open"], high=c["high"],
                   low=c["low"], close=c["close"], volume=c["volume"])
            for c in parsed]


def _append_live(candles: list[Candle], symbol: str) -> tuple[list[Candle], dict | None]:
    """Append today's live quote candle when Upstox history is stale (it lags
    a day). Shared by the index/stock learner and breakout paths so every
    model sees the current session's move."""
    from trading_bot.core.upstox_client import append_live_day_candle
    return append_live_day_candle(candles, symbol, make=lambda d: Candle(**d))


def _intraday_candles(symbol: str):
    """~6 months of 5-minute candles for `symbol` via Upstox, TTL-cached.
    None when no token, the fetch fails, or too few bars came back."""
    def _fetch():
        up = UpstoxClient()
        if not up.available:
            return None
        rows = up.candles(symbol, days=cfg.LIVE_LEARNER_HISTORY_DAYS,
                          interval=cfg.LIVE_LEARNER_INTERVAL)
        parsed = parse_candles(rows, days=cfg.LIVE_LEARNER_MAX_HISTORY)
        candles = _candle_list(parsed)
        candles, _live = _append_live(candles, symbol)
        return candles if len(candles) >= 10 else None
    return _cached_fetch(_intra_cache, symbol, _fetch)


def _stock_candles(symbol: str):
    """5-MINUTE candles for one STOCK via Upstox, TTL-cached. Intraday bars
    feed both the about-to-breakout scan (today's session high) and the
    next-5-minute forecast, so stocks get the same intraday treatment as
    NIFTY/SENSEX. Returns None when there is no token, no instrument key,
    or too few bars."""
    def _fetch():
        up = UpstoxClient()
        if not up.available:
            return None
        rows = up.candles(symbol, days=cfg.BREAKOUT_HISTORY_DAYS,
                          interval=cfg.LIVE_LEARNER_INTERVAL)
        parsed = parse_candles(rows, days=cfg.LIVE_LEARNER_MAX_HISTORY)
        candles = _candle_list(parsed)
        candles.sort(key=lambda c: c.date)  # oldest first (scanner contract)
        candles, _live = _append_live(candles, symbol)
        return candles if len(candles) >= 10 else None
    # separate key space from the index daily cache
    return _cached_fetch(_daily_cache, "stock:" + symbol, _fetch)


def _stock_daily_candles(symbol: str):
    """~6 months of DAILY candles for one STOCK via Upstox, TTL-cached. Feeds
    the breakout model (resistance/volume/close rules are daily-bar based)."""
    def _fetch():
        up = UpstoxClient()
        if not up.available:
            return None
        rows = up.candles(symbol, days=cfg.BREAKOUT_HISTORY_DAYS, interval="day")
        parsed = parse_candles(rows, days=cfg.LIVE_LEARNER_MAX_HISTORY)
        candles = _candle_list(parsed)
        candles.sort(key=lambda c: c.date)  # oldest first
        candles, _live = _append_live(candles, symbol)
        return candles if len(candles) >= 30 else None
    return _cached_fetch(_daily_cache, "stockday:" + symbol, _fetch)


def _daily_candles(symbol: str, provider: str):
    """~6 months of daily candles for the learner (the signal path keeps its
    own 120-day cache; this longer window is for training only), TTL-cached."""
    def _fetch():
        if provider == "upstox":
            up = UpstoxClient()
            if not up.available:
                return None
            rows = up.candles(symbol, days=cfg.LIVE_LEARNER_HISTORY_DAYS,
                              interval="day")
            parsed = parse_candles(rows, days=cfg.LIVE_LEARNER_MAX_HISTORY)
            candles = _candle_list(parsed)
            candles, _live = _append_live(candles, symbol)
            return candles
        from trading_bot.core.bse_client import BseClient
        from trading_bot.core.nse_client import NseClient
        exchange = cfg.SYMBOLS.get(symbol, {}).get("exchange")
        want_bse = (provider == "bse") or (exchange == "BSE" and provider != "nse")
        if want_bse:
            candles = BseClient().fetch_candles(days=cfg.LIVE_LEARNER_HISTORY_DAYS)
        else:
            candles = NseClient().fetch_candles(symbol, cfg.LIVE_LEARNER_HISTORY_DAYS)
        return sorted(candles, key=lambda c: c.date)
    return _cached_fetch(_daily_cache, symbol, _fetch)


def _train_candles(symbol: str, provider: str):
    """(candles, interval) for the live learner: 5-minute bars via Upstox when
    possible, otherwise ~6 months of daily bars."""
    if provider == "upstox":
        intra = _intraday_candles(symbol)
        if intra is not None:
            return intra, cfg.LIVE_LEARNER_INTERVAL
    daily = _daily_candles(symbol, provider)
    if daily is not None:
        return daily, "1day"
    return None, None


def _train_stock(symbol: str, source: str, learner=None, sfc=None) -> None:
    """Background stock data agent: fetch REAL Upstox candles for one stock
    and train the stock models on them, exactly like the index learner gets
    trained on NIFTY. Refits the live 5-min learner AND the multi-timeframe
    StockForecaster (15m/30m/1h on 5-min bars, 1d/2d on daily bars) on the
    freshest ~6 months; past forecasts resolve automatically. The candle
    fetches are TTL-cached (45s), so each 5-min poll pulls fresh data.
    Best-effort — a failure for one stock never stops the poller."""
    intraday = _stock_candles(symbol)
    if intraday is not None and learner is not None:
        try:
            fc = learner.update(symbol, intraday, cfg.LIVE_LEARNER_INTERVAL)
            if fc.get("available"):
                print(f"  [learn] {symbol} 5min: {fc['direction']} "
                      f"{fc['points']:+.1f} pts ({fc['samples']} samples)")
        except Exception as e:  # noqa: BLE001 — one stock must not stop the poll
            print(f"  [learn] {symbol} skipped: {type(e).__name__}: {e}")
    if sfc is not None:
        try:
            horizons: dict = {}
            if intraday is not None:
                fi = sfc.forecast(symbol, intraday)
                horizons.update((fi or {}).get("horizons", {}))
            daily = _stock_daily_candles(symbol)
            if daily is not None:
                fd = sfc.forecast(symbol, daily)
                horizons.update((fd or {}).get("horizons", {}))
            if horizons:
                print(f"  [stock] {symbol}: horizons trained "
                      f"{sorted(horizons)} (spot {horizons.get('15min') and 'ok'})")
        except Exception as e:  # noqa: BLE001 — one stock must not stop the poll
            print(f"  [stock] {symbol} skipped: {type(e).__name__}: {e}")


class _CachedProvider(LiveProvider):
    """Degraded provider: serves the last-known-good chain + candles from the
    DataCache when the live Upstox fetch is blocked/rate-limited (HTTP 429/403),
    so the UI shows (stale) real data instead of a hard 'no data' error. The
    intraday read is skipped — the momentum agent simply drops out of the vote
    until live data returns."""

    def __init__(self, entry: dict) -> None:
        self._entry = entry

    def fetch_market(self, symbol: str):
        return (self._entry["chain"], self._entry["candles"],
                list(self._entry["warnings"]))

    def fetch_intraday(self, symbol: str):
        return None


def _leg_dict(leg, greeks=None) -> dict | None:
    if leg is None:
        return None
    out = {"oi": round(leg.oi, 2), "cioi": round(leg.cioi, 2),
           "volume": round(leg.volume, 2), "ltp": round(leg.ltp, 2),
           "iv": round(leg.iv, 4) if leg.iv is not None else None}
    if greeks is not None:
        out["greeks"] = greeks
    return out


def _chain_to_dict(chain) -> dict:
    greeks = chain_greeks(chain)
    by_strike = greeks.pop("by_strike", {})
    return {
        "symbol": chain.symbol,
        "spot": chain.spot,
        "timestamp": chain.timestamp.isoformat(timespec="seconds"),
        "expiry": chain.expiry,
        "expiries": chain.expiries,
        "source": chain.source,
        "interval": chain.strike_interval(),
        "num_strikes": len(chain.strikes),
        "greeks": greeks,
        "strikes": [{
            "strike": s.strike,
            "ce": _leg_dict(s.ce, by_strike.get(s.strike, {}).get("ce")),
            "pe": _leg_dict(s.pe, by_strike.get(s.strike, {}).get("pe")),
        } for s in chain.strikes],
    }


def _meta() -> dict:
    return {
        "symbols": [
            {"name": name, "exchange": meta["exchange"],
             "strike_interval": meta["strike_interval"]}
            for name, meta in cfg.SYMBOLS.items()
        ],
        "weights": cfg.AGENT_WEIGHTS,
        "thresholds": {
            "buy_call": cfg.BUY_CALL_THRESHOLD,
            "buy_put": cfg.BUY_PUT_THRESHOLD,
        },
        "providers": ["upstox"],
        "stocks": cfg.STOCK_SYMBOLS,
        "deepseek": {
            "enabled": bool(cfg.DEEPSEEK_API_KEY),
            "model": cfg.DEEPSEEK_MODEL,
        },
        "poll": {
            "seconds": getattr(Handler, "poll_seconds", cfg.POLL_DEFAULT_SECONDS),
            "min_confidence": cfg.MIN_SIGNAL_CONFIDENCE,
        },
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "OptionSignalBot/1.0"

    # Last reported active UI market tab (the browser pings POST /api/ui).
    # Gates the background stock API fetches on the Stocks tab being open.
    ui: dict = {"market": None, "at": 0.0}

    # ------------------------------------------------------------- helpers --
    def _send_json(self, obj: dict, status: int = 200) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.end_headers()
        self.wfile.write(body)

    def _send_text(self, text: str, status: int = 200, ctype: str = "text/plain; charset=utf-8") -> None:
        body = text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.end_headers()
        self.wfile.write(body)

    def _read_body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {}

    # ---------------------------------------------------------------- routes --
    def do_OPTIONS(self) -> None:  # CORS preflight
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/meta":
            self._send_json(_meta())
        elif path == "/api/chain":
            self._send_chain(parse_qs(urlparse(self.path).query))
        elif path == "/api/status":
            self._send_json(self._status())
        elif path == "/api/learning":
            journal = getattr(Handler, "journal", None)
            learner = getattr(Handler, "learner", None)
            out = journal.stats() if journal is not None else {"enabled": False}
            out["live_learner"] = (learner.stats() if learner is not None
                                    else {"enabled": False})
            self._send_json(out)
        elif path == "/api/trades":
            # Deduplicated trade history. Default: LIVE signals only (the Live
            # Trade tab). ?scope=training returns the self-test backfill
            # trades (the Learning tab) — the two are never mixed.
            from trading_bot.core.trade_history import summarize_trades
            journal = getattr(Handler, "journal", None)
            if journal is None:
                self._send_json({"trades": [], "count": 0, "scope": "live",
                                 "note": "journal disabled"})
                return
            qs = parse_qs(urlparse(self.path).query)
            scope = str((qs.get("scope") or ["live"])[0])
            src = None if scope == "all" else ("backfill" if scope == "training" else "live")
            trades = summarize_trades(journal.entries(), source=src)
            self._send_json({"trades": trades, "count": len(trades),
                             "scope": scope})
        elif path == "/api/stocks/breakouts":
            self._send_json(self._stock_breakouts())
        elif path == "/api/stocks/news":
            self._send_json(self._stock_news())
        elif path == "/api/news/event":
            agent = getattr(Handler, "event_news", None)
            self._send_json(agent.analyze() if agent is not None
                            else {"ok": False, "note": "event news agent disabled"})
        elif path == "/api/global-markets":
            agent = getattr(Handler, "global_markets", None)
            self._send_json(agent.analyze() if agent is not None
                            else {"ok": False,
                                  "verdict": {"bias": "🟡", "label": "Neutral",
                                              "summary": "global markets agent disabled"},
                                  "rows": [], "chain": []})
        elif path == "/api/health":
            self._send_json({"ok": True, "ui": os.path.exists(UI_PATH)})
        elif path in ("/", "/index.html"):
            self._serve_ui()
        else:
            self._send_json({"error": f"not found: {path}"}, status=404)

    def _send_chain(self, qs: dict) -> None:
        symbol = str((qs.get("symbol") or [cfg.DEFAULT_SYMBOL])[0]).upper()
        provider = str((qs.get("provider") or ["upstox"])[0])
        refresh = str((qs.get("refresh") or ["0"])[0]).lower() in ("1", "true", "yes")
        if symbol not in cfg.SYMBOLS:
            self._send_json({"error": f"unknown symbol {symbol!r}"}, status=400)
            return
        if provider != "upstox":
            self._send_json({"error": f"unknown provider {provider!r} - "
                                       f"only 'upstox' is supported"}, status=400)
            return
        cache = getattr(Handler, "cache", None)
        degraded = False
        try:
            up = UpstoxProvider(cache=cache,
                                cache_ttl=getattr(Handler, "poll_seconds", cfg.POLL_DEFAULT_SECONDS),
                                refresh=refresh)
            chain, _candles, warnings = up.fetch_market(symbol)
        except Exception as e:  # noqa: BLE001
            # Live provider blocked/rate-limited: degrade to the last-known-good
            # cached snapshot instead of failing the whole chain view.
            entry = cache.peek(symbol) if cache is not None else None
            if entry is None:
                traceback.print_exc()
                self._send_json({"error": f"{type(e).__name__}: {e}"}, status=500)
                return
            LOG.warning("live provider failed for %s (%s) - serving cached chain",
                        symbol, e)
            chain = entry["chain"]
            warnings = list(entry["warnings"])
            warnings.append("Live Upstox data is blocked/rate-limited right now - "
                            "showing the last good chain snapshot. It will refresh "
                            "automatically when the API recovers.")
            degraded = True
        feed = getattr(Handler, "feed", None)
        feed_info = None
        if feed is not None and not degraded:
            _changed, feed_info = feed.apply(chain)
            if not _changed:
                fst = feed.status()
                feed_info["connected"] = fst.get("connected")
                feed_info["error"] = fst.get("error")
        out = _chain_to_dict(chain)
        out["provider"] = provider
        out["lot_size"] = cfg.SYMBOLS.get(symbol, {}).get("lot_size")
        out["max_pain"] = _max_pain(chain)
        out["warnings"] = warnings
        out["feed"] = feed_info
        if cache is not None:
            if degraded:
                out["data_cache"] = {"cached": True, "degraded": True,
                                     "age_seconds": int(time.time() - entry["ts"]),
                                     "source": "cached"}
            else:
                out["data_cache"] = cache.info(symbol)
        self._send_json(out)

    def _stock_breakouts(self) -> dict:
        """Scan STOCK_SYMBOLS for stocks about to break out (Stocks tab).
        Intraday: session-high breakout score on 5-min candles PLUS the same
        next-5-minute forecast the indices get (live learner per stock).
        Best-effort: without a token or an empty list it returns a note
        instead of failing."""
        symbols = list(cfg.STOCK_SYMBOLS)
        if not symbols:
            return {"stocks": [], "configured": 0,
                    "note": "No stocks configured - add symbols to STOCK_SYMBOLS in config.py"}
        learner = getattr(Handler, "learner", None)
        model = getattr(Handler, "breakout_model", None)
        sfc = getattr(Handler, "stock_forecast", None)
        news = getattr(Handler, "news_agent", None)
        results = scan_stocks(symbols, _stock_candles)
        # index daily candles for relative-strength / market-trend checks
        index_candles = None
        try:
            index_candles = _daily_candles("NIFTY", "upstox")
        except Exception:  # noqa: BLE001
            index_candles = None
        for r in results:
            fc = None
            m = None
            if r.get("class") not in ("NO DATA", "ERROR", "INSUFFICIENT DATA"):
                try:
                    candles = _stock_candles(r["symbol"])
                    if candles:
                        fc = learner.update(r["symbol"], candles,
                                            cfg.LIVE_LEARNER_INTERVAL)
                except Exception:  # noqa: BLE001 — forecast must never break the scan
                    fc = None
                if model is not None:
                    try:
                        daily = _stock_daily_candles(r["symbol"])
                        if daily:
                            # score BOTH setups — breakout above resistance and
                            # breakdown below support — and surface the stronger
                            # one (the other stays in `alt`)
                            up = model.analyze(r["symbol"], daily,
                                               index_candles=index_candles,
                                               delivery_pct=None, direction="up")
                            dn = model.analyze(r["symbol"], daily,
                                               index_candles=index_candles,
                                               delivery_pct=None, direction="down")
                            m = up if (up.get("score") or 0) >= (dn.get("score") or 0) else dn
                            m["alt"] = dn if m is up else up
                    except Exception:  # noqa: BLE001 — model must never break the scan
                        m = None
                if sfc is not None:
                    try:
                        # intraday horizons (15m/30m/1h) from 5-min candles +
                        # daily horizons (1d/2d) from daily candles, merged
                        sf = {"symbol": r["symbol"].upper(), "available": False,
                              "horizons": {}, "spot": None, "last_candle": None}
                        intraday = _stock_candles(r["symbol"])
                        if intraday:
                            fi = sfc.forecast(r["symbol"], intraday)
                            sf["horizons"].update((fi or {}).get("horizons", {}))
                            sf["spot"] = (fi or {}).get("spot")
                            sf["last_candle"] = (fi or {}).get("last_candle")
                        daily = _stock_daily_candles(r["symbol"])
                        if daily:
                            fd = sfc.forecast(r["symbol"], daily)
                            sf["horizons"].update((fd or {}).get("horizons", {}))
                            if sf["spot"] is None:
                                sf["spot"] = (fd or {}).get("spot")
                            if sf["last_candle"] is None:
                                sf["last_candle"] = (fd or {}).get("last_candle")
                        sf["available"] = bool(sf["horizons"])
                        r["stock_forecast"] = sf
                    except Exception:  # noqa: BLE001 — forecast must never break the scan
                        r["stock_forecast"] = None
            r["forecast"] = fc
            r["model"] = m
            if news is not None:
                try:
                    r["news"] = news.analyze(r["symbol"])
                except Exception:  # noqa: BLE001 — news must never break the scan
                    r["news"] = None
        return {"stocks": results, "configured": len(symbols), "note": None}

    def _stock_news(self) -> dict:
        """Stock News sub-tab of the Stocks section: the per-stock news scan
        (multi-source Google News RSS) aggregated across STOCK_SYMBOLS into
        one feed — top stories with the stock each story is about + its news
        bias, the distinct outlets seen, and per-stock cards. Best-effort:
        without the agent or a network it returns a clean empty note."""
        symbols = list(cfg.STOCK_SYMBOLS)
        agent = getattr(Handler, "news_agent", None)
        stock_news: list[dict] = []
        for sym in symbols:
            n = agent.analyze(sym) if agent is not None else {}
            stock_news.append({
                "symbol": sym,
                "available": n.get("available", False),
                "bias": n.get("bias", "NEUTRAL"),
                "sentiment": n.get("sentiment", 0.0),
                "move_score": n.get("move_score", 0),
                "count": n.get("count", 0),
                "catalysts": n.get("catalysts", []),
                "headlines": n.get("headlines", []),
                "note": n.get("note"),
                "fetched_at": n.get("fetched_at"),
            })
        agg = aggregate_stock_news(stock_news)
        return {"stocks": stock_news, "configured": len(symbols), **agg,
                "note": (None if any(s.get("available") for s in stock_news)
                          else "news feed unavailable right now")}

    def _status(self) -> dict:
        cache = getattr(Handler, "cache", None)
        info = {}
        if cache is not None:
            for sym in cfg.SYMBOLS:
                i = cache.info(sym)
                if i:
                    info[sym] = i
        feed = getattr(Handler, "feed", None)
        return {
            "poll_seconds": getattr(Handler, "poll_seconds", cfg.POLL_DEFAULT_SECONDS),
            "min_confidence": cfg.MIN_SIGNAL_CONFIDENCE,
            "cache": info,
            "feed": feed.status() if feed is not None else {"connected": False, "error": "feed disabled"},
        }

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        body = self._read_body()
        if path == "/api/ui":
            self._send_json(_record_ui(str(body.get("market") or "")))
            return
        symbol = str(body.get("symbol") or cfg.DEFAULT_SYMBOL).upper()
        provider = str(body.get("provider") or "upstox")
        if provider != "upstox":
            self._send_json({"error": f"unknown provider {provider!r} - "
                                       f"only 'upstox' is supported"}, status=400)
            return
        if symbol not in cfg.SYMBOLS:
            self._send_json({"error": f"unknown symbol {symbol!r}"}, status=400)
            return
        if path == "/api/learning/self-test":
            self._send_json(self._run_self_test(symbol, provider))
            return
        if path != "/api/signal":
            self._send_json({"error": f"not found: {path}"}, status=404)
            return
        refresh = bool(body.get("refresh"))
        cache = getattr(Handler, "cache", None)
        # previous snapshot (premium/volume change checks for the buy rules)
        prev_chain = cache.prev(symbol) if cache is not None else None
        journal = getattr(Handler, "journal", None)
        degraded = False
        degraded_entry = None
        try:
            try:
                up = UpstoxProvider(cache=cache,
                                    cache_ttl=getattr(Handler, "poll_seconds", cfg.POLL_DEFAULT_SECONDS),
                                    refresh=refresh)
                engine = SignalEngine(provider=up, llm="auto", journal=journal)
                sig = engine.run(symbol, prev_chain=prev_chain,
                                  intraday=_intraday_candles(symbol))
            except Exception as e:  # noqa: BLE001
                # Live provider blocked/rate-limited: degrade to the last-known-
                # good cached snapshot instead of a hard 'no data' error. The
                # signal is rebuilt from cached chain + candles; the momentum
                # agent (which needs live 5-min bars) drops out until data
                # returns. With no cache to fall back to the error propagates
                # to the outer handler below.
                entry = cache.peek(symbol) if cache is not None else None
                if entry is None:
                    raise
                LOG.warning("live provider failed for %s (%s) - serving cached signal",
                            symbol, e)
                degraded = True
                degraded_entry = entry
                engine = SignalEngine(provider=_CachedProvider(entry),
                                      llm="auto", journal=journal)
                sig = engine.run(symbol, prev_chain=prev_chain, intraday=None)
            out = sig.to_dict()
            out["symbol_meta"] = cfg.SYMBOLS.get(sig.symbol, {})
            if cache is not None:
                if degraded and degraded_entry is not None:
                    age = int(time.time() - degraded_entry["ts"])
                    out["data_cache"] = {"cached": True, "degraded": True,
                                         "age_seconds": age, "source": "cached"}
                    out.setdefault("warnings", []).append(
                        f"Live Upstox data is blocked/rate-limited right now - showing the "
                        f"last good snapshot ({age}s old). It refreshes automatically when "
                        f"the API recovers.")
                else:
                    out["data_cache"] = cache.info(symbol)
            # Live self-learning: on every (auto-)refresh the learner merges
            # the freshest candles, resolves its last forecast, refits and
            # predicts the next candle (5-min via Upstox, daily otherwise).
            out["next_candle"] = self._forecast(symbol, provider)
            # Quick-scalp plan for the AI Analysis tab: 50-pt spot scalp built
            # from the 5-min forecast + EMA20 trend + OI walls. Best-effort -
            # a failure never breaks the signal.
            out["scalping"] = self._scalping(symbol, out)
            self._send_json(out)
        except Exception as e:  # noqa: BLE001 — report cleanly to the UI
            traceback.print_exc()
            self._send_json({"error": f"{type(e).__name__}: {e}"}, status=500)

    def _scalping(self, symbol: str, out: dict) -> dict | None:
        """Build the quick-scalp plan from the signal payload. Best-effort:
        any missing piece degrades to None / NO TRADE, never an error."""
        from trading_bot.core.scalping import build_scalping_plan
        try:
            spot = out.get("spot")
            if spot is None:
                return None
            aa = out.get("ai_analysis") or {}
            lv = aa.get("levels") or {}
            interval = (cfg.SYMBOLS.get(symbol) or {}).get("strike_interval") or 50.0
            return build_scalping_plan(
                spot=float(spot),
                forecast=out.get("next_candle"),
                levels=lv,
                resistance=lv.get("resistance") or [],
                support=lv.get("support") or [],
                symbol=symbol,
                interval=float(interval),
            )
        except Exception as e:  # noqa: BLE001 — scalping must never break a signal
            LOG.warning("scalping plan skipped for %s: %s", symbol, e)
            return None

    def _forecast(self, symbol: str, provider: str) -> dict | None:
        """Run the live learner for this signal refresh: 5-minute candles when
        the provider is Upstox (TTL-cached), otherwise ~6 months of daily
        candles. Best-effort — any failure returns None and never fails the
        signal."""
        learner = getattr(Handler, "learner", None)
        if learner is None:
            return None
        try:
            candles, interval = _train_candles(symbol, provider)
            if candles is None:
                return None
            return learner.update(symbol, candles, interval)
        except Exception as e:  # noqa: BLE001 — learning must never break a signal
            LOG.warning("live learner skipped for %s: %s", symbol, e)
            return None

    def _run_self_test(self, symbol: str, provider: str) -> dict:
        from trading_bot.core.history import build_chain_history
        from trading_bot.core.self_test import run_self_test
        from trading_bot.core.upstox_client import UpstoxClient, parse_candles
        journal = getattr(Handler, "journal", None)
        cache = getattr(Handler, "cache", None)
        ttl = getattr(Handler, "poll_seconds", cfg.POLL_DEFAULT_SECONDS)
        try:
            chains = None
            # Long-window daily candles straight from the Upstox client
            # (SELF_TEST_HISTORY_DAYS ~ 10 months): the walk-forward needs
            # several months so BOTH the call and the put side accumulate a
            # real resolved track record across up AND down regimes.
            up = UpstoxClient()
            if not up.available:
                return {"ok": False,
                        "reason": "no Upstox token - self-test needs Upstox candles"}
            rows = up.candles(symbol, days=cfg.SELF_TEST_HISTORY_DAYS)
            candles = _candle_list(parse_candles(rows, cfg.SELF_TEST_HISTORY_DAYS))
            if len(candles) < 65:
                return {"ok": False,
                        "reason": f"only {len(candles)} candles from Upstox"}
            try:
                chains = build_chain_history(UpstoxClient(), symbol)
            except Exception:  # noqa: BLE001 - candle-only fallback
                chains = None
            # mode="legacy" = the candle-only backfill replay (static blend +
            # ATR targets, no 50% confidence gate): it emits a signal on nearly
            # every walk-forward day across BOTH up and down regimes, so the
            # journal accumulates a real resolved track record per direction
            # instead of ~18 gated signals. Chain-covered days still blend the
            # option-chain agents' scores into the entry.
            return run_self_test(candles, symbol, journal, chains=chains,
                                 mode="legacy")
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "reason": f"{type(e).__name__}: {str(e)[:160]}"}

    def _serve_ui(self) -> None:
        if not os.path.exists(UI_PATH):
            self._send_text(
                "UI not built at ui/index.html.\n\n"
                "Use the API directly:\n"
                "  curl -X POST localhost:8000/api/signal -H 'Content-Type: application/json' "
                "-d '{\"symbol\":\"NIFTY\",\"provider\":\"upstox\"}'\n",
                status=404,
            )
            return
        with open(UI_PATH, "rb") as f:
            body = f.read()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt: str, *args) -> None:  # quieter logs
        sys.stderr.write("  %s - %s\n" % (self.address_string(), fmt % args))


def _feed_loop(store: FeedStore, stop: threading.Event) -> None:
    """Background Upstox V3 feed: subscribe to every NSE index's current-week
    option chain and stream live ticks into the FeedStore. Reconnects with
    backoff until stopped or the token disappears."""
    client = UpstoxClient()
    if not client.available:
        store.error = "no Upstox token - feed disabled"
        print("  [feed] disabled: no Upstox token")
        return
    symbols = [s for s in cfg.SYMBOLS if cfg.SYMBOLS[s]["exchange"] == "NSE"]
    attempt = 0
    while not stop.is_set():
        try:
            instruments: list[str] = []
            for symbol in symbols:
                try:
                    payload = client.option_chain(symbol, expiry="current_week")
                    store.build_instrument_map(symbol, payload)
                    for item in payload.get("data") or []:
                        for key_name in ("call_options", "put_options"):
                            leg = item.get(key_name) or {}
                            ik = leg.get("instrument_key")
                            if ik:
                                instruments.append(ik)
                except Exception as e:  # noqa: BLE001 — skip symbol, keep going
                    print(f"  [feed] chain {symbol}: {type(e).__name__}: {str(e)[:80]}")
            store.instruments = len(instruments)
            if not instruments:
                store.error = "no option instruments to subscribe"
                time.sleep(30)
                continue
            feed = UpstoxFeed(client)
            ws = feed.connect(instruments, mode="full")
            store.connected = True
            store.error = None
            attempt = 0
            print(f"  [feed] connected, {len(instruments)} instruments (full mode)")
            for _opcode, payload in ws:
                if stop.is_set():
                    break
                try:
                    tick = decode_feed_response(payload)
                    if tick.get("feeds"):
                        store.on_tick(tick["feeds"])
                except Exception:  # noqa: BLE001 — bad frame, keep going
                    continue
            store.connected = False
            print("  [feed] disconnected - reconnecting")
        except Exception as e:  # noqa: BLE001
            store.connected = False
            store.error = str(e)[:200]
            attempt += 1
            print(f"  [feed] error (attempt {attempt}): {type(e).__name__}: {str(e)[:120]}")
        if stop.is_set():
            break
        base = min(60, 2 ** min(attempt, 5))
        jitter = random.uniform(0, base * 0.25)  # ±25% jitter
        time.sleep(base + jitter)


def _record_ui(market: str) -> dict:
    """Record the UI's active market tab (heartbeat from POST /api/ui).
    Only known markets are stored; the poller's stock gate reads this."""
    market = str(market or "").strip().lower()
    if market in ("nifty", "sensex", "finnifty", "stocks"):
        Handler.ui = {"market": market, "at": time.time()}
    return {"ok": True, "market": Handler.ui.get("market")}


def _stocks_tab_active(poll: int) -> bool:
    """True while the UI's Stocks market tab is open. The browser pings
    POST /api/ui with the active market tab; when it is not "stocks" (or the
    UI is closed entirely) the background poller skips the per-stock Upstox
    API fetches so no candles/models are pulled for a tab nobody is looking
    at. "stocks" stays active for a grace window of ~2 poll cycles after the
    last ping, so a brief tab switch doesn't churn the stock models."""
    ui = getattr(Handler, "ui", None) or {}
    return (ui.get("market") == "stocks"
            and time.time() - float(ui.get("at") or 0.0) < max(120, poll * 2))


_last_stocks_tab: list[bool | None] = [None]  # last skip decision (for log flips)


def _poll_loop(cache: DataCache, poll: int, source: str = "auto",
               learner=None, sfc=None) -> None:
    """Background data agent: every `poll` seconds (default 5 min) it refreshes
    live market data for every symbol AND re-trains the live learner on the
    freshest candles, so signals and the next-candle forecast stay current even
    when nobody is looking at the UI. Stocks get the same treatment via
    `_train_stock` — real Upstox candles are fetched per STOCK_SYMBOLS entry
    and the breakout + multi-timeframe forecast models are refit on them — but
    ONLY while the Stocks tab is open (see `_stocks_tab_active`), so an idle
    server never burns Upstox calls on stocks nobody is viewing."""
    while True:
        for symbol in cfg.SYMBOLS:
            try:
                if source == "upstox":
                    provider = UpstoxProvider(cache=cache, cache_ttl=poll)
                else:
                    provider = LiveProvider(force=None, cache=cache, cache_ttl=poll)
                provider.fetch_market(symbol)  # cache.set inside (or cache hit)
                info = cache.info(symbol)
                src = info["source"] if info else "?"
                print(f"  [poll] {symbol}: {src} "
                      f"(age {info['age_seconds']}s)" if info else f"  [poll] {symbol}: n/a")
                # background self-learning: refresh training candles (TTL-
                # cached) and let the learner resolve/refit/predict. Best-
                # effort — a failed train must never stop the poller.
                if learner is not None:
                    try:
                        candles, interval = _train_candles(symbol, source)
                        if candles is not None:
                            fc = learner.update(symbol, candles, interval)
                            if fc.get("available"):
                                print(f"  [learn] {symbol} {interval}: {fc['direction']} "
                                      f"{fc['points']:+.1f} pts ({fc['samples']} samples)")
                    except Exception as e:  # noqa: BLE001
                        print(f"  [learn] {symbol} skipped: {type(e).__name__}: {e}")
            except Exception as e:  # noqa: BLE001 — keep polling
                print(f"  [poll] {symbol} failed: {type(e).__name__}: {e}")
        # stocks: fetch real Upstox candles and train the stock models — but
        # only while the Stocks tab is actually open. The browser pings
        # POST /api/ui with the active market tab; when it's not "stocks" we
        # skip the per-stock Upstox API fetches entirely (no wasted calls).
        stocks_open = _stocks_tab_active(poll)
        if stocks_open != _last_stocks_tab[0]:
            _last_stocks_tab[0] = stocks_open
            if stocks_open:
                print(f"  [poll] Stocks tab open - training "
                      f"{len(cfg.STOCK_SYMBOLS)} stocks")
            else:
                print(f"  [poll] Stocks tab inactive - skipping "
                      f"{len(cfg.STOCK_SYMBOLS)} stock API fetches")
        for symbol in cfg.STOCK_SYMBOLS:
            if not stocks_open:
                break
            try:
                _train_stock(symbol, source, learner=learner, sfc=sfc)
            except Exception as e:  # noqa: BLE001 — keep polling
                print(f"  [stock] {symbol} failed: {type(e).__name__}: {e}")
        time.sleep(poll)


def main() -> int:
    p = argparse.ArgumentParser(description="Option Signal Bot UI + API server")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--no-ui", action="store_true", help="API only (no / route)")
    p.add_argument("--poll", type=int, default=cfg.POLL_DEFAULT_SECONDS,
                   help=f"background live-data refresh interval in seconds "
                        f"(default {cfg.POLL_DEFAULT_SECONDS} = 5 min)")
    p.add_argument("--no-poll", action="store_true", help="disable the background poller")
    p.add_argument("--provider", choices=["upstox"], default="upstox",
                   help="data source (Upstox is the only supported source)")
    p.add_argument("--no-feed", action="store_true",
                   help="disable the real-time Upstox WebSocket OI feed")
    args = p.parse_args()

    cache = DataCache(ttl=args.poll, path=cfg.DATA_CACHE_FILE)
    Handler.cache = cache
    if cfg.DATA_CACHE_FILE and os.path.exists(cfg.DATA_CACHE_FILE):
        print(f"  Cache:    restored {len(cache._data)} snapshot(s) from "
              f"{cfg.DATA_CACHE_FILE} (last-good data survives throttles/restarts)")
    Handler.poll_seconds = args.poll
    Handler.default_provider = args.provider
    Handler.journal = PredictionJournal(cfg.LEARNING_FILE)
    if Handler.journal.path:
        print(f"  Learning: prediction journal at {Handler.journal.path}")
    else:
        print("  Learning: disabled (LEARNING_FILE empty)")

    Handler.learner = LiveLearner(cfg.LIVE_LEARNER_FILE)
    if Handler.learner.path:
        print(f"  Live learner: next-candle forecast, retrains on every refresh "
              f"({Handler.learner.path})")
    else:
        print("  Live learner: disabled (LIVE_LEARNER_FILE empty)")

    Handler.breakout_model = BreakoutModel(cfg.BREAKOUT_MODEL_FILE)
    if Handler.breakout_model.path:
        print(f"  Breakout model: stock checklist + outcome learning "
              f"({Handler.breakout_model.path})")
    else:
        print("  Breakout model: in-memory (BREAKOUT_MODEL_FILE empty)")

    Handler.stock_forecast = StockForecaster(cfg.STOCK_FORECAST_FILE)
    if Handler.stock_forecast.path:
        print(f"  Stock forecast: 15m/30m/1h/1d/2d per stock, trained on 6 months "
              f"({Handler.stock_forecast.path})")
    else:
        print("  Stock forecast: in-memory (STOCK_FORECAST_FILE empty)")

    Handler.news_agent = NewsAgent()
    print(f"  News agent: market-news move bias per stock "
          f"(Google News RSS, {cfg.NEWS_FEED_TTL_SECONDS}s TTL)")

    Handler.event_news = EventNewsAgent()
    print(f"  Event news: major-event scan + stock suggestions "
          f"(GET /api/news/event, {cfg.EVENT_NEWS_TTL_SECONDS}s TTL)")

    Handler.global_markets = GlobalMarketsAgent()
    print(f"  Global markets: US/global dashboard for NIFTY "
          f"(GET /api/global-markets, {cfg.GLOBAL_MARKETS_TTL_SECONDS}s TTL)")

    if not args.no_poll:
        t = threading.Thread(target=_poll_loop,
                             args=(cache, args.poll, args.provider,
                                   Handler.learner, Handler.stock_forecast),
                             daemon=True)
        t.start()

    if not args.no_feed:
        feed = FeedStore()
        Handler.feed = feed
        stop = threading.Event()
        t2 = threading.Thread(target=_feed_loop, args=(feed, stop), daemon=True)
        t2.start()

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Option Signal Bot server on http://{args.host}:{args.port}")
    print(f"  UI:       {'enabled at /' if not args.no_ui else 'disabled'}")
    print(f"  API:      POST /api/signal   GET /api/meta   GET /api/status")
    print(f"  Poller:   {'every ' + str(args.poll) + 's (' + args.provider + ')' if not args.no_poll else 'disabled'}")
    if not args.no_poll:
        print(f"  Learner:  background train+forecast for every index AND stock "
              f"({len(cfg.STOCK_SYMBOLS)} stocks configured) on each poll")
    print(f"  Feed:     {'Upstox V3 websocket OI feed' if not args.no_feed else 'disabled'}")
    up = UpstoxClient()
    if up.available:
        print(f"  Upstox:   token ready" + (f" (file: {up.token_file_path()})" if os.path.exists(up.token_file_path()) else " (env vars)"))
    else:
        print(f"  Upstox:   no token - set UPSTOX_ACCESS_TOKEN (see README 'Upstox data')")
    print(f"  Gate:     BUY signals need >= {cfg.MIN_SIGNAL_CONFIDENCE*100:.0f}% confidence")
    print("  Press Ctrl+C to stop.")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped.")
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
