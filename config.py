"""Central configuration for the Option Signal Bot.

Tweak weights / thresholds here — everything else reads from this module.
"""

from __future__ import annotations

import os


# ---------------------------------------------------------------------------
# .env loading (no third-party deps)
# ---------------------------------------------------------------------------
def _load_dotenv(path: str | None) -> None:
    """Minimal .env loader: KEY=VALUE lines -> os.environ. Real environment
    variables win over the file, comments/blank lines are skipped, and values
    may be wrapped in single/double quotes."""
    if not path or not os.path.exists(path):
        return
    try:
        with open(path, "r", encoding="utf-8") as fh:
            for raw in fh:
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                key = key.strip()
                value = value.strip().strip("'\"")
                if key and key not in os.environ:
                    os.environ[key] = value
    except OSError:
        pass


_ENV_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
_load_dotenv(_ENV_FILE)

# Common aliases found in hand-written .env files:
#   REDIRECT_URI  -> UPSTOX_REDIRECT_URI
#   UPSTOX_TOKEN  -> UPSTOX_ACCESS_TOKEN
if "UPSTOX_REDIRECT_URI" not in os.environ and os.environ.get("REDIRECT_URI"):
    os.environ["UPSTOX_REDIRECT_URI"] = os.environ["REDIRECT_URI"]
if "UPSTOX_ACCESS_TOKEN" not in os.environ and os.environ.get("UPSTOX_TOKEN"):
    os.environ["UPSTOX_ACCESS_TOKEN"] = os.environ["UPSTOX_TOKEN"]

# ---------------------------------------------------------------------------
# Symbols
# ---------------------------------------------------------------------------
# TTL for the live market-quote cache (the synthetic current-day candle).
# Kept short so every background poll sees a fresh bar.
UPSTOX_QUOTE_TTL_SECONDS = 30

# NSE index options are fetched from NSE; SENSEX options trade on BSE.
SYMBOLS = {
    "NIFTY": {
        "exchange": "NSE",
        "chart_name": "NIFTY 50",       # name used by NSE chart / indices APIs
        "all_indices_name": "NIFTY 50",  # name in /api/allIndices
        "strike_interval": 50,
        "lot_size": 75,
    },
    "BANKNIFTY": {
        "exchange": "NSE",
        "chart_name": "NIFTY BANK",
        "all_indices_name": "NIFTY BANK",
        "strike_interval": 100,
        "lot_size": 30,
    },
    "SENSEX": {
        "exchange": "BSE",
        "chart_name": "SENSEX",
        "all_indices_name": None,  # Sensex spot comes from BSE
        "strike_interval": 100,
        "lot_size": 20,
    },
    "FINNIFTY": {
        "exchange": "NSE",
        "chart_name": "NIFTY FIN SERVICE",
        "all_indices_name": "NIFTY FIN SERVICE",
        "strike_interval": 50,
        "lot_size": 40,
    },
    "MIDCPNIFTY": {
        "exchange": "NSE",
        "chart_name": "NIFTY MID SELECT",
        "all_indices_name": "NIFTY MID SELECT",
        "strike_interval": 100,
        "lot_size": 100,
    },
    "NIFTYNXT50": {
        "exchange": "NSE",
        "chart_name": "NIFTY NEXT 50",
        "all_indices_name": "NIFTY NEXT 50",
        "strike_interval": 50,
        "lot_size": 60,
    },
}

DEFAULT_SYMBOL = "NIFTY"

# ---------------------------------------------------------------------------
# Trading stocks (equities) — the Stocks market tab + live stock models
# ---------------------------------------------------------------------------
# Upstox is the only data source. Every symbol here gets ~6 months of real
# 5-minute + daily candles fetched via Upstox, and the breakout model + the
# 15m/30m/1h/1d/2d forecast models are trained on them in the background
# every poll (5 min) — exactly like NIFTY. Override the list with the
# STOCK_SYMBOLS env var (comma-separated). Defaults span every price-range
# tab and are liquid NSE names; swap in your own list whenever you want.
STOCK_SYMBOLS: list[str] = [s.strip() for s in os.environ.get(
    "STOCK_SYMBOLS",
    "RELIANCE,TCS,HDFCBANK,ICICIBANK,INFY,SBIN,AXISBANK,LT,BHARTIARTL,"
    "ITC,SUNPHARMA,TATASTEEL,ONGC,HINDUNILVR,ADANIENT,YESBANK,IDFCFIRSTB",
).split(",") if s.strip()]

# ---------------------------------------------------------------------------
# Breakout scanner (Stocks market tab) — find stocks ABOUT to break out
# ---------------------------------------------------------------------------
# INTRADAY by default (the bot is an intraday tool): on 5-minute candles the
# scanner flags stocks coiling tightly just below TODAY'S session high, with a
# volatility squeeze and rising volume. Daily candles (fallback) use the
# prior N-day high instead.
BREAKOUT_INTRADAY_MIN_BARS = 6        # 5-min bars needed in today's session
BREAKOUT_INTRADAY_WINDOW_BARS = 12    # consolidation window ≈ last hour
BREAKOUT_INTRADAY_MAX_RANGE_PCT = 0.3 # tight intraday close-range (vs 3.0 daily)
BREAKOUT_INTRADAY_PROXIMITY_PCT = 0.15  # within this % of today's high
BREAKOUT_LOOKBACK_DAYS = 20           # daily-mode: window for the resistance high
BREAKOUT_WINDOW_DAYS = 10             # daily-mode: consolidation window
BREAKOUT_MAX_RANGE_PCT = 3.0          # daily-mode: max close-range % of price
BREAKOUT_PROXIMITY_PCT = 1.5          # daily-mode: within this % of the high
BREAKOUT_MIN_DAYS = 30                # daily-mode: minimum candles to score
BREAKOUT_MIN_SCORE = 40               # below this the symbol is just "ranging"
BREAKOUT_WATCH_SCORE = 65             # at/above this -> "BREAKOUT WATCH"
BREAKOUT_HISTORY_DAYS = 365           # candles fetched per stock (~1 year)

# ---------------------------------------------------------------------------
# Breakout model — the user's full breakout checklist, learned from outcomes
# ---------------------------------------------------------------------------
# A separate, rule-based model (core/breakout_model.py) that scores each stock
# against the user's checklist (resistance/volume/close/momentum/retest/
# relative strength/delivery/R:R), derives structural entry-SL-target, flags
# FAKE breakouts, and LEARNS: every tradeable signal is recorded and resolved
# against the candles that follow, so the model reports the realized success
# rate of each grade (A+ / Good / Watch / Avoid).
BREAKOUT_MODEL_FILE = os.environ.get(
    "BREAKOUT_MODEL_FILE",
    os.path.join(os.path.expanduser("~"), ".option-signal-bot", "breakout_model.json"),
)
BREAKOUT_MODEL_VOL_MULT = 1.5        # breakout volume vs 20-day average (rule 2)
BREAKOUT_MODEL_RS_EDGE = 0.01        # stock 5d return must beat index by this
BREAKOUT_MODEL_DELIVERY_PCT = 60.0   # delivery % counts as "strong" above this
BREAKOUT_MODEL_RR = 2.0              # filter: measured move must pay >= this R:R
BREAKOUT_MODEL_MEASURED_LOOKBACK = 10  # sessions for the consolidation support
                                      # (range low) used by the measured-move
                                      # target: T2 = resistance + range height
BREAKOUT_MODEL_RETEST_DAYS = 8       # lookback for a breakout->retest->bounce
BREAKOUT_MODEL_OUTCOME_DAYS = 3      # resolve a signal against the next N days
BREAKOUT_MODEL_RETEST_TOL = 0.01     # retest low may dip 1% under resistance
BREAKOUT_MODEL_RESISTANCE_CUT = 5    # skip the last N days when finding the
                                     # pre-breakout level (today + recent move)
BREAKOUT_MODEL_MAX_SCORE = 14        # 15 minus sector (not available yet)

# ---------------------------------------------------------------------------
# Market-news scan for stocks (Stocks tab) — check the news, not just price
# ---------------------------------------------------------------------------
# core/news_feed.py pulls recent headlines per stock from Google News RSS
# (no API key), scores sentiment, tags catalysts (earnings, order win, rating
# change, ...) and produces a BULLISH/BEARISH/NEUTRAL move bias that sits
# alongside the breakout scan. Best-effort: a network failure yields a clean
# "no news" result, never an error.
NEWS_FEED_TTL_SECONDS = 600          # cache news per symbol (10 min)
NEWS_FEED_MAX_HEADLINES = 6          # headlines kept per stock

# ---------------------------------------------------------------------------
# Major-event news agent (Market News tab) — the big story, not per-stock noise
# ---------------------------------------------------------------------------
# core/event_news.py scans a taxonomy of market-moving events (PM speech /
# government announcement, RBI policy, Union Budget, US Fed, crude oil,
# elections, geopolitics, earnings season, GDP/inflation) across Google News
# RSS, writes a plain-language summary of whichever events are live right now,
# and suggests the stocks each event touches (preferring the STOCK_SYMBOLS
# watchlist). Best-effort like the per-stock scanner: a network failure yields
# a clean "news feed unavailable" result, never an error.
EVENT_NEWS_TTL_SECONDS = 600          # cache the full report (10 min)
EVENT_NEWS_MAX_HEADLINES = 8          # headlines fetched per event query
EVENT_NEWS_MAX_EVENTS = 3             # events surfaced at once (most intense first)
EVENT_NEWS_MIN_SCORE = 2.0            # event score needed to count as "live"
EVENT_NEWS_LOOKBACK_HOURS = 48        # headlines older than this are stale
NEWS_QUERIES = {                      # symbol -> Google News search query
    "RELIANCE": "Reliance Industries stock NSE",
    "TCS": "Tata Consultancy Services stock",
    "HDFCBANK": "HDFC Bank stock",
    "INFY": "Infosys stock",
    "YESBANK": "Yes Bank stock",
    "IDFC": "IDFC First Bank stock",
}
# Fallback query for any stock without a hand-tuned entry, so the news agent
# always has something to search for a configured symbol.
for _news_sym in STOCK_SYMBOLS:
    NEWS_QUERIES.setdefault(_news_sym, f"{_news_sym} stock NSE")


# ---------------------------------------------------------------------------
# Global markets dashboard (US/global tape -> NIFTY opening bias). Data comes
# from Yahoo's public chart API (no key). Thresholds below follow the user's
# global dashboard: USD/INR 95.50 is the danger zone, crude ~$85 elevated,
# US 10Y 4.50%+ caution / 4.70%+ elevated.
GLOBAL_MARKETS_TTL_SECONDS = 300        # cache the dashboard (5 min)
GLOBAL_MARKETS_TIMEOUT_SECONDS = 15     # per-feed HTTP timeout
GLOBAL_USDINR_DANGER = 95.50            # rupee zone: above -> FII-pressure risk
GLOBAL_BRENT_HIGH = 85.0                # crude level: above -> negative for India
GLOBAL_BRENT_WEEK_RISE = 2.0            # crude weekly % rise that is a headwind
GLOBAL_YIELD_HIGH = 4.70                # US 10Y: above -> FII drawn to US assets
GLOBAL_YIELD_LOW = 4.30                 # US 10Y: below -> EM-friendly liquidity


# ---------------------------------------------------------------------------
# Multi-timeframe stock forecast — 15 min / 30 min / 1 hr / 1 day / 2 days
# ---------------------------------------------------------------------------
# core/stock_forecast.py trains one weighted ridge model per (symbol, horizon)
# on the stock's 6-month history: the intraday horizons (15m/30m/1h) are fit on
# 5-minute candles (3/6/12 bars ahead), the daily horizons (1d/2d) on daily
# candles. Each horizon reports direction + points + confidence + predicted
# close, and LEARNS: forecasts are resolved against the candles that actually
# followed and the magnitude is rescaled toward the realized ratio.
STOCK_FORECAST_INTRADAY_HORIZONS = {"15min": 3, "30min": 6, "1hr": 12}
STOCK_FORECAST_DAILY_HORIZONS = {"1day": 1, "2day": 2}
STOCK_FORECAST_MIN_SAMPLES = 30       # training rows per horizon (~6 weeks)
STOCK_FORECAST_WARMUP = 20            # rows before EMA20/ATR14/RSI14 are valid
STOCK_FORECAST_RECENCY_HALF_LIFE_DAYS = 30
STOCK_FORECAST_FLAT_ATR_FRAC = 0.15   # moves under 15% of ATR (x sqrt(h)) are FLAT
# Each model trains on the full ~6 months of fetched candles (185 days).
# Longer horizons are a blend of their own model and the compounded
# shorter-horizon view, so 30m ~ 2x15m, 1h ~ 2x30m and 2d ~ 2x1d stay
# internally consistent instead of disagreeing.
STOCK_FORECAST_BLEND_WEIGHT = 0.5     # 1.0 = own model only, 0.0 = pure compounding
STOCK_FORECAST_MAX_CONFIDENCE = 0.85  # hard cap - never overclaim on 5-min moves
# Standardized features are winsorized at +-MAX_FEATURE_Z before prediction so
# one extreme bar (e.g. right after a breakout spike) can't linearly
# extrapolate into a nonsense 200-point move.
STOCK_FORECAST_MAX_FEATURE_Z = 4.0
STOCK_FORECAST_FILE = os.environ.get(
    "STOCK_FORECAST_FILE",
    os.path.join(os.path.expanduser("~"), ".option-signal-bot", "stock_forecast.json"),
)

# Lot sizes are indicative (NSE/BSE revise them periodically) and only used
# for the "Show Lot" display toggle in the UI - never for math.

# ---------------------------------------------------------------------------
# Signal engine
# ---------------------------------------------------------------------------
# How much each agent's directional score (-1..+1) counts towards the final
# score. Must sum to 1.0 for the fully-live case.
#
# intraday_momentum (the 5-minute session read) carries the largest weight
# on purpose: every other agent reads daily candles or slow OI metrics, so a
# sharp intraday move in the index would otherwise never reach the composite.
# It was raised to 0.30 so an EARLY move (a fresh break of the recent range,
# still small in completed-ATR terms) can cross the BUY threshold on its own
# instead of waiting for the move to finish. candle_pattern (a daily-lag read
# that duplicates the technical agent) funds the increase.
AGENT_WEIGHTS = {
    "candle_pattern": 0.10,
    "option_chain_analysis": 0.20,
    "technical_analysis": 0.20,
    "option_seller_position": 0.20,
    "intraday_momentum": 0.30,
}

# Final composite score thresholds for a directional BUY signal. Kept low so
# every data-backed lean fires a trade (the composite already weighs the four
# agents — a 0.20+ lean is a real read, not noise).
BUY_CALL_THRESHOLD = 0.20   # score >= +0.20 -> BUY CALL
BUY_PUT_THRESHOLD = -0.20   # score <= -0.20 -> BUY PUT

# Confidence floor for emitting a BUY CALL / BUY PUT. Data-driven: any
# directional score (past BUY_CALL/BUY_PUT_THRESHOLD) with at least 50%
# confidence fires — no over-conservative withholding of clear moves.
MIN_SIGNAL_CONFIDENCE = 0.50

# How often the API server refreshes live market data in the background.
POLL_DEFAULT_SECONDS = 300   # 5 minutes

# ---------------------------------------------------------------------------
# Technical analysis
# ---------------------------------------------------------------------------
TA_WEIGHTS = {"trend": 0.35, "rsi": 0.15, "macd": 0.25, "bollinger": 0.15, "momentum": 0.10}
RSI_PERIOD = 14
EMA_FAST, EMA_MID, EMA_SLOW = 9, 20, 50
MIN_CANDLES = 40  # fewer candles -> TA & candle agents degrade confidence

# ---------------------------------------------------------------------------
# Intraday momentum agent (5-minute session) — the fast input in the vote.
# ---------------------------------------------------------------------------
# The agent scores the LIVE intraday session in units of the 5-minute ATR. To
# fire EARLY (the whole point of a fast input) it reads the move in two ways:
#   * completed  - how far spot has travelled from the previous session's
#                  close (INTRADAY_MOVE_FULL_ATR = full credit, lowered from
#                  1.5 so a move that is only starting still scores)
#   * early      - spot poking beyond TODAY'S recent consolidation range via
#                  the LIVE spot (refreshed every ~30-45s), so a breakout of
#                  the last hour's range registers within a minute of the
#                  move starting — not after a full 1.5-ATR move completes.
# Plus prior-session range breakout, last-bars consistency and volume
# confirmation. It drops out of the vote (data_ok=False) whenever 5-minute
# candles are unavailable, so non-Upstox / CLI paths degrade cleanly.
INTRADAY_MIN_BARS = 15          # 5-min bars required to score
INTRADAY_ATR_PERIOD = 14
INTRADAY_MOVE_FULL_ATR = 1.0    # |session move| in ATR units = full score
INTRADAY_BREAKOUT_ATR = 1.0     # prior-session breakout depth (ATR units) = full strength
INTRADAY_EARLY_BREAK_ATR = 0.5  # fresh poke beyond the recent range (ATR units) = full early credit
INTRADAY_RECENT_RANGE_BARS = 12 # recent-range window: break of the last N bars (~1 hour)
INTRADAY_CONSISTENCY_BARS = 5   # last N closes stacked for the consistency term
INTRADAY_MOVE_BARS = 3          # momentum measured over last N bars' net move
INTRADAY_VOLUME_WINDOW = 20     # bars averaged for the volume baseline

# ---------------------------------------------------------------------------
# Option chain analysis
# ---------------------------------------------------------------------------
CHAIN_WEIGHTS = {"pcr": 0.30, "max_pain": 0.25, "oi_walls": 0.30, "greeks": 0.15}

# IV above this (fraction) flags premium as expensive for buyers.
HIGH_IV_THRESHOLD = 0.35
# IV above this heavily penalises the confidence of any BUY signal.
VERY_HIGH_IV_THRESHOLD = 0.50

# ---------------------------------------------------------------------------
# Trade plan (Live Trade tab)
# ---------------------------------------------------------------------------
# Hard premium stop: exit the option when the premium falls this fraction
# below the entry price (protects the buyer when the structural stop-loss
# based on seller walls is far away).
PREMIUM_STOP_LOSS_PCT = 0.35

# Time-based exit: if days to expiry <= this, tighten target/stop to avoid
# holding through accelerated theta decay and dissolving OI walls.
TIME_EXIT_DAYS = 3
TIME_EXIT_TARGET_MULT = 0.7
TIME_EXIT_STOP_MULT = 0.7

# ---------------------------------------------------------------------------
# Intraday mode (same-day entry/exit on intraday candles)
# ---------------------------------------------------------------------------
# Which intraday candle interval the bot analyses when run in intraday mode.
# Upstox supports 1minute..300minute via the V3 historical-candle endpoint;
# 15minute and 5minute are the recommended scalping/trend timeframes.
INTRADAY_INTERVAL = os.environ.get("INTRADAY_INTERVAL", "15minute")

# Entry window: signal is only considered for the first N candles of the day
# (e.g. 15-min candles: 4 candles = first hour 09:15-10:15). Signals after
# this window are not taken (we want same-day hold time).
INTRADAY_MAX_ENTRY_CANDLE = 4

# Exit window: close the trade by candle N (from the day start). 13 x 15-min
# candles = 09:15-15:15, i.e. the final bar of the NSE session.
INTRADAY_MAX_HOLD_CANDLES = 13

# Intraday targets/stops are measured in index points off entry, tighter than
# the structural OI-wall levels used by the daily trade plan. Tuned on the
# 15-minute NIFTY backtest: 30/20 points gave the best win-rate/trade tradeoff.
INTRADAY_TARGET_POINTS = 30.0
INTRADAY_STOP_POINTS = 20.0
INTRADAY_TIME_EXIT_CANDLES = 6  # force-exit after this many candles in the trade

# ---------------------------------------------------------------------------
# Quick scalp (AI Analysis tab)
# ---------------------------------------------------------------------------
# 50-point spot scalp target, scaled proportionally for higher-priced indices
# (SENSEX ~78k gets ~3x NIFTY's points for the same percentage move) via
# SCALP_SPOT_BASE, then rounded to the strike grid.
SCALP_TARGET_POINTS = 50.0
SCALP_SPOT_BASE = 25000.0
# A 5-min forecast below this confidence is not allowed to drive the scalp
# direction on its own; the EMA20 trend is used instead.
SCALP_MIN_CONFIDENCE = 0.55
# Directional vote needed (composite of the 5-min model + EMA20 trend) before
# the scalp is called BUY or SELL; below it the plan says NO TRADE.
SCALP_DIRECTION_THRESHOLD = 0.25
# Structural stops are clamped to [0.4x, 0.6x] of the target so the scalp
# keeps a ~1:1.7 .. 1:2.5 risk/reward (a razor-thin structure stop below a
# noisy 5-min bar is a guaranteed scratch).
SCALP_STOP_MIN_MULT = 0.4
SCALP_STOP_MAX_MULT = 0.6

# ---------------------------------------------------------------------------
# Confidence modifiers
# ---------------------------------------------------------------------------
# Live market data only - the bot never fabricates data, so confidence is
# capped at a level that still respects uncertainty in the underlying maths.
LIVE_MAX_CONFIDENCE = 0.95

# Confidence formula: confidence = strength * agreement_factor * agent_conf_blend
# strength = CONFIDENCE_BASE_STRENGTH + |score| * CONFIDENCE_SCORE_MULTIPLIER
# agreement_factor = CONFIDENCE_BASE_AGREEMENT + CONFIDENCE_AGREEMENT_WEIGHT * agreement
# where agreement = 1 - stdev(agent_scores)
CONFIDENCE_BASE_STRENGTH = 0.25
CONFIDENCE_SCORE_MULTIPLIER = 1.15
CONFIDENCE_BASE_AGREEMENT = 0.75
CONFIDENCE_AGREEMENT_WEIGHT = 0.25

# ---------------------------------------------------------------------------
# Upstox (broker API) - real live market data without NSE bot-protection.
#
# Two ways to authenticate (see README "Upstox data"):
#   1. Manual: create an app on the Upstox developer console, click "Generate"
#      and paste the access token into UPSTOX_ACCESS_TOKEN (valid ~1 day).
#   2. OAuth code flow: set client id/secret + redirect URI and run
#      `python trading_bot/main.py --upstox-auth` once to get a refresh token.
# The client auto-refreshes the access token when UPSTOX_REFRESH_TOKEN is set.
UPSTOX_CLIENT_ID = os.environ.get("UPSTOX_CLIENT_ID", "")
UPSTOX_CLIENT_SECRET = os.environ.get("UPSTOX_CLIENT_SECRET", "")
UPSTOX_REDIRECT_URI = os.environ.get("UPSTOX_REDIRECT_URI", "http://127.0.0.1:8080/upstox/callback")
UPSTOX_ACCESS_TOKEN = os.environ.get("UPSTOX_ACCESS_TOKEN", "")
UPSTOX_REFRESH_TOKEN = os.environ.get("UPSTOX_REFRESH_TOKEN", "")
# JSON file where Upstox tokens are auto-saved/loaded so the server can be
# restarted without re-pasting the access token. Override via env var.
UPSTOX_TOKEN_FILE = os.environ.get(
    "UPSTOX_TOKEN_FILE",
    os.path.join(os.path.expanduser("~"), ".option-signal-bot", "upstox_tokens.json"),
)

# Upstox caps intraday (5-minute and finer) history at ~1 month; longer
# lookbacks are rejected with HTTP 400 "Invalid date range". The candles()
# client clamps intraday requests to this window (daily data has no such
# limit). The v3/v2 REST endpoint selection lives in upstox_client.py.
UPSTOX_INTRADAY_MAX_DAYS = int(os.environ.get("UPSTOX_INTRADAY_MAX_DAYS", "30"))

# Public instrument master (no auth) used to resolve a stock symbol to its
# ISIN-based v3 instrument key (e.g. NSE_EQ|INE009A01021). Cached in memory
# for UPSTOX_INSTRUMENT_TTL_SECONDS between refreshes.
UPSTOX_INSTRUMENT_MASTER_URL = os.environ.get(
    "UPSTOX_INSTRUMENT_MASTER_URL",
    "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz",
)
UPSTOX_INSTRUMENT_TTL_SECONDS = int(os.environ.get("UPSTOX_INSTRUMENT_TTL_SECONDS", "86400"))

# Underlying instrument keys used by the Upstox APIs (edit if a symbol name
# changes on their side). SENSEX options are not tradable on Upstox, so its
# chain is unavailable there; the spot/candles come from BSE index keys.
UPSTOX_INSTRUMENTS = {
    "NIFTY": "NSE_INDEX|Nifty 50",
    "BANKNIFTY": "NSE_INDEX|Nifty Bank",
    "FINNIFTY": "NSE_INDEX|Nifty Fin Service",
    "MIDCPNIFTY": "NSE_INDEX|Nifty Mid Select",
    "NIFTYNXT50": "NSE_INDEX|Nifty Next 50",
    "SENSEX": "BSE_INDEX|SENSEX",
}
# Every configured stock resolves to its NSE equity instrument key, so the
# StockForecaster / breakout scan / live learner can fetch real candles for it.
for _stock_sym in STOCK_SYMBOLS:
    UPSTOX_INSTRUMENTS.setdefault(_stock_sym, f"NSE_EQ|{_stock_sym}")

# ---------------------------------------------------------------------------
# Self-learning (prediction journal)
# ---------------------------------------------------------------------------
# The bot records every directional signal in a JSON journal and re-evaluates
# it against the candles that follow (target hit / stop hit / direction right).
# From those outcomes it re-weights the agents and calibrates confidence.
# Override the file path via env var; set to "" to disable learning.
LEARNING_FILE = os.environ.get(
    "LEARNING_FILE",
    os.path.join(os.path.expanduser("~"), ".option-signal-bot", "learning.json"),
)

# Minimum resolved directional predictions before learned agent weights kick in.
LEARNING_MIN_SAMPLES = 10

# Minimum resolved directional predictions PER DIRECTION (BUY CALL / BUY PUT)
# before that side's OWN learned agent weights and confidence calibration kick
# in. Kept lower than LEARNING_MIN_SAMPLES so a quieter side (e.g. puts during
# an uptrend) still gets its own calibrated learning instead of being drowned
# out by the other side's outcomes.
LEARNING_MIN_DIR_SAMPLES = 5

# Calendar days of daily candles the walk-forward self-test replays (server
# /api/learning/self-test and `main.py --self-test`). ~10 months of calendar
# time = roughly 6+ months of trading days, enough that the replay walks
# through BOTH up and down regimes so the BUY PUT side (and the BUY CALL side)
# each accumulate a real, resolved track record instead of one direction
# dominating because the recent market only trended one way.
SELF_TEST_HISTORY_DAYS = 365          # walk-forward replays a full year of daily candles

# ---------------------------------------------------------------------------
# Disk cache (last-known-good market data)
# ---------------------------------------------------------------------------
# Every successful poll writes the fetched chain + candles to this JSON file
# and the server restores it on boot, so during a provider rate-limit window
# (or right after a restart) /api/signal and /api/chain can serve the last
# good snapshot (marked "cached · degraded") instead of failing with no data.
# Set to "" to disable persistence (in-memory only).
DATA_CACHE_FILE = os.environ.get(
    "DATA_CACHE_FILE",
    os.path.join(os.path.expanduser("~"), ".option-signal-bot", "data_cache.json"),
)

# ---------------------------------------------------------------------------
# Live learner (predict + train on every auto-refresh)
# ---------------------------------------------------------------------------
# A small stdlib-only online model that refits on every refresh using the
# freshest candles and predicts the NEXT candle (interval + expected points
# move). It keeps its own history + track record on disk so learning
# accumulates across server restarts. Override via env var; "" disables.
LIVE_LEARNER_FILE = os.environ.get(
    "LIVE_LEARNER_FILE",
    os.path.join(os.path.expanduser("~"), ".option-signal-bot", "live_learner.json"),
)

# Intraday interval the learner trains on when the provider supports it
# (Upstox candles endpoint accepts "1minute".."300minute"). Non-Upstox
# providers fall back to daily candles (labeled "1day" in the forecast).
LIVE_LEARNER_INTERVAL = os.environ.get("LIVE_LEARNER_INTERVAL", "5minute")

# Minimum feature rows before the model is fit (fewer -> forecast withheld).
LIVE_LEARNER_MIN_SAMPLES = 40

# Maximum candles kept per (symbol, interval) for retraining. Sized for ~6
# months of intraday bars (≈130 trading days x 75 five-minute bars ≈ 9,750;
# the daily fallback only needs a few hundred).
LIVE_LEARNER_MAX_HISTORY = 12000

# How much history the learner asks its data source for (calendar days).
# ≈ 6 months of trading days for the daily candles; the intraday fetch uses
# the same window and takes whatever the source returns.
LIVE_LEARNER_HISTORY_DAYS = 365       # ~1 year of daily candles per symbol

# Recency weighting: a sample that is this many TRADING days old counts half
# as much as today's, so the model adapts to the current regime while still
# training on the whole 6-month window. Set to 0 for uniform weights.
LIVE_LEARNER_RECENCY_HALF_LIFE_DAYS = 60

# Cap on rows used for the logistic (direction-probability) fit. The ridge
# (points-move) fit can use everything; capping the logistic keeps the
# per-refresh refit fast on multi-month histories.
LIVE_LEARNER_LOGISTIC_MAX_ROWS = 4000

# Maximum track-record entries kept per (symbol, interval).
LIVE_LEARNER_MAX_TRACK = 200
# Minimum resolved entries in a confidence bucket (10% wide) before the
# calibration curve adjusts that bucket.
LEARNING_MIN_BIN_SAMPLES = 5
# How strongly learned weights blend with the static AGENT_WEIGHTS (0..1).
LEARNING_WEIGHT_BLEND = 0.5
# Confidence shrink: alpha = min(CALIBRATION_MAX_ALPHA, samples / CALIBRATION_SHRINK_N)
CALIBRATION_MAX_ALPHA = 0.7
CALIBRATION_SHRINK_N = 30

# ---------------------------------------------------------------------------
# DeepSeek LLM (optional enhancement for the option-chain analysis agent)
# ---------------------------------------------------------------------------
# Set DEEPSEEK_API_KEY to enable. Without a key the engine stays fully
# deterministic and the LLM agent gracefully falls back to rule-based scoring.
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
DEEPSEEK_URL = os.environ.get("DEEPSEEK_URL", "https://api.deepseek.com/chat/completions")
DEEPSEEK_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")
DEEPSEEK_TIMEOUT = 60        # seconds (LLM calls are slow)
DEEPSEEK_MAX_TOKENS = 700
DEEPSEEK_TEMPERATURE = 0.2

# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------
HTTP_TIMEOUT = 12          # seconds per request
HTTP_RETRIES = 2           # attempts per endpoint (incl. first)
HTTP_RETRY_DELAY = 1.5     # seconds between retries
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)
