"""Major-event news agent — find the market-moving story of the day.

Where the per-stock scanner (news_feed.py) asks *"is this stock in the news
right now?"*, this agent asks the inverse: *"what is the BIG event right now,
and which stocks does it touch?"*. It pulls recent headlines from Google News
RSS (same stdlib plumbing as news_feed.py) across a taxonomy of event types
that move the Indian market — PM / government announcements, RBI policy,
Union Budget, the US Fed, crude oil, elections, geopolitics, earnings season
and macro data — detects which ones are live right now (fresh + enough
headline hits), writes a plain-language summary for each, and suggests the
stocks that event typically moves, preferring the configured STOCK_SYMBOLS
watchlist.

Best-effort by design, exactly like the per-stock scanner: a network failure
yields a clean report with `ok: False` and a note — never an exception.

    GET /api/news/event   ->  {ok, fetched_at, market, events, suggested}
"""

from __future__ import annotations

import email.utils
import re
import threading
import time
from datetime import datetime, timedelta, timezone

from trading_bot import config as cfg
from trading_bot.core.news_feed import fetch_google_news

IST = timezone(timedelta(hours=5, minutes=30))

# ---------------------------------------------------------------------------
# Event taxonomy — the story types that move the Indian market
# ---------------------------------------------------------------------------
# Each event: the queries to hit, the keywords that make a headline count as
# THIS event, a template summary, an expected market lean, and the stocks it
# touches (symbol, reason). `extra` stocks are liquid names worth watching even
# when they are not in STOCK_SYMBOLS (flagged in_watchlist=False in the UI).
EVENTS: list[dict] = [
    {
        "id": "pm_speech",
        "name": "PM / government announcement",
        "icon": "🏛",
        "queries": ["PM Modi speech today", "Prime Minister announcement India",
                    "government scheme announcement stock market"],
        "keywords": ["modi", "prime minister", "pm announces", "pm said",
                     "narendra modi", "addresses", "inaugurat", "government announces",
                     "cabinet approves"],
        "weight": 2.0,
        "market_bias": "NEUTRAL",
        "summary_tpl": ("A government announcement is dominating the tape — "
                        "'{title}'. Policy-led moves hit infra, defence and "
                        "energy names first; the sector named in the speech is "
                        "where the money usually rotates."),
        "suggest": [
            ("LT", "infrastructure & capital projects — first beneficiary of government capex"),
            ("ADANIENT", "infrastructure, ports & logistics exposure"),
            ("TATASTEEL", "steel — raw material for any infra/construction push"),
            ("RELIANCE", "energy & conglomerate exposure"),
        ],
        "extra": [
            ("HAL", "defence — direct beneficiary of defence-policy announcements"),
            ("BEL", "defence electronics — order-flow sensitivity to defence budgets"),
        ],
    },
    {
        "id": "rbi_policy",
        "name": "RBI / interest-rate policy",
        "icon": "🏦",
        "queries": ["RBI repo rate decision", "RBI MPC meeting", "RBI policy today"],
        "keywords": ["rbi", "repo rate", "mpc", "monetary policy", "rate cut",
                     "rate hike", "reserve bank"],
        "weight": 2.0,
        "market_bias": "NEUTRAL",
        "summary_tpl": ("RBI / rate news is the top story — '{title}'. A rate "
                        "decision moves banks first (margins + loan growth), "
                        "then housing and autos through borrowing costs."),
        "suggest": [
            ("HDFCBANK", "rate-sensitive bank — NIMs and loan growth react first"),
            ("ICICIBANK", "rate-sensitive bank — biggest NIM swing on a cut"),
            ("SBIN", "rate-sensitive PSU bank — largest loan book"),
            ("AXISBANK", "rate-sensitive bank — retail book benefits from easing"),
            ("IDFCFIRSTB", "rate-sensitive bank — high-beta to policy"),
            ("YESBANK", "rate-sensitive bank — leverage to rate direction"),
        ],
        "extra": [
            ("DLF", "housing finance/realty — cheaper mortgages lift demand"),
            ("LICHSGFIN", "housing finance — direct borrowing-cost exposure"),
        ],
    },
    {
        "id": "budget",
        "name": "Union Budget",
        "icon": "📕",
        "queries": ["Union Budget India stock market", "budget announcement today"],
        "keywords": ["budget", "union budget", "fiscal", "finance minister",
                     "income tax changes", "capex outlay", "sitharaman"],
        "weight": 2.0,
        "market_bias": "NEUTRAL",
        "summary_tpl": ("Budget/fiscal news is live — '{title}'. Spending "
                        "sectors (infra, defence, energy), consumption names "
                        "and tax-sensitive stocks move on the announcements."),
        "suggest": [
            ("ITC", "consumption/FMCG — tax and rural-spend sensitivity"),
            ("HINDUNILVR", "consumption/FMCG — rural demand read"),
            ("LT", "infrastructure — capex-outlay beneficiary"),
            ("TATASTEEL", "infrastructure raw material"),
            ("SUNPHARMA", "healthcare — budgeted health-spend read"),
        ],
        "extra": [
            ("BHEL", "power equipment — capex-outlay beneficiary"),
            ("IRCTC", "railways — spending-cycle play"),
        ],
    },
    {
        "id": "fed_global",
        "name": "US Fed / global rates",
        "icon": "🌎",
        "queries": ["US Federal Reserve rate decision", "Fed rate cut today",
                    "US Fed Powell speech"],
        "keywords": ["fed", "federal reserve", "powell", "us rate", "fomc",
                     "us cpi", "us inflation"],
        "weight": 1.6,
        "market_bias": "NEUTRAL",
        "summary_tpl": ("Global rates are the story — '{title}'. Easing "
                        "pressure supports rate-sensitive and dollar-earning "
                        "names (IT, banks); a hawkish read pressures them."),
        "suggest": [
            ("TCS", "IT — dollar revenue + rate-cycle sensitivity"),
            ("INFY", "IT — dollar revenue + rate-cycle sensitivity"),
            ("HDFCBANK", "banks — global rate direction sets FII flows"),
        ],
        "extra": [],
    },
    {
        "id": "crude_oil",
        "name": "Crude oil / energy",
        "icon": "🛢",
        "queries": ["crude oil price today", "OPEC decision oil price",
                    "oil prices surge today"],
        "keywords": ["crude", "oil price", "opec", "brent", "wti", "oil rises",
                     "oil falls"],
        "weight": 1.6,
        "market_bias": "NEUTRAL",
        "summary_tpl": ("Crude is moving the tape — '{title}'. Higher oil "
                        "lifts upstream producers but squeezes refining, "
                        "aviation and inflation-sensitive consumer names; "
                        "falling oil does the reverse."),
        "suggest": [
            ("ONGC", "upstream producer — direct leverage to crude price"),
            ("RELIANCE", "energy major — refining + upstream mix"),
        ],
        "extra": [
            ("BPCL", "refiner — margins swing with crude"),
            ("HPCL", "refiner — margins swing with crude"),
        ],
    },
    {
        "id": "election",
        "name": "Elections / politics",
        "icon": "🗳",
        "queries": ["election results India stock market", "election news today market"],
        "keywords": ["election", "by-election", "exit poll", "assembly election",
                     "opinion poll", "lok sabha"],
        "weight": 1.8,
        "market_bias": "NEUTRAL",
        "summary_tpl": ("Election news is live — '{title}'. Political "
                        "continuity signals drive sentiment-led sectors "
                        "(infra, defence, energy); contested outcomes add "
                        "volatility across the board."),
        "suggest": [
            ("ADANIENT", "sentiment-driven infra/ports complex"),
            ("TATASTEEL", "infra/industrial sentiment"),
        ],
        "extra": [
            ("HAL", "defence — policy-continuity beneficiary"),
            ("BEL", "defence electronics — order-flow sentiment"),
        ],
    },
    {
        "id": "geopolitics",
        "name": "Geopolitics / conflict",
        "icon": "🌐",
        "queries": ["India stock market geopolitical tension", "war news oil gold market"],
        "keywords": ["war", "conflict", "attack", "strikes", "sanctions",
                     "tension", "border", "geopolitic"],
        "weight": 1.8,
        "market_bias": "BEARISH",
        "summary_tpl": ("Geopolitical risk is the story — '{title}'. This is "
                        "a risk-off tape: expect crude and gold to firm and "
                        "equities to stay nervous until the situation settles."),
        "suggest": [
            ("ONGC", "crude sensitivity — oil firms when conflict tightens supply"),
        ],
        "extra": [
            ("HAL", "defence — order flow + sentiment on conflict"),
            ("BEL", "defence electronics — sentiment on conflict"),
        ],
    },
    {
        "id": "earnings",
        "name": "Earnings season",
        "icon": "📊",
        "queries": ["Q1 results today stock market", "Q2 earnings today",
                    "India earnings season market"],
        "keywords": ["results", "q1", "q2", "q3", "q4", "earnings", "net profit",
                     "revenue growth", "guidance"],
        "weight": 1.4,
        "market_bias": "NEUTRAL",
        "summary_tpl": ("Earnings are driving the tape — '{title}'. Results "
                        "move the reporting names hard; the sector's leaders "
                        "set the tone for the whole group."),
        "suggest": [
            ("TCS", "large-cap IT — the first big reporter of the season"),
            ("INFY", "large-cap IT — sets sector tone"),
            ("ITC", "consumer staple — steady earnings read"),
            ("HINDUNILVR", "consumer staple — volume/earnings read"),
            ("BHARTIARTL", "telecom — tariff-driven earnings momentum"),
        ],
        "extra": [],
    },
    {
        "id": "macro_data",
        "name": "GDP / inflation data",
        "icon": "📈",
        "queries": ["India GDP growth today", "India CPI inflation data",
                    "IIP data India today"],
        "keywords": ["gdp", "cpi", "inflation", "iip", "economic growth",
                     "unemployment", "manufacturing pmi"],
        "weight": 1.4,
        "market_bias": "NEUTRAL",
        "summary_tpl": ("Macro data is the story — '{title}'. Growth and "
                        "inflation prints move the rate path, so banks and "
                        "consumption names lead the reaction."),
        "suggest": [
            ("HDFCBANK", "banks — rate path + credit growth read"),
            ("ICICIBANK", "banks — rate path read"),
            ("ITC", "consumption — rural/growth read"),
        ],
        "extra": [],
    },
]

# Fallback queries for the general market tape (always evaluated alongside the
# events; produces the headline "market" bias even when no single event is live).
_MARKET_QUERIES = ["share market today NSE", "NIFTY 50 today",
                   "stock market India today"]


def _headline_matches(headline: str, keywords: list[str]) -> bool:
    t = headline.lower()
    return any(k in t for k in keywords)


def _freshness(pub_date: str, lookback_hours: int) -> float:
    """1.0 for recent headlines, decaying linearly to 0.0 at lookback_hours.
    Unparseable dates count as fresh (we'd rather over-report than miss)."""
    try:
        dt = email.utils.parsedate_to_datetime(pub_date)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        age = (datetime.now(timezone.utc) - dt).total_seconds() / 3600.0
        if age < 0:
            return 1.0
        if age >= lookback_hours:
            return 0.0
        return max(0.0, 1.0 - age / lookback_hours)
    except (TypeError, ValueError):
        return 1.0


def _market_sentiment(headlines: list[dict]) -> dict:
    """BULLISH / BEARISH / NEUTRAL read of the general tape."""
    if not headlines:
        return {"bias": "NEUTRAL", "sentiment": 0.0, "count": 0, "headline": None}
    up_re = re.compile(r"\b(?:rises?|gains?|surges?|rall(?:y|ies)|jumps?|"
                       r"record high|all-time high|52-week high)\b")
    down_re = re.compile(r"\b(?:falls?|drops?|slumps?|slides?|tumbles?|"
                         r"crashes?|declines?)\b")
    score = 0.0
    for h in headlines:
        t = h.get("title", "").lower()
        ups = len(up_re.findall(t))
        downs = len(down_re.findall(t))
        if ups > downs:
            score += 1
        elif downs > ups:
            score -= 1
    n = len(headlines)
    net = score / n if n else 0.0
    bias = ("BULLISH" if net >= 0.2
            else "BEARISH" if net <= -0.2 else "NEUTRAL")
    return {"bias": bias, "sentiment": round(net, 3), "count": n,
            "headline": headlines[0]["title"]}


def _detect(event: dict, headlines: list[dict],
            lookback_hours: int, min_score: float) -> dict | None:
    hits = [h for h in headlines
            if _headline_matches(h.get("title", ""), event["keywords"])]
    if not hits:
        return None
    # detection is gated on hit count x event weight (fresh enough); the
    # reported score then carries a freshness discount (0.75..1.0). A single
    # fresh hit at weight 2.0 clears the default 2.0 bar; anything outside the
    # lookback window is dropped outright.
    fresh = max(_freshness(h.get("date", ""), lookback_hours) for h in hits)
    base = event["weight"] * min(len(hits), 3)
    if fresh <= 0.05 or base < min_score:
        return None
    score = base * (0.75 + 0.25 * fresh)
    top = max(hits, key=lambda h: (h.get("date", "")))
    summary = event["summary_tpl"].format(title=top["title"][:140])
    return {
        "id": event["id"],
        "name": event["name"],
        "icon": event.get("icon", "📰"),
        "score": round(score, 1),
        "headlines": hits[:cfg.EVENT_NEWS_MAX_HEADLINES],
        "summary": summary,
        "market_bias": event["market_bias"],
    }


def _suggest_for(event: dict) -> list[dict]:
    watch = {s.upper() for s in cfg.STOCK_SYMBOLS}
    out = []
    for sym, reason in event.get("suggest", []):
        out.append({"symbol": sym, "reason": reason,
                    "in_watchlist": sym in watch, "event": event["name"]})
    for sym, reason in event.get("extra", []):
        out.append({"symbol": sym, "reason": reason,
                    "in_watchlist": sym in watch, "event": event["name"]})
    return out


def build_report(fetcher, max_headlines: int, lookback_hours: int,
                 min_score: float, max_events: int) -> dict:
    """Fetch + detect events, write summaries and stock suggestions."""
    fetched_at = datetime.now(IST).isoformat(timespec="seconds")
    total_fetched = 0

    def _fetch(q: str) -> list[dict]:
        nonlocal total_fetched
        heads = fetcher(q, max_headlines)
        total_fetched += len(heads)
        return heads

    # market tape first (always)
    market_heads: list[dict] = []
    for q in _MARKET_QUERIES:
        try:
            market_heads += _fetch(q)
        except Exception:  # noqa: BLE001 — one query failing is not fatal
            continue
    market = _market_sentiment(market_heads[:12])

    # event detection
    detected: list[dict] = []
    for event in EVENTS:
        headlines: list[dict] = []
        for q in event["queries"]:
            try:
                headlines += _fetch(q)
            except Exception:  # noqa: BLE001 — one query failing is not fatal
                continue
        ev = _detect(event, headlines, lookback_hours, min_score)
        if ev:
            detected.append(ev)

    # every request failed -> honest "unavailable" instead of a fake quiet tape
    if total_fetched == 0:
        return {"ok": False, "fetched_at": fetched_at,
                "market": {"bias": "NEUTRAL", "sentiment": 0.0,
                            "count": 0, "headline": None},
                "events": [], "suggested": [],
                "note": "news feed unavailable right now (all requests failed)"}

    detected.sort(key=lambda e: e["score"], reverse=True)
    detected = detected[:max_events]

    suggested: list[dict] = []
    seen = set()
    for ev in detected:
        for s in _suggest_for(next(e for e in EVENTS if e["id"] == ev["id"])):
            if s["symbol"] in seen:
                continue
            seen.add(s["symbol"])
            suggested.append(s)
    suggested.sort(key=lambda s: (not s["in_watchlist"], s["symbol"]))

    return {
        "ok": True,
        "fetched_at": fetched_at,
        "market": market,
        "events": detected,
        "suggested": suggested,
        "note": (None if detected else
                 "no major event detected in the last 48h — reading the general tape"),
    }


class EventNewsAgent:
    """Major-event scan with a short TTL cache (best-effort)."""

    def __init__(self, ttl: int | None = None, fetcher=None) -> None:
        self._ttl = ttl if ttl is not None else cfg.EVENT_NEWS_TTL_SECONDS
        self._fetcher = fetcher or fetch_google_news
        self._cache: dict = {}
        self._lock = threading.Lock()

    def analyze(self) -> dict:
        with self._lock:
            now = time.time()
            hit = self._cache.get("event")
            if hit and now - hit[0] < self._ttl:
                return hit[1]
            try:
                out = build_report(
                    self._fetcher,
                    max_headlines=cfg.EVENT_NEWS_MAX_HEADLINES,
                    lookback_hours=cfg.EVENT_NEWS_LOOKBACK_HOURS,
                    min_score=cfg.EVENT_NEWS_MIN_SCORE,
                    max_events=cfg.EVENT_NEWS_MAX_EVENTS,
                )
            except Exception as e:  # noqa: BLE001 — news must never break the UI
                out = {"ok": False, "fetched_at": datetime.now(IST).isoformat(
                           timespec="seconds"),
                       "market": {"bias": "NEUTRAL", "sentiment": 0.0,
                                  "count": 0, "headline": None},
                       "events": [], "suggested": [],
                       "note": f"news feed unavailable right now ({type(e).__name__})"}
            self._cache["event"] = (now, out)
            return out


__all__ = ["EventNewsAgent", "EVENTS", "build_report"]
