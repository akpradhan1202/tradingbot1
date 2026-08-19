"""Market-news scanner for the Stocks tab — check the news, not just price.

Alongside the breakout scan, every stock also asks *"what is the market
saying about this stock right now?"*. Headlines are pulled from Google News
RSS (no API key), scored for relevance + sentiment, tagged with catalysts
(earnings, order win, rating change, launch, governance risk, ...) and rolled
up into a BULLISH / BEARISH / NEUTRAL **move bias** with a 0-100 move score,
so a stock coiling under resistance with a positive catalyst stands out from
one that is only quiet.

Best-effort by design: a network failure yields a clean "news feed
unavailable" result, never an error — the breakout scan keeps working.
Pure stdlib (urllib + ElementTree), matching the rest of the bot.
"""
from __future__ import annotations

import email.utils
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone

from trading_bot import config as cfg

IST = timezone(timedelta(hours=5, minutes=30))
_NEWS_URL = "https://news.google.com/rss/search"

_STOPWORDS = {"the", "and", "for", "with", "its", "into", "after", "from",
              "stock", "share", "shares", "nse", "bse", "news", "ltd", "inc"}

_POSITIVE = (
    "surge", "surges", "rall", "gain", "gains", "jump", "jumps", "spike",
    "record high", "all-time high", "52-week high", "upgrade", "upgraded",
    "buy rating", "overweight", "strong buy", "beats", "beat estimates",
    "profit", "profit jump", "order win", "order worth", "contract win",
    "bagged", "wins order", "launch", "unveil", "partnership", "tie-up",
    "expansion", "raise guidance", "hikes target", "target raised",
    "outperform", "positive", "growth", "rises", "soars", "green",
)
_NEGATIVE = (
    "falls", "fell", "drop", "drops", "slump", "slips", "slides", "plunge",
    "crashes", "downgrade", "downgraded", "sell rating", "underweight",
    "reduce", "target cut", "target lowered", "cut to", "loss", "net loss",
    "misses", "below estimates", "probe", "fraud", "scam", "penalty",
    "sebi", "tax notice", "default", "insolvency", "bankruptcy", "warns",
    "warning", "cautious", "weak", "pressure", "worst", "red", "slashes",
    "stock falls", "tumble", "tumbles", "erodes",
)
_NEGATIONS = ("no ", "not ", "without ", "fails to", "unable to")

_CATALYSTS = (
    (re.compile(r"results|quarter|earnings|profit|revenue|q[1-4]\b|dividend"),
     "earnings/results"),
    (re.compile(r"order|contract|bagged|wins? \d|deal worth|defence"), "order/contract"),
    (re.compile(r"upgrade|downgrade|target price|target raised|rating|overweight|underweight"),
     "rating change"),
    (re.compile(r"launch|unveil|announce|introduc"), "launch/announcement"),
    (re.compile(r"sebi|probe|fraud|penalty|scam|tax notice|insolvency|default"),
     "governance risk"),
    (re.compile(r"fundraise|qip|fpo|share sale|stake sale|raise ₹|raises ₹"), "funding/stake"),
    (re.compile(r"guidance|outlook|forecast"), "guidance"),
)


def _query_terms(query: str) -> list[str]:
    """Tokens that make a headline relevant to this stock's query."""
    terms = set()
    for tok in re.findall(r"[a-z0-9]+", query.lower()):
        if len(tok) > 2 and tok not in _STOPWORDS:
            terms.add(tok)
    return list(terms)


def fetch_google_news(query: str, max_items: int = 10) -> list[dict]:
    """Pull recent headlines from Google News RSS (stdlib urllib + ElementTree)."""
    params = urllib.parse.urlencode(
        {"q": query, "hl": "en-IN", "gl": "IN", "ceid": "IN:en"})
    req = urllib.request.Request(
        f"{_NEWS_URL}?{params}",
        headers={"User-Agent": cfg.USER_AGENT,
                 "Accept": "application/rss+xml, text/xml, */*"})
    with urllib.request.urlopen(req, timeout=cfg.HTTP_TIMEOUT) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    root = ET.fromstring(raw)
    out: list[dict] = []
    for item in root.iter("item"):
        title = (item.findtext("title") or "").strip()
        if not title:
            continue
        src = item.find("source")
        out.append({
            "title": title,
            "source": (src.text or "").strip() if src is not None else "",
            "date": (item.findtext("pubDate") or "").strip(),
            "link": (item.findtext("link") or "").strip(),
        })
    return out[:max_items]


def score_headline(title: str, symbol: str, terms: list[str]) -> dict:
    """Relevance + sentiment + catalyst for one headline."""
    t = title.lower()
    relevant = symbol.lower() in t or any(term in t for term in terms)
    if not relevant:
        return {"title": title, "relevant": False, "sentiment": 0.0,
                "score": 0.0, "catalyst": None}

    # count positive/negative keywords, honouring simple negations
    pos = neg = 0
    for word in _POSITIVE:
        i = t.find(word)
        while i != -1:
            before = t[max(0, i - 8):i]
            if not any(before.endswith(n) for n in _NEGATIONS):
                pos += 1
            i = t.find(word, i + 1)
    for word in _NEGATIVE:
        i = t.find(word)
        while i != -1:
            before = t[max(0, i - 8):i]
            if not any(before.endswith(n) for n in _NEGATIONS):
                neg += 1
            i = t.find(word, i + 1)

    if pos and not neg:
        score = 1.0
    elif neg and not pos:
        score = -1.0
    elif pos == neg:
        score = 0.0
    else:
        score = 0.75 if pos > neg else -0.75
    sentiment = "positive" if score > 0 else "negative" if score < 0 else "neutral"

    catalyst = None
    for pattern, tag in _CATALYSTS:
        if pattern.search(t):
            catalyst = tag
            break
    return {"title": title, "relevant": True, "sentiment": sentiment,
            "score": score, "catalyst": catalyst}


def analyze_stock(symbol: str, headlines: list[dict],
                  terms: list[str] | None = None) -> dict:
    """Roll scored headlines up into a move bias for one stock."""
    terms = terms or _query_terms(symbol)
    scored = []
    for h in headlines:
        r = score_headline(h.get("title", ""), symbol, terms)
        if r["relevant"]:
            scored.append({**h, **r})
    if not scored:
        return {"symbol": symbol, "available": False, "bias": "NEUTRAL",
                "sentiment": 0.0, "move_score": 0, "count": 0,
                "catalysts": [], "headlines": [],
                "note": "no recent headlines mentioning this stock"}

    net = sum(s["score"] for s in scored) / len(scored)
    sentiment = round(max(-1.0, min(1.0, net)), 3)
    bias = ("BULLISH" if sentiment >= 0.15
            else "BEARISH" if sentiment <= -0.15 else "NEUTRAL")
    move_score = round(min(100.0, abs(sentiment) * 90.0
                           + min(len(scored), 6) * 6.0))
    catalysts = []
    for s in scored:
        if s["catalyst"] and s["catalyst"] not in catalysts:
            catalysts.append(s["catalyst"])
    note = None
    if bias == "BULLISH":
        note = "news flow is supportive — positive catalysts in the tape"
    elif bias == "BEARISH":
        note = "news flow is negative — caution flagged by the tape"
    return {
        "symbol": symbol, "available": True, "bias": bias,
        "sentiment": sentiment, "move_score": move_score,
        "count": len(scored), "catalysts": catalysts[:4],
        "headlines": scored[:cfg.NEWS_FEED_MAX_HEADLINES], "note": note,
    }


def aggregate_stock_news(stock_news: list[dict], max_feed: int = 50) -> dict:
    """Combine per-stock NewsAgent outputs into one multi-source feed.

    `stock_news` is the list of `analyze_stock`-shaped dicts (one per symbol,
    with `symbol`, `bias` and `headlines`). Returns:

        {feed: [...top stories across all stocks, newest first, deduped...],
         distinct_sources: int, source_list: [outlet names by frequency],
         total_headlines: int}

    Every headline keeps its `symbol` and that stock's news `bias`, so the
    Stocks tab can show "which stock is this story about + how its news is
    reading" in one card. Google News RSS aggregates many outlets already,
    and the `source` field (Hindustan Times, Mint, Business Standard, ...)
    makes the multi-source nature visible.
    """
    feed: list[dict] = []
    seen: set[str] = set()
    sources: dict[str, int] = {}
    for n in stock_news:
        sym = n.get("symbol")
        bias = n.get("bias", "NEUTRAL")
        for h in n.get("headlines", []):
            key = (h.get("title") or "").strip().lower()[:90]
            if not key or key in seen:
                continue
            seen.add(key)
            src = h.get("source") or "?"
            sources[src] = sources.get(src, 0) + 1
            feed.append({"title": h.get("title"), "source": src,
                         "date": h.get("date"), "link": h.get("link"),
                         "symbol": sym, "bias": bias})
    feed.sort(key=lambda h: _rss_ts(h.get("date") or ""), reverse=True)
    return {
        "feed": feed[:max_feed],
        "distinct_sources": len(sources),
        "source_list": sorted(sources, key=sources.get, reverse=True)[:12],
        "total_headlines": sum(len(s.get("headlines", [])) for s in stock_news),
    }


def _rss_ts(pub_date: str) -> float:
    try:
        dt = email.utils.parsedate_to_datetime(pub_date)
        return dt.timestamp() if dt else 0.0
    except (TypeError, ValueError):
        return 0.0


class NewsAgent:
    """Per-symbol news scan with a short TTL cache (best-effort)."""

    def __init__(self, ttl: int | None = None, fetcher=None) -> None:
        self._ttl = ttl if ttl is not None else cfg.NEWS_FEED_TTL_SECONDS
        self._fetcher = fetcher or fetch_google_news
        self._cache: dict = {}
        self._lock = threading.Lock()

    def analyze(self, symbol: str) -> dict:
        with self._lock:
            now = time.time()
            hit = self._cache.get(symbol)
            if hit and now - hit[0] < self._ttl:
                return hit[1]
            query = cfg.NEWS_QUERIES.get(symbol, f"{symbol} stock NSE news")
            try:
                headlines = self._fetcher(query, cfg.NEWS_FEED_MAX_HEADLINES)
                out = analyze_stock(symbol, headlines,
                                    terms=_query_terms(query))
                out["query"] = query
                out["fetched_at"] = datetime.now(IST).isoformat(
                    timespec="seconds")
            except Exception as e:  # noqa: BLE001 — news must never break the scan
                out = {"symbol": symbol, "available": False, "bias": "NEUTRAL",
                       "sentiment": 0.0, "move_score": 0, "count": 0,
                       "catalysts": [], "headlines": [], "query": query,
                       "fetched_at": datetime.now(IST).isoformat(
                           timespec="seconds"),
                       "note": f"news feed unavailable right now ({type(e).__name__})"}
            self._cache[symbol] = (now, out)
            return out


__all__ = ["NewsAgent", "fetch_google_news", "analyze_stock", "score_headline",
           "aggregate_stock_news"]
