"""NSE India data client (https://www.nseindia.com).

NSE puts its JSON APIs behind Akamai bot protection. The flow that works from
most residential IPs:

  1. GET the homepage with a browser-like User-Agent to obtain session cookies.
  2. Immediately call the JSON API with the same cookie jar + Referer header.

From datacenter / cloud IPs the option-chain & historical endpoints are often
blocked (HTTP 404/503 with an Akamai challenge). In that case the fetch raises
DataFetchError — the bot never substitutes simulated data for a live read.

Only the Python standard library is used.
"""

from __future__ import annotations

import http.cookiejar
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta

from .models import Candle, OptionChain, OptionLeg, OptionStrike

try:
    import config as cfg  # when run as `python trading_bot/...`
except ImportError:       # when run as `python -m trading_bot.main`
    from .. import config as cfg  # type: ignore

_BASE = "https://www.nseindia.com"


class DataFetchError(RuntimeError):
    """Raised when an upstream data source can't be reached / parsed."""


class NseClient:
    """Thin, session-aware client for the public NSE JSON endpoints."""

    # symbol -> NSE API identifiers
    CHART_NAMES = {
        "NIFTY": "NIFTY 50",
        "BANKNIFTY": "NIFTY BANK",
        "FINNIFTY": "NIFTY FIN SERVICE",
        "MIDCPNIFTY": "NIFTY MID SELECT",
        "NIFTYNXT50": "NIFTY NEXT 50",
    }

    def __init__(self) -> None:
        jar = http.cookiejar.CookieJar()
        self._opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
        self._warmed = False
        self._last_headers: dict[str, str] = {}

    # ------------------------------------------------------------------ HTTP
    def _request(self, url: str, referer: str | None = None) -> str:
        headers = {
            "User-Agent": cfg.USER_AGENT,
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "en-US,en;q=0.9",
            "Connection": "keep-alive",
        }
        if referer:
            headers["Referer"] = referer
        self._last_headers = headers
        last_err: Exception | None = None
        for attempt in range(cfg.HTTP_RETRIES):
            try:
                req = urllib.request.Request(url, headers=headers)
                with self._opener.open(req, timeout=cfg.HTTP_TIMEOUT) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
                if resp.status == 404:
                    raise DataFetchError(f"NSE returned 404 (likely bot-blocked): {url}")
                return raw
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
                last_err = e
                time.sleep(cfg.HTTP_RETRY_DELAY * (attempt + 1))
        raise DataFetchError(f"NSE request failed after {cfg.HTTP_RETRIES} tries: {url} ({last_err})")

    def warmup(self) -> None:
        """Seed session cookies by hitting the homepage (and option-chain page)."""
        if self._warmed:
            return
        try:
            self._request(f"{_BASE}/", referer=None)
            self._request(f"{_BASE}/option-chain", referer=f"{_BASE}/")
        except DataFetchError:
            pass  # some pages 404 under bot rules; cookies may still be set
        self._warmed = True

    # --------------------------------------------------------------- spot ---
    def fetch_spot(self, symbol: str) -> float:
        """Spot price from /api/allIndices. Works even when other NSE APIs are
        bot-blocked (it is the least protected endpoint)."""
        self.warmup()
        raw = self._request(f"{_BASE}/api/allIndices", referer=f"{_BASE}/")
        data = json.loads(raw)
        name = cfg.SYMBOLS[symbol]["all_indices_name"]
        for item in data.get("data", []):
            if item.get("index") == name:
                val = item.get("last")
                if val is not None:
                    return float(val)
        raise DataFetchError(f"index {name!r} not found in NSE /api/allIndices")

    # ------------------------------------------------------- option chain ---
    def fetch_option_chain(self, symbol: str) -> OptionChain:
        """Option chain for index options, normalized into our OptionChain model."""
        if symbol not in cfg.SYMBOLS or cfg.SYMBOLS[symbol]["exchange"] != "NSE":
            raise DataFetchError(f"{symbol} is not an NSE index option — use the BSE client")
        self.warmup()
        url = f"{_BASE}/api/option-chain-indices?symbol={symbol}"
        raw = self._request(url, referer=f"{_BASE}/option-chain")
        data = json.loads(raw)
        records = data.get("records") or {}
        expiries = records.get("expiryDates") or []
        if not expiries:
            raise DataFetchError("no expiry dates in NSE option chain response")
        expiry = expiries[0]
        spot = float(records.get("underlyingValue") or 0.0)
        chain = OptionChain(
            symbol=symbol,
            spot=spot,
            timestamp=datetime.now(),
            source="nse",
            expiries=expiries,
            expiry=expiry,
            underlying_name=self.CHART_NAMES.get(symbol, symbol),
        )
        strikes: dict[float, OptionStrike] = {}
        for row in records.get("data", []):
            strike = float(row.get("strikePrice") or 0.0)
            if strike <= 0:
                continue
            st = strikes.setdefault(strike, OptionStrike(strike=strike))
            ce, pe = row.get("CE"), row.get("PE")
            if ce:
                st.ce = OptionLeg(
                    strike=strike, side="CE",
                    oi=float(ce.get("openInterest") or 0.0),
                    cioi=float(ce.get("changeinOpenInterest") or 0.0),
                    volume=float(ce.get("totalTradedVolume") or 0.0),
                    ltp=float(ce.get("lastPrice") or 0.0),
                    iv=_num_or_none(ce.get("impliedVolatility")),
                    bid=_num_or_none(ce.get("bidprice")),
                    ask=_num_or_none(ce.get("askPrice")),
                )
            if pe:
                st.pe = OptionLeg(
                    strike=strike, side="PE",
                    oi=float(pe.get("openInterest") or 0.0),
                    cioi=float(pe.get("changeinOpenInterest") or 0.0),
                    volume=float(pe.get("totalTradedVolume") or 0.0),
                    ltp=float(pe.get("lastPrice") or 0.0),
                    iv=_num_or_none(pe.get("impliedVolatility")),
                    bid=_num_or_none(pe.get("bidprice")),
                    ask=_num_or_none(pe.get("askPrice")),
                )
        chain.strikes = [strikes[k] for k in sorted(strikes)]
        if not chain.strikes:
            raise DataFetchError("option chain response contained no strikes")
        return chain

    # ------------------------------------------------------------- candles ---
    def fetch_candles(self, symbol: str, days: int = 120) -> list[Candle]:
        """Daily OHLCV candles for an index, from the NSE chart API."""
        chart_name = self.CHART_NAMES.get(symbol) or cfg.SYMBOLS[symbol]["chart_name"]
        self.warmup()
        today = datetime.now()
        frm = (today - timedelta(days=int(days * 1.7) + 30)).strftime("%d-%m-%Y")
        to = today.strftime("%d-%m-%Y")

        # Primary: chart-databyindex (used by nseindia chart page)
        url = (
            f"{_BASE}/api/chart-databyindex?index={urllib.parse.quote(chart_name)}"
            f"&from={frm}&to={to}&period=1day&indices=true"
        )
        raw = self._request(url, referer=f"{_BASE}/chart-page")
        data = json.loads(raw)
        candles = _parse_chart_payload(data)
        if not candles:
            # Fallback: historical/indicesHistory
            url2 = (
                f"{_BASE}/api/historical/indicesHistory?indexType={urllib.parse.quote(chart_name)}"
                f"&from={frm}&to={to}"
            )
            raw2 = self._request(url2, referer=f"{_BASE}/")
            candles = _parse_history_payload(json.loads(raw2))
        if not candles:
            raise DataFetchError(f"no candle data returned for {chart_name}")
        candles.sort(key=lambda c: c.date)   # chronological, oldest first
        return candles[-days:]


# ---------------------------------------------------------------------------
# Parsers
# ---------------------------------------------------------------------------
def _num_or_none(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _parse_chart_payload(data: dict) -> list[Candle]:
    """chart-databyindex returns {grapthData: [[timestamp_ms, o, h, l, c, v], ...]}."""
    out: list[Candle] = []
    for row in data.get("grapthData") or []:
        if len(row) < 5:
            continue
        ts, o, h, l, c = row[0], row[1], row[2], row[3], row[4]
        vol = row[5] if len(row) > 5 else 0.0
        try:
            dt = datetime.fromtimestamp(ts / 1000).strftime("%Y-%m-%d")
        except (TypeError, OSError, ValueError):
            dt = ""
        out.append(Candle(date=dt, open=float(o), high=float(h), low=float(l), close=float(c), volume=float(vol)))
    return out


def _parse_history_payload(data: dict) -> list[Candle]:
    """indicesHistory returns {data: [{CH_CLOSING_PRICE, ...}, ...]} (older shape)."""
    out: list[Candle] = []
    for row in data.get("data") or []:
        try:
            out.append(Candle(
                date=str(row.get("CH_TIMESTAMP", "")),
                open=float(row.get("CH_OPENING_PRICE") or 0),
                high=float(row.get("CH_TRADE_HIGH_PRICE") or 0),
                low=float(row.get("CH_TRADE_LOW_PRICE") or 0),
                close=float(row.get("CH_CLOSING_PRICE") or 0),
                volume=float(row.get("CH_TOTAL_TRADED_VOLUME") or 0),
            ))
        except (TypeError, ValueError):
            continue
    return out
