"""BSE (Bombay Stock Exchange) client — used for SENSEX.

Sensex index options trade on BSE. Unlike NSE, BSE does not expose a stable,
public JSON option-chain endpoint: the web UI is a server-rendered ASP.NET app
and the api.bseindia.com endpoints rotate / are bot-protected. So this client
is best-effort:

  * Sensex spot  -> usually reachable (SensexLive API or the sensex/code/16 page).
  * Sensex candles -> chart API, best effort.
  * Sensex option chain -> frequently unreachable; a failed fetch raises
    DataFetchError so the caller knows the data is not live.

Only the Python standard library is used.
"""

from __future__ import annotations

import html
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta

from .models import Candle, OptionChain, OptionLeg, OptionStrike
from .nse_client import DataFetchError

try:
    import config as cfg  # type: ignore
except ImportError:
    from .. import config as cfg  # type: ignore

_API = "https://api.bseindia.com/BseIndiaAPI/api"
_WWW = "https://www.bseindia.com"

SENSEX_SCRIP_CODE = "16"


class BseClient:
    def __init__(self) -> None:
        self._opener = urllib.request.build_opener()

    def _get(self, url: str, referer: str) -> str:
        req = urllib.request.Request(url, headers={
            "User-Agent": cfg.USER_AGENT,
            "Accept": "application/json, text/html, */*",
            "Accept-Language": "en-US,en;q=0.9",
            "Referer": referer,
        })
        last_err: Exception | None = None
        for attempt in range(cfg.HTTP_RETRIES):
            try:
                with self._opener.open(req, timeout=cfg.HTTP_TIMEOUT) as resp:
                    return resp.read().decode("utf-8", errors="replace")
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
                last_err = e
                time.sleep(cfg.HTTP_RETRY_DELAY * (attempt + 1))
        raise DataFetchError(f"BSE request failed: {url} ({last_err})")

    # ------------------------------------------------------------- spot ----
    def fetch_spot(self) -> float:
        try:
            raw = self._get(f"{_API}/SensexLive/w", referer=f"{_WWW}/")
            data = json.loads(raw)
            val = data.get("Value") or data.get("SensexValue") or data.get("currentValue")
            if val is not None:
                return float(val)
        except (DataFetchError, json.JSONDecodeError, ValueError):
            pass
        # Fallback: parse the SENSEX page for the headline number.
        page = self._get(f"{_WWW}/sensex/code/{SENSEX_SCRIP_CODE}/", referer=f"{_WWW}/")
        m = re.search(r'"currentValue"\s*:\s*"?([\d,]+\.?\d*)', page)
        if not m:
            m = re.search(r'SENSEX</h2>[^<]*<span[^>]*>([\d,]+\.?\d*)', html.unescape(page))
        if m:
            return float(m.group(1).replace(",", ""))
        raise DataFetchError("could not extract SENSEX spot from BSE")

    # ---------------------------------------------------------- candles ----
    def fetch_candles(self, days: int = 120) -> list[Candle]:
        today = datetime.now()
        frm = (today - timedelta(days=int(days * 1.7) + 30)).strftime("%d/%m/%Y")
        to = today.strftime("%d/%m/%Y")
        url = (
            f"{_API}/IndexChartData/w?indexName=SENSEX&fromDate={urllib.parse.quote(frm)}"
            f"&toDate={urllib.parse.quote(to)}"
        )
        raw = self._get(url, referer=f"{_WWW}/indices/")
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as e:
            raise DataFetchError(f"BSE chart response is not JSON: {e}") from e
        candles: list[Candle] = []
        rows = data.get("Data") or data.get("data") or data.get("ChartData") or []
        for r in rows:
            if isinstance(r, dict):
                ts = r.get("TimeStamp") or r.get("Date") or r.get("time") or ""
                o = r.get("Open"); h = r.get("High"); l = r.get("Low"); c = r.get("Close")
                if c is None:
                    continue
                try:
                    dt = datetime.strptime(str(ts)[:10], "%Y-%m-%d").strftime("%Y-%m-%d") if ts else ""
                except ValueError:
                    dt = ""
                candles.append(Candle(
                    date=dt,
                    open=float(o or c), high=float(h or c), low=float(l or c),
                    close=float(c), volume=0.0,
                ))
        if not candles:
            raise DataFetchError("BSE chart API returned no candles")
        candles.sort(key=lambda c: c.date)   # chronological, oldest first
        return candles[-days:]

    # ------------------------------------------------------ option chain ----
    def fetch_option_chain(self) -> OptionChain:
        """Best-effort SENSEX option chain. Raises DataFetchError when blocked."""
        spot = self.fetch_spot()
        # BSE option-chain UI fetches expiries then chain data; try the graph API.
        url = (
            f"{_API}/OptionChainGraph/w?UnderlyingScripCode={SENSEX_SCRIP_CODE}"
            f"&ExpiryDate={datetime.now().strftime('%d-%b-%Y')}"
        )
        raw = self._get(url, referer=f"{_WWW}/markets/optionchain/OptionChain.aspx")
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as e:
            raise DataFetchError(f"BSE option chain is not JSON (likely blocked): {e}") from e

        strikes: dict[float, OptionStrike] = {}
        rows = data.get("Data") or data.get("data") or data.get("OptionChainData") or []
        for r in rows:
            if not isinstance(r, dict):
                continue
            strike = float(r.get("StrikePrice") or r.get("strikePrice") or 0)
            if strike <= 0:
                continue
            st = strikes.setdefault(strike, OptionStrike(strike=strike))
            ce = r.get("CE") or r.get("Call") or r.get("call")
            pe = r.get("PE") or r.get("Put") or r.get("put")
            if isinstance(ce, dict):
                st.ce = OptionLeg(strike=strike, side="CE", oi=float(ce.get("OpenInterest") or ce.get("openInterest") or 0),
                                  cioi=float(ce.get("ChangeInOpenInterest") or ce.get("changeinOpenInterest") or 0),
                                  ltp=float(ce.get("LastPrice") or ce.get("lastPrice") or 0),
                                  iv=_num(ce.get("ImpliedVolatility") or ce.get("impliedVolatility")))
            if isinstance(pe, dict):
                st.pe = OptionLeg(strike=strike, side="PE", oi=float(pe.get("OpenInterest") or pe.get("openInterest") or 0),
                                  cioi=float(pe.get("ChangeInOpenInterest") or pe.get("changeinOpenInterest") or 0),
                                  ltp=float(pe.get("LastPrice") or pe.get("lastPrice") or 0),
                                  iv=_num(pe.get("ImpliedVolatility") or pe.get("impliedVolatility")))
        if not strikes:
            raise DataFetchError("BSE option chain contained no strikes")
        chain = OptionChain(
            symbol="SENSEX", spot=spot, timestamp=datetime.now(), source="bse",
            expiries=[datetime.now().strftime("%d-%b-%Y")], expiry=datetime.now().strftime("%d-%b-%Y"),
            strikes=[strikes[k] for k in sorted(strikes)], underlying_name="SENSEX",
        )
        return chain


def _num(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None
