"""Upstox broker API client (pure standard library).

Pulls live market data from Upstox's v2/v3 REST APIs so the bot no longer has
to fight NSE's bot protection:

  * option chain      GET /v2/option/chain   (OI, prev-OI, LTP, IV, greeks)
  * historical candles (verified against the live API):
      day/week/month, 1minute, 30minute -> v2
        /v2/historical-candle/{key}/{interval}/{to}/{from}
      5/10/15/60...minute -> v3
        /v3/historical-candle/{key}/minutes/{N}/{to}/{from}
      Intraday lookbacks are clamped to UPSTOX_INTRADAY_MAX_DAYS (~30 days,
      Upstox rejects longer intraday ranges); daily history has no such cap.
  * instrument keys: v3 needs ISIN-form keys (NSE_EQ|INE009A01021); stock
    symbols are resolved via the public instrument master
    (resolve_instrument_key), index keys pass through unchanged.

Authentication is OAuth 2.0 authorization-code flow (see the README and
`main.py --upstox-auth`); a manual access token from the Upstox developer
console also works. The client auto-refreshes the access token once when a
request comes back 401 and a refresh token is available.

No third-party packages — urllib only, matching the rest of the codebase.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta

from trading_bot import config as cfg

API_BASE = "https://api.upstox.com"

# matches intraday interval keys like "5minute", "15minute", "30minute", "60minute"
_INTRADAY_RE = re.compile(r"^(\d+)minute$")
# intervals the v2 historical-candle endpoint supports directly
_V2_INTERVALS = {"1minute", "30minute", "day", "week", "month"}

# ---------------------------------------------------------------------------
# Instrument-master resolution (stock symbol -> ISIN-based v3 key)
# ---------------------------------------------------------------------------
# Upstox v3 REST endpoints need ISIN-based instrument keys (NSE_EQ|INE...),
# NOT the symbol form (NSE_EQ|INFY) that v2 accepts. The public instrument
# master maps trading_symbol -> instrument_key; it is fetched once per
# process and cached for UPSTOX_INSTRUMENT_TTL_SECONDS.
_master_cache: dict = {"fetched_at": 0.0, "symbols": {}}

# Live-quote cache (symbol -> (fetched_at, dict|None)) for the synthetic
# current-day candle. Short TTL so each background poll sees a fresh bar.
_quote_cache: dict[str, tuple[float, dict | None]] = {}
_quote_lock = threading.Lock()
_master_lock = threading.Lock()


def _looks_like_isin_key(key: str) -> bool:
    """NSE_EQ|<12-char ISIN> (or an index/BSE key) is already a concrete key."""
    if key.startswith("NSE_INDEX|") or key.startswith("BSE_INDEX|"):
        return True
    if key.startswith("NSE_EQ|") or key.startswith("BSE_EQ|"):
        suffix = key.split("|", 1)[1]
        return bool(re.fullmatch(r"[A-Z]{2}[0-9A-Z]{10}", suffix))
    return True


def _fetch_master_symbols() -> dict[str, str]:
    """trading_symbol -> instrument_key from the public Upstox instrument
    master. Best effort: on any failure an empty map is returned so calls
    degrade to the symbol-form key (which v2 still accepts)."""
    url = cfg.UPSTOX_INSTRUMENT_MASTER_URL
    req = urllib.request.Request(url, headers={"User-Agent": cfg.USER_AGENT})
    with urllib.request.urlopen(req, timeout=cfg.HTTP_TIMEOUT) as resp:  # noqa: S310
        raw = resp.read()
        if raw[:2] == b"\x1f\x8b":
            import gzip
            data = json.loads(gzip.decompress(raw))
        else:
            data = json.loads(raw)
    rows = data if isinstance(data, list) else (data.get("data") or data.get("instruments") or [])
    out: dict[str, str] = {}
    for it in rows:
        key = it.get("instrument_key") or ""
        sym = it.get("trading_symbol") or ""
        if key.startswith("NSE_EQ|") and sym:
            out[sym] = key
    return out


def resolve_instrument_key(symbol: str, configured: str | None = None) -> str:
    """Return a concrete Upstox instrument key for `symbol`.

    The configured key (NSE_EQ|<SYMBOL> for stocks, NSE_INDEX|... for
    indices) is used as-is when it is already concrete; symbol-form NSE_EQ
    keys are resolved to their ISIN form via the public instrument master.
    Falls back to the configured key when the master is unreachable.
    """
    key = configured or cfg.UPSTOX_INSTRUMENTS.get(symbol.upper(), "")
    if not key or _looks_like_isin_key(key):
        return key
    if not key.startswith("NSE_EQ|"):
        return key
    now = time.time()
    with _master_lock:
        if now - _master_cache["fetched_at"] > cfg.UPSTOX_INSTRUMENT_TTL_SECONDS:
            try:
                _master_cache["symbols"] = _fetch_master_symbols()
            except Exception:  # noqa: BLE001 — master is best effort
                pass
            _master_cache["fetched_at"] = now
        resolved = _master_cache["symbols"].get(symbol.upper())
    return resolved or key


class UpstoxError(Exception):
    pass


class UpstoxClient:
    def __init__(self) -> None:
        self.client_id = cfg.UPSTOX_CLIENT_ID
        self.client_secret = cfg.UPSTOX_CLIENT_SECRET
        self.redirect_uri = cfg.UPSTOX_REDIRECT_URI
        self.access_token = cfg.UPSTOX_ACCESS_TOKEN
        self.refresh_token = cfg.UPSTOX_REFRESH_TOKEN
        self._expires_at: float = 0.0
        self._token_file = cfg.UPSTOX_TOKEN_FILE
        self._load_token_file()

    # ------------------------------------------------------------------ auth
    @property
    def available(self) -> bool:
        """True when we hold an access token (or can mint one by refreshing)."""
        return bool(self.access_token or (self.refresh_token and self.client_id and self.client_secret))

    @property
    def token_source(self) -> str:
        if self.access_token:
            return "upstox"
        if self.refresh_token and self.client_id and self.client_secret:
            return "upstox"
        return "none"

    def authorize_url(self, state: str = "") -> str:
        """Step 1 of the OAuth flow — the URL the user opens to log in."""
        q = urllib.parse.urlencode({
            "response_type": "code",
            "client_id": self.client_id,
            "redirect_uri": self.redirect_uri,
            "state": state,
        })
        return f"{API_BASE}/v2/login/authorization/dialog?{q}"

    def exchange_code(self, code: str) -> dict:
        """Step 3 — swap the one-time authorization code for tokens."""
        data = self._token_call({
            "code": code,
            "grant_type": "authorization_code",
        })
        self._store_tokens(data)
        return data

    def refresh_access_token(self) -> dict:
        if not (self.refresh_token and self.client_id and self.client_secret):
            raise UpstoxError("cannot refresh: UPSTOX_REFRESH_TOKEN / client id/secret not set")
        data = self._token_call({
            "refresh_token": self.refresh_token,
            "grant_type": "refresh_token",
        })
        self._store_tokens(data)
        return data

    def _token_call(self, extra: dict) -> dict:
        form = {
            "client_id": self.client_id,
            "client_secret": self.client_secret,
            "redirect_uri": self.redirect_uri,
            **extra,
        }
        body = urllib.parse.urlencode(form).encode()
        req = urllib.request.Request(
            f"{API_BASE}/v2/login/authorization/token", data=body,
            headers={"accept": "application/json",
                     "Content-Type": "application/x-www-form-urlencoded"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=cfg.HTTP_TIMEOUT) as resp:  # noqa: S310 — https only
            data = json.loads(resp.read().decode())
        if not data.get("access_token"):
            raise UpstoxError(f"token exchange failed: {data}")
        return data

    def _store_tokens(self, data: dict) -> None:
        self.access_token = data.get("access_token", self.access_token)
        if data.get("refresh_token"):
            self.refresh_token = data["refresh_token"]
        if data.get("expires_in"):
            self._expires_at = time.time() + float(data["expires_in"])
        self.save_tokens()

    def save_tokens(self, access_token: str | None = None,
                    refresh_token: str | None = None) -> str:
        """Persist the current tokens to the token file. Returns the file path.

        Used by the CLI to store a manually-generated token from the Upstox
        developer console, and called automatically on every exchange/refresh.
        """
        if access_token:
            self.access_token = access_token
        if refresh_token:
            self.refresh_token = refresh_token
        if not self._token_file:
            return ""
        try:
            parent = os.path.dirname(self._token_file)
            if parent:
                os.makedirs(parent, exist_ok=True)
            flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
            if hasattr(os, "O_NOFOLLOW"):
                flags |= os.O_NOFOLLOW
            fd = os.open(self._token_file, flags, 0o600)  # noqa: SIM115
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump({"access_token": self.access_token,
                           "refresh_token": self.refresh_token,
                           "expires_at": self._expires_at}, fh)
            return self._token_file
        except OSError:
            return ""  # token persistence is best-effort

    def _load_token_file(self) -> None:
        if not self._token_file or not os.path.exists(self._token_file):
            return
        try:
            with open(self._token_file, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            self.access_token = data.get("access_token", self.access_token)
            self.refresh_token = data.get("refresh_token", self.refresh_token)
            self._expires_at = float(data.get("expires_at", 0.0) or 0.0)
        except (OSError, ValueError):
            pass

    def token_file_path(self) -> str:
        return self._token_file

    def ensure_token(self) -> None:
        """Make a usable access token available, refreshing proactively when the
        saved one has expired (so restarts just work). Raises UpstoxError when
        nothing is configured."""
        if self.access_token and self._expires_at and time.time() >= self._expires_at \
                and self.refresh_token:
            self.refresh_access_token()
        if not self.access_token:
            if self.available and self.refresh_token:
                self.refresh_access_token()
            if not self.access_token:
                raise UpstoxError(
                    "no Upstox access token - set UPSTOX_ACCESS_TOKEN (see README "
                    "'Upstox data', or run `python trading_bot/main.py --upstox-auth`)")

    # -------------------------------------------------------------- requests
    def _curl_json(self, method: str, url: str, headers: dict,
                   body: bytes | None, timeout: int) -> tuple[int, dict] | None:
        """Fallback transport via Windows curl.exe (Schannel TLS). Cloudflare's
        bot protection flags Python urllib's TLS fingerprint (HTTP 403 error
        1010) but passes curl's Schannel handshake, so when urllib is 403'd we
        retry the exact same request through curl to keep live data flowing.
        Returns None when curl is unavailable or the response isn't JSON."""
        import shutil
        import subprocess
        if shutil.which("curl.exe") is None:
            return None
        cmd = ["curl.exe", "-s", "--max-time", str(timeout), "-X", method,
               "-w", "\n%{http_code}"]
        for k, v in headers.items():
            cmd += ["-H", f"{k}: {v}"]
        if body is not None:
            cmd += ["--data-binary", "@-"]
        cmd.append(url)
        try:
            proc = subprocess.run(cmd, input=body, capture_output=True,
                                  timeout=timeout + 10, check=False)
        except (subprocess.SubprocessError, OSError):  # noqa: BLE001
            return None
        out = proc.stdout.decode("utf-8", "replace").strip()
        if not out or "\n" not in out:
            return None
        payload, _, code_line = out.rpartition("\n")
        try:
            status = int(code_line.strip())
        except ValueError:
            return None
        try:
            return status, json.loads(payload)
        except json.JSONDecodeError:
            return None

    def _request_json(self, method: str, path: str, params: dict | None = None,
                      form: dict | None = None) -> dict:
        self.ensure_token()

        def _call() -> tuple[int, dict]:
            url = f"{API_BASE}{path}"
            if params:
                url += "?" + urllib.parse.urlencode(params)
            headers = {
                "accept": "application/json",
                "Authorization": f"Bearer {self.access_token}",
                "User-Agent": cfg.USER_AGENT,
            }
            if form is not None:
                headers["Content-Type"] = "application/x-www-form-urlencoded"
                body = urllib.parse.urlencode(form).encode()
            else:
                body = None
            try:
                req = urllib.request.Request(url, data=body, headers=headers,
                                             method=method)
                with urllib.request.urlopen(req, timeout=cfg.HTTP_TIMEOUT) as resp:  # noqa: S310
                    return resp.status, json.loads(resp.read().decode())
            except urllib.error.HTTPError as e:
                # Cloudflare flags urllib's TLS fingerprint (403 error 1010)
                # while Windows curl.exe (Schannel) passes — retry via curl.
                if e.code == 403:
                    got = self._curl_json(method, url, headers, body,
                                          cfg.HTTP_TIMEOUT)
                    if got is not None:
                        return got
                raise

        for attempt in range(cfg.HTTP_RETRIES):
            try:
                status, data = _call()
            except UpstoxError:
                raise
            except Exception as e:  # noqa: BLE001 — network error, retry
                if attempt == cfg.HTTP_RETRIES - 1:
                    raise UpstoxError(f"Upstox request failed: {e}") from e
                time.sleep(cfg.HTTP_RETRY_DELAY)
                continue
            if status == 401 and self.refresh_token and attempt == 0:
                self.refresh_access_token()
                continue
            if status in (429, 403):
                # Rate-limited / blocked (Cloudflare bot protection). One short
                # wait lets a transient limit clear; then fail fast so the
                # server can serve cached data instead of hanging the request.
                if attempt == 0:
                    time.sleep(3.0)
                    continue
                raise UpstoxError(
                    "Upstox API is blocking this client (HTTP 429/403 rate "
                    "limit or bot protection) - wait a few minutes and retry")
            if status != 200:
                raise UpstoxError(f"Upstox HTTP {status}: {json.dumps(data)[:200]}")
            return data
        raise UpstoxError("Upstox request failed")  # pragma: no cover

    # ------------------------------------------------------------- market data
    _EXPIRY_LADDER = ["current_week", "next_week", "current_month", "next_month"]

    def option_chain(self, symbol: str, expiry: str = "current_week") -> dict:
        """Raw option-chain payload for `symbol` (see `parse_option_chain`).

        `expiry` may be a keyword (current_week / next_week / current_month / ...)
        or an explicit YYYY-MM-DD date. Keywords walk a fallback ladder to the
        first non-empty expiry: right after a weekly expiry, Upstox's
        `current_week` can legitimately return an empty chain while `next_week`
        already carries the live contracts, so the bot silently picks the next
        actively-traded expiry instead of giving up.
        """
        key = cfg.UPSTOX_INSTRUMENTS.get(symbol.upper())
        if not key:
            raise UpstoxError(f"no Upstox instrument key for {symbol}")
        tried: list[str] = []
        for exp in self._expiry_candidates(expiry):
            tried.append(exp)
            data = self._request_json(
                "GET", "/v2/option/chain",
                params={"instrument_key": key, "expiry_date": exp})
            if data.get("status") == "success" and data.get("data"):
                return data
        raise UpstoxError(
            f"option chain returned no data for {symbol} "
            f"(tried expiry: {' -> '.join(tried)})")

    def _expiry_candidates(self, expiry: str) -> list[str]:
        """Ladder of expiry values to try, in order. Explicit dates are used
        as-is (no fallback); keywords walk forward through the ladder."""
        if expiry not in self._EXPIRY_LADDER:
            return [expiry]
        idx = self._EXPIRY_LADDER.index(expiry)
        return self._EXPIRY_LADDER[idx:]

    def candles(self, symbol: str, days: int = 70, interval: str = "day") -> list:
        """OHLC candles as raw rows [[ts, o, h, l, c, vol], ...], newest last.

        interval accepts the Upstox candle keys: "day", "week", "month",
        "1minute", "5minute", "15minute", "30minute", "60minute", ...

        Endpoint selection (verified against the live API):
        * 1minute / 30minute / day / week / month -> v2
          /v2/historical-candle/{key}/{interval}/{to}/{from} (v2 accepts both
          symbol-form and ISIN-form NSE_EQ keys, and index keys too);
        * other minute intervals (5/10/15/60...) -> v3
          /v3/historical-candle/{key}/minutes/{N}/{to}/{from}, with the
          lookback clamped to UPSTOX_INTRADAY_MAX_DAYS (~30) because Upstox
          rejects longer intraday ranges.

        Stock keys are resolved from the symbol form (NSE_EQ|INFY) to the
        ISIN form (NSE_EQ|INE009A01021) the v3 API requires."""
        base = cfg.UPSTOX_INSTRUMENTS.get(symbol.upper())
        if not base:
            raise UpstoxError(f"no Upstox instrument key for {symbol}")
        key = resolve_instrument_key(symbol.upper(), base)
        now = datetime.now().date()
        to_date = now.isoformat()
        intraday_match = _INTRADAY_RE.match(interval)
        if intraday_match and interval not in _V2_INTERVALS:
            # 5-minute and coarser-than-30-minute intraday: v3 minutes/N path
            lookback = min(int(days * 1.6) + 5, cfg.UPSTOX_INTRADAY_MAX_DAYS)
            from_date = (now - timedelta(days=lookback)).isoformat()
            data = self._request_json(
                "GET", f"/v3/historical-candle/{urllib.parse.quote(key)}/minutes/"
                       f"{intraday_match.group(1)}/{to_date}/{from_date}")
        else:
            # 1minute / 30minute / day / week / month: v2 path (works for
            # stocks and indices alike). Intraday 1m/30m is capped at the
            # same ~30-day window as the v3 minute path.
            if intraday_match:
                lookback = min(int(days * 1.6) + 5, cfg.UPSTOX_INTRADAY_MAX_DAYS)
                from_date = (now - timedelta(days=lookback)).isoformat()
            else:
                from_date = (now - timedelta(days=int(days * 1.6) + 5)).isoformat()
            data = self._request_json(
                "GET", f"/v2/historical-candle/{urllib.parse.quote(key)}/{interval}"
                       f"/{to_date}/{from_date}")
        rows = (data.get("data") or {}).get("candles") or []
        return [list(r) for r in rows]

    def live_quote(self, symbol: str) -> dict | None:
        """Today's live OHLC via /v2/market-quote/quotes.

        Returns ``{date, open, high, low, close, volume}`` (the day's OHLC
        plus the latest price) or None when the quote is unavailable. This is
        the ONLY Upstox endpoint that carries the current session's price
        action: the historical-candle API lags a full trading day for
        intraday intervals, so the quote is used to build the synthetic
        current-day candle (see ``append_live_day_candle``). TTL-cached."""
        key = resolve_instrument_key(
            symbol.upper(), cfg.UPSTOX_INSTRUMENTS.get(symbol.upper(), ""))
        if not key:
            return None
        now = time.time()
        with _quote_lock:
            hit = _quote_cache.get(key)
            if hit and now - hit[0] < cfg.UPSTOX_QUOTE_TTL_SECONDS:
                return hit[1]
        try:
            enc = urllib.parse.quote(key, safe="")
            data = self._request_json(
                "GET", f"/v2/market-quote/quotes?instrument_key={enc}")
            quotes = (data.get("data") or {})
            q = next(iter(quotes.values()), None) or {}
            ohlc = q.get("ohlc") or {}
            last = q.get("last_price") or ohlc.get("close")
            if not ohlc.get("open") or not last:
                out = None
            else:
                out = {
                    "date": q.get("timestamp") or datetime.now().isoformat(timespec="seconds"),
                    "open": float(ohlc["open"]),
                    "high": float(ohlc["high"]),
                    "low": float(ohlc["low"]),
                    "close": float(last),
                    "volume": float(q.get("volume") or 0.0),
                }
        except Exception:  # noqa: BLE001 — quote is best-effort
            out = None
        with _quote_lock:
            _quote_cache[key] = (now, out)
        return out


# ---------------------------------------------------------------------------
# Live current-day candle
# ---------------------------------------------------------------------------
def append_live_day_candle(candles: list, symbol: str, make=None,
                           now=None, client=None) -> tuple[list, dict | None]:
    """Append a synthetic current-day candle built from the live market quote.

    Upstox's historical-candle API returns intraday bars only up to the
    previous trading day, so during the session the latest real bar is always
    stale. When the last historical bar is NOT today (or is older), the live
    quote's day-OHLC is appended so candle/technical agents and the live
    learner actually see today's move (open/high/low/latest close).

    ``make`` converts the dict row to the caller's candle type (default:
    append the dict as-is). Returns ``(candles, info)`` where ``info`` is
    ``{appended, date, open, high, low, close}`` or None when nothing was
    appended (bar already fresh, quote unavailable, or no token)."""
    if not candles:
        return candles, None
    last = candles[-1]
    last_date = str(getattr(last, "date", None) or (last.get("date") if isinstance(last, dict) else ""))
    if not last_date:
        return candles, None
    today = (now or datetime.now()).date().isoformat()
    if str(last_date)[:10] >= today:
        return candles, None
    client = client or UpstoxClient()
    if not client.available:
        return candles, None
    q = client.live_quote(symbol)
    if not q:
        return candles, None
    out = list(candles)
    out.append(make(q) if make else q)
    info = {"appended": True, "date": q["date"], "open": q["open"],
            "high": q["high"], "low": q["low"], "close": q["close"]}
    return out, info


# ---------------------------------------------------------------------------
# Parsing helpers (used by the engine provider)
# ---------------------------------------------------------------------------
def parse_option_chain(payload: dict, symbol: str) -> dict:
    """Turn the /v2/option/chain payload into {spot, expiry, rows}."""
    rows = payload.get("data") or []
    spot = 0.0
    expiry = ""
    parsed = []
    for item in rows:
        strike = float(item.get("strike_price") or 0)
        if not spot:
            spot = float(item.get("underlying_spot_price") or 0.0)
        expiry = item.get("expiry") or expiry
        parsed.append({
            "strike": strike,
            "ce": _parse_leg(item.get("call_options")),
            "pe": _parse_leg(item.get("put_options")),
        })
    if spot <= 0 and rows:
        spot = float(rows[0].get("underlying_spot_price") or 0.0)
    return {"spot": spot, "expiry": expiry, "rows": parsed}


def _parse_leg(leg: dict | None) -> dict | None:
    if not leg or not isinstance(leg, dict):
        return None
    md = leg.get("market_data") or {}
    gk = leg.get("option_greeks") or {}
    iv = gk.get("iv")
    # Upstox reports IV in percent (e.g. 13.5 = 13.5%); normalise to fraction.
    if iv is not None:
        iv = float(iv) / 100.0 if abs(float(iv)) > 5.0 else float(iv)
    return {
        "ltp": _num(md.get("ltp")),
        "oi": _num(md.get("oi")),
        "prev_oi": _num(md.get("prev_oi")),
        "volume": _num(md.get("volume")),
        "bid": _num(md.get("bid_price")),
        "ask": _num(md.get("ask_price")),
        "iv": iv,
        "delta": _num(gk.get("delta")),
        "gamma": _num(gk.get("gamma")),
        "theta": _num(gk.get("theta")),
        "vega": _num(gk.get("vega")),
    }


def parse_candles(rows: list, days: int = 70) -> list[dict]:
    """Rows -> [{date, open, high, low, close, volume}], oldest first, newest last.

    Daily candles (midnight timestamps) get a plain date ("2026-08-12");
    intraday candles keep the full ISO timestamp ("2026-08-14T09:15:00").
    Upstox returns candles newest-first; this normalises to chronological
    order so every consumer (agents, self-test walk-forward) can rely on
    candles[-1] being the most recent bar."""
    out = []
    for r in rows:
        if len(r) < 5:
            continue
        ts = str(r[0])
        date = ts[:10]
        # a non-midnight time component means an intraday bar -> keep it
        if len(ts) > 10 and ts[10:19] != "T00:00:00":
            date = ts[:19]
        out.append({"date": date, "open": _num(r[1]), "high": _num(r[2]),
                    "low": _num(r[3]), "close": _num(r[4]),
                    "volume": _num(r[5]) if len(r) > 5 else 0.0})
    out.sort(key=lambda c: c["date"])
    return out[-days:]


def _num(v) -> float:
    try:
        return float(v) if v is not None else 0.0
    except (TypeError, ValueError):
        return 0.0
